#!/usr/bin/env python3

import cv2
import json
import logging
import numpy as np
import pandas as pd
import rasterio
import torch

from pathlib import Path
from typing import List, Optional
from sklearn.cluster import MiniBatchKMeans

# ============================================================================
# CONSTANTS & CONFIG
# ============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATCH_SIZE = 256 # tamanho do patch (256x256)
BLOCK_SIZE = 64 # tamanho do bloco para features locais (loc_mean_std, loc_var_mean)
GRAD_KSIZE = 5 # tamanho do kernel para cálculo do gradiente Sobel

DINOV2_MAX_PATCHES_PER_SCENE = 250 # nº maximo de patches aleatórios por cena normal para construir o memory bank
DINOV2_NUM_CLUSTERS = 150 # nº de clusters para K-means no memory bank
DINOV2_BATCH_SIZE = 16 # tamanho do batch para extração de features DINOv2

REFERENCE_SCENES = [
    "aukerman", "sance", "toledo", "sheffield-park-1",
    "sheffield-park-3", "helenenschacht", "wietrznia",
    "aricanduva-1", "puerto-maldonado"
]

# ============================================================================
# LOGs
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# FEATURE SELECTION CONFIG
# ============================================================================

class FeatureSelectionConfig:
    FEATURE_NAMES = [
        "nan_frac_mean", "std_raw_mean", "std_raw_max", "iqr_mean", "iqr_max",
        "grad_mean_mean", "grad_p95_mean", "grad_p95_max", "grad_std_mean",
        "loc_var_mean_mean", "coeff_var_mean", "dino_dist_mean", "dino_dist_max"
    ]

    @classmethod
    def feature_names(cls) -> List[str]:
        return cls.FEATURE_NAMES


# ============================================================================
# DSM FEATURE EXTRACTION
# ============================================================================

import scipy.stats

class DSMFeatureExtractor:
    ALL_FEATURE_NAMES = [
        "nan_frac", "std_raw", "skew", "kurt", "iqr",
        "grad_mean", "grad_std", "grad_p95", "loc_mean_std",
        "loc_var_mean", "coeff_var"
    ]

    @staticmethod
    def extract(patch_dsm: np.ndarray) -> np.ndarray:
        valid_mask = ~np.isnan(patch_dsm)
        valid = patch_dsm[valid_mask].ravel()
        total_px = patch_dsm.size

        nan_fraction = 1.0 - len(valid) / total_px

        if len(valid) < 100:
            return np.zeros(11, dtype=np.float32)

        std_raw = float(np.std(valid))
        skewness = float(scipy.stats.skew(valid)) if std_raw > 1e-5 else 0.0
        kurtosis = float(scipy.stats.kurtosis(valid)) if std_raw > 1e-5 else 0.0
        skewness = 0.0 if np.isnan(skewness) else skewness
        kurtosis = 0.0 if np.isnan(kurtosis) else kurtosis

        p5, p95 = np.percentile(valid, [5, 95])
        iqr_p5_p95 = float(p95 - p5)

        denom = max(p95 - p5, 1e-6)
        dsm_norm = np.clip((patch_dsm - p5) / denom, 0.0, 1.0)
        dsm_norm = np.nan_to_num(dsm_norm, nan=0.5).astype(np.float32)

        gx = cv2.Sobel(dsm_norm, cv2.CV_64F, 1, 0, ksize=GRAD_KSIZE)
        gy = cv2.Sobel(dsm_norm, cv2.CV_64F, 0, 1, ksize=GRAD_KSIZE)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        grad_flat = grad_mag[valid_mask].ravel()

        grad_mean = float(np.mean(grad_flat))
        grad_std = float(np.std(grad_flat))
        grad_p95 = float(np.percentile(grad_flat, 95))

        H, W = dsm_norm.shape
        block_means, block_stds = [], []
        step = max(16, BLOCK_SIZE)

        for y in range(0, H - step, step):
            for x in range(0, W - step, step):
                b_vals = dsm_norm[y : y + step, x : x + step][
                    valid_mask[y : y + step, x : x + step]
                ]
                if b_vals.size >= step:
                    block_means.append(float(np.mean(b_vals)))
                    block_stds.append(float(np.std(b_vals)))

        local_mean_std = float(np.std(block_means)) if len(block_means) >= 4 else 0.0
        local_var_mean = float(np.mean(block_stds)) if len(block_stds) >= 4 else 0.0

        coeff_var = float(std_raw / (abs(np.mean(valid)) + 1e-6))

        return np.nan_to_num(
            np.array(
                [
                    nan_fraction, std_raw, skewness, kurtosis, iqr_p5_p95,
                    grad_mean, grad_std, grad_p95, local_mean_std,
                    local_var_mean, coeff_var
                ],
                dtype=np.float32
            )
        )

    @staticmethod
    def get_selected(all_features: np.ndarray) -> List[float]:
        """
        Seleciona 11 features a partir de todas.

        """
        return all_features.tolist()

    @staticmethod
    def get_selected_names() -> List[str]:
        return DSMFeatureExtractor.ALL_FEATURE_NAMES


# ============================================================================
# DINOV2 FEATURE EXTRACTION
# ============================================================================

class DINOv2FeatureExtractor:
    """Extrai features visuais via DINOv2."""

    FEATURE_NAMES = ["dino_dist"]

    def __init__(self):
        self.model: Optional[torch.nn.Module] = None
        self.memory_bank: Optional[torch.Tensor] = None

    def load_model(self) -> None:
        if self.model is None:
            logger.info("🔷 Carregando DINOv2 vit_b14...")
            self.model = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitb14", pretrained=True
            ).to(DEVICE).eval()
            logger.info(f"✓ DINOv2 carregado em {DEVICE}")

    def _preprocess_image(self, rgb: np.ndarray) -> torch.Tensor:
        img = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        return torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0)

    def build_memory_bank(self, rgb_patches: List[np.ndarray]) -> None:
        self.load_model()
        logger.info(f"🔷 Extraindo embeddings de {len(rgb_patches)} patches normais...")

        features_list = []
        with torch.no_grad():
            for i in range(0, len(rgb_patches), DINOV2_BATCH_SIZE):
                batch = rgb_patches[i : i + DINOV2_BATCH_SIZE]
                batch_tensors = torch.cat(
                    [self._preprocess_image(p) for p in batch]
                ).to(DEVICE)
                features_list.append(self.model(batch_tensors).cpu())

        all_features = torch.cat(features_list, dim=0).numpy()

        logger.info(f"🔷 Aplicando K-means com {DINOV2_NUM_CLUSTERS} clusters...")
        kmeans = MiniBatchKMeans(
            n_clusters=min(DINOV2_NUM_CLUSTERS, len(all_features)),
            random_state=42,
            batch_size=256
        )
        kmeans.fit(all_features)

        centroides = torch.from_numpy(kmeans.cluster_centers_).to(DEVICE)
        self.memory_bank = torch.nn.functional.normalize(centroides, p=2, dim=1)
        logger.info(f"✓ Memory bank construído com {self.memory_bank.shape[0]} protótipos")

    def get_anomaly_score(self, rgb_patch: np.ndarray) -> float:
        if self.memory_bank is None:
            raise ValueError("Memory bank não construído.")

        self.load_model()

        with torch.no_grad():
            img_tensor = self._preprocess_image(rgb_patch).to(DEVICE)
            feat = torch.nn.functional.normalize(self.model(img_tensor), p=2, dim=1)
            dist = torch.cdist(feat, self.memory_bank)
            score = torch.topk(dist, 1, largest=False, dim=1)[0].mean().item()

        return float(score)


# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================

def extract_dataset_features(
    config_path: str,
    output_csv: str = "dataset_features.csv",
    output_info: str = "feature_selection.json"
) -> None:
    """
    Pipeline de extração com feature selection balance equilibrada.

    Reduz 24 → 13 features mantendo poder discriminativo.
    """

    # 1. Carregar
    logger.info(f"\n[ETAPA 1] Carregando configurações de {config_path}...")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    dataset_root = Path(config["dataset_root"])
    logger.info(f"Dataset root: {dataset_root}")

    dsm_extractor = DSMFeatureExtractor()
    dinov2_extractor = DINOv2FeatureExtractor()

    # 2. Memory Bank
    logger.info("\n" + "=" * 100)
    logger.info("ETAPA 2: Construindo Memory Bank DINOv2")
    logger.info("=" * 100)

    normal_rgb_patches = []
    normal_scenes = [
        s for s in config["scenes"]
        if s["label"] == "Normal" and s["scene_id"] in REFERENCE_SCENES
    ]

    logger.info(f"Coletando patches de {len(normal_scenes)} cenas normais...")

    for scene in normal_scenes:
        rgb_path = dataset_root / scene["folder"] / "odm_orthophoto" / "odm_orthophoto.tif"

        if not rgb_path.exists():
            logger.warning(f"RGB não encontrado: {rgb_path}")
            continue

        rgb_full = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
        H, W = rgb_full.shape[:2]

        for _ in range(DINOV2_MAX_PATCHES_PER_SCENE):
            y = np.random.randint(0, max(1, H - PATCH_SIZE))
            x = np.random.randint(0, max(1, W - PATCH_SIZE))
            patch = rgb_full[y : y + PATCH_SIZE, x : x + PATCH_SIZE]

            if patch.shape == (PATCH_SIZE, PATCH_SIZE, 3):
                normal_rgb_patches.append(patch)

    dinov2_extractor.build_memory_bank(normal_rgb_patches)

    # salvar memory bank para train_pipeline usar
    memory_bank_file = Path("./models/dinov2_memory_bank_intermediate.pth")
    if dinov2_extractor.memory_bank is not None:
        memory_bank_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"centroides": dinov2_extractor.memory_bank.cpu().numpy()},
            memory_bank_file
        )
        logger.info(f"✓ Memory bank salvo (intermediário): {memory_bank_file}")
        logger.info(f"  Será incluído nos modelos durante o treinamento")

    # 3. Extração
    logger.info("\n" + "=" * 100)
    logger.info("ETAPA 3: Extraindo Features")
    logger.info("=" * 100)

    dataset_rows = []
    all_scenes = config["scenes"]
    logger.info(f"Processando {len(all_scenes)} cenas...")

    for scene_idx, scene in enumerate(all_scenes, 1):
        scene_id = scene["scene_id"]
        true_label = 1 if scene["label"] == "Defeituoso" else 0

        dsm_path = dataset_root / scene["folder"] / "odm_dem" / "dsm.tif"
        rgb_path = dataset_root / scene["folder"] / "odm_orthophoto" / "odm_orthophoto.tif"

        if not dsm_path.exists() or not rgb_path.exists():
            logger.warning(f"[{scene_idx}/{len(all_scenes)}] Dados faltando: {scene_id}")
            continue

        with rasterio.open(dsm_path) as src:
            dsm_full = src.read(1).astype(np.float32)
            dsm_full[dsm_full == src.nodata] = np.nan

        rgb_full = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)

        if rgb_full.shape[:2] != dsm_full.shape:
            rgb_full = cv2.resize(rgb_full, (dsm_full.shape[1], dsm_full.shape[0]))

        H, W = dsm_full.shape

        feature_aggregators = {
            "nan_frac": [], "std_raw": [], "skew": [], "kurt": [], "iqr": [],
            "grad_mean": [], "grad_std": [], "grad_p95": [], "loc_mean_std": [],
            "loc_var_mean": [], "coeff_var": []
        }
        dino_distances = []

        for y in range(0, H - PATCH_SIZE, PATCH_SIZE):
            for x in range(0, W - PATCH_SIZE, PATCH_SIZE):
                patch_dsm = dsm_full[y : y + PATCH_SIZE, x : x + PATCH_SIZE]

                if np.isnan(patch_dsm).sum() / patch_dsm.size > 0.8:
                    continue

                # DSM: extrair 11 features
                all_dsm_features = dsm_extractor.extract(patch_dsm)
                for i, feat_name in enumerate(DSMFeatureExtractor.ALL_FEATURE_NAMES):
                    feature_aggregators[feat_name].append(all_dsm_features[i])

                # DINOv2: 2 features
                patch_rgb = rgb_full[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                dino_score = dinov2_extractor.get_anomaly_score(patch_rgb)
                dino_distances.append(dino_score)

        # Agregar: MEAN e MAX para cada feature
        if len(feature_aggregators["std_raw"]) > 0:
            n_patches = len(feature_aggregators["std_raw"])

            row = {"scene_id": scene_id, "label": true_label, "n_patches": n_patches}

            # Agregar DSM features: mean e max
            for feat_name in DSMFeatureExtractor.ALL_FEATURE_NAMES:
                values = np.array(feature_aggregators[feat_name])
                row[f"{feat_name}_mean"] = float(np.mean(values))
                row[f"{feat_name}_max"] = float(np.max(values))

            # Agregar DINOv2: mean e max
            dino_arr = np.array(dino_distances)
            row["dino_dist_mean"] = float(np.mean(dino_arr))
            row["dino_dist_max"] = float(np.max(dino_arr))

            dataset_rows.append(row)

            logger.info(
                f"[{scene_idx}/{len(all_scenes)}] ✓ {scene_id:30s} "
                f"({n_patches:3d} patches, label={true_label})"
            )
        else:
            logger.warning(f"[{scene_idx}/{len(all_scenes)}] Nenhum patch extraído: {scene_id}")

    # 4. Selecionar 13 features (5 DSM mean/max + 1 DINOv2 mean/max)
    logger.info("\n" + "=" * 100)
    logger.info("ETAPA 4: Selecionando 13 Features e Salvando")
    logger.info("=" * 100)

    # DataFrame com TODAS as features
    df_all = pd.DataFrame(dataset_rows)

    # Selecionar as 13 features
    selected_cols = ["scene_id", "label", "n_patches"] + FeatureSelectionConfig.feature_names()
    available_cols = [col for col in selected_cols if col in df_all.columns]
    df_selected = df_all[available_cols]

    df_selected.to_csv(output_csv, index=False)

    logger.info(f"Dataset salvo: {output_csv}")
    logger.info(f"Shape: {df_selected.shape[0]} × {df_selected.shape[1]}")
    logger.info(f"Classes: Normal={sum(df_selected['label']==0)}, Defeituoso={sum(df_selected['label']==1)}")

    # 5. Metadados
    feature_selection_meta = {
        "version": "v1.0",
        "timestamp": pd.Timestamp.now().isoformat(),
        "feature_names": FeatureSelectionConfig.feature_names(),
        "strategy": "Conservadora: manter features MAX críticas + remover instáveis",
        "reduction": {
            "before": 24,
            "after": 13,
            "percent_reduction": "42%"
        },
        "samples_per_features_ratio": f"{df_selected.shape[0] / (df_selected.shape[1] - 3):.2f}",
        "expected_performance": {
            "auroc": "0.75-0.80 (vs 0.79 original, vs 0.35 v3)",
            "recall": "0.55-0.65 (vs 0.57 original, vs 0.29 v3)"
        },
        "dataset_stats": {
            "num_scenes": len(df_selected),
            "num_features": df_selected.shape[1] - 3,
            "num_normal": int(sum(df_selected['label'] == 0)),
            "num_defective": int(sum(df_selected['label'] == 1))
        }
    }

    with open(output_info, "w") as f:
        json.dump(feature_selection_meta, f, indent=2, ensure_ascii=False)

    logger.info(f"✓ Metadados salvos: {output_info}")

    logger.info("\n" + "=" * 100)
    logger.info(f"✓ EXTRAÇÃO DE FEATURES CONCLUÍDA COM SUCESSO")


if __name__ == "__main__":
    CONFIG_PATH = "config/dataset-label.json" # caminho config dataset
    extract_dataset_features(CONFIG_PATH)
