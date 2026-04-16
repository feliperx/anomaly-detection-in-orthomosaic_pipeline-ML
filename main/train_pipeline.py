#!/usr/bin/env python3

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, List, Any

import numpy as np
import pandas as pd
import pickle
import torch
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve
)
from sklearn.inspection import permutation_importance
import warnings

warnings.filterwarnings("ignore")


# Parâmetros RF
RF_N_ESTIMATORS = 150
RF_MAX_DEPTH = 3
RF_MIN_SAMPLES_LEAF = 2
RF_CLASS_WEIGHT = {0: 1, 1: 3}

# Parâmetros SVM
SVM_KERNEL = "rbf"
SVM_C = 1.0
SVM_GAMMA = "scale"
SVM_CLASS_WEIGHT = {0: 1, 1: 3}

# Parâmetros Gerais
RANDOM_STATE = 60
FEATURE_IMPORTANCE_TOP_K = 10
VALIDATION_METHOD = "Leave-One-Out Cross-Validation (LOO-CV)"

# ============================================================================
# LOGs
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# MODELO CHECKPOINT
# ============================================================================

class ModelCheckpoint:
    """Serializa e carrega modelos sklearn em formato .pth (PyTorch)."""

    def __init__(self, model_type: str, feature_names: List[str]):
        self.model_type = model_type
        self.feature_names = feature_names

    def save(self, model: Any, file_path: str, metadata: Dict = None) -> None:
        """Salva modelo + metadados em .pth."""
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_type": self.model_type,
            "model_state": pickle.dumps(model),
            "feature_names": self.feature_names,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat()
        }

        torch.save(checkpoint, file_path)
        logger.info(f"✓ Modelo salvo: {file_path}")

    @staticmethod
    def load(file_path: str) -> Tuple[Any, str, List[str], Dict]:
        """Carrega modelo + metadados de .pth."""
        checkpoint = torch.load(file_path, map_location="cpu")

        model = pickle.loads(checkpoint["model_state"])
        model_type = checkpoint["model_type"]
        feature_names = checkpoint["feature_names"]
        metadata = checkpoint["metadata"]

        logger.info(f"✓ Modelo carregado: {file_path}")
        return model, model_type, feature_names, metadata


# ============================================================================
# MÉTRICAS
# ============================================================================

class MetricsComputer:
    """Computa métricas de classificação binária."""

    @staticmethod
    def compute(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: np.ndarray
    ) -> Dict[str, float]:
        """
        Calcula métricas de classificação binária.

        Args:
            y_true: Labels verdadeiros
            y_pred: Predições binárias
            y_scores: Scores contínuos (para AUROC)

        Returns:
            Dict com métricas
        """
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "auroc": float(roc_auc_score(y_true, y_scores))
        }


# ============================================================================
# EXTRAÇÃO DE FEATURE IMPORTANCE
# ============================================================================

class FeatureImportanceExtractor:

    @staticmethod
    def from_random_forest(
        model: RandomForestClassifier,
        feature_names: List[str],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Extrai feature importance do RF"""
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        return [
            {
                "feature": feature_names[i],
                "importance": float(importances[i]),
                "importance_pct": float(importances[i] * 100)
            }
            for i in indices[:top_k]
        ]

    @staticmethod
    def from_svm_permutation(
        model: SVC,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Extrai feature importance do SVM via permutation importance.

        ⚠️ Nota: Com datasets pequenos (< 50 amostras), permutation importance
        pode retornar valores muito ruidosos ou próximos de zero.
        """
        # n_repeats=50 para estabilizar estimativas com datasets pequenos
        perm_importance = permutation_importance(
            model, X_test, y_test, n_repeats=50, random_state=RANDOM_STATE
        )

        importances = perm_importance.importances_mean

        # normalizar considerando o máximo, não a soma (para datasets pequenos)
        max_importance = np.abs(importances).max()
        if max_importance > 1e-10:
            normalized = np.abs(importances) / max_importance
        else:
            normalized = np.abs(importances)

        indices = np.argsort(normalized)[::-1]

        return [
            {
                "feature": feature_names[i],
                "importance": float(normalized[i]),
                "importance_pct": float(normalized[i] * 100),
                "raw_importance": float(importances[i])
            }
            for i in indices[:top_k]
        ]


# ============================================================================
# TREINAMENTO
# ============================================================================

class CombinedModelTrainer:
    """Treina RF e SVM com features combinadas (DSM + DINOv2)."""

    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names
        self.rf_model = None
        self.svm_model = None

    def train_random_forest(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[RandomForestClassifier, np.ndarray, np.ndarray, np.ndarray]:
        """
        Treina Random Forest com LOO-CV.

        Returns:
            (model_final, y_true, y_pred, y_scores)
        """
        logger.info(f"Treinando Random Forest ({len(self.feature_names)} features)...")

        loo = LeaveOneOut()
        y_true, y_pred, y_scores = [], [], []

        rf = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            class_weight=RF_CLASS_WEIGHT,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            rf.fit(X_train, y_train)

            pred = rf.predict(X_test)[0]
            score = rf.predict_proba(X_test)[0][1]

            y_true.append(y_test[0])
            y_pred.append(pred)
            y_scores.append(score)

        # Treinar novamente no dataset todo para extrair importância
        rf_final = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            class_weight=RF_CLASS_WEIGHT,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        rf_final.fit(X, y)
        self.rf_model = rf_final

        return rf_final, np.array(y_true), np.array(y_pred), np.array(y_scores)

    def train_svm(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[SVC, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
        """
        Treina SVM com LOO-CV e scaling PER-FOLD.

        ⚠️ IMPORTANTE: O StandardScaler é criado DENTRO do loop LOO-CV
        para evitar data leakage (o teste nunca vaza para o treino).

        Returns:
            (model_final, y_true, y_pred, y_scores, scaler_final)
        """
        logger.info(f"Treinando SVM ({len(self.feature_names)} features)...")

        loo = LeaveOneOut()
        y_true, y_pred, y_scores = [], [], []

        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Scaler criado APENAS com dados de treino
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            svm = SVC(
                kernel=SVM_KERNEL,
                C=SVM_C,
                gamma=SVM_GAMMA,
                class_weight=SVM_CLASS_WEIGHT,
                probability=True,
                random_state=RANDOM_STATE
            )

            svm.fit(X_train_scaled, y_train)

            pred = svm.predict(X_test_scaled)[0]
            score = svm.predict_proba(X_test_scaled)[0][1]

            y_true.append(y_test[0])
            y_pred.append(pred)
            y_scores.append(score)

        scaler_final = StandardScaler()
        X_scaled = scaler_final.fit_transform(X)

        svm_final = SVC(
            kernel=SVM_KERNEL,
            C=SVM_C,
            gamma=SVM_GAMMA,
            class_weight=SVM_CLASS_WEIGHT,
            probability=True,
            random_state=RANDOM_STATE
        )
        svm_final.fit(X_scaled, y)
        self.svm_model = (svm_final, scaler_final)

        return svm_final, np.array(y_true), np.array(y_pred), np.array(y_scores), scaler_final


# ============================================================================
# ANÁLISE DE THRESHOLD
# ============================================================================

class ThresholdAnalysis:
    """Calcula threshold ótimo usando Youden Index."""

    @staticmethod
    def find_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, Dict[str, Any]]:
        """Encontra threshold que maximiza Youden Index (sensibilidade + especificidade - 1)."""
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        youden = tpr - fpr
        optimal_idx = np.argmax(youden)
        optimal_threshold = thresholds[optimal_idx]

        return optimal_threshold, {
            "threshold": float(optimal_threshold),
            "youden_index": float(youden[optimal_idx]),
            "sensitivity": float(tpr[optimal_idx]),
            "specificity": float(1 - fpr[optimal_idx])
        }


# ============================================================================
# VISUALIZAÇÃO
# ============================================================================

def plot_metrics_comparison(
    metrics_rf: Dict[str, float],
    metrics_svm: Dict[str, float],
    output_path: str = "metrics_comparison.png"
) -> None:
    """
    Plota comparação de métricas entre RF e SVM.

    Args:
        metrics_rf: Métricas do Random Forest
        metrics_svm: Métricas do SVM
        output_path: Caminho para salvar PNG
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Comparação: Random Forest vs SVM", fontsize=14, fontweight="bold")

    metrics_to_plot = ["auroc", "precision", "recall", "f1_score"]
    colors = {"RF": "#3498db", "SVM": "#e74c3c"}

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]

        models = ["RF", "SVM"]
        values = [metrics_rf[metric], metrics_svm[metric]]
        bar_colors = [colors[model] for model in models]

        bars = ax.bar(models, values, color=bar_colors, alpha=0.7, edgecolor="black", linewidth=1.5)

        # Adicionar valores nas barras
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.4f}',
                    ha='center', va='bottom', fontweight='bold')

        ax.set_ylabel(metric.upper(), fontweight="bold", fontsize=11)
        ax.set_title(f"Métrica: {metric.upper()}", fontsize=11, fontweight="bold")
        ax.set_ylim([0, 1.05])
        ax.grid(axis="y", alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info(f"✓ Gráfico salvo: {output_path}")
    plt.close()


# ============================================================================
# PIPELINE PRINCIPAL
# ============================================================================

# caminho para CSV
def main(csv_path: str = "dataset_features.csv") -> None:
    """
    Pipeline principal
    """

    # ========== Step 1: Carregar Dataset ==========
    logger.info("\n[Step 1] Carregando dataset...")
    df = pd.read_csv(csv_path)
    logger.info(f"Dataset: {df.shape[0]} cenas × {df.shape[1]} colunas")

    # Identificar colunas de features (excluindo scene_id, label, n_patches)
    exclude_cols = {"scene_id", "label", "n_patches"}
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    scene_ids = df["scene_id"].values
    X = df[feature_cols].values
    y = df["label"].values

    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"Classes: Normal={sum(y==0)}, Defeituoso={sum(y==1)}")

    # ========== Step 2: Treinar Modelos ==========
    logger.info("\n[Step 2] Treinando modelos com LOO-CV...")

    trainer = CombinedModelTrainer(feature_cols)

    rf_final, y_true_rf, y_pred_rf, y_scores_rf = trainer.train_random_forest(X, y)
    metrics_rf = MetricsComputer.compute(y_true_rf, y_pred_rf, y_scores_rf)

    svm_final, y_true_svm, y_pred_svm, y_scores_svm, scaler_final = trainer.train_svm(X, y)
    metrics_svm = MetricsComputer.compute(y_true_svm, y_pred_svm, y_scores_svm)

    # ========== DEBUG: Verificar y_scores ==========
    logger.info("\n[DEBUG] Estatísticas de y_scores:")
    logger.info(f"  RF  - min={y_scores_rf.min():.4f}, max={y_scores_rf.max():.4f}, std={y_scores_rf.std():.4f}")
    logger.info(f"  SVM - min={y_scores_svm.min():.4f}, max={y_scores_svm.max():.4f}, std={y_scores_svm.std():.4f}")
    logger.info(f"  Iguais? {np.allclose(y_scores_rf, y_scores_svm)}")

    logger.info(f"\n✓ Random Forest - AUROC: {metrics_rf['auroc']:.4f}, F1: {metrics_rf['f1_score']:.4f}")
    logger.info(f"✓ SVM        - AUROC: {metrics_svm['auroc']:.4f}, F1: {metrics_svm['f1_score']:.4f}")

    # ========== Step 3: Feature Importance ==========
    logger.info("\n[Step 3] Extraindo feature importance...")

    top_features_rf = FeatureImportanceExtractor.from_random_forest(
        rf_final, feature_cols, top_k=FEATURE_IMPORTANCE_TOP_K
    )

    X_scaled_final = scaler_final.transform(X)
    top_features_svm = FeatureImportanceExtractor.from_svm_permutation(
        svm_final, X_scaled_final, y, feature_cols, top_k=FEATURE_IMPORTANCE_TOP_K
    )

    logger.info(f"✓ Top {FEATURE_IMPORTANCE_TOP_K} features extraídas para ambos modelos")

    # ========== Step 3b: Análise de Threshold ==========
    logger.info("\n[Step 3b] Analisando thresholds...")

    threshold_rf, analysis_rf = ThresholdAnalysis.find_optimal_threshold(y_true_rf, y_scores_rf)
    threshold_svm, analysis_svm = ThresholdAnalysis.find_optimal_threshold(y_true_svm, y_scores_svm)

    logger.info(f"✓ RF  - Threshold ótimo: {threshold_rf:.4f}")
    logger.info(f"✓ SVM - Threshold ótimo: {threshold_svm:.4f}")

    # ========== Step 4: Salvar Modelos ==========
    logger.info("\n[Step 4] Salvando modelos...")

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    rf_checkpoint = ModelCheckpoint("RandomForest", feature_cols)
    rf_checkpoint.save(
        rf_final,
        str(models_dir / "rf_model.pth"),
        metadata={
            "metrics": metrics_rf,
            "optimal_threshold": analysis_rf,
            "top_features": top_features_rf,
            "hyperparameters": {
                "n_estimators": RF_N_ESTIMATORS,
                "max_depth": RF_MAX_DEPTH,
                "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
                "class_weight": RF_CLASS_WEIGHT,
                "random_state": RANDOM_STATE
            }
        }
    )

    svm_checkpoint = ModelCheckpoint("SVM", feature_cols)
    svm_checkpoint.save(
        (svm_final, scaler_final),
        str(models_dir / "svm_model.pth"),
        metadata={
            "metrics": metrics_svm,
            "optimal_threshold": analysis_svm,
            "top_features": top_features_svm,
            "hyperparameters": {
                "kernel": SVM_KERNEL,
                "C": SVM_C,
                "gamma": SVM_GAMMA,
                "class_weight": SVM_CLASS_WEIGHT,
                "random_state": RANDOM_STATE
            },
            "scaler_included": True
        }
    )

    # ========== Step 5: Gerar Relatório ==========
    logger.info("\n[Step 5] Gerando relatório...")

    report = {
        "timestamp": datetime.now().isoformat(),
        "pipeline_version": "v4_clean",
        "dataset": {
            "csv_file": csv_path,
            "n_samples": len(df),
            "n_features": len(feature_cols),
            "class_distribution": {
                "normal": int(sum(y == 0)),
                "defective": int(sum(y == 1))
            }
        },
        "validation": {
            "method": VALIDATION_METHOD,
            "n_splits": len(df),
            "description": "Cada iteração treina com n-1 amostras e testa em 1"
        },
        "hyperparameters": {
            "random_forest": {
                "n_estimators": RF_N_ESTIMATORS,
                "max_depth": RF_MAX_DEPTH,
                "min_samples_leaf": RF_MIN_SAMPLES_LEAF,
                "class_weight": str(RF_CLASS_WEIGHT),
                "random_state": RANDOM_STATE
            },
            "svm": {
                "kernel": SVM_KERNEL,
                "C": SVM_C,
                "gamma": SVM_GAMMA,
                "class_weight": str(SVM_CLASS_WEIGHT),
                "random_state": RANDOM_STATE
            }
        },
        "results": {
            "random_forest": {
                "metrics": metrics_rf,
                "optimal_threshold": analysis_rf,
                "scenes": [
                    {
                        "scene_id": str(scene_ids[i]),
                        "label": "Normal" if y[i] == 0 else "Defeituoso",
                        "anomaly_score": float(y_scores_rf[i])
                    }
                    for i in range(len(scene_ids))
                ]
            },
            "svm": {
                "metrics": metrics_svm,
                "optimal_threshold": analysis_svm,
                "scenes": [
                    {
                        "scene_id": str(scene_ids[i]),
                        "label": "Normal" if y[i] == 0 else "Defeituoso",
                        "anomaly_score": float(y_scores_svm[i])
                    }
                    for i in range(len(scene_ids))
                ]
            }
        },
        "feature_importance": {
            "random_forest": top_features_rf,
            "svm": top_features_svm
        }
    }

    with open("report_pipeline.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info("✓ Relatório salvo: report_pipeline.json")

    # ========== Step 6: Visualizações ==========
    logger.info("\n[Step 6] Gerando visualizações...")
    plot_metrics_comparison(metrics_rf, metrics_svm)

    # ========== RESUMO FINAL ==========
    logger.info("\n" + "=" * 80)
    logger.info("RESUMO FINAL")
    logger.info("=" * 80)

    summary_table = pd.DataFrame({
        "Modelo": ["Random Forest", "SVM"],
        "AUROC": [f"{metrics_rf['auroc']:.4f}", f"{metrics_svm['auroc']:.4f}"],
        "Precision": [f"{metrics_rf['precision']:.4f}", f"{metrics_svm['precision']:.4f}"],
        "Recall": [f"{metrics_rf['recall']:.4f}", f"{metrics_svm['recall']:.4f}"],
        "F1-Score": [f"{metrics_rf['f1_score']:.4f}", f"{metrics_svm['f1_score']:.4f}"],
        "Accuracy": [f"{metrics_rf['accuracy']:.4f}", f"{metrics_svm['accuracy']:.4f}"]
    })

    print("\n" + "=" * 100)
    print(summary_table.to_string(index=False))
    print("=" * 100)

    logger.info("\n✓ Pipeline finalizado com sucesso!")


if __name__ == "__main__":
    main()
