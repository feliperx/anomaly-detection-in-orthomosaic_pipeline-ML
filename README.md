# Pipeline de Detecção de Anomalias em Ortomosaicos

Sistema de aprendizado de máquina para identificar defeitos em ortomosaicos (imagens aéreas) usando modelos Random Forest e SVM com extração de features geométricas e visuais.

## Características

- **Extração DSM**: 11 features baseadas em modelos de superfície digital (elevação, variação, gradientes)
- **Extração Visual**: Features baseadas em DINOv2 com clustering (K-means)
- **Modelos**: Random Forest + SVM com predição em consenso
- **Batch Processing**: Processamento em lote de cenas para testes e validação

## Requisitos

- Python 3.8+
- CUDA (opcional, para GPU)
- Dependências em `environment.yml`

## Setup

```bash
# Criar ambiente
conda env create -f environment.yml

# Ativar ambiente
conda activate dev

# Atualizar dependências (se necessário)
conda env update --file environment.yml

# Desativar
conda deactivate
```

## Estrutura do Projeto

```
main/
├── train_pipeline.py          # Treinamento dos modelos
├── extract_features_csv.py    # Extração de features para CSV
├── dataset_features.csv       # Features extraídas
├── config/
│   └── dataset-label.json     # Config dataset de treinamento com as labels
└── reports/                   # Realtório: métricas de treinamento, score de anomalia
```

## Dataset

- **Fonte**: [Kaggle - DB Ortomosaico e MDS](https://www.kaggle.com/datasets/xaudev/db-ortomosaico-e-mds)
- **Formato**: Ortomosaicos (RGB) + DSM (GeoTIFF)
- **Rótulos**: Normal / Defeituoso

- **Importante**: Depois que baixar o dataset configurar caminho no **dataset-label.json** em **dataset_root**.
