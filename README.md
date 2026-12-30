# Liver Disease Prediction Using Machine Learning

## Overview

This project aims to develop and evaluate machine learning classification models using the Indian Liver Patient Dataset (ILPD).

The study compares several classification algorithms to investigate their performance in predicting liver disease status based on patient attributes.

In addition to model development, this project emphasizes reproducible machine learning practices through environment management, dataset integrity verification, and workflow documentation.

## Project Objectives

- Explore and understand the Indian Liver Patient Dataset.
- Perform data preprocessing and exploratory data analysis.
- Develop and compare multiple machine learning classification models.
- Evaluate model performance using several classification metrics.
- Establish a reproducible project structure and computational environment.

## Dataset

**Indian Liver Patient Dataset (ILPD)**

- Source: [UCI Machine Learning Repository](https://doi.org/10.24432/C5D02C)
- Original dataset: 583 records
- Predictor features: 10
- Target variable: `Dataset`

The dataset contains patient attributes, including age, gender, bilirubin levels, enzyme levels, proteins, and albumin-related measurements.

Dataset files are stored locally in `data/raw/` and are not included in this repository.

## Machine Learning Methods

The following classification algorithms are investigated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The experiments include baseline models and class-weighted configurations.

Evaluation metrics include:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Balanced Accuracy
- Confusion Matrix

## Project Structure

```text
liver-disease-prediction/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── liver_disease_prediction.ipynb
├── scripts/
├── workflow/
│   └── nextflow/
├── config/
├── docs/
├── outputs/
│   ├── figures/
│   └── metrics/
├── reports/
├── pixi.toml
├── pixi.lock
├── checksums.sha256
├── README.md
└── LICENSE
```

## Reproducibility

This project uses the following tools:

| Tool | Purpose |
|---|---|
| Python | Programming language |
| Pixi | Environment and dependency management |
| Jupyter Notebook | Data analysis and experimentation |
| SHA-256 | Dataset integrity verification |
| Git and GitHub | Version control |

Snakemake, Nextflow, and Quarto are planned components of the reproducible workflow.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/fairuzizdhihark/liver-disease-prediction.git
cd liver-disease-prediction
```

### 2. Obtain the dataset

Download the Indian Liver Patient Dataset from [Kaggle](https://www.kaggle.com/datasets/uciml/indian-liver-patient-records).

Place the CSV file at:

```text
data/raw/indian_liver_patient.csv
```

### 3. Install the environment

```bash
pixi install
```

### 4. Verify dataset integrity

```bash
sha256sum -c checksums.sha256
```

### 5. Launch Jupyter Notebook

```bash
pixi run jupyter notebook
```

Open `notebooks/liver_disease_prediction.ipynb` to explore the analysis and experiments.

## Disclaimer

This project is developed for educational and research purposes only. The models are experimental and are not intended to replace professional medical diagnosis or clinical decision-making.
