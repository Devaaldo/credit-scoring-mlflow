# Credit Scoring with Random Forest and MLflow

End-to-end machine learning pipeline for credit score classification, featuring experiment tracking, hyperparameter optimization via random search, and model management with MLflow.

## Overview

This project trains a Random Forest classifier on PCA-transformed credit features to predict credit score categories. All experiments — parameters, metrics, and artifacts — are tracked in MLflow for full reproducibility.

**Dataset:** PCA-preprocessed credit scoring dataset (`train_pca.csv`, `test_pca.csv`).  
**Target:** `Credit_Score` (multiclass classification).  
**Tracked metrics:** Accuracy, weighted F1, Precision, Recall, ROC-AUC.

## Project Structure

```
credit-scoring-mlflow/
├── data/
│   ├── train_pca.csv          # Training data (PCA-transformed)
│   └── test_pca.csv           # Test data
├── src/
│   ├── train.py               # Single-run training with fixed hyperparameters
│   └── train_random_search.py # Hyperparameter optimization via random search
├── requirements.txt
└── .gitignore
```

## Quickstart

**1. Clone and install dependencies**
```bash
git clone https://github.com/<your-username>/credit-scoring-mlflow.git
cd credit-scoring-mlflow
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add data**

Place `train_pca.csv` and `test_pca.csv` in the `data/` directory.

**3. Start the MLflow tracking server**
```bash
mlflow server --host 127.0.0.1 --port 5000
```

**4. Run training**
```bash
# Single run with fixed hyperparameters
python src/train.py

# Random search over 20 trials — logs best model separately
python src/train_random_search.py
```

**5. Open MLflow UI**

Navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000) to compare runs, inspect metrics, and download registered models.

## Scripts

| Script | Description |
|---|---|
| `src/train.py` | Baseline run with fixed hyperparameters. Logs metrics, feature importances, and model signature. |
| `src/train_random_search.py` | 20-trial random search using `ParameterSampler`. Selects best model by weighted F1 and re-logs it in a dedicated final run. |

## Key Design Decisions

- **Stratified split** — preserves class distribution in both train and test sets.
- **Weighted F1 as selection metric** — more robust than accuracy for imbalanced credit score classes.
- **Model signature** — inferred via `mlflow.models.infer_signature` for MLflow Model Registry compatibility.
- **Separate best-model run** — random search trial runs are lightweight; the winner is re-trained and logged with full artifacts in a clean final run.
