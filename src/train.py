import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ── Config ────────────────────────────────────────────────────────────────────
TRACKING_URI = "http://127.0.0.1:5000/"
EXPERIMENT_NAME = "Latihan Credit Scoring"
DATA_PATH = "data/train_pca.csv"
TARGET_COL = "Credit_Score"
SEED = 42

# Hyperparameters
N_ESTIMATORS = 505
MAX_DEPTH = 37
MIN_SAMPLES_LEAF = 2
N_JOBS = -1

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# ── Data Loading & Splitting ──────────────────────────────────────────────────
data = pd.read_csv(DATA_PATH)

X = data.drop(TARGET_COL, axis=1)
y = data[TARGET_COL]

# Stratify preserves class distribution — critical for imbalanced credit data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# ── Training & Experiment Tracking ───────────────────────────────────────────
with mlflow.start_run(run_name=f"RF_n{N_ESTIMATORS}_d{MAX_DEPTH}"):

    params = {
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "random_state": SEED,
        "n_jobs": N_JOBS,
    }
    mlflow.log_params(params)

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # Multiclass AUC requires probability estimates per class (OvR strategy)
    n_classes = len(np.unique(y))
    auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted") if n_classes > 2 else roc_auc_score(y_test, y_proba[:, 1])

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
        "roc_auc_weighted": auc,
    }
    mlflow.log_metrics(metrics)

    # Feature importances as MLflow artifact for interpretability
    feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    feat_imp_path = "feature_importances.csv"
    feat_imp.to_csv(feat_imp_path, header=["importance"])
    mlflow.log_artifact(feat_imp_path)

    # Log model with schema-inferred signature and an input example
    input_example = X_train.iloc[:5]
    signature = mlflow.models.infer_signature(X_train, model.predict(X_train))
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
    )

    # ── Console Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  Experiment : {EXPERIMENT_NAME}")
    print(f"  Train size : {len(X_train):,}  |  Test size: {len(X_test):,}")
    print("-" * 60)
    for name, val in metrics.items():
        print(f"  {name:<25} {val:.4f}")
    print("-" * 60)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))
    print("=" * 60)
