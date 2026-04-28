import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import ParameterSampler, train_test_split

# ── Config ────────────────────────────────────────────────────────────────────
TRACKING_URI = "http://127.0.0.1:5000/"
EXPERIMENT_NAME = "Latihan Credit Scoring"
DATA_PATH = "data/train_pca.csv"
TARGET_COL = "Credit_Score"
SEED = 42
N_ITER = 20  # number of random search trials

# Search space — true random distributions, not a fixed grid
PARAM_DISTRIBUTIONS = {
    "n_estimators": randint(100, 1000),
    "max_depth": randint(5, 50),
    "min_samples_leaf": randint(1, 10),
    "max_features": ["sqrt", "log2", None],
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# ── Data Loading & Splitting ──────────────────────────────────────────────────
data = pd.read_csv(DATA_PATH)

X = data.drop(TARGET_COL, axis=1)
y = data[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

n_classes = len(np.unique(y))
input_example = X_train.iloc[:5]

# ── Random Search ─────────────────────────────────────────────────────────────
# ParameterSampler draws N_ITER random combinations from PARAM_DISTRIBUTIONS
sampler = ParameterSampler(PARAM_DISTRIBUTIONS, n_iter=N_ITER, random_state=SEED)

best_f1 = -1.0
best_run_id = None
best_params = {}

print(f"\nStarting Random Search — {N_ITER} trials\n" + "=" * 60)

for i, params in enumerate(sampler, start=1):
    params["random_state"] = SEED
    params["n_jobs"] = -1

    with mlflow.start_run(run_name=f"rf_trial_{i:02d}") as run:
        mlflow.log_params(params)

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        # Weighted AUC handles multiclass and binary uniformly
        auc = (
            roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            if n_classes > 2
            else roc_auc_score(y_test, y_proba[:, 1])
        )

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
            "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
            "roc_auc_weighted": auc,
        }
        mlflow.log_metrics(metrics)

        print(
            f"  Trial {i:02d} | "
            f"n_est={params['n_estimators']:>4} | "
            f"depth={params['max_depth']:>2} | "
            f"F1={metrics['f1_weighted']:.4f} | "
            f"AUC={metrics['roc_auc_weighted']:.4f}"
        )

        # Track best trial by F1 (more robust than accuracy for credit scoring)
        if metrics["f1_weighted"] > best_f1:
            best_f1 = metrics["f1_weighted"]
            best_run_id = run.info.run_id
            best_params = params.copy()

# ── Log Best Model as Separate Run ───────────────────────────────────────────
# Re-train best model and log it with full artifacts in a dedicated run
print("\n" + "=" * 60)
print(f"  Best trial run_id : {best_run_id}")
print(f"  Best params       : {best_params}")
print(f"  Best F1 (weighted): {best_f1:.4f}")
print("=" * 60)

with mlflow.start_run(run_name="rf_best_model"):
    mlflow.log_params(best_params)
    mlflow.set_tag("source_run_id", best_run_id)
    mlflow.set_tag("selection_metric", "f1_weighted")

    best_model = RandomForestClassifier(**best_params)
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)

    auc = (
        roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
        if n_classes > 2
        else roc_auc_score(y_test, y_proba[:, 1])
    )

    final_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
        "roc_auc_weighted": auc,
    }
    mlflow.log_metrics(final_metrics)

    # Feature importances artifact
    feat_imp = (
        pd.Series(best_model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
    )
    feat_imp_path = "feature_importances.csv"
    feat_imp.to_csv(feat_imp_path, header=["importance"])
    mlflow.log_artifact(feat_imp_path)

    # Log with inferred signature for model registry compatibility
    signature = mlflow.models.infer_signature(X_train, best_model.predict(X_train))
    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="model",
        signature=signature,
        input_example=input_example,
    )

    print("\nClassification Report (Best Model):\n")
    print(classification_report(y_test, y_pred))
