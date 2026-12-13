# ===============================
# evaluation.py
# ===============================
#
# STAGE 3: FINAL MODEL AND EVALUATION
#
# Stage 3 loads the best settings from Stage 1, fits the encoders and preprocessor
# on the full training set, and trains one final model using all training data.
#
# It saves the fitted objects for future predictions, evaluates the model on the
# train and test sets, saves metrics and predictions, and logs the model and
# supporting files to MLflow/DagsHub.
#
# KEY DIFFERENCE:
# Stage 2 measures performance using fold-based predictions (OOF predictions),
# whereas Stage 3 trains the final full-data model for future use.
#
# Stage 3 training metrics are calculated on data the model has already seen.
# Therefore, Stage 2 OOF training metrics provide a fairer estimate of
# performance on unseen data.
#
# MAIN OPERATIONS:
# 1. Loads training parameters, datasets and the best model parameters from Stage 1.
# 2. Fits the category cleaner and TargetEncoder on the full training dataset.
# 3. Applies target encoding to the training and testing datasets.
# 4. Fits the preprocessing pipeline, including imputation, encoding and scaling.
# 5. Builds and trains the final model using the best model and hyperparameters.
# 6. Saves the fitted preprocessor, final model, category cleaner and target encoder.
# 7. Generates predictions and calculates MAE, MSE, RMSE, R2 and MAPE.
# 8. Saves evaluation metrics and predictions as JSON and CSV files.
# 9. Logs the model, parameters, metrics and supporting artifacts to MLflow.
# 10. Saves run information for register_model.py and app.py.
# 11. Verifies that model artifacts are available in the MLflow run.
#
# ===============================

# ============================================================
# GLOBAL CONFIG
# ============================================================
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import joblib
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn import set_config
from sklearn.base import clone

from category_encoders.target_encoder import TargetEncoder

import mlflow
import dagshub
import mlflow.sklearn
import mlflow.lightgbm
import mlflow.xgboost

set_config(transform_output="pandas")

# Shared column groups, preprocessor, TE cleaner, estimator builder and metrics
from src.models.model_config import (
    TE_COLS,
    TE_SMOOTHING,
    apply_te,
    build_final_estimator,
    build_preprocessor,
    build_te_cleaner,
    calc_metrics,
    read_params,
)

# ============================================================
# DAGSHUB + MLFLOW SETUP
# ============================================================
dagshub.init(
    repo_owner="bowlekarbhushan88",
    repo_name="rebuild_estatemind_copilot",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/bowlekarbhushan88/rebuild_estatemind_copilot.mlflow"
)


# ============================================================
# LOGGER
# ============================================================
logger = logging.getLogger("evaluation")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# ============================================================
# HELPERS
# ============================================================
def save_json(obj, path: Path):
    """Save a dictionary as a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def ensure_cols_exist(df: pd.DataFrame, cols: list, name="data"):
    """Ensure that the required columns exist in the DataFrame."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {name}: {missing}")

# ============================================================
# CONFIG FROM params.yaml
# ============================================================
train_params = read_params()["Train"]

TARGET = train_params["target_col"]
RANDOM_STATE = int(train_params["random_state"])
KNN_NEIGH = int(train_params["knn_neighbors"])


# ============================================================
# PREPROCESSING (defined once in src/models/model_config.py)
# ============================================================
te_cols = TE_COLS
builder_location_project_name_pipeline = build_te_cleaner()
preprocessor = build_preprocessor(KNN_NEIGH)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent

    logger.info(f"TARGET from params.yaml: {TARGET}")

    train_path = root_path / "data" / "interim" / "train.csv"
    test_path = root_path / "data" / "interim" / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    if TARGET not in train_df.columns:
        raise ValueError(f"TARGET='{TARGET}' not found in train.csv")

    X_train = train_df.drop(columns=[TARGET]).copy()
    y_train = train_df[TARGET].copy()

    X_test = test_df.drop(columns=[TARGET], errors="ignore").copy()
    y_test = test_df[TARGET].copy() if TARGET in test_df.columns else None

    artifacts_dir = root_path / "cache" / "artifacts_auto"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = root_path / "cache" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    run_info_path = root_path / "cache" / "run_information.json"

    stage1_best_params_path = artifacts_dir / "best_trial_params_auto.pkl"

    # Artifact paths
    preprocessor_path = artifacts_dir / "preprocessor.joblib"
    model_local_path = artifacts_dir / "final_model.joblib"
    cleaner_path = artifacts_dir / "cleaner_full_for_te.pkl"
    te_path = artifacts_dir / "te_full.pkl"

    if not stage1_best_params_path.exists():
        raise FileNotFoundError(f"Stage1 artifact not found: {stage1_best_params_path}")

    # ============================================================
    # STAGE 3 — BUILD ARTIFACTS
    # ============================================================
    logger.info("Building Stage3 artifacts")

    best_trial_params = joblib.load(stage1_best_params_path)
    best_model_name = best_trial_params["model"]
    best_params = {k: v for k, v in best_trial_params.items() if k != "model"}

    # Fit TE artifacts
    ensure_cols_exist(X_train, te_cols, name="X_train")

    cleaner_full_for_te = clone(builder_location_project_name_pipeline)
    cleaner_full_for_te.fit(X_train[te_cols])

    y_train_log = np.log1p(y_train)
    X_train_clean = cleaner_full_for_te.transform(X_train[te_cols])

    te_full = TargetEncoder(smoothing=TE_SMOOTHING)
    te_full.fit(X_train_clean, y_train_log)

    # Apply TE
    X_train_stage3 = apply_te(X_train, cleaner_full_for_te, te_full, te_cols)
    X_test_stage3 = apply_te(X_test, cleaner_full_for_te, te_full, te_cols)

    # Fit PREPROCESSOR
    preproc = clone(preprocessor)
    preproc.fit(X_train_stage3, y_train_log)

    X_train_pre = preproc.transform(X_train_stage3)
    X_test_pre = preproc.transform(X_test_stage3)

    # Train model
    final_model = build_final_estimator(best_model_name, best_params, random_state=RANDOM_STATE)
    final_model.fit(X_train_pre, y_train_log)

    # Save local artifacts
    joblib.dump(preproc, preprocessor_path)
    joblib.dump(final_model, model_local_path)
    joblib.dump(cleaner_full_for_te, cleaner_path)
    joblib.dump(te_full, te_path)

    logger.info("Saved artifacts:")
    logger.info(f"- {preprocessor_path.name}")
    logger.info(f"- {model_local_path.name}")
    logger.info(f"- {cleaner_path.name}")
    logger.info(f"- {te_path.name}")

    # ============================================================
    # EVALUATION
    # ============================================================
    y_train_pred_log = final_model.predict(X_train_pre)
    y_train_pred = np.expm1(y_train_pred_log)

    train_metrics = calc_metrics(y_train, y_train_pred)
    logger.info(f"TRAIN metrics: {train_metrics}")

    y_test_pred_log = final_model.predict(X_test_pre)
    y_test_pred = np.expm1(y_test_pred_log)

    test_metrics = None
    if y_test is not None:
        test_metrics = calc_metrics(y_test, y_test_pred)
        logger.info(f"TEST metrics: {test_metrics}")
    else:
        logger.warning("No target column found in test.csv → skipping test metrics")

    # save metrics
    result = {
        "target_col": TARGET,
        "best_model_name": best_model_name,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }

    metrics_json_path = eval_dir / "eval_metrics.json"
    save_json(result, metrics_json_path)

    # save predictions
    train_pred_path = eval_dir / "predictions_train.csv"
    pd.DataFrame({"y_true": y_train, "y_pred": y_train_pred}).to_csv(train_pred_path, index=False)

    test_pred_path = eval_dir / "predictions_test.csv"
    if y_test is not None:
        pd.DataFrame({"y_true": y_test, "y_pred": y_test_pred}).to_csv(test_pred_path, index=False)
    else:
        pd.DataFrame({"y_pred": y_test_pred}).to_csv(test_pred_path, index=False)

    logger.info("Saved evaluation files.")

    # ============================================================
    # MLFLOW LOGGING — MODEL + SUPPORTING ARTIFACTS
    # ============================================================
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_name = f"stage3_eval_{best_model_name}_{ts}"

    ARTIFACT_PATH = "model"   # folder name inside mlflow artifacts

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # Save run_information.json for register_model.py & app.py
        run_info = {
            "run_id": run_id,
            "model_name": f"HomePrice_{best_model_name}",   # stable model name
            "artifact_path": ARTIFACT_PATH
        }
        save_json(run_info, run_info_path)
        logger.info(f"Saved run information: {run_info_path}")


        logger.info(f"MLflow run started | run_id={run_id}")

        mlflow.set_tag("stage", "stage3+evaluation")
        mlflow.log_param("target_col", TARGET)
        mlflow.log_param("best_model_name", best_model_name)

        mlflow.log_metrics({f"train_{k.lower()}": v for k, v in train_metrics.items()})
        if test_metrics:
            mlflow.log_metrics({f"test_{k.lower()}": v for k, v in test_metrics.items()})

        
        logger.info(f"Logging {best_model_name} model to MLflow...")

        if best_model_name == "LGBM":
            model_info = mlflow.lightgbm.log_model(
                final_model,
                name=ARTIFACT_PATH
            )
        elif best_model_name == "XGB":
            model_info = mlflow.xgboost.log_model(
                final_model,
                name=ARTIFACT_PATH
            )
        else:  # RF or ET
            model_info = mlflow.sklearn.log_model(
                sk_model=final_model,
                name=ARTIFACT_PATH,
                skops_trusted_types=["sklearn.tree._tree.Tree"]
            )

        # MLflow 3 stores the model as a "logged model" (models:/m-<id>), NOT inside
        # the run's artifacts/<ARTIFACT_PATH> folder. Save its URI so register_model.py
        # registers the real model location.
        run_info["model_uri"] = model_info.model_uri
        save_json(run_info, run_info_path)
        logger.info(f"Logged model URI: {model_info.model_uri}")


        # Log other supporting artifacts
        mlflow.log_artifact(str(metrics_json_path))
        mlflow.log_artifact(str(train_pred_path))
        mlflow.log_artifact(str(test_pred_path))
        mlflow.log_artifact(str(preprocessor_path))
        mlflow.log_artifact(str(cleaner_path))
        mlflow.log_artifact(str(te_path))

        logger.info("MLflow logging complete")


