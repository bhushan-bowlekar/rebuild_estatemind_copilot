# ===============================
# preprocess_train.py
# ===============================

# This script performs data preprocessing, automatic model selection and baseline CV ensemble training.

# Stage 1 – Optuna Model Selection:
# 1. Loads training parameters from params.yaml and the train/test datasets.
# 2. Performs fold-safe target encoding to prevent data leakage.
# 3. Applies preprocessing pipelines, including imputation, encoding and scaling.
# 4. Uses Optuna to search across LGBM, XGB, Random Forest and Extra Trees with different hyperparameters.
# 5. Evaluates each trial using cross-validation MAE and selects the best model and hyperparameters.
# 6. Saves the best trial parameters, per-model-family summary and complete Optuna study.

# Stage 2 – Baseline CV Ensemble:
# 1. Uses the best model and hyperparameters selected in Stage 1.
# 2. Trains a separate model on each cross-validation fold.
# 3. Generates Out-of-Fold (OOF) predictions for the training dataset.
# 4. Averages test predictions across all CV folds.
# 5. Calculates baseline train and test evaluation metrics.
# 6. Saves OOF and averaged test predictions for further analysis.
# ===============================

# Limit numerical-library threads before importing NumPy, pandas, and
# scikit-learn, to reduce CPU oversubscription.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


import logging
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from tqdm.auto import tqdm

from category_encoders.target_encoder import TargetEncoder
from lightgbm import LGBMRegressor, early_stopping
from sklearn import set_config
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

# Shared column groups, preprocessor, TE cleaner, estimator builder and metrics
from src.models.model_config import (
    TE_COLS,
    TE_SMOOTHING,
    build_final_estimator,
    build_preprocessor,
    build_te_cleaner,
    calc_metrics,
    read_params,
)

set_config(transform_output="pandas")

# ============================================================
# LOGGER SETUP
# ============================================================
logger = logging.getLogger("preprocess_train")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# ============================================================
# CONFIG FROM params.yaml
# ============================================================
train_params = read_params()["Train"]

TARGET = train_params["target_col"]
N_TRIALS = int(train_params["n_trials"])
CV_FOLDS = int(train_params["cv_folds"])
RANDOM_STATE = int(train_params["random_state"])
EARLY_STOPPING_ROUNDS = int(train_params["early_stopping_rounds"])
KNN_NEIGH = int(train_params["knn_neighbors"])

#help to save training artifacts and prediction files.
CACHE_DIR = "cache"

# ============================================================
# PREPROCESSING (defined once in src/models/model_config.py)
# ============================================================
impute_topk_target_encoding_cols = TE_COLS
builder_location_project_name_pipeline = build_te_cleaner()
preprocessor = build_preprocessor(KNN_NEIGH)


# ============================================================
# TARGET ENCODING (FOLD SAFE)
# ============================================================
def add_fold_target_encoding(
    X_tr_raw: pd.DataFrame,
    y_tr_fold: np.ndarray,
    X_val_raw: pd.DataFrame,
    te_cols: list,
    cleaner_pipeline,
    X_test_raw: pd.DataFrame = None,
    smoothing: float = TE_SMOOTHING
):
    """Perform fold-safe target encoding on the specified columns.
    This function fits a target encoder on the training fold and applies it to the validation fold and optionally the test set. 
    It ensures that the target encoding is done in a way that prevents data leakage."""
    cleaner = clone(cleaner_pipeline)

    X_tr_clean = cleaner.fit_transform(X_tr_raw[te_cols])
    X_val_clean = cleaner.transform(X_val_raw[te_cols])
    X_test_clean = cleaner.transform(X_test_raw[te_cols]) if X_test_raw is not None else None

    X_tr = X_tr_raw.copy()
    X_val = X_val_raw.copy()
    X_test = X_test_raw.copy() if X_test_raw is not None else None

    y_tr_series = pd.Series(y_tr_fold, index=X_tr.index)
    global_mean = y_tr_series.mean()

    for col in te_cols:
        te = TargetEncoder(smoothing=smoothing)
        te.fit(X_tr_clean[[col]], y_tr_series)

        X_tr[f"{col}_te"] = te.transform(X_tr_clean[[col]]).iloc[:, 0].fillna(global_mean)
        X_val[f"{col}_te"] = te.transform(X_val_clean[[col]]).iloc[:, 0].fillna(global_mean)

        if X_test is not None:
            X_test[f"{col}_te"] = te.transform(X_test_clean[[col]]).iloc[:, 0].fillna(global_mean)

    X_tr = X_tr.drop(columns=te_cols)
    X_val = X_val.drop(columns=te_cols)
    if X_test is not None:
        X_test = X_test.drop(columns=te_cols)

    return X_tr, X_val, X_test


# ============================================================
# OPTUNA MODEL BUILD
# ============================================================
def build_model_from_trial(trial, model_name):
    """Build a model based on the trial's hyperparameters and the specified model name."""
    if model_name == "LGBM":
        return LGBMRegressor(
            n_estimators      = trial.suggest_int("n_estimators", 300, 1500),
            learning_rate     = trial.suggest_float("learning_rate", 0.006, 0.03),
            max_depth         = trial.suggest_int("max_depth", 4, 12),
            num_leaves        = trial.suggest_int("num_leaves", 16, 256),
            min_child_samples = trial.suggest_int("min_child_samples", 5, 120),
            subsample         = trial.suggest_float("subsample", 0.5, 0.95),
            colsample_bytree  = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_alpha         = trial.suggest_float("reg_alpha", 0.0, 10.0),
            reg_lambda        = trial.suggest_float("reg_lambda", 0.0, 50.0),
            random_state      = RANDOM_STATE,
            n_jobs            = 1,
            verbosity         = -1,
        )
    elif model_name == "XGB":
        return XGBRegressor(
            n_estimators     = trial.suggest_int("n_estimators", 300, 1500),
            learning_rate    = trial.suggest_float("learning_rate", 0.005, 0.05),
            max_depth        = trial.suggest_int("max_depth", 3, 12),
            subsample        = trial.suggest_float("subsample", 0.4, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_alpha        = trial.suggest_float("reg_alpha", 0.0, 10.0),
            reg_lambda       = trial.suggest_float("reg_lambda", 0.0, 50.0),
            random_state     = RANDOM_STATE,
            n_jobs           = 1,
            verbosity        = 0,
            tree_method      = "hist",
        )
    elif model_name == "RF":
        return RandomForestRegressor(
            n_estimators      = trial.suggest_int("n_estimators", 200, 1000),
            max_depth         = trial.suggest_int("max_depth", 3, 30),
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf  = trial.suggest_int("min_samples_leaf", 1, 10),
            max_features      = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, None]),
            random_state      = RANDOM_STATE,
            n_jobs            = 1,
        )
    elif model_name == "ET":
        return ExtraTreesRegressor(
            n_estimators      = trial.suggest_int("n_estimators", 200, 1000),
            max_depth         = trial.suggest_int("max_depth", 3, 30),
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10),
            min_samples_leaf  = trial.suggest_int("min_samples_leaf", 1, 10),
            max_features      = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5, None]),
            random_state      = RANDOM_STATE,
            n_jobs            = 1,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def fit_model(model, model_name, X_tr, y_tr, X_val, y_val):
    """Fit the model with early stopping for LGBM and XGB, or standard fitting for RF and ET."""
    if model_name == "XGB":
        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS, eval_metric="mae")
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    elif model_name == "LGBM":
        model.set_params(metric="mae")
        model.fit(X_tr, y_tr, eval_X=X_val, eval_y=y_val,
                  callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    else:
        model.fit(X_tr, y_tr)

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    n_trials = N_TRIALS
    cv_folds = CV_FOLDS

    logger.info("Training parameters loaded from params.yaml")
    logger.info(
        f"TARGET={TARGET}, trials={n_trials}, folds={cv_folds}, "
        f"seed={RANDOM_STATE}, early_stop={EARLY_STOPPING_ROUNDS}, knn={KNN_NEIGH}"
    )

    # ---------------- load train/test ----------------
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

    y_train_log = np.log1p(y_train)

    logger.info(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    # ============================================================
    # STAGE 1 — OPTUNA MODEL SELECTION
    # Optuna tries different model families and hyperparameters. 
    # It evaluates each trial using cross-validation and chooses the model and settings with the lowest average CV MAE. 
    # The best trial’s settings and the Optuna study are saved.
    # ============================================================
    print("\n" + "=" * 70)
    print("STAGE 1 — MODEL SELECTION (OPTUNA CV SEARCH)")
    print("=" * 70)

    cv_for_opt = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # Hide Optuna's informational messages
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # The seeded sampler makes trials repeatable; the median pruner can stop underperforming trials after 5 startup trials.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5)
    )

    # Show a progress bar that updates as Optuna completes each trial.
    pbar = tqdm(total=n_trials, desc=f"Optuna Auto Model Search ({n_trials} trials)", position=0, leave=True)
    # Track the best CV MAE, parameters, and trial number separately for each model family.
    best_per_family = {m: {"mae": np.inf, "params": None, "trial": None} for m in ["LGBM", "XGB", "RF", "ET"]}

    def objective(trial):
        """Objective function for Optuna to minimize: average CV MAE for a given trial's model and hyperparameters."""
        model_name = trial.suggest_categorical("model", ["LGBM", "XGB", "RF", "ET"])
        model = build_model_from_trial(trial, model_name=model_name)

        fold_losses = []
        for train_idx, val_idx in cv_for_opt.split(X_train):
            X_tr_raw = X_train.iloc[train_idx].copy()
            X_val_raw = X_train.iloc[val_idx].copy()

            y_tr_fold = y_train_log.iloc[train_idx].values
            y_val_fold = y_train_log.iloc[val_idx].values

            X_tr_df, X_val_df, _ = add_fold_target_encoding(
                X_tr_raw, y_tr_fold, X_val_raw,
                te_cols=impute_topk_target_encoding_cols,
                cleaner_pipeline=builder_location_project_name_pipeline,
                X_test_raw=None
            )

            preproc = clone(preprocessor)

            preproc.fit(X_tr_df, y_tr_fold) 
            X_tr_pre = preproc.transform(X_tr_df)
            X_val_pre = preproc.transform(X_val_df)

            fit_model(model, model_name, X_tr_pre, y_tr_fold, X_val_pre, y_val_fold)

            y_val_pred_log = model.predict(X_val_pre)

            y_val_pred_orig = np.expm1(y_val_pred_log)
            y_val_true_orig = np.expm1(y_val_fold)

            loss = mean_absolute_error(y_val_true_orig, y_val_pred_orig)
            fold_losses.append(loss)

            # Report the average MAE so far after this CV fold.
            # Optuna uses it to compare this trial with previous trials.
            trial.report(float(np.mean(fold_losses)), step=len(fold_losses))

            # Stop this trial early if its reported score is worse than the median.
            if trial.should_prune():
                raise optuna.TrialPruned()

        #rejected trials by pruner will not be considered for best_per_family update, only completed trials will be considered.
        avg_mae = float(np.mean(fold_losses))

        if avg_mae < best_per_family[model_name]["mae"]:
            best_per_family[model_name]["mae"] = avg_mae
            best_per_family[model_name]["params"] = trial.params.copy()
            best_per_family[model_name]["trial"] = trial.number

        return avg_mae

    def tqdm_callback(study_, trial_):
        """Optuna callback after each trial: advance the progress bar and show the best MAE and model so far."""
        pbar.update(1)
        if study_.best_value is not None:
            best_model = study_.best_trial.params.get("model", "")
            pbar.set_postfix({"Best MAE": f"{study_.best_value:.4f}", "Best Model": best_model})

    study.optimize(objective, n_trials=n_trials, n_jobs=1, callbacks=[tqdm_callback])
    pbar.close()

    best_trial = study.best_trial
    best_params = best_trial.params.copy()
    best_model_name = best_params.pop("model")

    print("\nOptuna search complete.")
    print(f"\n[STAGE 1 RESULT]")
    print(f"Best Trial      : {best_trial.number}")
    print(f"Best Model      : {best_model_name}")
    print(f"Best CV MAE     : {study.best_value:.4f}")
    print(f"Best Parameters : {best_params}")

    # Save artifacts
    # Set the folder path for the Optuna artifacts.
    artifacts_dir = os.path.join(CACHE_DIR, "artifacts_auto")
    os.makedirs(artifacts_dir, exist_ok=True) # Create the folder if it does not already exist.

    # Save the best trial's parameters as a pickle file in that folder.
    joblib.dump(best_trial.params, os.path.join(artifacts_dir, "best_trial_params_auto.pkl"))  
    joblib.dump(best_per_family, os.path.join(artifacts_dir, "best_per_family_summary_auto.pkl"))
    joblib.dump(study, os.path.join(artifacts_dir, "optuna_study_auto.pkl")) #study contains a record for every trial

    logger.info(f"Saved Optuna artifacts to: {artifacts_dir}")

    # ============================================================
    # STAGE 2 — BASELINE CV ENSEMBLE
    # Stage 2 takes the winning model and settings from Stage 1, then trains a separate model for each CV fold. 
    # It creates OOF predictions for the training rows—each row is predicted by a model that did not train on it—and averages predictions for the test rows. 
    # These predictions are used to calculate baseline metrics and are saved for later analysis.
    # ============================================================
    

    print("\n" + "=" * 70)
    print("STAGE 2 — BASELINE CV-ENSEMBLE (OOF + TEST AVERAGING)") #OOF - out-of-fold predictions
    print("=" * 70)

    print(f"\nTraining baseline CV-ensemble with {cv_folds} folds using: {best_model_name}")

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    oof_preds_baseline = np.zeros(X_train.shape[0], dtype=float)
    test_preds_accum_baseline = np.zeros(X_test.shape[0], dtype=float)

    fold = 0
    for train_idx, val_idx in kf.split(X_train):
        fold += 1
        print(f"\n-- Baseline Fold {fold}/{cv_folds} --")

        X_tr_raw = X_train.iloc[train_idx].copy()
        X_val_raw = X_train.iloc[val_idx].copy()

        y_tr_fold = y_train_log.iloc[train_idx].values
        y_val_fold = y_train_log.iloc[val_idx].values

        X_tr_df, X_val_df, X_test_df_te = add_fold_target_encoding(
            X_tr_raw, y_tr_fold, X_val_raw,
            te_cols=impute_topk_target_encoding_cols,
            cleaner_pipeline=builder_location_project_name_pipeline,
            X_test_raw=X_test.copy()
        )

        preproc = clone(preprocessor)

        preproc.fit(X_tr_df, y_tr_fold)
        X_tr_pre = preproc.transform(X_tr_df)
        X_val_pre = preproc.transform(X_val_df)
        X_test_pre = preproc.transform(X_test_df_te)


        model = build_final_estimator(best_model_name, best_params, RANDOM_STATE)

        fit_model(model, best_model_name, X_tr_pre, y_tr_fold, X_val_pre, y_val_fold)

        y_val_pred_log = model.predict(X_val_pre)
        test_pred_fold_log = model.predict(X_test_pre)

        #In each fold, we randomly select different validation rows from X_train. We use val_idx to store predictions in their original row positions.
        oof_preds_baseline[val_idx] = y_val_pred_log
        #We use the entire X_test in every fold. We add predictions from each fold using += 
        test_preds_accum_baseline += test_pred_fold_log
    
    # and finally divide by cv_folds to get the average prediction.
    test_preds_avg_baseline = test_preds_accum_baseline / cv_folds

    # Train metrics
    y_pred_train_baseline = np.expm1(oof_preds_baseline)
    y_train_orig = np.expm1(y_train_log)
    train_metrics_baseline = calc_metrics(y_train_orig, y_pred_train_baseline)

    print("\n[STAGE 2 RESULT — BASELINE CV ENSEMBLE]")
    print(f"Best Model      : {best_model_name}") 
    print("\n==== BASELINE CV-ENSEMBLE Train Metrics (OOF) ====")
    print(
        f"MAE: {train_metrics_baseline['MAE']:.4f} | "
        f"MSE: {train_metrics_baseline['MSE']:.4f} | "
        f"RMSE: {train_metrics_baseline['RMSE']:.4f} | "
        f"R²: {train_metrics_baseline['R2']:.4f} | "
        f"MAPE: {train_metrics_baseline['MAPE']:.2f}%"
    )

    if y_test is not None:
        y_pred_test_baseline = np.expm1(test_preds_avg_baseline)
        test_metrics_baseline = calc_metrics(y_test, y_pred_test_baseline)

        print("\n==== BASELINE CV-ENSEMBLE Test Metrics ====")
        print(
            f"MAE: {test_metrics_baseline['MAE']:.4f} | "
            f"MSE: {test_metrics_baseline['MSE']:.4f} | "
            f"RMSE: {test_metrics_baseline['RMSE']:.4f} | "
            f"R²: {test_metrics_baseline['R2']:.4f} | "
            f"MAPE: {test_metrics_baseline['MAPE']:.2f}%"
        )
    else:
        print("\nTest labels not found in test.csv, skipping test metrics.")

    # Save predictions
    pred_dir = os.path.join(CACHE_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    joblib.dump(oof_preds_baseline, os.path.join(pred_dir, "oof_preds_log_baseline.pkl"))
    joblib.dump(test_preds_avg_baseline, os.path.join(pred_dir, "test_preds_avg_log_baseline.pkl"))

    logger.info(f"Saved predictions to: {pred_dir}")

    print("\nDONE (Stage 1 + Stage 2 complete)")
