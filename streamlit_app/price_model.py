# ===============================
# price_model.py  (Streamlit app)
# ===============================
#
# Plain helpers for the "Price prediction" page (no Streamlit calls here,
# so they are easy to test).
#
# Loads the local model and predicts one row. The steps that turn a few user
# inputs into a model-ready row (locality template, ratio features, range,
# local price per sqft) live in src/models/estimate.py, shared with POST /estimate.
#
# Uses the local artifacts saved by the DVC "evaluation" stage, so the page
# does not need MLflow / DagsHub at runtime.
# ===============================

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.pipeline import Pipeline

from src.models.model_config import TE_COLS, apply_te
# shared with POST /estimate (src/models/estimate_api.py)
from src.models.estimate import (  # noqa: F401
    MIN_SAME_BHK,
    add_ratio_features,
    build_input,
    compare_text,
    locality_rows,
    locality_template,
    market_rate,
    price_range,
)
ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "data" / "interim" / "train.csv"
ARTIFACTS_DIR = ROOT_DIR / "cache" / "artifacts_auto"
METRICS_PATH = ROOT_DIR / "cache" / "evaluation" / "eval_metrics.json"

# files this page needs (pulled with DVC on the cloud, see data_setup.py)
PRICE_FILES = [
    "data/interim/train.csv",
    "cache/artifacts_auto/final_model.joblib",
    "cache/artifacts_auto/preprocessor.joblib",
    "cache/artifacts_auto/cleaner_full_for_te.pkl",
    "cache/artifacts_auto/te_full.pkl",
    "cache/evaluation/eval_metrics.json",
]
# =============================
# LOAD
# =============================
MODEL_NAMES = {"RF": "Random Forest", "ET": "Extra Trees", "LGBM": "LightGBM", "XGB": "XGBoost"}


def load_price_model() -> dict:
    """Model pipeline (preprocessor + model), TE cleaner/encoder, test metrics and training data."""
    pipe = Pipeline([
        ("preprocessor", joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")),
        ("model", joblib.load(ARTIFACTS_DIR / "final_model.joblib")),
    ])
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return {
        "pipe": pipe,
        "cleaner": joblib.load(ARTIFACTS_DIR / "cleaner_full_for_te.pkl"),
        "te": joblib.load(ARTIFACTS_DIR / "te_full.pkl"),
        "test_mape": metrics["test_metrics"]["MAPE"],  # typical % error on unseen flats
        "model_name": MODEL_NAMES.get(metrics.get("best_model_name"), "ML model"),
        "train": pd.read_csv(TRAIN_PATH, low_memory=False),
    }


# =============================
# PREDICT
# =============================
def predict_price(model: dict, X: pd.DataFrame) -> float:
    """Predicted price in ₹ Cr (same steps as app.py: TE -> preprocessor -> model -> expm1)."""
    X_te = apply_te(X, model["cleaner"], model["te"], TE_COLS)
    # pandas output between steps, as in training and app.py (keeps feature names)
    with config_context(transform_output="pandas"):
        pred_log = float(model["pipe"].predict(X_te)[0])
    return float(np.expm1(pred_log))
