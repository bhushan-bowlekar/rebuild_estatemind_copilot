# ===============================
# price_model.py  (Streamlit app)
# ===============================
#
# Plain helpers for the "Price prediction" page (no Streamlit calls here,
# so they are easy to test).
#
# The trained model needs ~70 cleaned features, but a user only knows a few
# (city, location, BHK, area, furnishing, status). So:
#   1. locality_template(): typical values of the properties already listed in
#      that location (median for numbers, most common value for text), from the
#      training data -> fills everything the user did not enter.
#   2. build_input(): put the user's values on top, recompute the ratio
#      features (same formulas as src/data/data_cleaning.py).
#   3. predict_price(): same steps as app.py -> target encoding, preprocessor,
#      model, then expm1 (the model predicts log1p(price)).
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
MIN_SAME_BHK = 3  # use same-BHK listings for the template only when there are enough


# =============================
# LOAD
# =============================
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
        "train": pd.read_csv(TRAIN_PATH, low_memory=False),
    }


# =============================
# BUILD ONE INPUT ROW
# =============================
def locality_rows(train: pd.DataFrame, city: str, location: str, bed: float) -> pd.DataFrame:
    """Listings in the same location (same BHK when there are enough of them)."""
    rows = train[(train["city"] == city) & (train["location"] == location)]
    same_bhk = rows[rows["bed"] == bed]
    return same_bhk if len(same_bhk) >= MIN_SAME_BHK else rows


def locality_template(rows: pd.DataFrame) -> pd.Series:
    """Typical listing: median of each number column, most common value of each text column."""
    features = rows.drop(columns=["price"])
    values = {}
    for col in features.columns:
        s = features[col]
        if pd.api.types.is_numeric_dtype(s):
            values[col] = s.median()
        else:
            mode = s.dropna().mode()
            values[col] = mode.iloc[0] if len(mode) else np.nan
    return pd.Series(values)


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same formulas as add_engineered_features() in src/data/data_cleaning.py."""
    df = df.copy()

    def div(a, b):
        return df[a].div(df[b]).replace([np.inf, -np.inf], np.nan)

    df["bath_bed_ratio"] = div("bath", "bed")
    df["bed_area_ratio"] = div("bed", "area")
    df["bed_bath_ratio"] = div("bed", "bath")
    df["bed_balcony_ratio"] = div("bed", "balcony")
    df["project_density"] = div("available_units", "project_in_acres")
    df["compactness_ratio"] = div("area", "project_in_acres")
    df["floor_ratio"] = div("flat_on_floor", "total_floor")
    df["remaining_floors"] = df["total_floor"] - df["flat_on_floor"]
    df["area_per_bedroom"] = div("area", "bed")
    df["area_per_bathroom"] = div("area", "bath")
    df["area_per_balcony"] = div("area", "balcony")
    df["area_per_parking"] = div("area", "parking")
    df["balcony_to_bed_ratio"] = div("balcony", "bed")
    df["parking_to_bed_ratio"] = div("parking", "bed")
    df["lift_to_total_floor_ratio"] = div("lift", "total_floor")
    return df


def build_input(template: pd.Series, user: dict) -> pd.DataFrame:
    """
    One model-ready row: the locality template with the user's values on top.
    `user` keys are training column names (bed, area, furnish, status, bath, ...);
    a value of None keeps the typical value for the locality.
    """
    row = template.copy()
    for col, value in user.items():
        if value is not None:
            row[col] = value

    # keep status / construction / property type consistent with each other
    if row.get("status") == "under construction":
        row["construction"] = "under construction"
        row["property_type"] = "new property"
    elif row.get("construction") == "under construction":
        row["construction"] = np.nan  # ready to move -> age unknown

    # no specific project / builder chosen -> the encoder's "missing" value
    for col in ["project_name", "builder"]:
        row[col] = np.nan

    X = add_ratio_features(row.to_frame().T.infer_objects())
    # text columns stay text even when empty (the encoders fill "missing")
    text_cols = list(dict.fromkeys([c for c in template.index if isinstance(template[c], str)] + ["project_name", "builder"]))
    X[text_cols] = X[text_cols].astype(object)
    return X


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


def price_range(price: float, mape: float) -> tuple:
    """Likely range from the model's typical error on unseen flats (test MAPE)."""
    return price * (1 - mape / 100), price * (1 + mape / 100)


def market_rate(rows: pd.DataFrame) -> float:
    """Median listed ₹ per sqft of the given listings (price is in Cr)."""
    return float((rows["price"] * 1e7 / rows["area"]).median())


def compare_text(diff: float) -> str:
    """Price per sqft vs the location in words: 12.3 -> '12% dearer per sqft than usual here'."""
    if round(diff) == 0:
        return "about the usual rate here"
    return f"{abs(diff):.0f}% {'dearer' if diff > 0 else 'cheaper'} per sqft than usual here"
