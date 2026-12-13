# ===============================
# model_config.py
# ===============================
#
# ONE place for everything that preprocess_train.py, evaluation.py and app.py
# must agree on:
#   - params.yaml reading
#   - target-encoding columns, category cleaner and smoothing
#   - feature column groups and category orders
#   - the preprocessing ColumnTransformer
#   - the final estimator builder
#   - metrics
#   - applying the saved target encoder (training evaluation + API)
#
# Change a column list here and Optuna (preprocess_train.py), the final model
# (evaluation.py) and the API (app.py) all get the same change.
#
# Only functions and constants live here. Fitted objects are still saved by
# evaluation.py (preprocessor.joblib, te_full.pkl, ...), so loading old
# artifacts is not affected by this file.
# ===============================

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lightgbm import LGBMRegressor
from sklearn.compose import make_column_transformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from xgboost import XGBRegressor

from src.models.custom_transformers import (
    CategoryCleaner,
    ConstructionOrdinalEncoder,
    FrequencyThresholdCategoriesTransformer,
    ImputeAndScaleAmenity,
    MissingIndicatorAdder,
    MultiLabelBinarizerTransformer,
)


# ============================================================
# PARAMS
# ============================================================
ROOT_PATH = Path(__file__).resolve().parent.parent.parent
PARAMS_FILE_PATH = ROOT_PATH / "params.yaml"


def read_params(file_path: Path = PARAMS_FILE_PATH) -> dict:
    """Read parameters from a YAML file and return them as a dictionary."""
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


# ============================================================
# TARGET ENCODING SETUP
# ============================================================
TE_COLS = ["builder", "project_name", "location"]
FREQ_THRESHOLDS = {"project_name": 50, "builder": 20, "location": 20}
TE_SMOOTHING = 0.5


def build_te_cleaner() -> Pipeline:
    """Builds a pipeline for cleaning and preparing columns for target encoding."""
    return Pipeline([
        ("cat_clean", CategoryCleaner(cols=TE_COLS)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("clip", FrequencyThresholdCategoriesTransformer(thresholds=FREQ_THRESHOLDS)),
    ])


def apply_te(X: pd.DataFrame, cleaner, te, te_cols: list = TE_COLS) -> pd.DataFrame:
    """Apply the fitted target encoder to a new DataFrame."""
    X = X.copy()

    # API rows may not contain every column
    for col in te_cols:
        if col not in X.columns:
            X[col] = np.nan

    X_clean = cleaner.transform(X[te_cols].copy())
    X_te_df = te.transform(X_clean)

    for col in te_cols:
        X[f"{col}_te"] = X_te_df[col].values

    return X.drop(columns=te_cols, errors="ignore")


# ============================================================
# COLUMN GROUPS
# ============================================================
features_to_fill_knn = [
    'project_in_acres','area','education_mean_km','education_min_km',
    'transport_mean_km','transport_min_km','shopping_centre_mean_km','shopping_centre_min_km',
    'overall_min_mean_km','overall_avg_mean_km','overall_min_min_km','overall_avg_min_km',
    'available_units','towers','flat_on_floor','total_floor','bath','parking',
    'commercial_hub_mean_km','commercial_hub_min_km','balcony','bath_bed_ratio','bed_area_ratio',
    'bed_bath_ratio','bed_balcony_ratio','project_density','compactness_ratio','floor_ratio','remaining_floors',
    'area_per_bedroom','area_per_bathroom','area_per_balcony','area_per_parking','balcony_to_bed_ratio',
    'parking_to_bed_ratio','lift_to_total_floor_ratio',"water_availability_hours","locality_rank",
    "locality_rating","locality_review_count","environment_rating","commuting_rating",
    "places_of_interest_rating","project_age_months"
]
features_to_fill_iterative = ['lattitude','longitude']
features_to_fill_median = ['lift']

impute_mf_and_OHE = ['property_type']
impute_mf_and_ordinal_encode = ['status','furnish']
ordinal_categories = [['under construction','ongoing','ready to move'],
                      ['unfurnished','semi-furnished','furnished']]

impute_missing_and_OHE = ['ownership','facing']
impute_missing_and_multilable = ['overlooking','extra_rooms','flooring']

assignweight_missingindicator_KNNimputation_minmaxscale = ['assigned_amenities_score']

missingindicator_ordinal_encode = ['construction']
construction_categories = [[
    'missing','under construction','new construction','less than 5 years',
    '5 to 10 years','10 to 15 years','15 to 20 years','above 20 years'
]]

onehotencode = ['city','seller']

min_max_scaling = [
    'education_within_2km','transport_within_2km','shopping_centre_within_2km',
    'commercial_hub_within_2km','hospital_within_2km','tourist_within_2km','total_within_2km'
]
knn_impute_scaling = ['distance_to_center_km']


# ============================================================
# PREPROCESSOR
# ============================================================
def build_preprocessor(knn_neighbors: int):
    """Builds a ColumnTransformer that applies the appropriate preprocessing pipelines to each group of features."""
    property_type_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy="most_frequent")),
        ('OHE', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    status_furnish_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy="most_frequent")),
        ('ordinal_encode', OrdinalEncoder(
            categories=ordinal_categories,
            handle_unknown='use_encoded_value',
            unknown_value=-1
        ))
    ])

    ownership_facing_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy="constant", fill_value="missing")),
        ('OHE', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    overlooking_extra_rooms_flooring_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("multilable", MultiLabelBinarizerTransformer())
    ])

    assigned_amenities_pipeline = Pipeline([
        ('add_missing_indicator', MissingIndicatorAdder(column='assigned_amenities_score')),
        ('impute_and_scale', ImputeAndScaleAmenity(column='assigned_amenities_score', n_neighbors=knn_neighbors))
    ])

    construction_pipeline = Pipeline([
        ('add_missing_indicator', MissingIndicatorAdder(column='construction')),
        ('ordinal_encode', ConstructionOrdinalEncoder(column='construction', categories=construction_categories))
    ])

    city_seller_pipeline = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    distance_to_center_km_pipeline = Pipeline([
        ('impute', KNNImputer(n_neighbors=knn_neighbors)),
        ('scaler', MinMaxScaler())
    ])

    within2km_pipeline = Pipeline([("scaler", StandardScaler())])

    return make_column_transformer(
        (KNNImputer(n_neighbors=knn_neighbors), features_to_fill_knn),
        (SimpleImputer(strategy="median"), features_to_fill_iterative),
        (SimpleImputer(strategy="median"), features_to_fill_median),
        (property_type_pipeline, impute_mf_and_OHE),
        (status_furnish_pipeline, impute_mf_and_ordinal_encode),
        (ownership_facing_pipeline, impute_missing_and_OHE),
        (overlooking_extra_rooms_flooring_pipeline, impute_missing_and_multilable),
        (assigned_amenities_pipeline, assignweight_missingindicator_KNNimputation_minmaxscale),
        (construction_pipeline, missingindicator_ordinal_encode),
        (city_seller_pipeline, onehotencode),
        (distance_to_center_km_pipeline, knn_impute_scaling),
        (within2km_pipeline, min_max_scaling),
        remainder=SimpleImputer(strategy="median"),
        verbose_feature_names_out=False,
        n_jobs=1
    )


# ============================================================
# FINAL ESTIMATOR
# ============================================================
def build_final_estimator(best_model_name: str, best_params: dict, random_state: int):
    """Builds the final estimator based on the best model name and parameters."""
    if best_model_name == "LGBM":
        return LGBMRegressor(**best_params, random_state=random_state, n_jobs=1, verbosity=-1)
    elif best_model_name == "RF":
        return RandomForestRegressor(**best_params, random_state=random_state, n_jobs=1)
    elif best_model_name == "ET":
        return ExtraTreesRegressor(**best_params, random_state=random_state, n_jobs=1)
    elif best_model_name == "XGB":
        return XGBRegressor(**best_params, random_state=random_state, n_jobs=1, verbosity=0, tree_method="hist")
    else:
        raise ValueError(f"Unknown model: {best_model_name}")


# ============================================================
# METRICS
# ============================================================
def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate the Mean Absolute Percentage Error (MAPE) between true and predicted values."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def calc_metrics(y_true, y_pred) -> dict:
    """Calculate various regression metrics between true and predicted values."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape}
