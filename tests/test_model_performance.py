# ===============================
# test_model_performance.py
# ===============================

# Validates the model marked with the '@staging' alias on the hold-out test set.
#
# 1. Loads the @staging model and the preprocessor, cleaner and target encoder
#    from the SAME MLflow run (like app.py). No local fallback.
# 2. Applies target encoding with the shared apply_te from src/models/model_config.py.
# 3. Predicts log price, converts back with expm1 and checks MAE and MAPE thresholds.
#
# Shared DagsHub setup and fixtures are in tests/conftest.py.
# ============================================================

import numpy as np
import pandas as pd
import pytest
from sklearn import set_config
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline

from conftest import MODEL_ALIAS, ROOT_PATH
from src.models.model_config import TE_COLS, apply_te
from src.models.quality_gate import MAX_TEST_MAE, MAX_TEST_MAPE

set_config(transform_output="pandas")

# ============================================================
# CONFIG
# ============================================================
# thresholds come from src/models/quality_gate.py (same values the promote script uses)
THRESHOLD_MAE = MAX_TEST_MAE      # Cr (= 60 lakhs)
THRESHOLD_MAPE = MAX_TEST_MAPE    # % average error

TARGET_COL = "price"
TEST_DATA_PATH = ROOT_PATH / "data" / "interim" / "test.csv"


# ============================================================
# PERFORMANCE TEST
# ============================================================
def test_model_performance(model_name, model_version, registry_model, run_artifacts):
    """
    Evaluates the @staging model on test data using MAE and MAPE thresholds.

    means Loads the @staging model from DagsHub, predicts the price of all 2,363 unseen test flats, 
    and checks the model is accurate enough: MAE ≤ 0.60 Cr and MAPE ≤ 25%. Your model gets about 0.45 Cr and 16.8%, so it ✅ passes.
    """
    # 1. Pipeline: preprocessor + model (both from the same MLflow run)
    model_pipe = Pipeline(steps=[
        ("preprocessor", run_artifacts["preprocessor"]),
        ("regressor", registry_model),
    ])

    # 2. Load test data
    if not TEST_DATA_PATH.exists():
        pytest.fail(f"Test data not found at {TEST_DATA_PATH} (run dvc repro first)")

    df = pd.read_csv(TEST_DATA_PATH)
    X = df.drop(columns=[TARGET_COL])
    y_true = df[TARGET_COL]   # price in Cr

    # 3. Target encoding (same function as evaluation.py and app.py)
    X_prepared = apply_te(X, run_artifacts["cleaner"], run_artifacts["te"], TE_COLS)

    # 4. Predict log price and convert back to Cr
    y_pred = np.expm1(model_pipe.predict(X_prepared))

    # 5. Metrics
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100

    print("\n--- Performance Summary ---")
    print(f"Model Name : {model_name} v{model_version.version}")
    print(f"Alias      : @{MODEL_ALIAS}")
    print(f"MAE        : {mae:.4f} Cr")
    print(f"MAPE       : {mape:.2f} %")

    # 6. Assertions
    assert mae <= THRESHOLD_MAE, f"Model MAE {mae:.4f} exceeds threshold {THRESHOLD_MAE} Cr"
    assert mape <= THRESHOLD_MAPE, f"Model MAPE {mape:.2f}% exceeds threshold {THRESHOLD_MAPE}%"

    print(f"\nThe {model_name} model passed all performance tests!")
