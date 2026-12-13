# ===============================
# tests/conftest.py
# ===============================

# Shared setup for the model tests (pytest loads this file automatically).
#
# 1. Connects to the same DagsHub / MLflow repo as app.py, evaluation.py and register_model.py.
# 2. Reads the model name from cache/run_information.json (written by evaluation.py).
# 3. Provides fixtures that load the @staging model version and the preprocessor,
#    cleaner and target encoder from the SAME MLflow run (exactly like app.py).
#
# There is NO local fallback: if the registry is broken, the tests must fail.

# ===============================

import os
import sys
import json
from pathlib import Path

import joblib
import mlflow
import dagshub
import pytest
from mlflow import MlflowClient

# project root on sys.path so "src" can be imported
ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))

# ============================================================
# CONFIG & DAGSHUB INIT
# ============================================================
REPO_OWNER = "bowlekarbhushan88"
REPO_NAME = "rebuild_estatemind_copilot"   # same repo as app.py / evaluation.py / register_model.py
TRACKING_URI = f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.mlflow"

MODEL_ALIAS = "staging"   # same alias app.py loads

RUN_INFO_PATH = ROOT_PATH / "cache" / "run_information.json"

# Fix DagsHub/MLflow timeouts
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "600")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "5")

dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)


# ============================================================
# HELPERS
# ============================================================
def load_registry_model(model_name: str, alias: str):
    """Load the model with the right MLflow flavour (same logic as app.py)."""
    model_uri = f"models:/{model_name}@{alias}"
    family = model_name.replace("HomePrice_", "")   # "HomePrice_RF" -> "RF"

    if family == "LGBM":
        return mlflow.lightgbm.load_model(model_uri)
    if family == "XGB":
        return mlflow.xgboost.load_model(model_uri)
    return mlflow.sklearn.load_model(model_uri)     # RF or ET


def load_run_artifact(run_id: str, file_name: str):
    """Download one artifact file from an MLflow run and load it with joblib."""
    local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=file_name)
    return joblib.load(local_path)


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture(scope="session")
def model_name() -> str:
    """The registered model name from cache/run_information.json (written by evaluation.py)."""
    if not RUN_INFO_PATH.exists():
        pytest.fail(f"Run information missing at {RUN_INFO_PATH} (run dvc repro first)")
    with open(RUN_INFO_PATH, "r") as f:
        return json.load(f)["model_name"]


@pytest.fixture(scope="session")
def model_version(model_name):
    """The registered model version that currently has the alias."""
    try:
        return MlflowClient().get_model_version_by_alias(name=model_name, alias=MODEL_ALIAS)
    except Exception as e:
        pytest.fail(f"No version of {model_name} has alias @{MODEL_ALIAS} in {REPO_NAME}: {e}")


@pytest.fixture(scope="session")
def registry_model(model_name, model_version):
    """Load the model from the MLflow registry (same flavour as app.py)."""
    try:
        return load_registry_model(model_name, MODEL_ALIAS)
    except Exception as e:
        pytest.fail(
            f"Could not load {model_name}@{MODEL_ALIAS} (v{model_version.version}, "
            f"source {model_version.source}): {e}"
        )


@pytest.fixture(scope="session")
def run_artifacts(model_version):
    """Preprocessor, cleaner and target encoder from the same run as the model."""
    run_id = model_version.run_id
    try:
        return {
            "preprocessor": load_run_artifact(run_id, "preprocessor.joblib"),
            "cleaner": load_run_artifact(run_id, "cleaner_full_for_te.pkl"),
            "te": load_run_artifact(run_id, "te_full.pkl"),
        }
    except Exception as e:
        pytest.fail(f"Could not load preprocessor/cleaner/TE from run {run_id}: {e}")
