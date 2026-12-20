# ===============================
# test_model_registry.py
# ===============================

# Verifies the model registered with the @staging alias is usable by app.py.
#
# 1. A version of the model (name from run_information.json) has the @staging alias.
# 2. That version loads from the MLflow registry (no local fallback).
# 3. The preprocessor, cleaner and target encoder exist in the same MLflow run.
#
# Shared DagsHub setup and fixtures are in tests/conftest.py.
# ============================================================

from conftest import MODEL_ALIAS, REPO_NAME


def test_alias_exists(model_name, model_version):
    """
    Check that the model has a version with the @staging alias in the MLflow registry.

    means Asks DagsHub "which version of HomePrice_XGB has the @staging label?" and checks one exists 
    and is linked to an MLflow run. Example: v5 @staging, run_id abc123 ✅
    """
    print(f"\nFound {model_name} v{model_version.version} with alias @{MODEL_ALIAS} in {REPO_NAME}")
    assert model_version.run_id, "Registered version has no run_id"


def test_load_model_from_registry(model_name, model_version, registry_model):
    """Check that the model can be loaded from the MLflow registry and has a predict() method."""
    assert registry_model is not None, "Loaded model is empty"
    assert hasattr(registry_model, "predict"), "Loaded object has no predict()"
    print(f"\nLoaded {model_name} v{model_version.version} (@{MODEL_ALIAS}) from the registry")


def test_supporting_artifacts_in_same_run(model_version, run_artifacts):
    """Check that the preprocessor, cleaner and target encoder exist in the same MLflow run as the registered model."""
    for name, obj in run_artifacts.items():
        assert obj is not None, f"{name} is empty"
    assert hasattr(run_artifacts["preprocessor"], "transform"), "preprocessor has no transform()"
    assert hasattr(run_artifacts["cleaner"], "transform"), "cleaner has no transform()"
    assert hasattr(run_artifacts["te"], "transform"), "target encoder has no transform()"
    print(f"\nPreprocessor, cleaner and TE loaded from run {model_version.run_id}")
