# ===============================
# register_model.py
# ===============================

# This script registers the final trained model in the MLflow Model Registry using DagsHub.
#
# 1. Loads MLflow run information (run_id, model_name, artifact_path, model_uri) from run_information.json.
# 2. Uses the logged model URI saved by evaluation.py. 
# 3. Checks whether the registered model already exists; creates it if it does not.
# 4. Registers a new model version from that logged model (mlflow.register_model).
# 5. Assigns the "staging" alias to the newly registered model version.
# 6. Adds a "deployment_status" tag with the value "pending_review".
# 7. Saves the registered model details (model name, version, alias, run ID and model source) to registered_model_info.json.

# ===============================

import json
import logging
from pathlib import Path

import mlflow
import dagshub
from mlflow import MlflowClient
from mlflow.exceptions import RestException

# =====================================================
# LOGGER SETUP
# =====================================================
logger = logging.getLogger("register_model")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)

# =====================================================
# DAGSHUB + MLFLOW SETUP
# =====================================================
dagshub.init(repo_owner="bowlekarbhushan88", repo_name="rebuild_estatemind_copilot", mlflow=True)
TRACKING_URI = "https://dagshub.com/bowlekarbhushan88/rebuild_estatemind_copilot.mlflow"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)   

# =====================================================
# Functions
# =====================================================
def load_model_information(file_path: Path) -> dict:
    """read run_information.json and return its contents as a dictionary"""
    if not file_path.exists():
        raise FileNotFoundError(f"run_information.json not found at: {file_path}")
    with open(file_path, "r") as f:
        return json.load(f)

def ensure_registered_model_exists(client: MlflowClient, model_name: str):
    """Check if the registered model exists; if not, create it."""
    try:
        client.get_registered_model(model_name)
    except RestException as e:
        if "RESOURCE_DOES_NOT_EXIST" in str(e):
            logger.info(f"Creating new registered model: {model_name}")
            client.create_registered_model(model_name)
        else:
            raise

# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    run_info = load_model_information(root_path / "cache" / "run_information.json")

    run_id = run_info["run_id"]
    model_name = run_info["model_name"]
    artifact_path = run_info["artifact_path"]

    client = MlflowClient()

    # MLflow 3: the model lives at models:/m-<id> (saved by evaluation.py).
    # Older run_information.json files have no model_uri -> take the logged model id
    # from the run's outputs (DagsHub does not resolve runs:/<run_id>/<artifact_path>).
    model_uri = run_info.get("model_uri")
    if not model_uri:
        model_outputs = client.get_run(run_id).outputs.model_outputs
        if not model_outputs:
            raise RuntimeError(f"No logged model found for run {run_id}")
        latest = max(model_outputs, key=lambda m: m.step)
        model_uri = f"models:/{latest.model_id}"

    ensure_registered_model_exists(client, model_name)

    logger.info(f"Registering version for {model_name} from {model_uri}...")
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    model_source = mv.source
    
    # 1. Set alias
    client.set_registered_model_alias(
        name=model_name,
        alias="staging",
        version=mv.version
    )
    logger.info(f"✅ Set alias 'staging' for version {mv.version}")

    # 2. Set tag
    client.set_model_version_tag(
        name=model_name,
        version=mv.version,
        key="deployment_status",
        value="pending_review"
    )
    
    # =====================================================

    # Save registry info
    out_dir = root_path / "cache" / "model_registry"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    with open(out_dir / "registered_model_info.json", "w") as f:
        json.dump({
            "model_name": mv.name,
            "model_version": mv.version,
            "alias": "staging",  # Replaced 'alias':"staging"
            "run_id": run_id,
            "model_source": model_source
        }, f, indent=4)

    logger.info(f"Successfully registered model version {mv.version} with alias '@staging'")