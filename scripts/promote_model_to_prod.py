# ===============================
# scripts/promote_model_to_prod.py
# ===============================

# Promotes the @staging model version to @production, only when it is safe.
#
# 1. Reads the model name from cache/run_information.json (written by evaluation.py).
# 2. Gets the @staging version (the one CI just tested) and its test metrics from MLflow.
# 3. Quality gate: test MAE and MAPE must be within src/models/quality_gate.py thresholds.
# 4. Not worse than the current @production version (MAE and MAPE, small tolerance).
#    If there is no @production yet, the quality gate alone decides.
# 5. Moves the @production alias to the @staging version and tags it.
#
# Exit codes (for CI):
#   0 -> promoted, already production, or kept current production (new model is worse)
#   1 -> quality gate failed or something is missing
#
# Usage:
#   python scripts/promote_model_to_prod.py            # promote
#   python scripts/promote_model_to_prod.py --dry-run  # only show the decision

# ===============================

import sys
import json
import argparse
import logging
from pathlib import Path

import mlflow
import dagshub
from mlflow import MlflowClient

# project root on sys.path so "src" can be imported
ROOT_PATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_PATH))

from src.models.quality_gate import MAX_TEST_MAE, MAX_TEST_MAPE, PROMOTION_TOLERANCE

# =====================================================
# LOGGER SETUP
# =====================================================
logger = logging.getLogger("promote_model")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
if not logger.handlers:
    logger.addHandler(handler)

# =====================================================
# CONFIG
# =====================================================
REPO_OWNER = "bowlekarbhushan88"
REPO_NAME = "rebuild_estatemind_copilot"
TRACKING_URI = f"https://dagshub.com/{REPO_OWNER}/{REPO_NAME}.mlflow"

STAGING_ALIAS = "staging"
PRODUCTION_ALIAS = "production"

RUN_INFO_PATH = ROOT_PATH / "cache" / "run_information.json"


# =====================================================
# HELPERS
# =====================================================
def get_version_by_alias(client: MlflowClient, model_name: str, alias: str):
    """Return the model version with this alias, or None if no version has it."""
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except Exception:
        # DagsHub answers INVALID_PARAMETER_VALUE when the alias does not exist
        return None


def get_test_metrics(client: MlflowClient, run_id: str) -> dict:
    """Test metrics logged by evaluation.py (test_mae, test_mape, ...)."""
    metrics = client.get_run(run_id).data.metrics
    missing = [m for m in ("test_mae", "test_mape") if m not in metrics]
    if missing:
        raise RuntimeError(f"Run {run_id} has no {missing} metrics (was evaluation.py run?)")
    return metrics


def passes_quality_gate(metrics: dict) -> bool:
    """True if the model's test MAE <= MAX_TEST_MAE and test MAPE <= MAX_TEST_MAPE (src/models/quality_gate.py)."""
    ok = metrics["test_mae"] <= MAX_TEST_MAE and metrics["test_mape"] <= MAX_TEST_MAPE
    logger.info(
        f"Quality gate: MAE {metrics['test_mae']:.4f} <= {MAX_TEST_MAE} and "
        f"MAPE {metrics['test_mape']:.2f} <= {MAX_TEST_MAPE} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok


def not_worse_than(new: dict, current: dict) -> bool:
    """New model may be at most PROMOTION_TOLERANCE worse on MAE and MAPE (lower is better)."""
    limit = 1 + PROMOTION_TOLERANCE
    mae_ok = new["test_mae"] <= current["test_mae"] * limit
    mape_ok = new["test_mape"] <= current["test_mape"] * limit
    logger.info(
        f"Vs production: MAE {new['test_mae']:.4f} vs {current['test_mae']:.4f}, "
        f"MAPE {new['test_mape']:.2f} vs {current['test_mape']:.2f} "
        f"(tolerance {PROMOTION_TOLERANCE:.0%}) -> {'OK' if mae_ok and mape_ok else 'WORSE'}"
    )
    return mae_ok and mape_ok


# =====================================================
# MAIN
# =====================================================
def main(dry_run: bool = False) -> int:
    """
    Move the @production alias to the @staging model version if it is safe. Returns the exit code (0 = ok, 1 = error).
    means 1. find the @staging version, 2. check the quality gate,
    3. if a @production version exists, the new one must not be worse (within PROMOTION_TOLERANCE) - if it is, it is kept and 0 is returned,
    4. set @production and tag deployment_status=production. dry_run=True only logs the decision.
    """
    if not RUN_INFO_PATH.exists():
        logger.error(f"run_information.json not found at {RUN_INFO_PATH} (run dvc repro / dvc pull first)")
        return 1
    model_name = json.loads(RUN_INFO_PATH.read_text())["model_name"]

    dagshub.init(repo_owner=REPO_OWNER, repo_name=REPO_NAME, mlflow=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = MlflowClient()

    # 1. candidate = the @staging version (the one the CI tests checked)
    candidate = get_version_by_alias(client, model_name, STAGING_ALIAS)
    if candidate is None:
        logger.error(f"No version of {model_name} has alias @{STAGING_ALIAS}")
        return 1
    logger.info(f"Candidate: {model_name} v{candidate.version} (@{STAGING_ALIAS}, run {candidate.run_id})")
    new_metrics = get_test_metrics(client, candidate.run_id)

    # 2. quality gate
    if not passes_quality_gate(new_metrics):
        logger.error("Not promoted: model is below the quality gate")
        return 1

    # 3. compare with the current production version (if any)
    current = get_version_by_alias(client, model_name, PRODUCTION_ALIAS)
    if current is None:
        logger.info(f"No @{PRODUCTION_ALIAS} version yet -> quality gate alone decides")
    elif current.version == candidate.version:
        logger.info(f"v{candidate.version} is already @{PRODUCTION_ALIAS}, nothing to do")
        return 0
    else:
        logger.info(f"Current production: {model_name} v{current.version} (run {current.run_id})")
        if not not_worse_than(new_metrics, get_test_metrics(client, current.run_id)):
            logger.warning(f"Not promoted: v{candidate.version} is worse than production v{current.version}, keeping it")
            return 0

    # 4. promote
    if dry_run:
        logger.info(f"[dry-run] Would move @{PRODUCTION_ALIAS} to {model_name} v{candidate.version}")
        return 0

    client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, candidate.version)
    client.set_model_version_tag(model_name, candidate.version, "deployment_status", "production")
    logger.info(f"Promoted {model_name} v{candidate.version} to @{PRODUCTION_ALIAS}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Promote the @staging model to @production if it is safe.")
    parser.add_argument("--dry-run", action="store_true", help="only show the decision, change nothing")
    sys.exit(main(dry_run=parser.parse_args().dry_run))
