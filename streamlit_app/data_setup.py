# ===============================
# data_setup.py  (Streamlit app)
# ===============================
#
# The pages need files that live in DVC (DagsHub), not in git:
#   - recommendations: data/cleaned/final_cleaned_rec_data.csv, cache/recommender/features.npz
#   - price prediction: the model artifacts + training data (PRICE_FILES in price_model.py)
#
# On your PC they already exist (dvc pull / dvc repro) -> nothing happens.
# On Streamlit Community Cloud the repo is cloned WITHOUT them, so on first start
# we run "dvc pull" for just the missing files, using the DAGSHUB_TOKEN secret.
#
# The token is read from Streamlit secrets / environment only. It is never
# written to git or printed (it goes into .dvc/config.local, which git ignores).
# ===============================

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DAGSHUB_USER = "bowlekarbhushan88"
REQUIRED_FILES = [
    "data/cleaned/final_cleaned_rec_data.csv",
    "cache/recommender/features.npz",
]


def missing_files(files=REQUIRED_FILES) -> list:
    """Files from the list that are not on disk yet (paths relative to the project root)."""
    return [f for f in files if not (ROOT_DIR / f).exists()]


def get_token():
    """DAGSHUB_TOKEN from Streamlit secrets (cloud) or an environment variable."""
    try:
        import streamlit as st

        if "DAGSHUB_TOKEN" in st.secrets:
            return st.secrets["DAGSHUB_TOKEN"]
    except Exception:  # no secrets.toml on this machine
        pass
    return os.environ.get("DAGSHUB_TOKEN")


def run_dvc(*args):
    """Run 'python -m dvc <args>' in the project root; raises RuntimeError with the end of stderr if it fails."""
    # capture_output: the token (in "remote modify" args) never reaches the logs
    result = subprocess.run(
        [sys.executable, "-m", "dvc", *args],
        cwd=ROOT_DIR, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"'dvc {args[0]}' failed: {result.stderr.strip()[-500:]}")


def ensure_recommender_files():
    """Download the recommender files with dvc pull if they are missing."""
    ensure_files(REQUIRED_FILES)


def ensure_files(files: list):
    """Download the given DVC-tracked files with dvc pull if any are missing."""
    missing = missing_files(files)
    if not missing:
        return

    token = get_token()
    if not token:
        raise RuntimeError(
            f"Missing {missing} and no DAGSHUB_TOKEN secret is set. "
            "Locally run: dvc pull. On Streamlit Cloud add DAGSHUB_TOKEN in the app's Secrets."
        )

    run_dvc("remote", "modify", "origin", "--local", "auth", "basic")
    run_dvc("remote", "modify", "origin", "--local", "user", DAGSHUB_USER)
    run_dvc("remote", "modify", "origin", "--local", "password", token)
    run_dvc("pull", *missing)
