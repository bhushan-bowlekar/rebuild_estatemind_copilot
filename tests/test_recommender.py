# ===============================
# test_recommender.py
# ===============================

# Tests for the content-based recommender (src/recommender/content_based_filtering.py).
#
# Uses the files built by the DVC stage "recommender_build":
#   data/cleaned/final_cleaned_rec_data.csv, cache/recommender/features.npz, cache/recommender/pipeline.joblib
# (in CI they come from DagsHub with "dvc pull").
#
# 1. Artifacts : files exist, load, and match the data (one row per property, rows of length 1).
# 2. Behaviour : 10 results, sorted, input never in its own results, filters respected,
#                no-match returns None, same random_state -> same result.
# 3. Quality   : on 300 random properties the top 10 must mostly share city, location and BHK,
#                and similarity scores must not all be ~1.0 (the "unscaled features" bug).
# ============================================================

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy import sparse

from src.recommender import content_based_filtering as cbf

# ============================================================
# QUALITY THRESHOLDS (a little below today's values: 95% / 66% / 66%)
# ============================================================
MIN_SAME_CITY = 90.0        # % of top-10 results in the same city as the input
MIN_SAME_LOCATION = 55.0    # % in the same location
MIN_SAME_BHK = 55.0         # % with the same number of bedrooms
MIN_SIMILARITY_SPREAD = 0.02  # top-1 minus top-10 similarity must be at least this (not all ~1.0)
N_EVAL = 300                # random input properties used for the quality check


# ============================================================
# FIXTURES
# ============================================================
@pytest.fixture(scope="module")
def recommender():
    """(data, feature matrix) exactly as the app will load them."""
    for path in [cbf.REC_DATA_PATH, cbf.FEATURES_PATH, cbf.PIPELINE_PATH]:
        if not path.exists():
            pytest.fail(f"Missing {path}. Run 'dvc repro' (or 'dvc pull' in CI).")
    return cbf.load_recommender()


# ============================================================
# 1. ARTIFACTS
# ============================================================
def test_artifacts_match_data(recommender):
    """One feature row per property, and every row has length 1 (Normalizer)."""
    df, X = recommender
    assert X.shape[0] == len(df)
    row_lengths = np.sqrt(np.asarray(X.multiply(X).sum(axis=1))).ravel()
    assert np.allclose(row_lengths, 1.0)


def test_saved_pipeline_reproduces_matrix(recommender):
    """pipeline.joblib transforms the data into exactly the saved features.npz."""
    df, X = recommender
    pipe = joblib.load(cbf.PIPELINE_PATH)
    # app.py and test_model_performance.py switch scikit-learn to pandas output globally
    # (set_config); the recommender's one-hot output is sparse, so use the default here.
    with sklearn.config_context(transform_output="default"):
        X_again = sparse.csr_matrix(pipe.transform(df))
    assert X_again.shape == X.shape
    assert abs(X_again - X).max() < 1e-9


# ============================================================
# 2. BEHAVIOUR
# ============================================================
def test_returns_k_sorted_results_without_input(recommender):
    """
    Test that a recommendation returns exactly k results, sorted and without the input.
    means Asks for 10 recommendations for a random Thane property (random_state=0) and 
    checks there is 1 input row and 10 results, the cosine similarities go from highest 
    to lowest, and the input's id is not among the results.
    """
    df, X = recommender
    result = cbf.recommend_with_constraints(df, X, {"city": "thane"}, k=10, random_state=0)
    inp, similar = result["input"], result["similar"]

    assert len(inp) == 1
    assert len(similar) == 10
    sims = similar["cosine_similarity"].to_numpy()
    assert np.all(np.diff(sims) <= 1e-12), "results must be sorted, most similar first"
    assert inp["id"].iloc[0] not in set(similar["id"]), "input must not be in its own results"


def test_static_mode_respects_filters(recommender):
    """
    Test that static mode only returns properties matching the filters.
    means Asks for recommendations with filters city="thane", bed=2 in mode="static" and 
    checks every result is a 2 BHK in Thane.
    """
    df, X = recommender
    filters = {"city": "thane", "bed": 2}
    result = cbf.recommend_with_constraints(df, X, filters, mode="static", random_state=1)
    similar = result["similar"]
    assert (similar["city"] == "thane").all()
    assert (similar["bed"] == 2).all()


def test_partial_match_filter(recommender):
    """builder / location / station filters match on 'contains' (case-insensitive)."""
    df, _ = recommender
    filtered = cbf.filter_data(df, {"builder": "LODHA"})
    assert len(filtered) > 0
    assert filtered["builder"].str.contains("lodha", case=False).all()


def test_no_match_returns_none(recommender):
    """Test that filters matching no property return None.
    means Asks for recommendations with city="no such city" and checks the result is None.
    """
    df, X = recommender
    assert cbf.recommend_with_constraints(df, X, {"city": "no such city"}) is None


def test_same_random_state_same_result(recommender):
    """
    Test that the same random_state gives the same result.
    means Asks twice for Mumbai recommendations with random_state=42 and checks both calls 
    pick the same input property and return the same result ids in the same order.
    """
    df, X = recommender
    a = cbf.recommend_with_constraints(df, X, {"city": "mumbai"}, random_state=42)
    b = cbf.recommend_with_constraints(df, X, {"city": "mumbai"}, random_state=42)
    assert a["input"]["id"].iloc[0] == b["input"]["id"].iloc[0]
    assert list(a["similar"]["id"]) == list(b["similar"]["id"])


# ============================================================
# 3. QUALITY
# ============================================================
def test_recommendation_quality(recommender):
    """
    Top 10 (compared with ALL properties) should mostly share city, location and BHK.
    means Picks 300 random properties (N_EVAL, seed 0), asks for 10 recommendations for each (mode="dynamic", no filters),
    and checks the average % of results that share city, location and BHK with the input is at least the thresholds
    (MIN_SAME_CITY, MIN_SAME_LOCATION, MIN_SAME_BHK), and the average similarity spread (top-1 minus top-10)
    is at least MIN_SIMILARITY_SPREAD.
    """
    df, X = recommender
    rng = np.random.default_rng(0)
    input_ids = df["id"].iloc[rng.choice(len(df), N_EVAL, replace=False)]

    rows = []
    for input_id in input_ids:
        result = cbf.recommend_with_constraints(df, X, {}, mode="dynamic", k=10, input_id=input_id)
        inp, similar = result["input"].iloc[0], result["similar"]
        rows.append({
            "same_city": (similar["city"] == inp["city"]).mean() * 100,
            "same_location": (similar["location"] == inp["location"]).mean() * 100,
            "same_bhk": (similar["bed"] == inp["bed"]).mean() * 100,
            "spread": similar["cosine_similarity"].max() - similar["cosine_similarity"].min(),
        })
    m = pd.DataFrame(rows).mean()

    print(f"\nsame city {m['same_city']:.1f}% | same location {m['same_location']:.1f}% | "
          f"same BHK {m['same_bhk']:.1f}% | similarity spread {m['spread']:.4f}")

    assert m["same_city"] >= MIN_SAME_CITY, f"same city {m['same_city']:.1f}% < {MIN_SAME_CITY}%"
    assert m["same_location"] >= MIN_SAME_LOCATION, f"same location {m['same_location']:.1f}% < {MIN_SAME_LOCATION}%"
    assert m["same_bhk"] >= MIN_SAME_BHK, f"same BHK {m['same_bhk']:.1f}% < {MIN_SAME_BHK}%"
    assert m["spread"] >= MIN_SIMILARITY_SPREAD, (
        f"similarity spread {m['spread']:.4f} < {MIN_SIMILARITY_SPREAD}: scores are all ~equal "
        "(are numeric features still scaled?)"
    )
