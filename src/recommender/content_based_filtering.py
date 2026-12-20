# ===============================
# content_based_filtering.py
# ===============================
#
# Content-based property RECOMMENDER.
#
#   python -m src.recommender.content_based_filtering      (DVC stage: recommender_build)
#
# How it works:
#   1. Every property is turned into a numeric vector (numbers + one-hot
#      categories + builder/location), then each vector is scaled to length 1.
#   2. Two properties are similar when their vectors point the same way
#      (cosine similarity, 1.0 = identical).
#   3. recommend_with_constraints(): filter by the user's choices (city, BHK,
#      price range, ...), take one matching property as the "input" and return
#      the k most similar properties.
#
# Input : data/cleaned/final_cleaned_rec_data.csv
# Output: cache/recommender/pipeline.joblib   fitted feature pipeline
#         cache/recommender/features.npz      feature matrix (one row per property)
# ===============================

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, OneHotEncoder, StandardScaler

# =====================================================
# LOGGER SETUP
# =====================================================
logger = logging.getLogger("content_based_filtering")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

if not logger.handlers:
    logger.addHandler(handler)


ROOT_PATH = Path(__file__).parent.parent.parent
REC_DATA_PATH = ROOT_PATH / "data" / "cleaned" / "final_cleaned_rec_data.csv"
ARTIFACTS_DIR = ROOT_PATH / "cache" / "recommender"
PIPELINE_PATH = ARTIFACTS_DIR / "pipeline.joblib"
FEATURES_PATH = ARTIFACTS_DIR / "features.npz"


# =====================================================
# FEATURES
# =====================================================
NUMERIC_FEATURES = [
    'locality_rank', 'locality_rating', "environment_rating", "commuting_rating",
    "places_of_interest_rating", 'bed', 'bath', 'parking', 'area', 'flat_on_floor',
    'total_floor', 'balcony', 'project_in_acres', "project_age_months",
    'education_min_km', 'education_mean_km', 'shopping_centre_mean_km',
    'shopping_centre_min_km', 'commercial_hub_mean_km', 'commercial_hub_min_km',
    'costpersqft', 'distance_to_center_km',
    'education_within_2km', 'transport_within_2km', 'shopping_centre_within_2km',
    'commercial_hub_within_2km', 'hospital_within_2km', 'tourist_within_2km',
    'total_within_2km', 'amenities_count', 'lift'
]
CATEGORICAL_OHE = ['property_type', 'ownership', 'facing', 'city', 'furnish', 'status']
LOCATION_COLS = ['builder', 'location']
AMENITY_SCORE_COL = ['assigned_amenities_score']

# filters matched by "contains" (e.g. builder "lodha" also matches "lodha group");
# every other filter must match exactly
PARTIAL_MATCH_FILTERS = ['location', 'transportation_hubs_clean', 'builder']


def build_pipeline() -> Pipeline:
    """
    Convert property rows into a clean numeric matrix and scale every row to length 1:
    - numbers: missing -> median, then StandardScaler (mean 0, std 1)
    - categories (type, ownership, facing, city, furnish, status): missing -> most frequent, one-hot
    - builder / location: missing -> "missing", one-hot
    - amenity score: missing -> median, then StandardScaler
    - Normalizer: each row scaled to length 1, so cosine similarity compares direction, not size

    Why StandardScaler: without it, big raw numbers (costpersqft ~ 10,000s,
    area ~ 1,000s) fill almost the whole vector, every pair of properties scores
    ~1.0 and city, builder, location, BHK barely matter. Scaled, each feature
    has a fair say.
    """
    preprocessor = make_column_transformer(
        (Pipeline([
            ('impute', SimpleImputer(strategy="median")),
            ('scale', StandardScaler())
        ]), NUMERIC_FEATURES),

        (Pipeline([
            ('impute', SimpleImputer(strategy="most_frequent")),
            ('ohe', OneHotEncoder(handle_unknown='ignore'))
        ]), CATEGORICAL_OHE),

        (Pipeline([
            ('impute', SimpleImputer(strategy="constant", fill_value="missing")),
            ('ohe', OneHotEncoder(handle_unknown='ignore'))
        ]), LOCATION_COLS),

        (Pipeline([
            ('impute', SimpleImputer(strategy="median")),
            ('scale', StandardScaler())
        ]), AMENITY_SCORE_COL),
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("normalize", Normalizer())
    ])


def train(df: pd.DataFrame):
    """Fit the pipeline on all properties. Returns (pipeline, feature matrix as sparse CSR)."""
    pipe = build_pipeline()
    X = sparse.csr_matrix(pipe.fit_transform(df))
    return pipe, X


# =====================================================
# SAVE / LOAD
# =====================================================
def load_rec_data(path: Path = REC_DATA_PATH, columns: list = None) -> pd.DataFrame:
    """
    Cleaned recommender data with a 0..n-1 index (row i of the data = row i of the feature matrix).
    columns: load only these (the API needs ~20 of 64 columns: ~13 MB instead of ~200 MB of RAM).
    """
    return pd.read_csv(path, usecols=columns, low_memory=False).reset_index(drop=True)


def save_artifacts(pipe: Pipeline, X, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
    """Save the fitted pipeline (pipeline.joblib) and the feature matrix (features.npz) to artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, artifacts_dir / "pipeline.joblib")
    sparse.save_npz(artifacts_dir / "features.npz", sparse.csr_matrix(X))


def load_recommender(data_path: Path = REC_DATA_PATH, artifacts_dir: Path = ARTIFACTS_DIR,
                     columns: list = None):
    """Load (data, feature matrix) built by the DVC stage, so apps don't refit at startup."""
    df = load_rec_data(data_path, columns)
    X = sparse.load_npz(artifacts_dir / "features.npz")
    if X.shape[0] != len(df):
        raise ValueError(
            f"features.npz has {X.shape[0]} rows but the data has {len(df)}. Run: dvc repro"
        )
    return df, X


# =====================================================
# FILTER
# =====================================================
def filter_data(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Keep only properties that match the user's filters.
    "Any" or None means no filter. Text filters in PARTIAL_MATCH_FILTERS match
    when the value is contained in the column (case-insensitive); others must be equal.

    Example: {"city": "thane", "bed": 2, "builder": "lodha"} -> 2 BHK Lodha properties in Thane.
    """
    temp = df
    for k, v in filters.items():
        if v == "Any" or v is None:
            continue
        if k in PARTIAL_MATCH_FILTERS:
            temp = temp[temp[k].str.contains(str(v), case=False, na=False, regex=False)]
        else:
            temp = temp[temp[k] == v]
    return temp


# =====================================================
# RECOMMEND
# =====================================================
def recommend_with_constraints(df: pd.DataFrame, X, filters: dict, mode: str = "static", k: int = 10,
                               input_id: str = None, random_state=None):
    """
    Recommend properties similar to one input property.

    - The input property is input_id if given, otherwise a random property that
      matches the filters (random_state makes that choice repeatable).
    - mode="static":  compare only with properties that match the filters.
      mode="dynamic": compare with all properties.

    Returns {"input": 1-row DataFrame, "similar": k rows with a 'cosine_similarity'
    column, most similar first}, or None if no property matches the filters.
    """
    temp = filter_data(df, filters)
    if len(temp) == 0:
        return None

    if input_id is not None:
        matches = temp.index[temp['id'] == input_id]
        if len(matches) == 0:
            return None
        idx = matches[0]
    else:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(temp.index)

    vec = X[idx]  # df row label == feature matrix row (see load_rec_data)

    if mode == "static":
        compare_df = temp
        compare_X = X[temp.index]
    else:
        compare_df = df
        compare_X = X

    sims = cosine_similarity(vec, compare_X).ravel()
    order = np.argsort(sims)[::-1]  # most similar first

    # remove the input property itself (by id of the row, not by assuming it is first)
    order = order[compare_df.index.to_numpy()[order] != idx]
    top = order[:k]

    sim_df = compare_df.iloc[top].copy()
    sim_df["cosine_similarity"] = sims[top]

    inp = df.loc[[idx]].copy()
    inp["cosine_similarity"] = 1.0  # a property is identical to itself

    logger.info(f"Recommendation | input id: {inp['id'].iloc[0]} | matches: {len(temp)} | returned: {len(sim_df)}")
    return {"input": inp, "similar": sim_df}


# =====================================================
# REPEATED LISTINGS
# =====================================================
# Rows with the same values here are the same flat listed more than once.
REPEAT_KEYS = ["project_name", "price", "area", "bed"]


def drop_repeats(input_df: pd.DataFrame, similar: pd.DataFrame, k: int) -> pd.DataFrame:
    """Hide listings identical to the input property or to a higher-ranked result; keep the top k."""
    both = pd.concat([input_df[REPEAT_KEYS], similar[REPEAT_KEYS]], ignore_index=True)
    is_repeat = both.duplicated().to_numpy()[1:]  # row 0 is the input itself
    return similar[~is_repeat].head(k)


# =====================================================
# DVC STAGE: build and save the recommender
# =====================================================
if __name__ == "__main__":
    df = load_rec_data()
    logger.info(f"Recommender data loaded | shape: {df.shape}")

    pipe, X = train(df)
    save_artifacts(pipe, X)
    logger.info(f"Recommender built | feature matrix: {X.shape} | saved to {ARTIFACTS_DIR}")
