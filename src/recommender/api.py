# ===============================
# src/recommender/api.py
# ===============================
#
# POST /recommend for the FastAPI app (app.py includes this router).
#
# 1. Loads only the columns the API returns (~13 MB of RAM instead of ~200 MB).
# 2. Filters by city / location / BHK / furnishing / builder / station / price (Cr).
# 3. Picks the input property (input_id, or a random matching one) and returns
#    the k most similar properties, with repeated listings removed.
#    mode="static": only properties that match the filters.
#    mode="dynamic": all properties (each result says if it is in the filters).
# 4. Returns 503 if the recommender files are missing, 404 if nothing matches.
# 5. POST /flats returns listings by id (up to 20), in the order asked; unknown ids
#    are listed in "missing". Used by the Copilot's market insights page.
# ===============================

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.recommender.content_based_filtering import (
    drop_repeats,
    filter_data,
    load_recommender,
    recommend_with_constraints,
)

logger = logging.getLogger(__name__)

API_COLUMNS = [
    "id", "project_name", "location", "city", "price", "bed", "area", "costpersqft",
    "furnish", "builder", "transportation_hubs_clean", "status", "property_type",
    "latitude", "longitude", "rent_min", "rent_max", "ap_pjt_url",
]

# Extra candidates fetched so k results remain after repeated listings are dropped.
POOL_FACTOR = 10


class RecommendRequest(BaseModel):
    """Body of POST /recommend: optional filters, mode, k, and an input property (input_id) or a random one (random_state)."""
    city: Optional[str] = Field(default=None, examples=["thane"])
    location: Optional[str] = Field(default=None, description="Part of the locality name", examples=["ghodbunder road"])
    bed: Optional[int] = Field(default=None, ge=1, le=10, description="BHK")
    furnish: Optional[Literal["unfurnished", "semi-furnished", "furnished"]] = None
    builder: Optional[str] = Field(default=None, description="Part of the builder name")
    station: Optional[str] = Field(default=None, description="Part of the nearest station name")
    min_price: Optional[float] = Field(default=None, ge=0, description="Crore")
    max_price: Optional[float] = Field(default=None, ge=0, description="Crore")
    mode: Literal["static", "dynamic"] = "static"
    k: int = Field(default=10, ge=1, le=50)
    input_id: Optional[str] = Field(default=None, description="Property to find similar ones for")
    random_state: Optional[int] = Field(default=None, description="Makes the random input repeatable")


def _clean(value):
    """Strip and lowercase a text filter; empty or non-text -> None (no filter)."""
    return value.strip().lower() if isinstance(value, str) and value.strip() else None


def request_filters(req: RecommendRequest) -> dict:
    """Request -> filters for filter_data (column names of the data)."""
    return {
        "city": _clean(req.city),
        "location": _clean(req.location),
        "bed": req.bed,
        "furnish": req.furnish,
        "builder": _clean(req.builder),
        "transportation_hubs_clean": _clean(req.station),
    }


def matching_rows(df: pd.DataFrame, req: RecommendRequest) -> pd.DataFrame:
    """Properties that match all filters, including the price range."""
    rows = filter_data(df, request_filters(req))
    if req.min_price is not None:
        rows = rows[rows["price"] >= req.min_price]
    if req.max_price is not None:
        rows = rows[rows["price"] <= req.max_price]
    return rows


def _records(frame: pd.DataFrame) -> list:
    """DataFrame -> JSON-safe list of dicts (NaN -> null)."""
    frame = frame.astype(object).where(frame.notna(), None)
    return frame.to_dict(orient="records")


def recommend(df: pd.DataFrame, X, req: RecommendRequest) -> Optional[dict]:
    """Run a recommendation request; None if no property matches."""
    if req.min_price is not None and req.max_price is not None and req.min_price > req.max_price:
        raise ValueError("min_price is more than max_price")

    rows = matching_rows(df, req)
    if len(rows) == 0:
        return None

    input_id = req.input_id
    if input_id is None:
        input_id = rows["id"].iloc[np.random.default_rng(req.random_state).integers(len(rows))]
    elif input_id not in set(rows["id"]):
        return None

    pool = req.k * POOL_FACTOR
    if req.mode == "static":
        # rows keeps the original row labels, so they still index the feature matrix
        result = recommend_with_constraints(rows, X, {}, "static", pool, input_id)
    else:
        result = recommend_with_constraints(df, X, {}, "dynamic", pool, input_id)

    similar = drop_repeats(result["input"], result["similar"], req.k)
    similar = similar.rename(columns={"cosine_similarity": "similarity", "transportation_hubs_clean": "station"})
    similar["similarity"] = similar["similarity"].round(4)
    if req.mode == "dynamic":
        similar["in_filters"] = similar.index.isin(rows.index)

    inp = result["input"].drop(columns="cosine_similarity")
    inp = inp.rename(columns={"transportation_hubs_clean": "station"})
    return {
        "mode": req.mode,
        "matches": int(len(rows)),
        "input": _records(inp)[0],
        "similar": _records(similar),
    }


class FlatsRequest(BaseModel):
    """Body of POST /flats: 1 to 20 property ids."""
    ids: list[str] = Field(min_length=1, max_length=20, examples=[["cardid1234", "cardid5678"]])


def flats_by_id(df: pd.DataFrame, ids: list) -> dict:
    """Listings for these ids, in the order asked, without repeats; unknown ids in "missing"."""
    ids = list(dict.fromkeys(i.strip() for i in ids if i and i.strip()))
    rows = df[df["id"].isin(ids)].drop_duplicates("id").set_index("id", drop=False)
    found = [i for i in ids if i in rows.index]
    flats = rows.loc[found].rename(columns={"transportation_hubs_clean": "station"})
    return {"flats": _records(flats), "missing": [i for i in ids if i not in rows.index]}


# =====================================================
# ROUTER
# =====================================================
router = APIRouter()
_state = {"df": None, "X": None, "error": None}


def load(data_path=None, artifacts_dir=None) -> None:
    """Load the recommender once at startup; the endpoint returns 503 if this failed."""
    kwargs = {k: v for k, v in {"data_path": data_path, "artifacts_dir": artifacts_dir}.items() if v}
    try:
        _state["df"], _state["X"] = load_recommender(columns=API_COLUMNS, **kwargs)
        _state["error"] = None
        logger.info(f"Recommender loaded: {len(_state['df'])} properties")
    except Exception as e:  # missing DVC files should not stop /predict
        _state["df"], _state["X"], _state["error"] = None, None, str(e)
        logger.warning(f"Recommender not loaded: {e}")


@router.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    """Properties similar to one property that matches the filters."""
    if _state["df"] is None:
        raise HTTPException(status_code=503, detail=f"Recommender not available: {_state['error']}")
    try:
        result = recommend(_state["df"], _state["X"], req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if result is None:
        raise HTTPException(status_code=404, detail="No property matches these filters (or input_id).")
    return result


@router.post("/flats")
def flats_endpoint(req: FlatsRequest):
    """Listings by id (for flats the user picked on a chart)."""
    if _state["df"] is None:
        raise HTTPException(status_code=503, detail=f"Recommender not available: {_state['error']}")
    return flats_by_id(_state["df"], req.ids)
