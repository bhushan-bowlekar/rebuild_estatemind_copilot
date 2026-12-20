# ===============================
# src/models/estimate_api.py
# ===============================
#
# POST /estimate for the FastAPI app (app.py includes this router).
#
# Unlike /predict (which needs the full raw listing, ~60 fields), /estimate needs
# only what a person knows: city, location, BHK, carpet area, and optionally
# furnishing, status, bathrooms, balconies, parking, floor and total floors.
# Everything else = typical values of that location (src/models/estimate.py).
#
# app.py calls load() with its own predict function, so /estimate uses the same
# model as /predict (the @production model from the registry).
#
#   200 -> price (Cr), likely range, Rs per sqft vs the location
#   404 -> unknown location (with suggestions)   422 -> bad input
#   503 -> training data / metrics missing
# ===============================

import json
import logging
from pathlib import Path
from typing import Callable, Literal, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from src.models.estimate import estimate

logger = logging.getLogger(__name__)

ROOT_PATH = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT_PATH / "data" / "interim" / "train.csv"
METRICS_PATH = ROOT_PATH / "cache" / "evaluation" / "eval_metrics.json"


class EstimateRequest(BaseModel):
    """Body of POST /estimate: city, location, BHK and area, plus optional details (None = typical for the location)."""
    city: Literal["mumbai", "thane", "navi mumbai", "palghar"]
    location: str = Field(min_length=2, max_length=100, examples=["kharghar"])
    bed: int = Field(ge=1, le=10, description="BHK")
    area: float = Field(ge=150, le=12000, description="Carpet area in sqft")
    furnish: Optional[Literal["unfurnished", "semi-furnished", "furnished"]] = None
    status: Optional[Literal["ready to move", "under construction"]] = None
    bath: Optional[int] = Field(default=None, ge=1, le=10)
    balcony: Optional[int] = Field(default=None, ge=0, le=8)
    parking: Optional[int] = Field(default=None, ge=0, le=10)
    flat_on_floor: Optional[int] = Field(default=None, ge=0, le=100, description="0 = ground floor")
    total_floor: Optional[int] = Field(default=None, ge=1, le=100)

    @model_validator(mode="before")
    @classmethod
    def lowercase(cls, data):
        """Strip spaces and lowercase every text value before validation (eg: ' Kharghar ' -> 'kharghar')."""
        if isinstance(data, dict):
            data = {k: v.strip().lower() if isinstance(v, str) else v for k, v in data.items()}
        return data

    @model_validator(mode="after")
    def floor_fits(self):
        """Reject the request (422) if flat_on_floor is higher than total_floor."""
        if self.flat_on_floor is not None and self.total_floor is not None and self.flat_on_floor > self.total_floor:
            raise ValueError("flat_on_floor is higher than total_floor")
        return self


# =====================================================
# ROUTER
# =====================================================
router = APIRouter()
_state = {"train": None, "predict": None, "mape": None, "error": None}


def load(predict: Callable[[pd.DataFrame], float], train_path: Path = TRAIN_PATH,
         metrics_path: Path = METRICS_PATH) -> None:
    """Load the training data and test MAPE once; the endpoint returns 503 if this failed."""
    try:
        with open(metrics_path) as f:
            mape = json.load(f)["test_metrics"]["MAPE"]
        _state.update(train=pd.read_csv(train_path, low_memory=False), predict=predict, mape=mape, error=None)
        logger.info(f"Estimate ready: {len(_state['train'])} listings, test MAPE {mape:.1f}%")
    except Exception as e:  # missing DVC files should not stop /predict
        _state.update(train=None, predict=None, mape=None, error=str(e))
        logger.warning(f"Estimate not loaded: {e}")


@router.post("/estimate")
def estimate_endpoint(req: EstimateRequest):
    """Estimated price of a flat from a few details."""
    if _state["train"] is None:
        raise HTTPException(status_code=503, detail=f"Estimate not available: {_state['error']}")
    details = req.model_dump(exclude={"city", "location", "bed", "area"})
    try:
        return estimate(_state["train"], _state["predict"], _state["mape"],
                        req.city, req.location, req.bed, req.area, **details)
    except LookupError as e:
        suggestions = e.args[0]
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise HTTPException(status_code=404,
                            detail={"message": f"No listings for '{req.location}' in {req.city}.{hint}",
                                    "suggestions": suggestions})
