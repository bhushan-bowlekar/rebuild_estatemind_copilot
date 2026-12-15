# ===============================
# test_estimate_api.py
# ===============================

# Tests for POST /estimate (src/models/estimate_api.py + src/models/estimate.py).
#
# The router is mounted on a fresh FastAPI app with the LOCAL model artifacts
# (same files as the Streamlit price page), so app.py / MLflow is not loaded.
#
# 1. Output    : price inside its range, Rs per sqft adds up, same as the Streamlit page.
# 2. Behaviour : bigger flat -> higher price; details change the estimate; case-insensitive.
# 3. Location  : exact / single partial match / unknown -> 404 with suggestions.
# 4. Errors    : 422 bad input, 503 when files are missing.
# ============================================================

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.models import estimate_api
from src.models.estimate import match_location
from streamlit_app.price_model import (
    build_input,
    load_price_model,
    locality_rows,
    locality_template,
    predict_price,
)

FLAT = {"city": "navi mumbai", "location": "kharghar", "bed": 2, "area": 650}


@pytest.fixture(scope="module")
def model():
    return load_price_model()


@pytest.fixture(scope="module")
def client(model):
    estimate_api.load(lambda X: predict_price(model, X))
    app = FastAPI()
    app.include_router(estimate_api.router)
    return TestClient(app)


def post(client, **body):
    return client.post("/estimate", json=body)


def test_estimate_output(client):
    r = post(client, **FLAT)
    assert r.status_code == 200
    e = r.json()
    assert e["location"] == "kharghar"
    assert 0 < e["low"] < e["price"] < e["high"]
    assert e["price_per_sqft"] == pytest.approx(e["price"] * 1e7 / 650, rel=0.01)
    assert e["compared_listings"] > 0 and e["local_price_per_sqft"] > 0
    assert e["typical_error_pct"] > 0


def test_same_as_streamlit_page(client, model):
    """API and page share the helpers, so the estimate must be identical."""
    train = model["train"]
    rows = locality_rows(train, "navi mumbai", "kharghar", 2)
    page_price = predict_price(model, build_input(locality_template(rows), {"bed": 2, "area": 650}))
    assert post(client, **FLAT).json()["price"] == round(page_price, 2)


def test_bigger_flat_costs_more(client):
    small = post(client, **{**FLAT, "area": 500}).json()["price"]
    big = post(client, **{**FLAT, "area": 1200, "bed": 3}).json()["price"]
    assert big > small


def test_details_are_used(client):
    base = post(client, **FLAT).json()["price"]
    detailed = post(client, **FLAT, furnish="furnished", status="ready to move", bath=3,
                    flat_on_floor=15, total_floor=20).json()["price"]
    assert detailed != base


def test_input_is_case_insensitive(client):
    assert post(client, **{**FLAT, "location": " Kharghar "}).json()["location"] == "kharghar"


def test_unknown_location_is_404_with_suggestions(client):
    r = post(client, city="mumbai", location="zzzz nowhere", bed=2, area=650)
    assert r.status_code == 404
    assert r.json()["detail"]["suggestions"] == []
    r = post(client, city="mumbai", location="andheri", bed=2, area=650)  # many "andheri ..." places
    if r.status_code == 404:
        assert all("andheri" in s for s in r.json()["detail"]["suggestions"])
        assert 1 < len(r.json()["detail"]["suggestions"]) <= 5


@pytest.mark.parametrize("body", [
    {**FLAT, "city": "pune"},
    {**FLAT, "area": 50},
    {**FLAT, "bed": 0},
    {**FLAT, "furnish": "luxury"},
    {**FLAT, "flat_on_floor": 10, "total_floor": 5},
    {"city": "thane", "bed": 2, "area": 650},  # no location
])
def test_bad_input_is_422(client, body):
    assert client.post("/estimate", json=body).status_code == 422


def test_missing_files_return_503(model, tmp_path):
    estimate_api.load(lambda X: 1.0, train_path=tmp_path / "missing.csv")
    try:
        app = FastAPI()
        app.include_router(estimate_api.router)
        assert TestClient(app).post("/estimate", json=FLAT).status_code == 503
    finally:
        estimate_api.load(lambda X: predict_price(model, X))  # restore for other tests


def test_match_location_rules():
    train = pd.DataFrame({
        "city": ["thane"] * 5,
        "location": ["thane west", "kolshet", "kolshet road", "kolshet road", "majiwada"],
    })
    assert match_location(train, "thane", "Kolshet") == ("kolshet", [])           # exact wins
    assert match_location(train, "thane", "maji") == ("majiwada", [])             # single partial
    assert match_location(train, "thane", "kol sh") == (None, [])                 # nothing
    place, suggestions = match_location(train, "thane", "o")                      # many partial
    assert place is None and suggestions[0] == "kolshet road"                     # most listings first
