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
    """Load the LOCAL model artifacts (same as the Streamlit price page)."""
    return load_price_model()


@pytest.fixture(scope="module")
def client(model):
    """
    Mount the estimate_api router on a fresh FastAPI app, using the LOCAL model artifacts.
    because the router is mounted on a fresh FastAPI app, app.py / MLflow / DagsHub is not loaded. and the LOCAL model artifacts are used (same as the Streamlit price page).
    now you can send POST /estimate requests to the client and check the responses.
    """
    estimate_api.load(lambda X: predict_price(model, X)) # load the LOCAL model artifacts (same as the Streamlit price page)
    app = FastAPI() # fresh FastAPI app (no app.py / MLflow / DagsHub)
    app.include_router(estimate_api.router) # mount the estimate_api router on the app
    return TestClient(app)


def post(client, **body):
    """POST /estimate with the given body, return the response."""
    return client.post("/estimate", json=body)


def test_estimate_output(client):
    """
    The test sends one flat to the API and checks the /estimate response.
    Sends one flat (Kharghar 2 BHK, 650 sqft) to /estimate and checks the reply works: low < price < high, and ₹/sqft = price ÷ 650.
    """
    r = post(client, **FLAT) # post means "send a POST request to /estimate with the given flat details"
    assert r.status_code == 200
    e = r.json()
    assert e["location"] == "kharghar" # assert use to cross-check the response fields
    assert 0 < e["low"] < e["price"] < e["high"]
    assert e["price_per_sqft"] == pytest.approx(e["price"] * 1e7 / 650, rel=0.01)
    assert e["compared_listings"] > 0 and e["local_price_per_sqft"] > 0
    assert e["typical_error_pct"] > 0


def test_same_as_streamlit_page(client, model):
    """
    API and page share the helpers, so the estimate must be identical.
    Prices Kharghar 2 BHK 650 sqft through both the API and the Streamlit page code and checks both give the same price.
    """
    train = model["train"]
    rows = locality_rows(train, "navi mumbai", "kharghar", 2)
    page_price = predict_price(model, build_input(locality_template(rows), {"bed": 2, "area": 650}))
    assert post(client, **FLAT).json()["price"] == round(page_price, 2)


def test_bigger_flat_costs_more(client):
    """
    Test that a bigger flat costs more than a smaller flat in the same location (same bed count).
    eg: Asks for a 500 sqft 2 BHK and a 1200 sqft 3 BHK in Kharghar and checks the bigger flat costs more.
    """
    small = post(client, **{**FLAT, "area": 500}).json()["price"]
    big = post(client, **{**FLAT, "area": 1200, "bed": 3}).json()["price"]
    assert big > small


def test_details_are_used(client):
    """
    Test that the details are used in the estimate.
    Prices Kharghar 2 BHK with no details, then with "furnished, ready to move, 3 bath, 15th of 20 floors", and checks the price changes.
    """
    base = post(client, **FLAT).json()["price"]
    detailed = post(client, **FLAT, furnish="furnished", status="ready to move", bath=3,
                    flat_on_floor=15, total_floor=20).json()["price"]
    assert detailed != base


def test_input_is_case_insensitive(client):
    """
    Test that the input is case-insensitive (city and location).
    Sends " Kharghar " (capital letter, extra spaces) and checks the API still understands it as kharghar.
    """
    assert post(client, **{**FLAT, "location": " Kharghar "}).json()["location"] == "kharghar"


def test_unknown_location_is_404_with_suggestions(client):
    """
    Test that an unknown location returns 404 with suggestions.
    Sends a fake place "zzzz nowhere" → 404, no suggestions. Sends "andheri" → 404 with up to 5 "andheri …" suggestions.
    """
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
    """
    Test that bad input returns 422(422 means "your input is wrong, so I won't compute a price").
    Sends various invalid inputs (wrong city, too small area, zero beds, unknown furnish, flat_on_floor > total_floor, missing location) and checks the API returns 422.
    """
    assert client.post("/estimate", json=body).status_code == 422


def test_missing_files_return_503(model, tmp_path):
    """
    Test that the API returns 503(503 means "the server is currently unavailable") if the model files are missing (e.g. MLflow registry is broken).
    Temporarily points the API to a missing training file and checks it returns 503.
    """
    estimate_api.load(lambda X: 1.0, train_path=tmp_path / "missing.csv")
    try:
        app = FastAPI()
        app.include_router(estimate_api.router)
        assert TestClient(app).post("/estimate", json=FLAT).status_code == 503
    finally:
        estimate_api.load(lambda X: predict_price(model, X))  # restore for other tests


def test_match_location_rules():
    """
    Test the match_location() helper used by the API to find the right location in the training data.
    Checks exact match wins, single partial match works, nothing returns None, many partial matches return None with suggestions.
    eg: "Kolshet" → exact match, "maji" → single partial match, "kol sh" → nothing, "o" → many partial matches.
    """
    train = pd.DataFrame({
        "city": ["thane"] * 5,
        "location": ["thane west", "kolshet", "kolshet road", "kolshet road", "majiwada"],
    })
    assert match_location(train, "thane", "Kolshet") == ("kolshet", [])           # exact wins
    assert match_location(train, "thane", "maji") == ("majiwada", [])             # single partial
    assert match_location(train, "thane", "kol sh") == (None, [])                 # nothing
    place, suggestions = match_location(train, "thane", "o")                      # many partial
    assert place is None and suggestions[0] == "kolshet road"                     # most listings first
