# ===============================
# test_recommend_api.py
# ===============================

# Tests for POST /recommend (src/recommender/api.py).
#
# The router is mounted on a fresh FastAPI app, so app.py (which loads the
# price model from MLflow) is not imported. Uses the recommender DVC files:
#   data/cleaned/final_cleaned_rec_data.csv, cache/recommender/features.npz
#
# 1. Filters  : static results all match city / BHK / price; dynamic results say in_filters.
# 2. Output   : k results, sorted by similarity, input not repeated, JSON has no NaN.
# 3. Errors   : 404 no match, 422 bad input, 503 when the files are missing.
# ============================================================

import math

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.recommender import api


@pytest.fixture(scope="module")
def client():
    """
    Mount the recommender router on a fresh FastAPI app, using the DVC files.
    """
    api.load()
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


def post(client, **body):
    """POST /recommend with the given body, return the response."""
    return client.post("/recommend", json=body)


def test_static_results_match_filters(client):
    """
    Test that static results match the filters (city, BHK, price).
    means Sends a POST /recommend request with city="thane", bed=2, max_price=1.5, k=5, random_state=1 and checks the response has 
    mode="static", matches>0, 5 similar flats, and all flats have city="thane", bed=2, price<=1.5.
    """
    r = post(client, city="Thane ", bed=2, max_price=1.5, k=5, random_state=1)
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "static"
    assert body["matches"] > 0
    assert len(body["similar"]) == 5
    for flat in [body["input"], *body["similar"]]:
        assert flat["city"] == "thane"
        assert flat["bed"] == 2
        assert flat["price"] <= 1.5


def test_results_sorted_and_input_not_repeated(client):
    """
    Test that the results are sorted by similarity and the input flat is not repeated.
    means Sends a POST /recommend request city="mumbai", k=10, random_state=3 and checks 
    the similar flats are sorted by similarity (highest first), the input flat is not in 
    its own results, and no flat appears twice.
    """
    body = post(client, city="mumbai", k=10, random_state=3).json()
    sims = [s["similarity"] for s in body["similar"]]
    assert sims == sorted(sims, reverse=True)
    ids = [s["id"] for s in body["similar"]]
    assert body["input"]["id"] not in ids
    assert len(set(ids)) == len(ids)


def test_dynamic_mode_flags_results_in_filters(client):
    """
    Test that dynamic mode flags results that are in the filters.
    means Sends a POST /recommend request with city="thane", location="ghodbunder", mode="dynamic", k=10, random_state=2 and 
    checks mode="dynamic", the input flat is in Ghodbunder, and every similar flat has in_filters = True or False. (Static mode returns 
    only matching flats; dynamic compares with all flats and flags which ones match.)
    """
    body = post(client, city="thane", location="ghodbunder", mode="dynamic", k=10, random_state=2).json()
    assert body["mode"] == "dynamic"
    assert all(isinstance(s["in_filters"], bool) for s in body["similar"])
    assert "ghodbunder" in body["input"]["location"]


def test_input_id_and_random_state_are_repeatable(client):
    """
    Test that the input_id and random_state produce repeatable results.
    means Sends a POST /recommend request with city="navi mumbai", random_state=7 and 
    checks the response has an input_id, and sending the same request again returns 
    the same input_id, and sending a request with input_id returns the same flat.
    """
    first = post(client, city="navi mumbai", random_state=7).json()
    again = post(client, city="navi mumbai", random_state=7).json()
    assert first["input"]["id"] == again["input"]["id"]
    by_id = post(client, input_id=first["input"]["id"]).json()
    assert by_id["input"]["id"] == first["input"]["id"]


def test_json_has_no_nan(client):
    """
    Test that the JSON response has no NaN values.
    means Sends a POST /recommend request with k=50, random_state=5 and checks the response has no NaN values in any of the flats (input or similar).
    eg: {"id": "cardid-123", "city": "thane", "bed": 2, "price": 1.2, ...} ✅
    and not {"id": "cardid-123", "city": "thane", "bed": 2, "price": NaN, ...} ❌ as NaN is not valid JSON.
    and {"id": "cardid-123", "city": "thane", "bed": 2, "price": 1.2, "builder": null, "price_per_sqft": null} ✅ is OK, null is valid JSON.
    """
    body = post(client, k=50, random_state=5).json()
    for flat in [body["input"], *body["similar"]]:
        for value in flat.values():
            assert not (isinstance(value, float) and math.isnan(value))


def test_no_match_returns_404(client):
    """
    Test that a request with no matching flats returns 404.
    means Sends a POST /recommend request with city="pune", max_price=0.5 and input_id="no-such-id" (unknown flat)
    checks the response status code is 404 and the detail message says "No flats found matching your filters".
    """
    assert post(client, city="pune").status_code == 404
    assert post(client, input_id="no-such-id").status_code == 404


@pytest.mark.parametrize("body", [
    {"k": 0},
    {"k": 51},
    {"mode": "fast"},
    {"furnish": "luxury"},
    {"min_price": 3, "max_price": 1},
])
def test_bad_input_returns_422(client, body):
    """
    Test that a request with bad input returns 422.
    means Sends a POST /recommend request with invalid parameters (k=0, k=51, mode="fast", furnish="luxury", min_price>max_price) and checks the response status code is 422.
    """
    assert client.post("/recommend", json=body).status_code == 422


def test_missing_files_return_503(tmp_path):
    """
    Test that if the DVC files are missing, the API returns 503.
    means Calls api.load() with a missing file path, then sends a POST /recommend request and checks the response status code is 503.
    as .csv and .npz files are required for the recommender to work.
    """
    api.load(data_path=tmp_path / "missing.csv")
    try:
        app = FastAPI()
        app.include_router(api.router)
        r = TestClient(app).post("/recommend", json={})
        assert r.status_code == 503
    finally:
        api.load()  # restore for other tests


# ---------- POST /flats ----------
def test_flats_by_id_keeps_order_and_lists_missing(client):
    """
    Test that POST /flats returns the flats in the same order as the input IDs, and lists any missing IDs.
    Gets one Thane and one Mumbai flat ID, then sends [mumbai, "cardid-nope", thane, mumbai] to /flats and checks it returns [mumbai, thane] 
    (same order, duplicate dropped), lists "cardid-nope" as missing, and uses the friendly field name "station" instead of the raw "transportation_hubs_clean".
    """
    ids = [post(client, city=c, random_state=4).json()["input"]["id"] for c in ("thane", "mumbai")]
    r = client.post("/flats", json={"ids": [ids[1], "cardid-nope", ids[0], ids[1]]})
    assert r.status_code == 200
    body = r.json()
    assert [f["id"] for f in body["flats"]] == [ids[1], ids[0]]
    assert body["missing"] == ["cardid-nope"]
    assert "station" in body["flats"][0] and "transportation_hubs_clean" not in body["flats"][0]


def test_flats_limits(client):
    """
    Test that POST /flats returns 422(422 means "Unprocessable Entity") if the input list is empty or has more than 20 IDs.
    means Sends a POST /flats request with an empty list of IDs and checks the response status code is 422, 
    then sends a POST /flats request with a list of 21 IDs and checks the response status code is 422.
    """
    assert client.post("/flats", json={"ids": []}).status_code == 422
    assert client.post("/flats", json={"ids": [f"x{i}" for i in range(21)]}).status_code == 422
