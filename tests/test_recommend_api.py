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
    api.load()
    app = FastAPI()
    app.include_router(api.router)
    return TestClient(app)


def post(client, **body):
    return client.post("/recommend", json=body)


def test_static_results_match_filters(client):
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
    body = post(client, city="mumbai", k=10, random_state=3).json()
    sims = [s["similarity"] for s in body["similar"]]
    assert sims == sorted(sims, reverse=True)
    ids = [s["id"] for s in body["similar"]]
    assert body["input"]["id"] not in ids
    assert len(set(ids)) == len(ids)


def test_dynamic_mode_flags_results_in_filters(client):
    body = post(client, city="thane", location="ghodbunder", mode="dynamic", k=10, random_state=2).json()
    assert body["mode"] == "dynamic"
    assert all(isinstance(s["in_filters"], bool) for s in body["similar"])
    assert "ghodbunder" in body["input"]["location"]


def test_input_id_and_random_state_are_repeatable(client):
    first = post(client, city="navi mumbai", random_state=7).json()
    again = post(client, city="navi mumbai", random_state=7).json()
    assert first["input"]["id"] == again["input"]["id"]
    by_id = post(client, input_id=first["input"]["id"]).json()
    assert by_id["input"]["id"] == first["input"]["id"]


def test_json_has_no_nan(client):
    body = post(client, k=50, random_state=5).json()
    for flat in [body["input"], *body["similar"]]:
        for value in flat.values():
            assert not (isinstance(value, float) and math.isnan(value))


def test_no_match_returns_404(client):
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
    assert client.post("/recommend", json=body).status_code == 422


def test_missing_files_return_503(tmp_path):
    api.load(data_path=tmp_path / "missing.csv")
    try:
        app = FastAPI()
        app.include_router(api.router)
        r = TestClient(app).post("/recommend", json={})
        assert r.status_code == 503
    finally:
        api.load()  # restore for other tests
