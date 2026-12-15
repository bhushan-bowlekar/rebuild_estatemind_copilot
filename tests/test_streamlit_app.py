# ===============================
# test_streamlit_app.py
# ===============================
#
# Runs the Streamlit pages WITHOUT a browser (streamlit.testing AppTest):
# pick filters, click the button, and check the page shows results with
# no errors. Needs the DVC files (dvc pull), same as tests/test_recommender.py.
# ===============================

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.recommender.content_based_filtering import load_recommender, recommend_with_constraints
from streamlit_app.compare import (
    REPEAT_KEYS,
    drop_repeats,
    ADD_LABEL,
    REMOVE_LABEL,
    TRAY_MAX,
    best_in_tray,
    comparison_table,
    map_points,
    rent_estimate,
    results_table,
)

APP_DIR = Path(__file__).resolve().parents[1] / "streamlit_app"
HOME = str(APP_DIR / "main.py")
PAGE = str(APP_DIR / "pages" / "recommendations.py")
TIMEOUT = 120  # first run loads the 40 MB csv


def find_button(at, label):
    return next(b for b in at.button if b.label == label)


def results(at):
    """The results table (pick + similar), first dataframe on the page."""
    return at.dataframe[0].value


@pytest.fixture
def page():
    at = AppTest.from_file(PAGE, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def test_home_page_runs():
    at = AppTest.from_file(HOME, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception


def test_page_loads_with_all_properties(page):
    assert any("properties match your filters" in m.value for m in page.markdown)
    assert page.info, "start message should be shown before searching"


def test_filters_and_recommendations(page):
    page.selectbox(key="city").set_value("thane").run()
    page.selectbox(key="bed").set_value(2.0).run()
    find_button(page, "Find similar properties").click().run()

    assert not page.exception, page.exception
    assert [s.value for s in page.subheader] == ["Your pick + 10 similar properties"]
    # 1 pick + 10 similar in ONE table, pick on top, all from the chosen city
    table = results(page)
    assert len(table) == 11 and table["Rank"].iloc[0] == "Your pick"
    assert table["Price vs pick"].iloc[0] == 0
    assert "In filters" not in table.columns, "only shown when searching all properties"
    result = page.session_state["result"]
    assert (pd.concat([result["input"], result["similar"]])["city"] == "thane").all()


def test_search_all_marks_rows_outside_filters(page):
    page.selectbox(key="city").set_value("thane").run()
    page.radio[0].set_value("All properties").run()
    find_button(page, "Find similar properties").click().run()

    assert not page.exception, page.exception
    assert any("all properties" in i.value for i in page.info)
    assert "In filters" in results(page).columns


def test_no_exact_repeats_in_results():
    # Dosti West County 2 BHK: listed many times in the data -> without
    # drop_repeats the top 10 were 10 copies of the same flat
    df, X = load_recommender()
    result = recommend_with_constraints(df, X, {}, k=100, input_id="cardid73068997")
    similar = drop_repeats(result["input"], result["similar"], 10)
    assert len(similar) == 10
    both = pd.concat([result["input"], similar])
    assert not both.duplicated(REPEAT_KEYS).any(), "the same flat is shown twice"


def test_no_property_id_box(page):
    assert not page.text_input, "property id input was removed"


def test_reset_clears_filters_and_results(page):
    page.selectbox(key="city").set_value("thane").run()
    find_button(page, "Find similar properties").click().run()
    find_button(page, "Reset filters").click().run()

    assert page.selectbox(key="city").value == "Any"
    assert not page.subheader, "results should be cleared after reset"


# =============================
# COMPARE TRAY
# =============================
def add_to_tray(at, n):
    """Same as clicking 'Add' on the first n result rows."""
    result = at.session_state["result"]
    ids = pd.concat([result["input"]["id"], result["similar"]["id"]]).tolist()
    at.session_state["tray"] = ids[:n]
    at.run()


def search_thane(page):
    page.selectbox(key="city").set_value("thane").run()
    find_button(page, "Find similar properties").click().run()


def test_rent_estimate_is_rent_per_sqft_times_area():
    rows = pd.DataFrame({"rent_min": [37, np.nan, 40], "rent_max": [60, 80, 0], "area": [635, 700, 500]})
    rent = rent_estimate(rows)
    assert rent.loc[0].tolist() == [23500, 38100]  # 37*635=23495 -> rounded to 100
    assert np.isnan(rent.loc[1, "rent_min_month"]) and rent.loc[1, "rent_max_month"] == 56000
    assert np.isnan(rent.loc[2, "rent_max_month"])  # 0 = no data, not a free flat


def test_comparison_table_and_map_points_keep_tray_order():
    rows = pd.DataFrame({
        "id": ["a", "b"], "project_name": ["primera", None], "location": ["kolshet road", "thane west"],
        "price": [1.29, 0.86], "bed": [2.0, 2.0], "area": [695, 475], "costpersqft": [18561, 18105],
        "rent_min": [40, np.nan], "rent_max": [60, np.nan], "builder": ["kalpataru", "x"],
        "furnish": ["unfurnished", "semi"], "transportation_hubs_clean": [None, "thane"],
        "ap_pjt_url": ["https://a", "https://b"], "latitude": [19.2, np.nan], "longitude": [72.98, np.nan],
    })
    table = comparison_table(rows)
    assert table["#"].tolist() == [1, 2]
    assert table["Property"].tolist() == ["Primera", "Thane West"]  # no project name -> location
    points = map_points(rows)
    assert points["label"].tolist() == ["1"]  # flat without coordinates is left off the map
    assert points.loc[0, "price"] == "₹1.29 Cr"


def test_best_in_tray_names_the_winners():
    table = pd.DataFrame({"#": [1, 2], "Property": ["A", "B"], "Price": [2.0, 1.5],
                          "Price per sqft": [20000, 25000], "Area": [1000, 600],
                          "Rent from": [np.nan, np.nan]})
    winners = best_in_tray(table)
    assert [(w["title"], w["winner"]) for w in winners] == [
        ("Lowest price", "#2 B"), ("Best value (₹/sqft)", "#1 A"), ("Biggest home", "#1 A"),
    ]  # no rent data -> no rent winner
    assert winners[0]["value"] == "₹1.50 Cr" and (winners[0]["row"], winners[0]["column"]) == (1, "Price")


def test_results_table_marks_tray_and_price_vs_pick():
    base = {"project_name": "p", "location": "l", "bed": 2.0, "area": 600, "costpersqft": 1,
            "furnish": "f", "transportation_hubs_clean": "s", "builder": "b", "ap_pjt_url": "x"}
    inp = pd.DataFrame([{**base, "id": "a", "price": 2.0, "cosine_similarity": 1.0}])
    sim = pd.DataFrame([{**base, "id": "b", "price": 1.5, "cosine_similarity": 0.9}])
    table = results_table(inp, sim, tray_ids=["b"], matching_ids={"a"})
    assert table["Price vs pick"].tolist() == [0, -25]
    assert table["Compare"].tolist() == [ADD_LABEL, REMOVE_LABEL]
    assert table["In filters"].tolist() == [True, False]
    assert table["Listing"].isna().all(), "non-http urls are not shown as links"


def test_add_two_properties_shows_table_and_map(page):
    search_thane(page)
    add_to_tray(page, 2)

    assert not page.exception, page.exception
    assert results(page)["Compare"].tolist()[:3] == [REMOVE_LABEL, REMOVE_LABEL, ADD_LABEL]
    assert any(s.value.startswith("Compare properties (2/") for s in page.subheader)
    table = page.dataframe[1].value
    assert table["#"].tolist() == [1, 2]
    assert {"Rent from", "Rent to", "Price", "Area"} <= set(table.columns)
    assert {m.label for m in page.metric} >= {"Lowest price", "Biggest home"}, "winner cards"
    # random flats: either a map, or the "no coordinates" warning
    no_coords = any("map coordinates" in w.value for w in page.warning)
    assert page.get("deck_gl_json_chart") or no_coords, "map should be shown"


def test_tray_can_be_cleared(page):
    search_thane(page)
    add_to_tray(page, TRAY_MAX)
    assert len(page.session_state["tray"]) == TRAY_MAX

    find_button(page, "Clear tray").click().run()
    assert page.session_state["tray"] == []
    assert not any(s.value.startswith("Compare properties") for s in page.subheader)


def test_tray_survives_a_new_search(page):
    search_thane(page)
    add_to_tray(page, 1)
    first = list(page.session_state["tray"])

    find_button(page, "Find similar properties").click().run()  # new random selected property
    assert page.session_state["tray"] == first
