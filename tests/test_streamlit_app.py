# ===============================
# test_streamlit_app.py
# ===============================
# Runs the Streamlit pages WITHOUT a browser (streamlit.testing AppTest):
# pick filters, click the button, and check the page shows results with
# no errors. Needs the DVC files (dvc pull), same as tests/test_recommender.py.

# 1. Pages : home page runs; recommendations page loads, searches, marks rows
# outside the filters, resets, and has no property-id box.
# 2. Repeats : the same flat is never shown twice (drop_repeats).
# 3. Compare tray : plain helpers in streamlit_app/compare.py (rent estimate,
# comparison table, map points, winners, results table) and the tray on
# the page (add, clear, survives a new search).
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
    """Finds the button with the given label (eg: "Reset filters") and returns it."""
    return next(b for b in at.button if b.label == label)


def results(at):
    """The results table (pick + similar), first dataframe on the page."""
    return at.dataframe[0].value


@pytest.fixture
def page():
    """Opens the recommendations page, runs it once, checks there is no error and returns it."""
    at = AppTest.from_file(PAGE, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def test_home_page_runs():
    """Test that the home page (main.py) runs without an error."""
    at = AppTest.from_file(HOME, default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception


def test_page_loads_with_all_properties(page):
    """Test that the recommendations page opens with no filters set.
    means Checks the page shows "... properties match your filters" and the start 
    message (info box) before any search.
    """
    assert any("properties match your filters" in m.value for m in page.markdown)
    assert page.info, "start message should be shown before searching"


def test_filters_and_recommendations(page):
    """
    Test that a search with filters shows the pick + 10 similar properties.
    means Picks city=Thane, BHK=2, clicks "Find similar properties" and checks: no error; 
    the subheader is "Your pick + 10 similar properties"; the results table has 11 rows 
    with "Your pick" on top and its "Price vs pick" = 0; there is no "In filters" column; 
    and the pick and all results are in Thane.
    """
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
    """
    Test that searching all properties marks the rows that are outside the filters.
    means Picks city=Thane, chooses "All properties", searches, and checks there is no error, 
    the info box says it is searching all properties, and the results table has an "In filters" column.
    """
    page.selectbox(key="city").set_value("thane").run()
    page.radio[0].set_value("All properties").run()
    find_button(page, "Find similar properties").click().run()

    assert not page.exception, page.exception
    assert any("all properties" in i.value for i in page.info)
    assert "In filters" in results(page).columns


def test_no_exact_repeats_in_results():
    """
    Test that the same flat is never shown twice in the results.
    """
    # Dosti West County 2 BHK: listed many times in the data -> without
    # drop_repeats the top 10 were 10 copies of the same flat
    df, X = load_recommender()
    result = recommend_with_constraints(df, X, {}, k=100, input_id="cardid73068997")
    similar = drop_repeats(result["input"], result["similar"], 10)
    assert len(similar) == 10
    both = pd.concat([result["input"], similar])
    assert not both.duplicated(REPEAT_KEYS).any(), "the same flat is shown twice"


def test_no_property_id_box(page):
    """
    Test that the property-id input box was removed from the page.
    means Checks the page has no text input (property id) box.
    """
    assert not page.text_input, "property id input was removed"


def test_reset_clears_filters_and_results(page):
    """
    Test that "Reset filters" clears the filters and the results.
    means Picks city=Thane, searches, clicks "Reset filters", and checks 
    city is back to "Any" and no results heading is shown.
    """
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
    """Pick city=Thane and click 'Find similar properties'."""
    page.selectbox(key="city").set_value("thane").run()
    find_button(page, "Find similar properties").click().run()


def test_rent_estimate_is_rent_per_sqft_times_area():
    """
    Test that rent_estimate() = rent per sqft × area, rounded to ₹100.
    means Row 1: 37 × 635 = 23,495 → 23,500 and 60 × 635 = 38,100. 
    Row 2: missing rent_min → NaN, rent_max 80 × 700 = 56,000. 
    Row 3: rent_max 0 means no data → NaN, not a free flat.
    """
    rows = pd.DataFrame({"rent_min": [37, np.nan, 40], "rent_max": [60, 80, 0], "area": [635, 700, 500]})
    rent = rent_estimate(rows)
    assert rent.loc[0].tolist() == [23500, 38100]  # 37*635=23495 -> rounded to 100
    assert np.isnan(rent.loc[1, "rent_min_month"]) and rent.loc[1, "rent_max_month"] == 56000
    assert np.isnan(rent.loc[2, "rent_max_month"])  # 0 = no data, not a free flat


def test_comparison_table_and_map_points_keep_tray_order():
    """
    Test that comparison_table() and map_points() keep the tray order.
    means Two flats: checks the table numbers them 1 and 2, uses the location when 
    there is no project name ("Thane West"), and the map shows only the flat with coordinates, 
    labelled "1" with price "₹1.29 Cr".
    """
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
    """
    Test that best_in_tray() names the winner of each category.
    means Two flats: #2 B wins Lowest price, #1 A wins Best value (₹/sqft) and Biggest home; 
    there is no rent winner because no flat has rent data. Also checks the winning price shows 
    as "₹1.50 Cr" in row 1, column "Price".
    """
    table = pd.DataFrame({"#": [1, 2], "Property": ["A", "B"], "Price": [2.0, 1.5],
                          "Price per sqft": [20000, 25000], "Area": [1000, 600],
                          "Rent from": [np.nan, np.nan]})
    winners = best_in_tray(table)
    assert [(w["title"], w["winner"]) for w in winners] == [
        ("Lowest price", "#2 B"), ("Best value (₹/sqft)", "#1 A"), ("Biggest home", "#1 A"),
    ]  # no rent data -> no rent winner
    assert winners[0]["value"] == "₹1.50 Cr" and (winners[0]["row"], winners[0]["column"]) == (1, "Price")


def test_results_table_marks_tray_and_price_vs_pick():
    """
    Test that results_table() fills Price vs pick, Compare, In filters and Listing.
    means Pick at ₹2.0 Cr, one similar flat at ₹1.5 Cr that is in the tray: checks Price vs pick is 
    [0, −25], Compare shows [Add, Remove], In filters is [True, False], and non-http listing urls 
    are left empty.
    """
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
    """
    Test that adding two properties shows the compare table, winner cards and the map.
    means Searches Thane, adds the first 2 rows to the tray, and checks: no error; 
    those 2 rows show "Remove" and the 3rd shows "Add"; a "Compare properties (2/…)" heading; 
    the compare table numbers them 1 and 2 and has Rent from/to, Price and Area; the "Lowest 
    price" and "Biggest home" cards appear; and either a map or the "no map coordinates"
    warning is shown.
    """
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
    """
    Test that "Clear tray" empties the tray.
    means Searches Thane, fills the tray to TRAY_MAX (4), clicks "Clear tray", 
    and checks the tray is empty and the compare section is gone.
    """
    search_thane(page)
    add_to_tray(page, TRAY_MAX)
    assert len(page.session_state["tray"]) == TRAY_MAX

    find_button(page, "Clear tray").click().run()
    assert page.session_state["tray"] == []
    assert not any(s.value.startswith("Compare properties") for s in page.subheader)


def test_tray_survives_a_new_search(page):
    """
    Test that the tray is kept when you search again.
    means Searches Thane, adds 1 property, searches again (new random pick), 
    and checks the tray still holds the same property.
    """
    search_thane(page)
    add_to_tray(page, 1)
    first = list(page.session_state["tray"])

    find_button(page, "Find similar properties").click().run()  # new random selected property
    assert page.session_state["tray"] == first
