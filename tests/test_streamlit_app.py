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

from streamlit_app.compare import TRAY_MAX, comparison_table, map_points, rent_estimate

APP_DIR = Path(__file__).resolve().parents[1] / "streamlit_app"
HOME = str(APP_DIR / "main.py")
PAGE = str(APP_DIR / "pages" / "recommendations.py")
TIMEOUT = 120  # first run loads the 40 MB csv


def find_button(at, label):
    return next(b for b in at.button if b.label == label)


def card_titles(at):
    # every property card starts with the project name in bold
    return [m.value for m in at.markdown
            if m.value.startswith("**") and "properties match" not in m.value]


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
    assert [s.value for s in page.subheader] == ["Selected property", "Top 10 similar properties"]
    # 1 selected + 10 similar cards, all from the chosen city
    assert len(card_titles(page)) == 11
    places = [c.value for c in page.caption if not c.value.startswith(("Builder", "Content-based"))]
    assert len(places) == 11 and all(p.endswith(", Thane") for p in places)


def test_no_exact_repeats_in_results(page):
    # Dosti West County 2 BHK: listed many times in the data -> without
    # drop_repeats the top 10 were 10 copies of the same flat
    page.text_input[0].set_value("cardid73068997").run()
    find_button(page, "Find similar properties").click().run()
    assert len(card_titles(page)) == 11

    # card text = name + location + price/BHK/area -> identical text means a repeated listing
    cards = [m.value for m in page.markdown if m.value.startswith("💰")]
    titles = card_titles(page)
    keys = list(zip(titles, cards))
    assert len(keys) == len(set(keys)), "the same flat is shown twice"


def test_unknown_property_id_shows_warning(page):
    page.text_input[0].set_value("cardid_does_not_exist").run()
    find_button(page, "Find similar properties").click().run()

    assert not page.exception, page.exception
    assert page.warning and "No property matches" in page.warning[0].value


def test_reset_clears_filters_and_results(page):
    page.selectbox(key="city").set_value("thane").run()
    find_button(page, "Find similar properties").click().run()
    find_button(page, "Reset filters").click().run()

    assert page.selectbox(key="city").value == "Any"
    assert not page.subheader, "results should be cleared after reset"


# =============================
# COMPARE TRAY
# =============================
def tray_buttons(at, label):
    return [b for b in at.button if b.label == label]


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


def test_add_two_properties_shows_table_and_map(page):
    search_thane(page)
    for _ in range(2):
        tray_buttons(page, "Add to compare")[0].click().run()

    assert not page.exception, page.exception
    assert len(page.session_state["tray"]) == 2
    assert len(tray_buttons(page, "Remove from compare")) == 2
    assert any(s.value.startswith("Compare properties (2/") for s in page.subheader)
    table = page.dataframe[0].value
    assert table["#"].tolist() == [1, 2]
    assert {"Rent from", "Rent to", "Price", "Area"} <= set(table.columns)
    assert page.get("deck_gl_json_chart"), "map should be shown"


def test_tray_is_limited_and_can_be_cleared(page):
    search_thane(page)
    for _ in range(TRAY_MAX):
        tray_buttons(page, "Add to compare")[0].click().run()

    assert len(page.session_state["tray"]) == TRAY_MAX
    assert all(b.disabled for b in tray_buttons(page, "Add to compare")), "tray full -> add is disabled"

    find_button(page, "Clear tray").click().run()
    assert page.session_state["tray"] == []
    assert not any(s.value.startswith("Compare properties") for s in page.subheader)


def test_tray_survives_a_new_search(page):
    search_thane(page)
    tray_buttons(page, "Add to compare")[0].click().run()
    first = list(page.session_state["tray"])

    find_button(page, "Find similar properties").click().run()  # new random selected property
    assert page.session_state["tray"] == first
