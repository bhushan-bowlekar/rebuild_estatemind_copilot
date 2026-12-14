# ===============================
# test_streamlit_app.py
# ===============================
#
# Runs the Streamlit pages WITHOUT a browser (streamlit.testing AppTest):
# pick filters, click the button, and check the page shows results with
# no errors. Needs the DVC files (dvc pull), same as tests/test_recommender.py.
# ===============================

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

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
