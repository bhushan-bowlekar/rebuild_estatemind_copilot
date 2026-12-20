# ===============================
# test_price_prediction.py
# ===============================
#
# Price prediction page + its helpers (streamlit_app/price_model.py).
# Uses the local model artifacts and data/interim/*.csv (dvc pull / dvc repro).
# ===============================

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from streamlit_app.price_model import (
    add_ratio_features,
    build_input,
    compare_text,
    load_price_model,
    locality_rows,
    locality_template,
    predict_price,
    price_range,
)

ROOT = Path(__file__).resolve().parents[1]
PAGE = str(ROOT / "streamlit_app" / "pages" / "price_prediction.py")
RATIO_COLS = [
    "bath_bed_ratio", "bed_area_ratio", "project_density", "floor_ratio", "remaining_floors",
    "area_per_bedroom", "area_per_parking", "lift_to_total_floor_ratio",
]


@pytest.fixture(scope="module")
def model():
    """Load the LOCAL model artifacts (same as the Streamlit price page)."""
    return load_price_model()


def estimate(model, city, location, bed, area, **extra):
    """Estimate the price of one flat using the LOCAL model artifacts (same as the Streamlit price page)."""
    rows = locality_rows(model["train"], city, location, bed)
    X = build_input(locality_template(rows), {"bed": bed, "area": area, **extra})
    return predict_price(model, X)


# =============================
# HELPERS
# =============================
def test_ratio_features_match_cleaning_code(model):
    """
    Test that the ratio features are computed correctly.
    means Recomputes the ratio features on the first 500 training rows and checks that 8 of them (RATIO_COLS) match the values in the training data (which were computed by add_engineered_features() in src/data/data_cleaning.py). NaNs count as equal.
    """
    rows = model["train"].head(500) # 500 rows is enough to check the formulas, and keeps the test fast
    recomputed = add_ratio_features(rows)
    for col in RATIO_COLS:
        assert np.allclose(recomputed[col], rows[col], equal_nan=True), col


def test_real_listing_rows_predict_close_to_price(model):
    """
    Test that the model's predictions are close to the actual prices for real listings.
    means Takes 50 training rows, drops only the price column, predicts each row with predict_price() using the LOCAL model artifacts (same as the Streamlit price page), and checks the median relative error is < 15%.
    This proves the predict step (TE → preprocessor → model → expm1) works end to end.
    Every row is a full real listing: all its columns go to the model, including city, location, bed, area, furnish and status. locality_rows(), locality_template() and build_input() are not used.
    """
    rows = model["train"].head(50)
    preds = [predict_price(model, rows.drop(columns=["price"]).iloc[[i]]) for i in range(len(rows))]
    errors = np.abs(np.array(preds) - rows["price"].to_numpy()) / rows["price"].to_numpy()
    assert np.median(errors) < 0.15


def test_estimate_from_few_inputs_is_accurate_on_unseen_flats(model):
    """
    Test that the estimate() helper is accurate on unseen flats.
    means Takes 150 random unseen flats from test.csv (random_state=0), skips any whose city/location/BHK has no training listings, predicts the rest using the LOCAL model artifacts (same as the Streamlit price page), and checks that more than 100 were estimated and their median relative error is < 20% (measured ~11% with XGBoost).
    This proves the page's estimate path works end to end.
    It gives only the main inputs from the page (city, location, BHK, area, furnishing, status). Everything else (project_name, builder, floors, balcony, parking, lift, ...) comes from the locality template.
    """
    # what the page does: only city, location, BHK, area, furnishing, status from the user
    test = pd.read_csv(ROOT / "data" / "interim" / "test.csv", low_memory=False).sample(150, random_state=0)
    errors = []
    for _, flat in test.iterrows():
        if locality_rows(model["train"], flat.city, flat.location, flat.bed).empty:
            continue
        pred = estimate(model, flat.city, flat.location, flat.bed, flat.area,
                        furnish=flat.furnish if pd.notna(flat.furnish) else None,
                        status=flat.status if pd.notna(flat.status) else None)
        errors.append(abs(pred - flat.price) / flat.price)
    assert len(errors) > 100
    assert np.median(errors) < 0.20  # measured: ~11% (XGBoost)


def test_bigger_flat_costs_more(model):
    """
    Test that a bigger flat costs more than a smaller flat in the same location (same bed count).
    means Asks for a 550 sqft 2 BHK and a 1100 sqft 2 BHK in Thane West (city Thane) and checks the bigger flat costs more.
    """
    small = estimate(model, "thane", "thane west", 2.0, 550)
    big = estimate(model, "thane", "thane west", 2.0, 1100)
    assert big > small


def test_build_input_uses_user_values_and_keeps_typical_ones(model):
    """
    Test that build_input() uses the user's values and keeps the typical ones for the locality.
    means Takes the typical values for Thane West 2 BHK and passes bed=2, area=700, bath=None and status="under construction". Checks that:
    - area is 700, and bath keeps the typical value (None → typical)
    - construction becomes "under construction" and property_type becomes "new property" (kept in line with status)
    - project_name and builder are empty (no project chosen)
    - area_per_bedroom is recomputed as 700 / 2 = 350
    """
    rows = locality_rows(model["train"], "thane", "thane west", 2.0)
    template = locality_template(rows)
    X = build_input(template, {"bed": 2.0, "area": 700.0, "bath": None, "status": "under construction"})
    row = X.iloc[0]
    assert row["area"] == 700 and row["bath"] == template["bath"]  # None -> typical value
    assert row["construction"] == "under construction" and row["property_type"] == "new property"
    assert pd.isna(row["project_name"]) and pd.isna(row["builder"])  # no project chosen
    assert row["area_per_bedroom"] == 350  # ratios recomputed from the user's values


def test_locality_rows_falls_back_to_all_bhk_when_few():
    """
    Test that locality_rows() falls back to all BHKs when there are too few same-BHK listings.
    means Creates a fake training DataFrame with 3 2 BHKs and 1 3 BHK in the same city/location, and checks locality_rows() returns only the 2 BHKs when bed=2.0, but returns all 4 rows when bed=3.0 (because there's only one 3 BHK).
    """
    train = pd.DataFrame({"city": ["c"] * 4, "location": ["l"] * 4, "bed": [2.0, 2.0, 2.0, 3.0]})
    assert len(locality_rows(train, "c", "l", 2.0)) == 3  # enough 2 BHK
    assert len(locality_rows(train, "c", "l", 3.0)) == 4  # one 3 BHK -> whole location


def test_price_range():
    """
    Test that price_range() computes the likely range from the model's typical error on unseen flats (test MAPE).
    means Checks that price_range(2.0, 18) returns (1.64, 2.36).
    where 18 is the typical % error on unseen flats (test MAPE) and 2.0 is the predicted price in Cr.
    """
    assert price_range(2.0, 18) == pytest.approx((1.64, 2.36))


# =============================
# PAGE
# =============================
def metric(at, label):
    """
    Finds the metric with the given label (eg: "Estimated price") and returns it.
    Metrics have no key on the page, so the label is the only way to find them.
    """
    return next(m for m in at.metric if m.label == label)


def cr(value: str) -> float:
    """Convert a string like '₹1.23 Cr' (as shown on the page) to a float 1.23."""
    return float(value.replace("₹", "").replace(" Cr", ""))


def test_page_shows_estimate_and_updates():
    """
    Test that the price prediction page shows an estimate and updates when the user changes the area.
    means Opens the price prediction page, checks it shows an estimated price, then changes the area from 650 to 1300 and checks the estimated price increases.
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    assert not at.exception, at.exception
    first = cr(metric(at, "Estimated price").value)
    assert first > 0 and {m.label for m in at.metric} >= {"Likely range", "₹ per sqft"}

    number_input(at, "Carpet area").set_value(1300).run()
    assert cr(metric(at, "Estimated price").value) > first


def test_changing_city_keeps_a_valid_location():
    """
    Test that changing the city keeps a valid location.
    means Opens the price prediction page, changes the city from Mumbai (the default) to Palghar, 
    and checks the page reruns without an error and the result heading (subheader) now names Palghar.
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    selectbox(at, "City").set_value("palghar").run()
    assert not at.exception, at.exception
    assert "Palghar" in at.subheader[0].value


def number_input(at, label):
    """
    Inputs are found by label: their keys change on every Reset.
    means Finds the first number input whose label starts with the given text (eg: "Bathrooms" matches "Bathrooms (1–10)") and returns it.
    """
    return next(n for n in at.number_input if n.label.startswith(label))


def selectbox(at, label):
    """
    Selectboxes are found by label: their keys change on every Reset.
    means Finds the selectbox with the given label (eg: "City") and returns it.
    """
    return next(s for s in at.selectbox if s.label == label)


def segmented(at, label):
    """
    Segmented controls are found by label: their keys change on every Reset.
    means Finds the segmented control with the given label (eg: "BHK") and returns it.
    """
    return next(s for s in at.get("button_group") if s.label == label)


def test_details_are_prefilled_so_plus_minus_work():
    """
    Test that the details are prefilled so the plus and minus buttons work.
    means Opens the price prediction page and checks all the number inputs (Bathrooms, Balconies, Parking, Floor, Total floors) have a value (not None) so the user can click + or - to change them.
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    for label in ["Bathrooms", "Balconies", "Parking", "Floor", "Total floors"]:
        assert number_input(at, label).value is not None, label


def test_floor_above_total_floors_warns():
    """
    Test that the page warns when the user sets Floor > Total floors.
    means Opens the price prediction page, sets Floor=20 and Total floors=10, and checks the page shows a warning "Floor is higher than total floors" and does not show an estimated price.
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    number_input(at, "Floor").set_value(20)
    number_input(at, "Total floors").set_value(10).run()
    assert at.warning and "Floor is higher" in at.warning[0].value
    assert not at.metric


def test_reset_restores_everything():
    """
    Test that the Reset button restores all the inputs to their default values.
    means Opens the page, notes the default price and details, changes Location, BHK, 
    Furnishing, Carpet area and Floor, clicks Reset, then checks City = mumbai, 
    Location = mulund west, BHK = 2, Furnishing = unfurnished, all detail inputs are 
    back to their defaults and the Estimated price is the default again.
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    default_price = metric(at, "Estimated price").value
    default_details = [n.value for n in at.number_input]
    selectbox(at, "Location").set_value("agar bazar").run()
    segmented(at, "BHK").set_value(1).run()
    segmented(at, "Furnishing").set_value("furnished").run()
    number_input(at, "Carpet area").set_value(5623).run()
    number_input(at, "Floor").set_value(24).run()

    next(b for b in at.button if b.label == "Reset").click().run()
    assert selectbox(at, "City").value == "mumbai"
    assert selectbox(at, "Location").value == "mulund west"
    assert segmented(at, "BHK").value == 2 and segmented(at, "Furnishing").value == "unfurnished"
    assert [n.value for n in at.number_input] == default_details
    assert metric(at, "Estimated price").value == default_price


def test_compare_text():
    """
    Test that compare_text() returns the right text for the price per sqft difference.
    means Checks the wording: 12.4 → "12% dearer per sqft than usual here"; −7.6 → "8% cheaper …"; 0.3 → "about the usual rate here".
    """
    assert compare_text(12.4) == "12% dearer per sqft than usual here"
    assert compare_text(-7.6) == "8% cheaper per sqft than usual here"
    assert compare_text(0.3) == "about the usual rate here"


def test_detail_labels_show_allowed_range():
    """
    Test that the detail labels show the allowed range.
    means Opens the price prediction page and checks the labels for Bathrooms, 
    Floor and Total floors show the allowed ranges (1–10, 0–100, 1–100), and the Floor 
    input's help tooltip mentions "ground floor".
    """
    at = AppTest.from_file(PAGE, default_timeout=120).run()
    labels = [n.label for n in at.number_input]
    assert "Bathrooms (1–10)" in labels and "Floor (0–100)" in labels and "Total floors (1–100)" in labels
    assert "ground floor" in number_input(at, "Floor").help
