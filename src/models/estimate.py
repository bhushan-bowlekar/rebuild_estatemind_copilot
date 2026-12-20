# ===============================
# src/models/estimate.py
# ===============================
#
# Price estimate from the few details a person knows (city, location, BHK, area,
# optionally furnishing / status / bathrooms / floor ...).
#
# The trained model needs ~70 cleaned features, so:
#   1. locality_template(): typical values of the flats already listed in that
#      location (median for numbers, most common value for text), from the
#      training data -> fills everything the user did not give.
#   2. build_input(): put the user's values on top, recompute the ratio
#      features (same formulas as src/data/data_cleaning.py).
#   3. estimate(): predict, add a likely range (test MAPE) and compare the
#      price per sqft with the listings in that location.
#
# Used by the Streamlit price page and by POST /estimate (src/models/estimate_api.py).
# ===============================

from typing import Callable, Optional

import numpy as np
import pandas as pd

MIN_SAME_BHK = 3  # use same-BHK listings for the template only when there are enough


# =============================
# FIND THE LOCATION
# =============================
def match_location(train: pd.DataFrame, city: str, location: str) -> tuple[Optional[str], list]:
    """
    Location name as written in the data, or (None, suggestions).
    Exact match first, then a single location containing the text ("kharghar" ->
    "kharghar" or "sector 20 kharghar" if that is the only one).
    """
    city, location = city.strip().lower(), location.strip().lower()
    names = pd.Series(train.loc[train["city"] == city, "location"].dropna().unique())
    if location in set(names):
        return location, []
    partial = names[names.str.contains(location, regex=False)]
    if len(partial) == 1:
        return partial.iloc[0], []
    counts = train[(train["city"] == city) & train["location"].isin(partial)]["location"].value_counts()
    return None, counts.index[:5].tolist()


# =============================
# BUILD ONE INPUT ROW
# =============================
def locality_rows(train: pd.DataFrame, city: str, location: str, bed: float) -> pd.DataFrame:
    """Listings in the same location (same BHK when there are enough of them)."""
    rows = train[(train["city"] == city) & (train["location"] == location)]
    same_bhk = rows[rows["bed"] == bed]
    return same_bhk if len(same_bhk) >= MIN_SAME_BHK else rows


def locality_template(rows: pd.DataFrame) -> pd.Series:
    """Typical listing: median of each number column, most common value of each text column."""
    features = rows.drop(columns=["price"])
    values = {}
    for col in features.columns:
        s = features[col]
        if pd.api.types.is_numeric_dtype(s):
            values[col] = s.median()
        else:
            mode = s.dropna().mode()
            values[col] = mode.iloc[0] if len(mode) else np.nan
    return pd.Series(values)


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same formulas as add_engineered_features() in src/data/data_cleaning.py."""
    df = df.copy()

    def div(a, b):
        """df[a] / df[b], with division by 0 giving NaN instead of inf."""
        return df[a].div(df[b]).replace([np.inf, -np.inf], np.nan)

    df["bath_bed_ratio"] = div("bath", "bed")
    df["bed_area_ratio"] = div("bed", "area")
    df["bed_bath_ratio"] = div("bed", "bath")
    df["bed_balcony_ratio"] = div("bed", "balcony")
    df["project_density"] = div("available_units", "project_in_acres")
    df["compactness_ratio"] = div("area", "project_in_acres")
    df["floor_ratio"] = div("flat_on_floor", "total_floor")
    df["remaining_floors"] = df["total_floor"] - df["flat_on_floor"]
    df["area_per_bedroom"] = div("area", "bed")
    df["area_per_bathroom"] = div("area", "bath")
    df["area_per_balcony"] = div("area", "balcony")
    df["area_per_parking"] = div("area", "parking")
    df["balcony_to_bed_ratio"] = div("balcony", "bed")
    df["parking_to_bed_ratio"] = div("parking", "bed")
    df["lift_to_total_floor_ratio"] = div("lift", "total_floor")
    return df


def build_input(template: pd.Series, user: dict) -> pd.DataFrame:
    """
    One model-ready row: the locality template with the user's values on top.
    `user` keys are training column names (bed, area, furnish, status, bath, ...);
    a value of None keeps the typical value for the locality.
    """
    row = template.copy()
    for col, value in user.items():
        if value is not None:
            row[col] = value

    # keep status / construction / property type consistent with each other
    if row.get("status") == "under construction":
        row["construction"] = "under construction"
        row["property_type"] = "new property"
    elif row.get("construction") == "under construction":
        row["construction"] = np.nan  # ready to move -> age unknown

    # no specific project / builder chosen -> the encoder's "missing" value
    for col in ["project_name", "builder"]:
        row[col] = np.nan

    X = add_ratio_features(row.to_frame().T.infer_objects())
    # text columns stay text even when empty (the encoders fill "missing")
    text_cols = list(dict.fromkeys([c for c in template.index if isinstance(template[c], str)] + ["project_name", "builder"]))
    X[text_cols] = X[text_cols].astype(object)
    return X


# =============================
# RANGE AND LOCAL COMPARISON
# =============================
def price_range(price: float, mape: float) -> tuple:
    """Likely range from the model's typical error on unseen flats (test MAPE)."""
    return price * (1 - mape / 100), price * (1 + mape / 100)


def market_rate(rows: pd.DataFrame) -> float:
    """Median listed ₹ per sqft of the given listings (price is in Cr)."""
    return float((rows["price"] * 1e7 / rows["area"]).median())


def compare_text(diff: float) -> str:
    """Price per sqft vs the location in words: 12.3 -> '12% dearer per sqft than usual here'."""
    if round(diff) == 0:
        return "about the usual rate here"
    return f"{abs(diff):.0f}% {'dearer' if diff > 0 else 'cheaper'} per sqft than usual here"


# =============================
# ONE CALL: ESTIMATE + CONTEXT
# =============================
def estimate(train: pd.DataFrame, predict: Callable[[pd.DataFrame], float], mape: float,
             city: str, location: str, bed: int, area: float, **details) -> dict:
    """
    Estimated price (Cr) of a flat with a likely range and the local price per sqft.
    predict: model-ready row -> price in Cr. details: furnish, status, bath, balcony,
    parking, flat_on_floor, total_floor (None = typical for the location).
    Raises LookupError (with suggestions) if the location is unknown in that city.
    """
    city = city.strip().lower()
    place, suggestions = match_location(train, city, location)
    if place is None:
        raise LookupError(suggestions)

    rows = locality_rows(train, city, place, bed)
    X = build_input(locality_template(rows), {"bed": bed, "area": area, **details})
    price = predict(X)
    low, high = price_range(price, mape)
    per_sqft = price * 1e7 / area
    local_rate = market_rate(rows)
    diff = (per_sqft / local_rate - 1) * 100
    return {
        "city": city,
        "location": place,
        "price": round(price, 2),
        "low": round(low, 2),
        "high": round(high, 2),
        "price_per_sqft": round(per_sqft),
        "local_price_per_sqft": round(local_rate),
        "vs_local_pct": round(diff, 1),
        "vs_local_text": compare_text(diff),
        "compared_listings": int(len(rows)),
        "compared_same_bhk": bool((rows["bed"] == bed).all()),
        "typical_error_pct": round(mape, 1),
    }
