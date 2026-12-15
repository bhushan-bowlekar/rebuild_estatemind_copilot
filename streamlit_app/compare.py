# ===============================
# compare.py  (Streamlit app)
# ===============================
#
# Plain helpers for the "Compare properties" tray (no Streamlit calls here,
# so they are easy to test):
#   - rent estimate: locality rent per sqft (rent_min / rent_max, from the
#     scraped locality data) x the flat's area  -> rupees per month
#   - comparison table: one row per flat in the tray
#   - map points: flats that have latitude / longitude
# ===============================

import pandas as pd

TRAY_MAX = 4


def rent_estimate(rows: pd.DataFrame) -> pd.DataFrame:
    """Monthly rent range in rupees; NaN when the locality has no rent data."""
    def valid(col):
        values = pd.to_numeric(rows[col], errors="coerce")
        return values.where(values > 0)

    area = valid("area")
    return pd.DataFrame(
        {
            "rent_min_month": (valid("rent_min") * area).round(-2),
            "rent_max_month": (valid("rent_max") * area).round(-2),
        },
        index=rows.index,
    )


def tray_rows(df: pd.DataFrame, tray_ids: list) -> pd.DataFrame:
    """Rows of the flats in the tray, in the order they were added."""
    by_id = df.set_index("id")
    ids = [i for i in tray_ids if i in by_id.index]
    return by_id.loc[ids].reset_index()


def comparison_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per flat; '#' matches the number shown on the map."""
    rent = rent_estimate(rows)
    name = rows["project_name"].fillna(rows["location"]).astype("string").str.title()
    return pd.DataFrame(
        {
            "#": range(1, len(rows) + 1),
            "Property": name,
            "Location": rows["location"].astype("string").str.title(),
            "Price": rows["price"],
            "BHK": rows["bed"],
            "Area": rows["area"],
            "Price per sqft": rows["costpersqft"],
            "Rent from": rent["rent_min_month"],
            "Rent to": rent["rent_max_month"],
            "Builder": rows["builder"].astype("string").str.title(),
            "Furnishing": rows["furnish"].astype("string").str.title(),
            "Nearest station": rows["transportation_hubs_clean"].astype("string").str.title(),
            "Listing": rows["ap_pjt_url"],
        }
    ).reset_index(drop=True)


def map_points(rows: pd.DataFrame) -> pd.DataFrame:
    """Flats with coordinates, labelled with the same '#' as the table."""
    table = comparison_table(rows)
    points = pd.DataFrame(
        {
            "label": table["#"].astype(str),
            "name": table["Property"],
            "price": table["Price"].map(lambda p: f"₹{p:.2f} Cr"),
            "latitude": pd.to_numeric(rows["latitude"], errors="coerce").to_numpy(),
            "longitude": pd.to_numeric(rows["longitude"], errors="coerce").to_numpy(),
        }
    )
    return points.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
