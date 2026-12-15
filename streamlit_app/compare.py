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


ADD_LABEL = ":material/add: Add"
REMOVE_LABEL = ":material/remove: Remove"


def results_table(input_df: pd.DataFrame, similar: pd.DataFrame, tray_ids: list,
                  matching_ids=None) -> pd.DataFrame:
    """
    Selected property + similar ones, one row each, so they read across like a table.
    Row 0 is the selected property ("Your pick"); 'Compare' holds the button label.
    'Price vs pick' = % cheaper (-) or dearer (+) than the selected property.
    matching_ids: ids that match the filters -> adds an 'In filters' column
    (only used when searching all properties).
    """
    rows = pd.concat([input_df, similar], ignore_index=True)
    pick_price = float(input_df["price"].iloc[0])
    name = rows["project_name"].fillna(rows["location"]).astype("string").str.title()
    table = pd.DataFrame(
        {
            "Rank": ["Your pick"] + [str(i) for i in range(1, len(similar) + 1)],
            "Property": name,
            "Location": rows["location"].astype("string").str.title(),
            "Price": rows["price"],
            "Price vs pick": ((rows["price"] / pick_price - 1) * 100).round(0) if pick_price else None,
            "BHK": rows["bed"],
            "Area": rows["area"],
            "Price per sqft": rows["costpersqft"],
            "Match": rows["cosine_similarity"].clip(0, 1),
            "Furnishing": rows["furnish"].astype("string").str.title(),
            "Nearest station": rows["transportation_hubs_clean"].astype("string").str.title(),
            "Builder": rows["builder"].astype("string").str.title(),
            "Listing": rows["ap_pjt_url"].where(rows["ap_pjt_url"].astype("string").str.startswith("http")),
            "Compare": [REMOVE_LABEL if i in tray_ids else ADD_LABEL for i in rows["id"]],
        }
    )
    if matching_ids is not None:
        table.insert(table.columns.get_loc("Match") + 1, "In filters", rows["id"].isin(matching_ids))
    return table


def best_in_tray(table: pd.DataFrame) -> list:
    """Short 'who wins what' notes for the compare table, e.g. 'Lowest price: #2 Primera'."""
    checks = [
        ("Lowest price", "Price", "min"),
        ("Lowest price per sqft", "Price per sqft", "min"),
        ("Biggest area", "Area", "max"),
        ("Lowest rent from", "Rent from", "min"),
    ]
    notes = []
    for text, col, how in checks:
        values = pd.to_numeric(table[col], errors="coerce")
        if values.notna().sum() < 2:  # nothing to compare
            continue
        i = values.idxmin() if how == "min" else values.idxmax()
        notes.append(f"{text}: #{table.loc[i, '#']} {table.loc[i, 'Property']}")
    return notes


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
