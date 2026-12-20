# ===============================
# recommendations.py  (Streamlit page)
# ===============================
#
# Plain content-based recommendations (no LLM / Copilot code):
#   1. Pick filters in the sidebar (dropdowns only show values that still match).
#   2. One random matching property is the "input" ("Your pick").
#   3. The pick + the most similar properties are shown in ONE table (one row
#      per flat, sortable), with match %, price vs the pick and an Add/Remove
#      button. Exact repeats (same project + price + area + BHK) are hidden, so
#      the list is not 10 copies of the same flat.
#   4. "Add" puts up to 4 flats in a tray -> side-by-side table with an
#      estimated monthly rent, winner cards (cells highlighted) and a map (helpers in
#      streamlit_app/compare.py).
#
# Uses the files built by the DVC stage "recommender_build" (no refitting here)
# and the same filter_data / recommend_with_constraints as tests/test_recommender.py.
# ===============================

import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.recommender.content_based_filtering import (  # noqa: E402
    filter_data,
    load_recommender,
    recommend_with_constraints,
)
from streamlit_app.compare import (  # noqa: E402
    TRAY_MAX,
    best_in_tray,
    drop_repeats,
    comparison_table,
    map_points,
    results_table,
    tray_rows,
)
from streamlit_app.data_setup import ensure_recommender_files  # noqa: E402

st.set_page_config(page_title="Recommendations | EstateMind", page_icon="🔎", layout="wide")
st.session_state.setdefault("tray", [])  # ids of flats to compare, in the order added

# (column, label shown in the sidebar)
FILTERS = [
    ("city", "City"),
    ("location", "Location"),
    ("bed", "BHK"),
    ("furnish", "Furnishing"),
    ("price_range", "Price range (Cr)"),
    ("transportation_hubs_clean", "Nearby station"),
    ("builder", "Builder"),
]
ANY = "Any"
WIN_CELL = "background-color: rgba(34, 197, 94, 0.28); font-weight: 600"
POOL_FACTOR = 10  # ask the recommender for k * 10, then drop repeats and keep k


# =============================
# DATA
# =============================
@st.cache_resource(show_spinner="Loading recommender (first start on the cloud downloads the data)...")
def get_recommender():
    """Cleaned data + saved feature matrix (built by 'dvc repro'; dvc pull on the cloud)."""
    ensure_recommender_files()
    return load_recommender()


def current_filters(exclude=None) -> dict:
    """Current value of every sidebar filter ('Any' if not set), optionally without one column."""
    return {col: st.session_state.get(col, ANY) for col, _ in FILTERS if col != exclude}


def options_for(df: pd.DataFrame, col: str) -> list:
    """Values of `col` among properties matching all OTHER filters (dependent dropdowns)."""
    values = filter_data(df, current_filters(exclude=col))[col].dropna().unique().tolist()
    if col == "price_range":
        values = sorted(values, key=lambda v: float(str(v).split(" - ")[0]))
    else:
        values = sorted(values)
    return [ANY] + values


def reset_filters():
    """Reset button: every filter back to 'Any' and the results cleared (the compare tray is kept)."""
    for col, _ in FILTERS:
        st.session_state[col] = ANY
    st.session_state.pop("result", None)
    st.session_state.pop("result_ready", None)


def toggle_tray(prop_id):
    """Add the property to the compare tray, or remove it if it is already there (max TRAY_MAX)."""
    tray = st.session_state["tray"]
    if prop_id in tray:
        tray.remove(prop_id)
    elif len(tray) < TRAY_MAX:
        tray.append(prop_id)


def remove_clicked_row():
    """Remove the tray row whose 'Remove' button was clicked."""
    click = st.session_state.get("tray_remove")  # ButtonColumn click: .row = table row
    if click is not None and click.row < len(st.session_state["tray"]):
        st.session_state["tray"].pop(click.row)


def clear_tray():
    """Empty the compare tray."""
    st.session_state["tray"] = []


def show_value(col, value):
    """Filter value for display: 'Any' as is, bed 2.0 -> '2 BHK', text -> Title Case."""
    if value == ANY:
        return value
    if col == "bed":
        return f"{int(value)} BHK"
    return str(value).title() if isinstance(value, str) else value


# =============================
# DISPLAY
# =============================
def toggle_clicked_result(row_ids: list):
    """Compare-column click in the results table: add / remove that row's flat."""
    click = st.session_state.get("result_compare")  # .row = row in the results table
    if click is None or click.row >= len(row_ids):
        return
    prop_id = row_ids[click.row]
    if prop_id not in st.session_state["tray"] and len(st.session_state["tray"]) >= TRAY_MAX:
        st.toast(f"The compare tray holds up to {TRAY_MAX} properties. Remove one first.",
                 icon=":material/info:")
        return
    toggle_tray(prop_id)


def show_results(result: dict, matching_ids):
    """Selected property + similar ones in ONE table: easy to scan and compare row by row."""
    input_df, similar = result["input"], result["similar"]
    table = results_table(input_df, similar, st.session_state["tray"], matching_ids)
    row_ids = pd.concat([input_df["id"], similar["id"]]).tolist()

    st.subheader(f"Your pick + {len(similar)} similar properties")
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Rank": st.column_config.TextColumn(pinned=True, width="small"),
            "Property": st.column_config.TextColumn(pinned=True),
            "Price": st.column_config.NumberColumn("Price (₹ Cr)", format="%.2f"),
            "Price vs pick": st.column_config.NumberColumn(
                "vs pick", format="%+.0f%%",
                help="Price difference from your pick: negative = cheaper.",
            ),
            "BHK": st.column_config.NumberColumn(format="%d"),
            "Area": st.column_config.NumberColumn("Area (sqft)", format="%d"),
            "Price per sqft": st.column_config.NumberColumn("₹ per sqft", format="localized"),
            "Match": st.column_config.ProgressColumn(
                min_value=0, max_value=1, format="percent",
                help="Cosine similarity to your pick (100% = identical features).",
            ),
            "In filters": st.column_config.CheckboxColumn(
                help="Does this property match your sidebar filters?"
            ),
            "Listing": st.column_config.LinkColumn(display_text="Open"),
            "Compare": st.column_config.ButtonColumn(
                f"Compare (max {TRAY_MAX})", pinned=True,
                on_click=toggle_clicked_result, args=(row_ids,), key="result_compare",
            ),
        },
        alt="Selected property and the most similar properties, one row each",
    )


# =============================
# PAGE
# =============================
df, X = get_recommender()

st.title("🔎 Property Recommendations")
st.caption(f"Content-based filtering on {len(df):,} properties · cosine similarity on scaled property features")

with st.sidebar:
    st.header("Filters")
    for col, label in FILTERS:
        opts = options_for(df, col)
        if st.session_state.get(col, ANY) not in opts:  # value no longer valid after another filter changed
            st.session_state[col] = ANY
        st.selectbox(label, opts, key=col, format_func=lambda v, c=col: show_value(c, v))
    st.button("Reset filters", on_click=reset_filters, width="stretch",
              icon=":material/restart_alt:", key="reset_filters")
    # amber so it stands apart from the red "Find similar properties" button;
    # white on #b45309 is readable in light and dark mode
    st.html(
        "<style>"
        ".st-key-reset_filters button {background:#b45309; border-color:#b45309; color:#fff;}"
        ".st-key-reset_filters button:hover {background:#92400e; border-color:#92400e; color:#fff;}"
        "</style>"
    )

    st.header("Options")
    mode_label = st.radio(
        "Compare with",
        ["Only properties matching the filters", "All properties"],
        help="'All properties' can return similar homes outside your filters.",
    )
    k = st.slider("Number of recommendations", 5, 20, 10)

filters = current_filters()
matches = filter_data(df, filters)
search_all = not mode_label.startswith("Only")
st.markdown(f"**{len(matches):,}** properties match your filters.")

if st.button("Find similar properties", type="primary", icon=":material/search:"):
    result = recommend_with_constraints(
        df, X, filters,
        mode="dynamic" if search_all else "static",
        k=k * POOL_FACTOR,
    )
    if result is not None:
        result["similar"] = drop_repeats(result["input"], result["similar"], k)
        result["search_all"] = search_all
        result["n_matches"] = len(matches)
    st.session_state["result"] = result
    st.session_state["result_ready"] = True

if st.session_state.get("result_ready"):
    result = st.session_state.get("result")
    if result is None:
        st.warning("No property matches these filters. Loosen a filter or click **Reset filters**.")
    else:
        n_similar = len(result["similar"])
        if result["search_all"]:
            # results can come from outside the filters -> say so, and mark each row
            st.info(
                f"Searching **all properties**, so these {n_similar} similar homes can be outside "
                f"your filters (see the **In filters** column). Pick *Only properties matching the "
                f"filters* in the sidebar to stay inside them.",
                icon=":material/travel_explore:",
            )
        elif n_similar < k:
            st.info(
                f"Only {n_similar} other properties match your filters. "
                f"Loosen a filter or pick *All properties* in the sidebar to see more.",
                icon=":material/filter_alt:",
            )
        show_results(result, set(matches["id"]) if result["search_all"] else None)
        st.caption("Click a column header to sort · **Add** puts a property in the compare tray below.")
else:
    st.info("Choose filters in the sidebar, then click **Find similar properties**.")

# =============================
# COMPARE TRAY (kept across searches until cleared)
# =============================
if st.session_state["tray"]:
    rows = tray_rows(df, st.session_state["tray"])
    st.divider()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(f"Compare properties ({len(rows)}/{TRAY_MAX})")
        st.button("Clear tray", icon=":material/delete:", on_click=clear_tray)
    if len(rows) < 2:
        st.info("Add at least one more property to compare side by side.")

    table = comparison_table(rows)
    winners = best_in_tray(table)
    table["Remove"] = ":material/close: Remove"
    # colour the winning cells, so the table itself shows who wins what
    win_cells = {(w["row"], w["column"]) for w in winners}
    styled = table.style.apply(
        lambda col: [WIN_CELL if (i, col.name) in win_cells else "" for i in col.index]
    )
    st.dataframe(
        styled,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(width="small", pinned=True),
            "Property": st.column_config.TextColumn(pinned=True),
            "Price": st.column_config.NumberColumn("Price (₹ Cr)", format="%.2f"),
            "BHK": st.column_config.NumberColumn(format="%d"),
            "Area": st.column_config.NumberColumn("Area (sqft)", format="%d"),
            "Price per sqft": st.column_config.NumberColumn("₹ per sqft", format="localized"),
            "Rent from": st.column_config.NumberColumn("Rent from (₹/month)", format="localized"),
            "Rent to": st.column_config.NumberColumn("Rent to (₹/month)", format="localized"),
            "Listing": st.column_config.LinkColumn("Listing", display_text="Open"),
            "Remove": st.column_config.ButtonColumn(
                "Remove", on_click=remove_clicked_row, key="tray_remove"
            ),
        },
        alt="Side-by-side comparison of the properties in the compare tray",
    )
    if winners:
        st.markdown(":material/emoji_events: **Who wins what** :gray[— also highlighted green in the table]")
        with st.container(horizontal=True):
            for w in winners:
                st.metric(
                    w["title"], w["value"], delta=w["winner"],
                    delta_color="green", delta_arrow="off", icon=w["icon"], border=True,
                )
    st.caption(
        "Rent estimate = locality rent per sqft (from the listing site) × area. "
        "Empty when the locality has no rent data."
    )

    points = map_points(rows)
    if points.empty:
        st.warning("None of these properties has map coordinates.")
    else:
        view = pdk.data_utils.compute_view(points[["longitude", "latitude"]])  # fit all flats
        # one level out for a margin; 1 flat gives zoom 21 (too close), so keep 10-13
        view.zoom = min(max(view.zoom - 1, 10), 13)
        deck = pdk.Deck(
            map_style=None,  # Streamlit's default basemap, follows light/dark theme
            initial_view_state=view,
            layers=[
                pdk.Layer(
                    "ScatterplotLayer", data=points, get_position=["longitude", "latitude"],
                    get_radius=100, radius_min_pixels=10, radius_max_pixels=14,  # same size at any zoom
                    get_fill_color=[230, 57, 70, 220],
                    pickable=True,
                ),
                pdk.Layer(
                    "TextLayer", data=points, get_position=["longitude", "latitude"],
                    get_text="label", get_size=14, get_color=[255, 255, 255],
                ),
            ],
            tooltip={"text": "#{label} {name}\n{price}"},
        )
        st.pydeck_chart(
            deck, height=400,
            # new key when the tray changes -> map redraws and re-fits (else it keeps the old camera)
            key="tray_map_" + "_".join(st.session_state["tray"]),
            alt="Map of the properties in the compare tray, numbered as in the table",
        )
        if len(points) < len(rows):
            st.caption(f"Not on the map (no coordinates): {len(rows) - len(points)} of {len(rows)}.")
