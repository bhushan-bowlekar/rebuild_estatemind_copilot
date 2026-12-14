# ===============================
# recommendations.py  (Streamlit page)
# ===============================
#
# Plain content-based recommendations (no LLM / Copilot code):
#   1. Pick filters in the sidebar (dropdowns only show values that still match).
#   2. One matching property is the "input" (random, or a property id you type).
#   3. The most similar properties are shown with their similarity score.
#      Exact repeats (same project + price + area + BHK) are hidden, so the
#      list is not 10 copies of the same flat.
#
# Uses the files built by the DVC stage "recommender_build" (no refitting here)
# and the same filter_data / recommend_with_constraints as tests/test_recommender.py.
# ===============================

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.recommender.content_based_filtering import (  # noqa: E402
    filter_data,
    load_recommender,
    recommend_with_constraints,
)
from streamlit_app.data_setup import ensure_recommender_files  # noqa: E402

st.set_page_config(page_title="Recommendations | EstateMind", page_icon="🔎", layout="wide")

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
# Rows with the same values here are the same flat listed more than once.
REPEAT_KEYS = ["project_name", "price", "area", "bed"]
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
    for col, _ in FILTERS:
        st.session_state[col] = ANY
    st.session_state.pop("result", None)
    st.session_state.pop("result_ready", None)


def show_value(col, value):
    if value == ANY:
        return value
    if col == "bed":
        return f"{int(value)} BHK"
    return str(value).title() if isinstance(value, str) else value


# =============================
# DISPLAY
# =============================
def drop_repeats(input_df: pd.DataFrame, similar: pd.DataFrame, k: int) -> pd.DataFrame:
    """Hide listings identical to the selected property or to a higher-ranked result."""
    both = pd.concat([input_df[REPEAT_KEYS], similar[REPEAT_KEYS]], ignore_index=True)
    is_repeat = both.duplicated().to_numpy()[1:]  # row 0 is the input itself
    return similar[~is_repeat].head(k)


def text(value, fmt="{}"):
    return fmt.format(value) if pd.notna(value) else "—"


def property_card(row: pd.Series, show_similarity: bool = True):
    with st.container(border=True):
        title = row.get("project_name") if pd.notna(row.get("project_name")) else row.get("location")
        st.markdown(f"**{str(title).title()}**")
        st.caption(f"{str(row.get('location', '')).title()}, {str(row.get('city', '')).title()}")
        st.markdown(
            f"💰 **₹{text(row.get('price'), '{:.2f}')} Cr** &nbsp;·&nbsp; "
            f"🛏 {text(row.get('bed'), '{:.0f}')} BHK &nbsp;·&nbsp; "
            f"📐 {text(row.get('area'), '{:.0f}')} sqft"
        )
        st.caption(
            f"Builder: {text(row.get('builder')).title()} · Furnishing: {text(row.get('furnish')).title()}"
            f" · Station: {text(row.get('transportation_hubs_clean')).title()}"
        )
        if show_similarity:
            st.progress(float(row["cosine_similarity"]), text=f"Similarity {row['cosine_similarity']:.3f}")
        if isinstance(row.get("ap_pjt_url"), str) and row["ap_pjt_url"].startswith("http"):
            st.link_button("View listing", row["ap_pjt_url"])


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
    st.button("Reset filters", on_click=reset_filters, width="stretch")

    st.header("Options")
    mode_label = st.radio(
        "Compare with",
        ["Only properties matching the filters", "All properties"],
        help="'All properties' can return similar homes outside your filters.",
    )
    k = st.slider("Number of recommendations", 5, 20, 10)
    input_id = st.text_input("Property id (optional)", placeholder="e.g. cardid72854713").strip() or None

filters = current_filters()
matches = filter_data(df, filters)
st.write(f"**{len(matches):,}** properties match your filters.")

if st.button("Find similar properties", type="primary"):
    result = recommend_with_constraints(
        df, X, filters,
        mode="static" if mode_label.startswith("Only") else "dynamic",
        k=k * POOL_FACTOR, input_id=input_id,
    )
    if result is not None:
        result["similar"] = drop_repeats(result["input"], result["similar"], k)
    st.session_state["result"] = result
    st.session_state["result_ready"] = True

if st.session_state.get("result_ready"):
    result = st.session_state.get("result")
    if result is None:
        st.warning("No property matches these filters" + (f" with id '{input_id}'." if input_id else "."))
    else:
        st.subheader("Selected property")
        c1, _ = st.columns([1, 2])
        with c1:
            property_card(result["input"].iloc[0], show_similarity=False)

        similar = result["similar"]
        st.subheader(f"Top {len(similar)} similar properties")
        for start in range(0, len(similar), 3):
            cols = st.columns(3)
            for col, (_, row) in zip(cols, similar.iloc[start:start + 3].iterrows()):
                with col:
                    property_card(row)
else:
    st.info("Choose filters in the sidebar, then click **Find similar properties**.")
