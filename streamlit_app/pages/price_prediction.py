# ===============================
# price_prediction.py  (Streamlit page)
# ===============================
#
# Estimate a flat's price with the trained model (same model files as app.py):
#   1. Pick city, location, BHK, area, furnishing and status
#      (optional: bathrooms, balconies, parking, floor).
#   2. Everything else the model needs is filled with the typical values of
#      the flats already listed in that location (helpers in streamlit_app/price_model.py).
#   3. Shows the estimate, a likely range (model's typical error) and how its
#      ₹ per sqft compares with the listings in that location.
#
# Updates live as inputs change (one prediction takes milliseconds).
# ===============================

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from streamlit_app.data_setup import ensure_files  # noqa: E402
from streamlit_app.price_model import (  # noqa: E402
    PRICE_FILES,
    build_input,
    compare_text,
    locality_rows,
    locality_template,
    market_rate,
    predict_price,
    price_range,
)

st.set_page_config(page_title="Price prediction | EstateMind", page_icon="💰", layout="wide")

BHK_OPTIONS = [1, 2, 3, 4, 5]
FURNISH = {"unfurnished": "Unfurnished", "semi-furnished": "Semi-furnished", "furnished": "Furnished"}
STATUS = {"ready to move": "Ready to move", "under construction": "Under construction"}


@st.cache_resource(show_spinner="Loading price model (first start on the cloud downloads it)...")
def get_model():
    """Price model + training data, loaded once per server (downloads the files with DVC first if missing)."""
    ensure_files(PRICE_FILES)
    from streamlit_app.price_model import load_price_model
    return load_price_model()


def title(text) -> str:
    """'thane west' -> 'Thane West' (for display)."""
    return str(text).title()


# Every input key ends with a version number. Reset bumps it, so the browser
# draws brand-new widgets with their defaults (only deleting the old values
# left the old numbers on screen).
st.session_state.setdefault("pp_version", 0)


def k(name: str) -> str:
    """
    Widget key for this input with the current Reset version.
    means eg: k('area') -> 'pp_area_v0'; after Reset -> 'pp_area_v1', so the widget is drawn again with its default.
    """
    return f"pp_{name}_v{st.session_state['pp_version']}"


def reset_inputs():
    """Back to the defaults for every input on this page."""
    old = st.session_state["pp_version"]
    for key in [key for key in st.session_state if str(key).endswith(f"_v{old}")]:
        del st.session_state[key]
    st.session_state["pp_version"] = old + 1


model = get_model()
train = model["train"]

st.title("💰 Price prediction")
st.caption(
    f"{model['model_name']} trained on {len(train):,} listings · "
    f"typical error about ±{model['test_mape']:.0f}% on flats it has not seen"
)

# =============================
# INPUTS
# =============================
with st.container(border=True):
    c1, c2 = st.columns(2)
    cities = sorted(train["city"].dropna().unique())
    city = c1.selectbox("City", cities, format_func=title, key=k("city"))

    counts = train.loc[train["city"] == city, "location"].value_counts()
    locations = sorted(counts.index)
    location = c2.selectbox(
        "Location", locations, index=locations.index(counts.index[0]),  # default: most listed
        format_func=title, key=k("location"),
        help="Start typing to search.",
    )

    c1, c2 = st.columns(2)
    bed = c1.segmented_control("BHK", BHK_OPTIONS, default=2, format_func=lambda b: f"{b} BHK",
                               key=k("bed"), required=True)
    area = c2.number_input("Carpet area (sqft)", min_value=150, max_value=12000, value=650, step=10,
                           key=k("area"),
                           help="Usable area inside the flat, from 150 to 12,000 sqft. "
                                "Type a number and press Enter, or use − / +.")

    c1, c2 = st.columns(2)
    furnish = c1.segmented_control("Furnishing", list(FURNISH), default="unfurnished",
                                   format_func=FURNISH.get, key=k("furnish"), required=True)
    status = c2.segmented_control("Status", list(STATUS), default="ready to move",
                                  format_func=STATUS.get, key=k("status"), required=True)

    rows = locality_rows(train, city, location, float(bed))
    template = locality_template(rows)

    with st.expander("More details (optional)"):
        st.caption(
            "Already filled with what is typical for a flat like this here. "
            "To change a value, type a number and press Enter, or use − / +."
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        place = f"{city}_{location}_{bed}"  # new place / BHK -> fields refill with its typical values

        def detail(col, label, field, name, low, high, help_text):
            """
            One optional detail number input, prefilled with the typical value for this location / BHK.
            means the start value is the locality template's value, rounded and kept inside low-high (NaN -> low);
            the label shows the allowed range, eg: 'Bathrooms (1–10)'.
            """
            typical = template.get(field)
            start = low if typical != typical else int(min(max(round(typical), low), high))  # NaN -> low
            return col.number_input(f"{label} ({low}–{high})", min_value=low, max_value=high,
                                    value=start, step=1, key=k(f"{name}_{place}"),
                                    help=f"{help_text} Allowed: {low} to {high}.")

        bath = detail(c1, "Bathrooms", "bath", "bath", 1, 10, "Number of bathrooms in the flat.")
        balcony = detail(c2, "Balconies", "balcony", "balcony", 0, 8, "Number of balconies in the flat.")
        parking = detail(c3, "Parking", "parking", "parking", 0, 10, "Number of parking spaces that come with the flat.")
        floor = detail(c4, "Floor", "flat_on_floor", "floor", 0, 100,
                       "The floor the flat is on. 0 = ground floor, 1 = first floor, and so on.")
        total_floor = detail(c5, "Total floors", "total_floor", "total_floor", 1, 100,
                             "How many floors the whole building has. Must be at least the flat's floor.")

    st.button("Reset", icon=":material/restart_alt:", on_click=reset_inputs, key="pp_reset",
              help="Clear all inputs back to the start values.")
    # same amber as "Reset filters" on the recommendations page
    st.html(
        "<style>"
        ".st-key-pp_reset button {background:#b45309; border-color:#b45309; color:#fff;}"
        ".st-key-pp_reset button:hover {background:#92400e; border-color:#92400e; color:#fff;}"
        "</style>"
    )

if floor > total_floor:
    st.warning("Floor is higher than total floors. Please check these two values.")
    st.stop()

# =============================
# PREDICT
# =============================
X = build_input(template, {
    "bed": float(bed), "area": float(area), "furnish": furnish, "status": status,
    "bath": bath, "balcony": balcony, "parking": parking,
    "flat_on_floor": floor, "total_floor": total_floor,
})
price = predict_price(model, X)
low, high = price_range(price, model["test_mape"])
rate = price * 1e7 / area
local_rate = market_rate(rows)
diff = (rate / local_rate - 1) * 100

same_bhk = (rows["bed"] == bed).all()
similar = f"{len(rows)} similar {bed} BHK flats" if same_bhk else f"{len(rows)} flats (few {bed} BHK ones)"

st.subheader(f"{bed} BHK · {area:,} sqft in {title(location)}, {title(city)}")
with st.container(horizontal=True):
    st.metric("Estimated price", f"₹{price:.2f} Cr", border=True, icon=":material/sell:")
    st.metric("Likely range", f"₹{low:.2f} – {high:.2f} Cr", border=True, icon=":material/straighten:",
              help=f"The real price will most likely be in this range (our estimates are off by about "
                   f"{model['test_mape']:.0f}% on average).")
    st.metric(
        "₹ per sqft", f"₹{rate:,.0f}", delta=compare_text(diff),
        delta_color="off", delta_arrow="off", border=True, icon=":material/square_foot:",
        help=(
            f"**₹{rate:,.0f} per sqft** = estimated price ÷ {area:,} sqft.\n\n"
            f"The {similar} listed in {title(location)} usually ask **₹{local_rate:,.0f} per sqft** "
            f"(the middle value of their asking prices).\n\n"
            f"So this estimate is **{compare_text(diff)}**. "
            "Bigger flats usually cost less per sqft, smaller flats more."
        ),
    )

st.caption(f"Compared with {similar} listed for sale in {title(location)}.")

with st.expander("How do we estimate this?"):
    st.markdown(
        f"""
- We learned prices from **{len(train):,} real flats** listed for sale in Mumbai, Thane,
  Navi Mumbai and Palghar.
- The price depends on much more than size: the floor, amenities, how close schools,
  stations and malls are, and how people rate the area.
- You give us the basics. For everything else we assume a **typical flat** like the
  {similar} in {title(location)}.
- No estimate is exact: on flats we had never seen, we were off by about
  {model['test_mape']:.0f}% on average. That is why we also show a **likely range**.
- **₹ per sqft** tells you if this estimate is cheaper (−) or dearer (+) than what
  flats in {title(location)} usually ask.
"""
    )
