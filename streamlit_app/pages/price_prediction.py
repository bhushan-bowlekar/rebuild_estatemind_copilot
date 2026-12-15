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
    ensure_files(PRICE_FILES)
    from streamlit_app.price_model import load_price_model
    return load_price_model()


def title(text) -> str:
    return str(text).title()


model = get_model()
train = model["train"]

st.title("💰 Price prediction")
st.caption(
    f"Random Forest trained on {len(train):,} listings · "
    f"typical error about ±{model['test_mape']:.0f}% on flats it has not seen"
)

# =============================
# INPUTS
# =============================
with st.container(border=True):
    c1, c2 = st.columns(2)
    cities = sorted(train["city"].dropna().unique())
    city = c1.selectbox("City", cities, format_func=title, key="pp_city")

    counts = train.loc[train["city"] == city, "location"].value_counts()
    locations = sorted(counts.index)
    location = c2.selectbox(
        "Location", locations, index=locations.index(counts.index[0]),  # default: most listed
        format_func=title, key="pp_location",
        help="Start typing to search.",
    )

    c1, c2 = st.columns(2)
    bed = c1.segmented_control("BHK", BHK_OPTIONS, default=2, format_func=lambda b: f"{b} BHK",
                               key="pp_bed", required=True)
    area = c2.number_input("Carpet area (sqft)", min_value=150, max_value=12000, value=650, step=10,
                           key="pp_area")

    c1, c2 = st.columns(2)
    furnish = c1.segmented_control("Furnishing", list(FURNISH), default="unfurnished",
                                   format_func=FURNISH.get, key="pp_furnish", required=True)
    status = c2.segmented_control("Status", list(STATUS), default="ready to move",
                                  format_func=STATUS.get, key="pp_status", required=True)

    rows = locality_rows(train, city, location, float(bed))
    template = locality_template(rows)

    with st.expander("More details (optional)"):
        st.caption("Leave empty to use what is typical for this location.")
        c1, c2, c3, c4, c5 = st.columns(5)

        def optional_number(col, label, field, key, max_value):
            typical = template.get(field)
            hint = f"Typical: {typical:.0f}" if typical == typical else "Typical: unknown"  # NaN check
            return col.number_input(label, min_value=0, max_value=max_value, value=None, step=1,
                                    placeholder=hint, key=key)

        bath = optional_number(c1, "Bathrooms", "bath", "pp_bath", 10)
        balcony = optional_number(c2, "Balconies", "balcony", "pp_balcony", 8)
        parking = optional_number(c3, "Parking", "parking", "pp_parking", 10)
        floor = optional_number(c4, "Floor", "flat_on_floor", "pp_floor", 100)
        total_floor = optional_number(c5, "Total floors", "total_floor", "pp_total_floor", 100)

if floor is not None and total_floor is not None and floor > total_floor:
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

st.subheader(f"{bed} BHK · {area:,} sqft in {title(location)}, {title(city)}")
with st.container(horizontal=True):
    st.metric("Estimated price", f"₹{price:.2f} Cr", border=True, icon=":material/sell:")
    st.metric("Likely range", f"₹{low:.2f} – {high:.2f} Cr", border=True, icon=":material/straighten:",
              help=f"± the model's typical error on unseen flats ({model['test_mape']:.0f}%).")
    st.metric(
        "₹ per sqft", f"₹{rate:,.0f}", delta=f"{diff:+.0f}% vs listings here",
        delta_color="off", delta_arrow="off", border=True, icon=":material/square_foot:",
        help=f"Listings used: median ₹{local_rate:,.0f}/sqft.",
    )

bhk_note = f"{bed} BHK listings" if (rows["bed"] == bed).all() else "listings (all BHK, few of this size)"
st.caption(f"Compared with {len(rows)} {bhk_note} in {title(location)}.")

with st.expander("How is this estimated?"):
    st.markdown(
        f"""
- The model (Random Forest, test R² 0.88) uses ~70 features: size, rooms, floor,
  amenities, distance to schools / stations / malls, locality ratings and more.
- You enter the main ones. The rest are the **typical values** (median / most common)
  of the {len(rows)} {bhk_note} in {title(location)} from the training data.
- Ratio features (area per bedroom, floor ratio, ...) are recomputed from your inputs,
  then the same target encoding + preprocessing as the API is applied.
- The model predicts log(price); the page converts it back to ₹ Cr.
"""
    )
