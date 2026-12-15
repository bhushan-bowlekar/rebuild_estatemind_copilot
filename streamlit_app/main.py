# ===============================
# main.py  (Streamlit home page)
# ===============================
#
#   streamlit run streamlit_app/main.py      -> http://localhost:8501
#
# Pages (in streamlit_app/pages/) appear in the sidebar automatically.
# ===============================

import streamlit as st

st.set_page_config(page_title="EstateMind", page_icon="🏠", layout="wide")

st.title("🏠 EstateMind")
st.markdown(
    """
Property tools for Mumbai, Thane, Navi Mumbai and Palghar.

- **Price prediction**: enter city, location, BHK and area and get an estimated
  price with a likely range (Random Forest model).
- **Recommendations**: pick a city, BHK, budget or builder and see a property
  together with the most similar ones, then compare up to 4 side by side.

Open a page from the sidebar.
"""
)
st.page_link("pages/price_prediction.py", label="Go to Price prediction", icon="💰")
st.page_link("pages/recommendations.py", label="Go to Recommendations", icon="🔎")
