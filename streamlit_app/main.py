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

- **Recommendations**: pick a city, BHK, budget or builder and see a property
  together with the most similar ones (content-based filtering, cosine similarity).

Open a page from the sidebar.
"""
)
st.page_link("pages/recommendations.py", label="Go to Recommendations", icon="🔎")
