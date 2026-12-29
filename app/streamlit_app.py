"""Entry point: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(APP_DIR), str(APP_DIR.parent / "src")]

st.set_page_config(page_title="PriceSense - Retail Price Recommendation", layout="wide")

# Streamlit drops widget values when you change page; re-assigning keeps them.
for key in list(st.session_state):
    if str(key).startswith("in_"):
        st.session_state[key] = st.session_state[key]

pages = [
    st.Page("views/recommend.py", title="Recommend", default=True),
    st.Page("views/whatif.py", title="What-if analysis"),
    st.Page("views/history.py", title="History"),
    st.Page("views/explorer.py", title="Data explorer"),
    st.Page("views/model_report.py", title="Model report"),
]
st.navigation(pages).run()
