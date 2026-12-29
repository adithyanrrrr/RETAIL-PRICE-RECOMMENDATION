"""Helpers shared by the screens: cached resources and formatting."""
import json

import streamlit as st

from pricing import config
from pricing.data import load_data
from pricing.database import HistoryStore
from pricing.recommender import Recommender


@st.cache_resource(show_spinner="Loading the model...")
def _load_model(modified: float) -> Recommender:
    return Recommender.load(config.MODEL_PATH)


def get_recommender() -> Recommender:
    """Cached; reloads automatically after retraining. Stops the page on failure."""
    try:
        modified = config.MODEL_PATH.stat().st_mtime if config.MODEL_PATH.exists() else 0.0
        return _load_model(modified)
    except Exception as error:
        st.error(f"The model could not be loaded. {error}")
        st.info("Run `python scripts/train.py` in the project folder, then refresh.")
        st.stop()


def get_store() -> HistoryStore:
    try:
        return HistoryStore(config.DB_PATH)
    except Exception as error:
        st.error(f"The history database could not be opened. {error}")
        st.stop()


@st.cache_data(show_spinner="Reading the dataset...")
def get_data():
    return load_data(config.DATA_PATH)


def get_metrics() -> dict:
    if not config.METRICS_PATH.exists():
        st.warning("No metrics found. Run `python scripts/train.py`.")
        st.stop()
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{config.CURRENCY}{abs(value):,.2f}"
