import streamlit as st

from src.model_utils import MODEL_PATH, load_metrics, load_model_bundle


@st.cache_resource(show_spinner="Loading the forecasting model...")
def get_bundle():
    return load_model_bundle()


@st.cache_data
def get_metrics():
    return load_metrics()


def require_model():
    if not MODEL_PATH.exists():
        st.error("Model not found. In the terminal, run: python train.py, then refresh this page.")
        st.stop()   # nothing below this line runs
    return get_bundle(), get_metrics()