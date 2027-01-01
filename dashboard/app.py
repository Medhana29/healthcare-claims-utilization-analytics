"""Healthcare Claims & Utilization Analytics dashboard.

Run with:  streamlit run dashboard/app.py
Each page lives in dashboard/components/; shared styling is in components/theme.py.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(
    page_title="Healthcare Claims & Utilization Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.components import anomalies, clustering, overview, predictions, theme  # noqa: E402


def copilot():
    from agent.copilot_page import render
    render()


PAGES = {
    "Overview": overview.render,
    "Patient Clustering": clustering.render,
    "Claims Anomalies": anomalies.render,
    "Forecasting & Prediction": predictions.render,
    "Claims Copilot": copilot,
}

theme.inject_css()

with st.sidebar:
    st.markdown('<div class="brand">Healthcare Claims &amp; Utilization</div>',
                unsafe_allow_html=True)
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Dataset: Synthea synthetic healthcare records. No real patients.")
    st.caption("Flagged claims are for human review, not confirmed fraud or error.")

PAGES[page]()
