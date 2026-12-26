"""Run on its own:  streamlit run agent/copilot_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Claims Copilot", page_icon="🤖", layout="wide")

from agent.copilot_page import render  # noqa: E402

render()
