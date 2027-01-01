"""Streamlit chat page for the Claims Copilot."""
import json
import os

import streamlit as st

from agent.copilot import MODEL, ask, get_client
from dashboard.components import theme

EXAMPLES = [
    "Give me an overview of the project results",
    "Which segment has the most flagged cost?",
    "Show the 5 most expensive flagged claims in segment 3",
    "Which flagged claims are possible duplicates?",
    "How well does the model catch inflated claims?",
    "How good are the forecasts?",
]


def _api_key():
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:  # no secrets file
        return None


def render():
    theme.page_header(
        "Claims Copilot",
        "Ask about segments, flagged claims, patients and forecasts. Answers come "
        "from this project's result files. Claims are flagged for review, not "
        "confirmed fraud. Synthetic data only.",
    )

    key = _api_key()
    if not key:
        st.warning(
            "No API key found. Set the GROQ_API_KEY environment variable (or add it "
            "to .streamlit/secrets.toml) and restart the app."
        )
        return
    os.environ["GROQ_API_KEY"] = key
    client = get_client()

    if "copilot_msgs" not in st.session_state:
        st.session_state.copilot_msgs = []

    st.write("Try one:")
    cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 3].button(example, key=f"ex_{i}", width="stretch"):
            st.session_state.copilot_pending = example

    for m in st.session_state.copilot_msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("trace"):
                with st.expander("Tools used"):
                    st.json(m["trace"])

    prompt = st.chat_input("Ask a question, e.g. 'Review claim 6350e1ca'")
    if st.session_state.get("copilot_pending"):
        prompt = st.session_state.pop("copilot_pending")

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.copilot_msgs]
        with st.chat_message("assistant"):
            with st.spinner("Checking the results..."):
                answer, trace = ask(client, history, prompt)
            st.markdown(answer)
            if trace:
                with st.expander("Tools used"):
                    st.json(json.loads(json.dumps(trace, default=str)))
        st.session_state.copilot_msgs.append({"role": "user", "content": prompt})
        st.session_state.copilot_msgs.append(
            {"role": "assistant", "content": answer,
             "trace": json.loads(json.dumps(trace, default=str))})

    st.caption(f"Model: {MODEL}")
