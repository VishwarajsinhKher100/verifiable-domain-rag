from __future__ import annotations

import streamlit as st

from ui import ask_tab, compare_tab, corpus_tab, eval_tab
from ui.common import initialize_state, show_system_status, sidebar_controls

st.set_page_config(
    page_title="Evaluated domain RAG",
    page_icon=":material/verified_user:",
    layout="wide",
)

initialize_state()
show_system_status()
settings = sidebar_controls()

st.title("Evaluated domain RAG system", icon=":material/verified_user:")
st.caption(
    "Operate retrieval and grounded generation, inspect corpus lineage, "
    "and compare evaluation runs."
)

ask, corpus, evaluation, comparison = st.tabs(
    [
        "Ask & inspect",
        "Corpus & chunks",
        "Eval runner & failures",
        "Experiment comparison",
    ],
    key="main_tabs",
    on_change="rerun",
)

if ask.open:
    with ask:
        ask_tab.render(settings)

if corpus.open:
    with corpus:
        corpus_tab.render()

if evaluation.open:
    with evaluation:
        eval_tab.render(settings)

if comparison.open:
    with comparison:
        compare_tab.render()
