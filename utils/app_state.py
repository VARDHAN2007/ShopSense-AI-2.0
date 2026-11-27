"""Shared app state helpers."""

from __future__ import annotations

import streamlit as st

from agent.recommendation_engine import RecommendationEngine, get_recommendation_engine


@st.cache_resource(show_spinner=False)
def get_engine() -> RecommendationEngine:
    return get_recommendation_engine()


def record_search(query: str, category: str | None = None) -> None:
    q = (query or "").strip()
    if not q:
        return
    hist = list(st.session_state.get("search_history", []))
    hist.append({"query": q, "category": category or "All"})
    st.session_state["search_history"] = hist[-50:]
