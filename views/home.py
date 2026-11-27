"""Home dashboard page."""

from __future__ import annotations

import json

import streamlit as st

from agent.query_processor import merge_requirements
from services.product_service import get_categories
from utils.app_state import record_search
from utils.config import APP_SUBTITLE, APP_TAGLINE, CATEGORY_ICONS
from utils.ui import get_products_by_ids, render_product_card


def render(engine, engine_error):
    st.markdown(
        f"""
        <div class="ss-hero">
          <span class="ss-badge">ShopSense AI 2.0</span>
          <h1>{APP_TAGLINE}</h1>
          <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    # Search bar
    st.markdown('<div class="ss-section-title">AI-Powered Product Search</div>', unsafe_allow_html=True)
    with st.container(border=True):
        query = st.text_input(
            "Search products with natural language",
            value=st.session_state.get("home_query", ""),
            placeholder="e.g., gaming laptop under ₹70000 with good performance",
            key="home_query_input",
        )
        st.session_state["home_query"] = query
        suggestions = [
            "Wireless headphones under ₹2000 with good bass",
            "Best smartphone under ₹30000 for camera",
            "Gaming laptop under ₹70000",
            "Smartwatch with long battery life",
        ]
        st.caption("Suggestions: " + " • ".join(suggestions))
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            if st.button("Search with AI", type="primary", use_container_width=True):
                _run_search(engine, query)
        with c2:
            if st.button("Ask Assistant", use_container_width=True):
                st.session_state["pending_chat_query"] = query
                st.session_state["nav_page"] = "AI Assistant"
                st.rerun()

    # Categories
    st.markdown('<div class="ss-section-title">Popular Categories</div>', unsafe_allow_html=True)
    cats = get_categories(engine.df)
    icons = CATEGORY_ICONS
    cols = st.columns(5)
    for i, cat in enumerate(cats[:10]):
        with cols[i % 5]:
            count = int((engine.df["Category"].astype(str) == cat).sum()) if "Category" in engine.df.columns else 0
            label = f"{icons.get(cat, '🛍️')} {cat}\n{count} products"
            if st.button(label, key=f"home_cat_{cat}", use_container_width=True):
                st.session_state["product_filters"] = {"category": cat}
                st.session_state["nav_page"] = "Products"
                st.rerun()

    # Featured / Trending / Recently viewed / Personalized
    left, right = st.columns(2)
    price_sort = engine.df.sort_values("Price", ascending=True, na_position="last") if "Price" in engine.df else engine.df
    with left:
        st.markdown('<div class="ss-section-title">Featured Products</div>', unsafe_allow_html=True)
        featured = (
            engine.df.sort_values(
                by=["Rating", "Price"] if "Price" in engine.df.columns else ["Rating"],
                ascending=[False, True] if "Price" in engine.df.columns else [False],
                na_position="last",
            ).head(3)
            if "Rating" in engine.df.columns
            else price_sort.head(3)
        )
        for _, row in featured.iterrows():
            render_product_card(row.to_dict(), key_prefix="home_feat")
    with right:
        st.markdown('<div class="ss-section-title">Trending Products</div>', unsafe_allow_html=True)
        trending = (
            engine.df.sort_values(by="Rating", ascending=False, na_position="last").head(3)
            if "Rating" in engine.df.columns
            else price_sort.tail(3).iloc[::-1]
        )
        for _, row in trending.iterrows():
            render_product_card(row.to_dict(), key_prefix="home_trend")

    recent_ids = st.session_state.get("recently_viewed", [])[:4]
    if recent_ids:
        st.markdown('<div class="ss-section-title">Recently Viewed</div>', unsafe_allow_html=True)
        recents = get_products_by_ids(engine, recent_ids)
        cols = st.columns(min(4, len(recents)) or 1)
        for i, p in enumerate(recents):
            with cols[i % len(cols)]:
                render_product_card(p, key_prefix=f"home_recent_{i}")

    last = st.session_state.get("last_recommendations", [])[:4]
    if last:
        st.markdown('<div class="ss-section-title">Personalized Recommendations</div>', unsafe_allow_html=True)
        for i, p in enumerate(last):
            render_product_card(p, key_prefix=f"home_personal_{i}")

    st.markdown(
        (
            "<div class='ss-footer'>Showing authorized products imported from the connected retailer source.</div>"
            if not engine.using_sample_data
            else "<div class='ss-footer'>No retailer products have been imported yet. The sample catalog is shown for demonstration and is not live market data.</div>"
        ),
        unsafe_allow_html=True,
    )


def _run_search(engine, query: str):
    query = (query or "").strip()
    if not query:
        st.warning("Please enter a search query.")
        return
    record_search(query, st.session_state.get("preferences", {}).get("category"))
    prefs = st.session_state.get("preferences", {})
    with st.spinner("Finding the best matches..."):
        result = engine.recommend(query=query, session_preferences=prefs, top_k=5)
    st.session_state["preferences"] = merge_requirements(prefs, result.get("requirements", {}))
    st.session_state["last_recommendations"] = result.get("products", [])
    st.session_state["last_explanation"] = result.get("explanation", "")
    st.session_state["last_query"] = query
    st.session_state["last_value_analysis"] = result.get("value_analysis", {})
    st.session_state["last_query_error"] = result.get("query_understanding_error")
    st.session_state["nav_page"] = "Recommendations"
    st.rerun()
