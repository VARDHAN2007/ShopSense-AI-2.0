"""Recommendations/results page."""

from __future__ import annotations

import json
import math

import pandas as pd
import streamlit as st

from agent.query_processor import merge_requirements
from services.product_service import get_brands, get_categories
from utils.app_state import record_search
from utils.ui import get_products_by_ids, render_product_card


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">AI Recommendations</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    if st.session_state.pop("clear_rec_preferences_pending", False):
        for key in (
            "rec_pref_category",
            "rec_pref_brand",
            "rec_pref_rating",
            "rec_pref_min_budget",
            "rec_pref_max_budget",
        ):
            st.session_state.pop(key, None)

    seed_id = st.session_state.pop("similar_seed_product_id", None)
    if seed_id:
        with st.spinner(f"Finding products similar to {seed_id}..."):
            try:
                sim = engine.find_similar_products(str(seed_id), top_k=5)
                st.session_state["last_recommendations"] = sim.get("products", [])
                st.session_state["last_explanation"] = sim.get("explanation", "")
                st.session_state["last_query"] = f"Similar to {seed_id}"
                st.session_state["last_value_analysis"] = engine.analyze_value(sim.get("products", []))
                st.session_state["last_query_error"] = None
            except Exception as exc:
                st.error(f"Similar search failed: {exc}")

    preferences = st.session_state.get("preferences", {}) or {}
    with st.expander("Personalization preferences", expanded=False):
        categories = ["Any category"] + get_categories(engine.df)
        brands = ["Any brand"] + get_brands(engine.df)
        selected_category = preferences.get("category")
        selected_brand = preferences.get("brand")
        if st.session_state.get("rec_pref_category") not in categories:
            st.session_state.pop("rec_pref_category", None)
        if st.session_state.get("rec_pref_brand") not in brands:
            st.session_state.pop("rec_pref_brand", None)
        category_index = categories.index(selected_category) if selected_category in categories else 0
        brand_index = brands.index(selected_brand) if selected_brand in brands else 0
        pref_cols = st.columns(3)
        with pref_cols[0]:
            preference_category = st.selectbox("Preferred category", categories, index=category_index, key="rec_pref_category")
        with pref_cols[1]:
            preference_brand = st.selectbox("Preferred brand", brands, index=brand_index, key="rec_pref_brand")
        with pref_cols[2]:
            rating_options = [0.0, 3.0, 3.5, 4.0, 4.5, 5.0]
            if "Rating" in engine.df.columns and pd.to_numeric(engine.df["Rating"], errors="coerce").notna().any():
                saved_rating = float(preferences.get("min_rating") or 0)
                if saved_rating not in rating_options:
                    rating_options.append(saved_rating)
                    rating_options.sort()
                rating_index = rating_options.index(saved_rating)
                preference_rating = st.selectbox(
                    "Minimum rating",
                    rating_options,
                    index=rating_index,
                    key="rec_pref_rating",
                )
            else:
                preference_rating = 0.0
                st.caption("Ratings are not available in this catalog.")
        budget_cols = st.columns(2)
        with budget_cols[0]:
            preference_min_budget = st.text_input(
                "Minimum budget",
                value=str(preferences.get("min_budget") or ""),
                placeholder="No minimum",
                key="rec_pref_min_budget",
            )
        with budget_cols[1]:
            preference_max_budget = st.text_input(
                "Maximum budget",
                value=str(preferences.get("max_budget") or ""),
                placeholder="No maximum",
                key="rec_pref_max_budget",
            )
        if st.button("Save preferences", key="save_rec_preferences"):
            try:
                min_budget = float(preference_min_budget) if preference_min_budget.strip() else None
                max_budget = float(preference_max_budget) if preference_max_budget.strip() else None
                if (
                    min_budget is not None and (not math.isfinite(min_budget) or min_budget < 0)
                    or max_budget is not None and (not math.isfinite(max_budget) or max_budget < 0)
                ):
                    raise ValueError("Budgets must be finite, non-negative values.")
                if min_budget is not None and max_budget is not None and min_budget > max_budget:
                    raise ValueError("Minimum budget cannot exceed maximum budget.")
                updated_preferences = dict(preferences)
                updated_preferences.update(
                    {
                        "category": None if preference_category == "Any category" else preference_category,
                        "brand": None if preference_brand == "Any brand" else preference_brand,
                        "min_budget": min_budget,
                        "max_budget": max_budget,
                        "min_rating": preference_rating or None,
                    }
                )
                st.session_state["preferences"] = updated_preferences
                st.success("Preferences saved for this session.")
            except ValueError as exc:
                st.error(str(exc))
        if st.button("Clear preferences", key="clear_rec_preferences"):
            st.session_state["preferences"] = {}
            st.session_state["clear_rec_preferences_pending"] = True
            st.rerun()

    query = st.text_input("Refine your search", value=st.session_state.get("last_query", ""), placeholder="Describe what you need...")
    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Get Recommendations", type="primary", use_container_width=True):
            q = (query or "").strip()
            if not q:
                st.warning("Please enter a query.")
            else:
                record_search(q)
                prefs = st.session_state.get("preferences", {})
                with st.spinner("Understanding your query and searching the catalog..."):
                    result = engine.recommend(query=q, session_preferences=prefs, top_k=5, conversation_context=json.dumps(prefs, ensure_ascii=False))
                st.session_state["preferences"] = merge_requirements(prefs, result.get("requirements", {}))
                st.session_state["last_recommendations"] = result.get("products", [])
                st.session_state["last_explanation"] = result.get("explanation", "")
                st.session_state["last_query"] = q
                st.session_state["last_value_analysis"] = result.get("value_analysis", {})
                st.session_state["last_query_error"] = result.get("query_understanding_error")
                st.rerun()
    with c2:
        if st.button("Ask in AI Assistant", use_container_width=True):
            st.session_state["pending_chat_query"] = query
            st.session_state["nav_page"] = "AI Assistant"
            st.rerun()
    if st.button("Recommend from my preferences", key="recommend_from_preferences", type="secondary"):
        prefs = st.session_state.get("preferences", {})
        interest_ids = list(dict.fromkeys(
            list(st.session_state.get("wishlist", []))
            + list(st.session_state.get("recently_viewed", []))
        ))[:8]
        interest_products = get_products_by_ids(engine, interest_ids)
        recent_searches = st.session_state.get("search_history", [])[-5:]
        search_context = " ".join(
            str(item.get("query", "")) for item in recent_searches if item.get("query")
        )
        product_context = " ".join(
            " ".join(
                str(product.get(field, ""))
                for field in ("Product Name", "Category", "Brand", "Description", "Features")
            )
            for product in interest_products
        )
        retrieval_context = " ".join(part for part in (search_context, product_context) if part)[:3000]
        profile_context = {
            "preferences": prefs,
            "wishlist_or_recently_viewed": [
                {
                    field: product.get(field)
                    for field in ("Product Name", "Category", "Brand", "Description", "Features")
                }
                for product in interest_products
            ],
            "recent_searches": recent_searches,
        }
        with st.spinner("Using your saved preferences, wishlist, recent views, and searches..."):
            result = engine.recommend(
                query="Personalized recommendations",
                session_preferences=prefs,
                top_k=5,
                conversation_context=json.dumps(profile_context, ensure_ascii=False, default=str),
                retrieval_context=retrieval_context,
            )
        st.session_state["last_recommendations"] = result.get("products", [])
        st.session_state["last_explanation"] = result.get("explanation", "")
        st.session_state["last_query"] = "Personalized recommendations"
        st.session_state["last_value_analysis"] = result.get("value_analysis", {})
        st.session_state["last_query_error"] = result.get("query_understanding_error")
        st.rerun()

    products = st.session_state.get("last_recommendations", [])
    explanation = st.session_state.get("last_explanation", "")
    if st.session_state.get("last_query_error"):
        st.warning(st.session_state["last_query_error"])
    if explanation:
        st.markdown("### Why these recommendations?")
        st.write(explanation)
    if not products:
        st.info("No recommendations yet. Search from Home or enter a query above.")
        return
    value_analysis = st.session_state.get("last_value_analysis") or {}
    if value_analysis:
        st.markdown("### Value for money")
        value_cols = st.columns(3)
        for column, label, key in zip(
            value_cols,
            ("Best value", "Best budget option", "Best premium option"),
            ("best_value", "budget_option", "premium_option"),
        ):
            product = value_analysis.get(key)
            with column:
                if product:
                    st.markdown(f"**{label}**")
                    st.write(product.get("Product Name", "Product"))
                    st.caption(f"Price: {product.get('Price', 'Not specified')}")
                    if key == "best_value":
                        st.caption(f"Relative score: {product.get('value_score', 'Not available')}")
                        st.caption(value_analysis.get("note", ""))
                    elif key == "budget_option":
                        st.caption("Lowest listed price among these matching products.")
                    else:
                        st.caption("Highest listed price among these matching products; this does not imply better performance.")
                else:
                    st.caption(f"{label}: insufficient comparable catalog data.")
    st.markdown("### Recommended Products")
    for i, p in enumerate(products, 1):
        render_product_card(p, key_prefix=f"recs_{i}")
