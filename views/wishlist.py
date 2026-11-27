"""Wishlist page."""

from __future__ import annotations

import streamlit as st

from utils.ui import get_products_by_ids, render_product_card


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">Wishlist</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    ids = st.session_state.get("wishlist", [])
    if not ids:
        st.info("Your wishlist is empty. Add products from any product card.")
        return

    products = get_products_by_ids(engine, ids)
    st.caption(f"{len(products)} saved product(s) in this session.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Compare wishlist products", disabled=len(products) < 2):
            st.session_state["compare_selection"] = [str(p.get("Product ID")) for p in products[:3]]
            st.session_state["nav_page"] = "Comparison"
            st.rerun()
    with c2:
        if st.button("Clear wishlist"):
            st.session_state["wishlist"] = []
            st.rerun()

    for p in products:
        render_product_card(p, key_prefix="wishlist")
