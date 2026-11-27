"""Product listing and discovery page."""

from __future__ import annotations

import streamlit as st
import pandas as pd

from services.product_service import filter_products, get_brands, get_categories, sort_products
from utils.ui import render_product_card


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">Product Discovery</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    df = engine.df.copy()
    preset = st.session_state.get("product_filters", {}) or {}

    with st.expander("Filters & Sorting", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        categories = ["All"] + get_categories(df)
        brands = ["All"] + get_brands(df)
        prices = pd.to_numeric(df["Price"], errors="coerce").dropna() if "Price" in df.columns else pd.Series(dtype=float)
        with c1:
            category = st.selectbox("Category", categories, index=max(0, categories.index(preset.get("category", "All"))) if preset.get("category", "All") in categories else 0)
        with c2:
            brand = st.selectbox("Brand", brands, index=max(0, brands.index(preset.get("brand", "All"))) if preset.get("brand", "All") in brands else 0)
        price_range = None
        with c3:
            if not prices.empty:
                min_price = max(0, int(prices.min()))
                max_price = max(min_price + 1, int(prices.max()))
                price_range = st.slider(
                    "Price range",
                    min_value=min_price,
                    max_value=max_price,
                    value=(min_price, max_price),
                    step=max(1, (max_price - min_price) // 100 or 1),
                )
            else:
                st.caption("Prices are not provided by this dataset.")
        min_rating = 0.0
        if "Rating" in df.columns and pd.to_numeric(df["Rating"], errors="coerce").notna().any():
            with c4:
                min_rating = st.selectbox("Minimum rating", [0.0, 3.0, 3.5, 4.0, 4.5], index=0)
        else:
            with c4:
                st.caption("Ratings not provided by this source.")
        c5, c6, c7 = st.columns(3)
        with c5:
            availability_values = ["All"]
            if "Availability" in df.columns:
                availability_values += sorted(
                    value for value in df["Availability"].dropna().astype(str).unique()
                    if value and value != "Unknown"
                )
            availability = st.selectbox("Availability", availability_values)
        with c6:
            sort_options = ["Best Match", "Price: Low to High", "Price: High to Low"]
            if "Rating" in df.columns and pd.to_numeric(df["Rating"], errors="coerce").notna().any():
                sort_options.append("Highest Rating")
            sort_by = st.selectbox("Sort by", sort_options)
        with c7:
            search = st.text_input("Search in results", value=preset.get("search", ""))

    apply_price_filter = price_range is not None and price_range != (min_price, max_price)
    filters = {
        "category": category, "brand": brand,
        "min_price": price_range[0] if apply_price_filter else None,
        "max_price": price_range[1] if apply_price_filter else None,
        "min_rating": min_rating, "availability": availability, "search": search,
    }
    st.session_state["product_filters"] = filters
    filtered = filter_products(df, filters)
    filtered = sort_products(filtered, sort_by)

    source_label = "Sample fallback catalog" if engine.using_sample_data else "Imported retailer catalog"
    st.caption(f"Showing {len(filtered)} of {len(df)} products. Source: {source_label}.")
    if filtered.empty:
        st.info("No products match the selected filters.")
        return

    for _, row in filtered.iterrows():
        render_product_card(row.to_dict(), key_prefix="products")


def pd_min(df):
    try:
        return max(0, int(float(df["Price"].min())))
    except Exception:
        return 0


def pd_max(df):
    try:
        return max(1000, int(float(df["Price"].max())))
    except Exception:
        return 100000
