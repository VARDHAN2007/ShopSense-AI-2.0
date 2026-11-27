"""Dashboard analytics page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.ui import format_price


def _price_bins(series: pd.Series, currency: str = "") -> pd.DataFrame:
    prices = pd.to_numeric(series, errors="coerce").dropna()
    if prices.empty:
        return pd.DataFrame(columns=["Price range", "Products"])
    max_price = float(prices.max())
    if max_price <= 10000:
        step = 1000
    elif max_price <= 50000:
        step = 5000
    elif max_price <= 100000:
        step = 10000
    else:
        step = 20000
    bins = list(range(0, int(max_price) + step * 2, step))
    labels = [
        f"{format_price(bins[i], currency)}-{format_price(bins[i + 1], currency)}"
        for i in range(len(bins) - 1)
    ]
    binned = pd.cut(prices, bins=bins, labels=labels, include_lowest=True, right=False)
    counts = binned.value_counts().reindex(labels, fill_value=0)
    return pd.DataFrame({"Price range": counts.index.astype(str), "Products": counts.values})


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">Dashboard Analytics</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    df = engine.df.copy()
    if df.empty:
        st.warning("No product data is available to analyze.")
        return

    prices = (
        pd.to_numeric(df["Price"], errors="coerce")
        if "Price" in df.columns
        else pd.Series(float("nan"), index=df.index, dtype=float)
    )
    ratings = (
        pd.to_numeric(df["Rating"], errors="coerce")
        if "Rating" in df.columns
        else pd.Series(float("nan"), index=df.index, dtype=float)
    )
    has_ratings = not ratings.dropna().empty
    currency_values = (
        df["currency"].fillna("").astype(str).str.strip().str.upper()
        if "currency" in df.columns
        else pd.Series("", index=df.index)
    )
    if engine.using_sample_data:
        currency_values = pd.Series("INR", index=df.index)
    currencies = set(currency_values.loc[prices.notna()].tolist())
    currency = next(iter(currencies)) if len(currencies) == 1 else ""
    categories = df["Category"].astype(str).str.strip() if "Category" in df.columns else pd.Series(dtype=str)

    total_products = int(len(df))
    total_categories = int(categories.replace("", pd.NA).dropna().nunique())
    total_brands = int(df["Brand"].astype(str).str.strip().replace("", pd.NA).dropna().nunique()) if "Brand" in df.columns else 0
    avg_price = float(prices.dropna().mean()) if not prices.dropna().empty and len(currencies) <= 1 else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Imported products" if not engine.using_sample_data else "Sample products", total_products)
    c2.metric("Categories", total_categories)
    c3.metric("Brands", total_brands)
    average_label = "Average price"
    if len(currencies) > 1:
        average_value = "Mixed currencies"
    else:
        average_value = format_price(avg_price, currency) if avg_price is not None else "N/A"
        if avg_price is not None and not currency:
            average_label = "Average price (currency unspecified)"
    c4.metric(average_label, average_value)
    if has_ratings:
        st.metric("Average rating", f"{float(ratings.dropna().mean()):.2f}/5")

    source_label = "imported dataset products" if not engine.using_sample_data else "the sample demo catalog"
    st.caption(f"Analytics are computed from {source_label} and current session activity.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Product distribution by category")
        if "Category" in df.columns:
            cat_counts = (
                df["Category"].astype(str).str.strip()
                .replace("", pd.NA)
                .dropna()
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Products")
            )
            if not cat_counts.empty:
                st.bar_chart(cat_counts.set_index("Category"))
                st.dataframe(cat_counts, use_container_width=True, hide_index=True)
            else:
                st.info("Category data is not available in the dataset.")
        else:
            st.info("Category data is not available in the dataset.")

    with right:
        st.markdown("#### Price distribution")
        if "Price" in df.columns and not prices.dropna().empty:
            for currency_code in sorted(currencies):
                group_mask = currency_values.eq(currency_code) if "currency" in df.columns or engine.using_sample_data else pd.Series(True, index=df.index)
                price_dist = _price_bins(df.loc[group_mask, "Price"], currency_code)
                if price_dist.empty:
                    continue
                label = currency_code or "currency unspecified"
                st.markdown(f"##### {label}")
                st.bar_chart(price_dist.set_index("Price range"))
                st.dataframe(price_dist, use_container_width=True, hide_index=True)
        else:
            st.info("Price data is not available in the dataset.")

    if has_ratings:
        r_left, r_right = st.columns(2)
        with r_left:
            st.markdown("#### Rating distribution")
            rating_series = ratings.dropna()
            rating_counts = (
                rating_series.round(1)
                .value_counts()
                .sort_index()
                .rename_axis("Rating")
                .reset_index(name="Products")
            )
            rating_counts["Rating"] = rating_counts["Rating"].map(lambda v: f"{v:.1f}")
            st.bar_chart(rating_counts.set_index("Rating"))
            st.dataframe(rating_counts, use_container_width=True, hide_index=True)
    else:
        r_right = st.container()
    with r_right:
        st.markdown("#### Popular products")
        comparable_currency = len(currencies) == 1 and bool(currency)
        st.caption(
            "Top-rated products from the loaded catalog."
            if has_ratings
            else "Lowest listed prices from the loaded catalog; no rating-based ranking is applied."
            if comparable_currency
            else "Catalog products; price ranking is omitted because currency is missing or mixed."
        )
        popular_cols = [c for c in ["Product Name", "Category", "Brand", "Price"] if c in df.columns]
        if has_ratings:
            popular_cols.append("Rating")
        if popular_cols and "Rating" in df.columns and has_ratings:
            popular = df.copy()
            popular["Rating"] = pd.to_numeric(popular["Rating"], errors="coerce")
            if comparable_currency and "Price" in popular.columns:
                popular["Price"] = pd.to_numeric(popular["Price"], errors="coerce")
            popular = popular.sort_values(
                by=["Rating", "Price"] if comparable_currency and "Price" in popular.columns else ["Rating"],
                ascending=[False, True] if comparable_currency and "Price" in popular.columns else [False],
                na_position="last",
            ).head(10)
        elif "Price" in df.columns and comparable_currency:
            popular = df.assign(Price=pd.to_numeric(df["Price"], errors="coerce")).sort_values(
                "Price", na_position="last"
            ).head(10)
        else:
            popular = df.head(10)
        if popular_cols:
            display = popular[popular_cols].copy()
            if "Price" in display.columns:
                display["Price"] = [
                    format_price(
                        row.get("Price"),
                        "INR" if engine.using_sample_data else str(row.get("currency") or ""),
                    )
                    if pd.notna(row.get("Price"))
                    else "N/A"
                    for _, row in popular.iterrows()
                ]
            if "Rating" in display.columns:
                display["Rating"] = display["Rating"].map(lambda v: f"{float(v):.1f}/5" if pd.notna(v) else "N/A")
            st.dataframe(display, use_container_width=True, hide_index=True)
        else:
            st.info("Product data is not available.")

    st.markdown("#### Session activity")
    s_left, s_right = st.columns(2)
    with s_left:
        st.markdown("##### Most searched categories (session)")
        search_history = st.session_state.get("search_history", [])
        cat_counts = {}
        for item in search_history:
            cat = (item.get("category") or "").strip()
            if cat and cat != "All":
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if cat_counts:
            rows = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:5]
            st.dataframe(pd.DataFrame(rows, columns=["Category", "Searches"]), use_container_width=True, hide_index=True)
        else:
            st.info("No category searches recorded in this session yet.")
    with s_right:
        st.markdown("##### Recently searched queries (session)")
        recent = list(reversed(st.session_state.get("search_history", [])[-10:]))
        if recent:
            st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
        else:
            st.info("No searches recorded in this session yet.")
