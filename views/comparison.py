"""Product comparison page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agent.product_comparator import compare_products, comparison_dataframe
from utils.ui import format_price, get_products_by_ids


def _spec_value(product: dict, key: str) -> str:
    value = product.get(key)
    if value is None or str(value).strip() == "" or str(value).lower() == "nan":
        return "Not specified"
    return str(value)


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">Product Comparison</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    all_products = engine.all_products()
    if not all_products:
        st.info("No products are available for comparison.")
        return

    id_to_name = {
        str(p["Product ID"]): f"{p.get('Product Name', 'Unknown')} ({p.get('Product ID', '')})"
        for p in all_products
        if p.get("Product ID")
    }
    ids = list(id_to_name.keys())
    preselected = [pid for pid in st.session_state.get("compare_selection", []) if pid in ids][:3]
    selection = st.multiselect(
        "Select 2 to 3 products to compare",
        options=ids,
        default=preselected,
        format_func=lambda x: id_to_name.get(x, str(x)),
    )
    if len(selection) > 3:
        st.warning("You can compare up to 3 products at a time. Showing the first 3 selected.")
        selection = selection[:3]
    st.session_state["compare_selection"] = selection

    selected = get_products_by_ids(engine, selection)
    if len(selected) < 2:
        st.info("Select at least two products to compare prices, brands, specifications, and availability.")
        if len(selected) == 1:
            st.caption("One product selected. Add at least one more to see a side-by-side comparison.")
        return

    user_goal = st.text_input(
        "What matters most in this comparison?",
        placeholder="e.g., best camera and battery within my budget",
        key="comparison_user_goal",
    )
    st.markdown("### Side-by-side comparison")
    cmp_df = comparison_dataframe(selected)
    if not cmp_df.empty:
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    cmp_result = compare_products(selected)
    prices_comparable = cmp_result.get("price_comparable", False)
    cheapest = min(selected, key=lambda p: float(p["Price"])) if prices_comparable else None
    rated = [
        p for p in selected
        if pd.notna(pd.to_numeric(p.get("Rating"), errors="coerce"))
    ]
    highest = max(rated, key=lambda p: float(p["Rating"])) if rated else None
    best = cmp_result.get("best_value") or {}

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "Lowest price" if prices_comparable else "Price comparison",
            cheapest.get("Product Name", "N/A") if cheapest else "Not comparable",
            format_price(cheapest.get("Price"), str(cheapest.get("currency") or "")) if cheapest else "Missing price or shared currency",
        )
    if highest:
        with c2:
            st.metric("Highest rating", f"{highest.get('Product Name', 'N/A')}", f"{highest.get('Rating')}/5")
    with c3:
        st.metric(
            "Best value" if best and prices_comparable else "Lowest listed price" if prices_comparable else "Price ranking",
            (
                best.get("Product Name", "Not comparable")
                if best
                else cheapest.get("Product Name", "Not comparable")
                if cheapest
                else "Not comparable"
            ),
            "Weighted available-data score" if best and prices_comparable else None,
        )

    st.caption(cmp_result.get("summary", ""))

    st.markdown("### Specifications and features")
    spec_rows = []
    fields = ["Category", "Brand", "Price", "Currency", "Availability", "Features", "Description"]
    if highest:
        fields.insert(2, "Rating")
    for field in fields:
        row = {"Attribute": field}
        for p in selected:
            name = str(p.get("Product Name") or p.get("Product ID") or "Product")
            source_field = "currency" if field == "Currency" else field
            value = _spec_value(p, source_field)
            if field == "Price" and value != "Not specified":
                value = format_price(p.get("Price"), str(p.get("currency") or ""))
            elif field == "Rating" and value != "Not specified":
                value = f"{p.get('Rating')}/5"
            row[name] = value
        spec_rows.append(row)
    st.table(pd.DataFrame(spec_rows))

    with st.expander("Pros and trade-offs (from available data)", expanded=True):
        for p in selected:
            features = _spec_value(p, "Features")
            availability = _spec_value(p, "Availability")
            description = _spec_value(p, "Description")
            st.markdown(f"**{p.get('Product Name', 'Product')}**")
            st.write(f"- Brand: {_spec_value(p, 'Brand')}")
            st.write(f"- Price: {format_price(p.get('Price'), str(p.get('currency') or ''))}")
            if highest:
                st.write(f"- Rating: {_spec_value(p, 'Rating')}/5")
            st.write(f"- Features/Specifications: {features}")
            st.write(f"- Description: {description}")
            st.write(f"- Availability: {availability}")

    if st.button("Generate AI Comparison Explanation", type="primary"):
        with st.spinner("Generating grounded comparison..."):
            try:
                explanation = engine.llm.generate_comparison_response(
                    selected,
                    user_goal=user_goal or "Compare the selected products for a shopper",
                )
            except Exception as exc:
                explanation = f"Could not generate an AI comparison right now: {exc}"
        st.markdown("### AI Comparison")
        st.write(explanation)
