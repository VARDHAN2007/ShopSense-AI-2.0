"""Product details page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.ui import format_price, record_product_view, render_product_card, safe_image, toggle_compare, toggle_wishlist


def _value(product: dict, key: str, default: str = "Not specified") -> str:
    value = product.get(key)
    if value is None:
        return default
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">Product Details</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return

    all_products = engine.all_products()
    options = [str(p.get("Product ID")) for p in all_products if p.get("Product ID")]
    if not options:
        st.info("No products available.")
        return

    pid = str(st.session_state.get("selected_product_id") or "")
    if pid not in options:
        pid = options[0]
        st.session_state["selected_product_id"] = pid

    selected = st.selectbox(
        "Select product",
        options=options,
        index=options.index(pid),
        format_func=lambda x: next(
            (f"{p.get('Product Name', 'Product')} ({p.get('Product ID', '')})" for p in all_products if str(p.get("Product ID")) == str(x)),
            str(x),
        ),
    )
    st.session_state["selected_product_id"] = selected
    record_product_view(str(selected))
    product_rows = engine.get_products_by_ids([selected])
    if not product_rows:
        st.error("Selected product could not be loaded.")
        return
    product = product_rows[0]

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        safe_image(_value(product, "Product Image URL", ""))
        st.caption(f"Source: {_value(product, 'source', 'Sample dataset')}")
    with right:
        st.markdown(f"## {_value(product, 'Product Name', 'Product')}")
        st.caption(
            f"{_value(product, 'Brand')} • {_value(product, 'Category')} • "
            f"ID: {_value(product, 'Product ID')}"
        )
        st.markdown(
            f"<div class='ss-price'>{format_price(product.get('Price'), str(product.get('currency', 'INR')))}</div>",
            unsafe_allow_html=True,
        )
        if product.get("Rating") not in (None, "") and str(product.get("Rating")).lower() != "nan":
            st.write(f"**Rating:** {product.get('Rating')}/5")
        st.write(f"**Availability:** {_value(product, 'Availability')}")
        st.write(f"**Description:** {_value(product, 'Description')}")
        st.write(f"**Last updated:** {_value(product, 'last_updated', _value(product, 'Last Updated', 'Not available'))}")
        product_url = _value(product, "Product URL", "")
        if product_url:
            st.link_button("View at retailer", product_url)

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Add/Remove Wishlist", use_container_width=True):
                toggle_wishlist(str(product.get("Product ID")))
                st.rerun()
        with c2:
            if st.button("Add/Remove Compare", use_container_width=True):
                toggle_compare(str(product.get("Product ID")))
                st.rerun()
        with c3:
            if st.button("Find Similar", use_container_width=True):
                st.session_state["similar_seed_product_id"] = str(product.get("Product ID"))
                st.session_state["nav_page"] = "Recommendations"
                st.rerun()

    st.markdown("### Specifications")
    features = _value(product, "Features")
    specifications = product.get("specifications")
    if isinstance(specifications, dict) and specifications:
        st.json(specifications)
    spec_items = [s.strip() for s in features.replace(";", ",").split(",") if s.strip()] if features != "Not specified" else []
    if spec_items:
        st.write(" | ".join(spec_items))
    else:
        st.info("Specifications are not specified in the available dataset.")

    st.markdown("### Features")
    if features != "Not specified":
        for item in spec_items:
            st.write(f"- {item}")
    else:
        st.info("Features are not specified in the available dataset.")

    st.markdown("### Available product information")
    info = {
        "Product ID": _value(product, "Product ID"),
        "Product Name": _value(product, "Product Name"),
        "Brand": _value(product, "Brand"),
        "Category": _value(product, "Category"),
        "Price": format_price(product.get("Price"), str(product.get("currency", "INR"))),
        "Availability": _value(product, "Availability"),
        "Description": _value(product, "Description"),
        "Features/Specifications": features,
        "Source": _value(product, "source", "Sample dataset"),
        "Image URL": _value(product, "Product Image URL", "Not specified"),
        "Product URL": product_url or "Not specified",
        "Dataset source": _value(product, "source"),
        "Dataset license": _value(product, "source_license"),
    }
    if product.get("Rating") not in (None, "") and str(product.get("Rating")).lower() != "nan":
        info["Rating"] = f"{product.get('Rating')}/5"
    if product.get("Review Count") not in (None, "") and str(product.get("Review Count")).lower() != "nan":
        info["Review count"] = product.get("Review Count")
    source_url = _value(product, "source_url", "")
    if source_url:
        info["Dataset source URL"] = source_url
    st.table(pd.DataFrame([{"Field": k, "Value": v} for k, v in info.items()]))

    st.markdown("### Why should you choose this product?")
    if st.button("Generate AI explanation", type="primary"):
        with st.spinner("Generating grounded explanation..."):
            prompt = (
                f"Explain why someone might choose this product, based only on available data. "
                f"Product: {product}. "
                "Mention advantages, disadvantages/trade-offs, and who it is suitable for. "
                "If information is missing, say it is not specified in the dataset."
            )
            try:
                explanation = engine.llm.generate_recommendation_response(
                    query=prompt,
                    requirements={"intent": "product_details"},
                    products=[product],
                )
            except Exception as exc:
                explanation = f"Could not generate explanation: {exc}"
        st.write(explanation)
    else:
        st.caption("Click the button to generate an AI explanation grounded in this product's available data.")

    st.markdown("### Discover Similar Products")
    st.caption("Top alternatives ranked by description similarity, category/brand overlap, and comparable listed prices.")
    try:
        sim = engine.find_similar_products(str(product.get("Product ID")), top_k=5)
        similar_products = sim.get("products", [])
        if similar_products:
            for i, p in enumerate(similar_products, 1):
                render_product_card(p, key_prefix=f"details_sim_{i}")
        else:
            st.info("No similar products found in the loaded catalog.")
    except Exception as exc:
        st.warning(f"Could not load similar products: {exc}")
