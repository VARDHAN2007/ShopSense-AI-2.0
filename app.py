"""ShopSense AI 2.0 - Streamlit app entrypoint.

Run with: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from utils.app_state import get_engine
from utils.config import APP_NAME, APP_SUBTITLE, APP_VERSION
from utils.data_loader import DataLoadError
from utils.ui import init_ui_state, inject_theme_css

from views import analytics, assistant, comparison, data_management, home, product_details, products, recommendations, wishlist

load_dotenv()

NAV_ITEMS = [
    {"label": "Home", "icon": "🏠", "render": home.render},
    {"label": "Products", "icon": "🛍️", "render": products.render},
    {"label": "Recommendations", "icon": "✨", "render": recommendations.render},
    {"label": "AI Assistant", "icon": "🤖", "render": assistant.render},
    {"label": "Comparison", "icon": "⚖️", "render": comparison.render},
    {"label": "Product Details", "icon": "📦", "render": product_details.render},
    {"label": "Wishlist", "icon": "❤️", "render": wishlist.render},
    {"label": "Analytics", "icon": "📊", "render": analytics.render},
]
PAGES = {item["label"]: item["render"] for item in NAV_ITEMS}
PAGE_ICONS = {item["label"]: item["icon"] for item in NAV_ITEMS}


def _reset_session() -> None:
    defaults = {
        "preferences": {},
        "chat_messages": [],
        "last_recommendations": [],
        "last_explanation": "",
        "last_query": "",
        "last_value_analysis": {},
        "last_query_error": None,
        "compare_selection": [],
        "wishlist": [],
        "recently_viewed": [],
        "search_history": [],
        "selected_product_id": None,
        "pending_chat_query": "",
    }
    for key, value in defaults.items():
        st.session_state[key] = value
    for key in (
        "rec_pref_category",
        "rec_pref_brand",
        "rec_pref_rating",
        "rec_pref_min_budget",
        "rec_pref_max_budget",
        "clear_rec_preferences_pending",
    ):
        st.session_state.pop(key, None)


def render_top_header(engine, engine_error) -> str:
    current = st.session_state.get("nav_page", "Home")
    if current not in PAGES:
        current = "Home"
        st.session_state["nav_page"] = current

    st.markdown(
        f"""
        <div class="ss-topbar">
          <div class="ss-topbar-brand">
            <div class="ss-brand-mark">🛍️</div>
            <div>
              <div class="ss-brand-name">{APP_NAME}</div>
              <div class="ss-brand-sub">{APP_SUBTITLE}</div>
            </div>
          </div>
          <div class="ss-topbar-meta">v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="ss-nav-anchor"></div>', unsafe_allow_html=True)
    nav_cols = st.columns(len(NAV_ITEMS), gap="small")
    for col, item in zip(nav_cols, NAV_ITEMS):
        label = item["label"]
        is_active = label == current
        button_label = f"{item['icon']} {label}"
        with col:
            if st.button(
                button_label,
                key=f"top_nav_{label}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                if st.session_state.get("nav_page") != label:
                    st.session_state["nav_page"] = label
                    st.rerun()

    with st.expander("Session & system status", expanded=False):
        info_col, status_col, action_col = st.columns([1.3, 1.3, 0.8], gap="medium")
        with info_col:
            dark_mode = st.toggle(
                "Dark mode",
                value=st.session_state.get("theme_mode", "dark") == "dark",
                key="theme_toggle_top",
            )
            st.session_state["theme_mode"] = "dark" if dark_mode else "light"
            prefs = st.session_state.get("preferences", {})
            if prefs:
                st.caption("Saved preferences")
                st.json({k: v for k, v in prefs.items() if v not in (None, "", [], {})})
            else:
                st.caption("No saved preferences yet.")
        with status_col:
            st.caption(
                f"Wishlist: {len(st.session_state.get('wishlist', []))} • "
                f"Compare: {len(st.session_state.get('compare_selection', []))}"
            )
            if engine_error:
                st.error(engine_error)
            elif engine is not None:
                st.success(f"Catalog loaded: {len(engine.df)} products")
                llm_status = engine.llm.status()
                if llm_status.get("configured"):
                    st.info(f"LLM: {llm_status.get('provider')} ({llm_status.get('model')})")
                else:
                    st.warning("LLM not configured. Using grounded fallback responses.")
                vs_meta = engine.vector_store.get("metadata", {}) if engine.vector_store else {}
                if vs_meta:
                    st.caption(
                        f"Vector index: {vs_meta.get('backend', 'unknown')} • "
                        f"cached={engine.vector_store.get('loaded_from_cache', False)}"
                    )
            if engine is not None:
                if engine.using_sample_data:
                    st.caption("Sample demo catalog is active; import a dataset to use its products.")
                else:
                    st.caption(f"Imported dataset catalog: {len(engine.df)} products.")
        if engine is not None:
            data_management.render_admin_section(engine)
        with action_col:
            if st.button("Clear session", use_container_width=True, key="clear_session_top"):
                _reset_session()
                st.rerun()

    st.markdown("<div class='ss-nav-spacer'></div>", unsafe_allow_html=True)
    return st.session_state.get("nav_page", "Home")


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} {APP_VERSION}",
        page_icon="🛍️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    init_ui_state()
    inject_theme_css()

    engine = None
    engine_error = None
    try:
        engine = get_engine()
    except DataLoadError as exc:
        engine_error = f"Dataset error: {exc}"
    except Exception as exc:
        engine_error = f"Initialization error: {exc}"

    page = render_top_header(engine, engine_error)
    renderer = PAGES.get(page, home.render)
    renderer(engine, engine_error)


if __name__ == "__main__":
    main()
