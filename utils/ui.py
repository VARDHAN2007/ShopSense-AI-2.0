"""Shared UI helpers for ShopSense AI."""

from __future__ import annotations

import html
from typing import Any, Dict, Iterable, List

import streamlit as st

from utils.config import CATEGORY_ICONS, THEMES


def init_ui_state() -> None:
    defaults = {
        "theme_mode": "dark",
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
        "nav_page": "Home",
        "pending_chat_query": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_theme() -> Dict[str, str]:
    mode = st.session_state.get("theme_mode", "dark")
    return THEMES.get(mode, THEMES["dark"])


def inject_theme_css() -> None:
    t = get_theme()
    css = f"""
    <style>
    :root {{
      --bg: {t['bg']};
      --bg-soft: {t['bg_soft']};
      --card: {t['card']};
      --card-glass: {t['card_glass']};
      --text: {t['text']};
      --muted: {t['muted']};
      --border: {t['border']};
      --primary: {t['primary']};
      --secondary: {t['secondary']};
      --accent: {t['accent']};
      --success: {t['success']};
      --warning: {t['warning']};
      --shadow: {t['shadow']};
      --gradient: {t['gradient']};
      --hero-gradient: {t['hero_gradient']};
      --input-bg: {t['input_bg']};
      --content-max: 1400px;
    }}
    *, *::before, *::after {{
      box-sizing: border-box;
    }}

    /* Base layout: natural top-to-bottom scroll, no page-level horizontal scroll */
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
      background: var(--bg);
      color: var(--text);
      max-width: 100%;
      overflow-x: hidden;
      overflow-y: auto;
    }}
    [data-testid="stAppViewContainer"] > .main {{
      width: 100%;
      max-width: 100%;
      overflow: visible;
    }}
    [data-testid="stHeader"] {{
      background: transparent;
    }}
    [data-testid="stSidebar"],
    [data-testid="stSidebarNav"],
    [data-testid="stSidebarNavItems"],
    [data-testid="collapsedControl"] {{
      display: none !important;
    }}

    /* Main content container: visible header, balanced width, responsive margins */
    .block-container {{
      width: 100%;
      max-width: var(--content-max);
      padding-top: 4.25rem;
      padding-bottom: 2.5rem;
      padding-left: 1.25rem;
      padding-right: 1.25rem;
      margin-left: auto;
      margin-right: auto;
    }}

    /* Header */
    .ss-topbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      width: 100%;
      max-width: 100%;
      padding: 1.15rem 1.35rem;
      margin: 0 0 0.85rem 0;
      background: var(--hero-gradient);
      border: 1px solid var(--border);
      border-radius: 20px;
      box-shadow: var(--shadow);
      overflow: visible;
    }}
    .ss-topbar-brand {{
      display: flex;
      align-items: center;
      gap: 0.9rem;
      min-width: 0;
      flex: 1 1 auto;
    }}
    .ss-brand-mark {{
      width: 46px;
      height: 46px;
      flex: 0 0 46px;
      border-radius: 14px;
      display: grid;
      place-items: center;
      font-size: 1.35rem;
      background: linear-gradient(135deg, var(--primary), var(--accent));
      box-shadow: var(--shadow);
    }}
    .ss-brand-name {{
      font-size: clamp(1.45rem, 2vw, 2rem);
      font-weight: 800;
      color: var(--text);
      line-height: 1.15;
      margin: 0;
      overflow-wrap: anywhere;
    }}
    .ss-brand-sub {{
      color: var(--muted);
      font-size: 0.95rem;
      line-height: 1.35;
      margin-top: 0.2rem;
      overflow-wrap: anywhere;
    }}
    .ss-topbar-meta {{
      color: var(--secondary);
      font-weight: 700;
      font-size: 0.85rem;
      padding: 0.4rem 0.8rem;
      border-radius: 999px;
      background: rgba(59,130,246,.12);
      border: 1px solid rgba(59,130,246,.25);
      white-space: nowrap;
      align-self: center;
      flex: 0 0 auto;
    }}

    /* Navigation: one horizontal row on desktop, horizontal scroll on narrow screens */
    .ss-nav-anchor {{
      display: block;
      height: 0;
      margin: 0;
    }}
    .ss-nav-spacer {{
      height: 0.75rem;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) {{
      display: flex !important;
      flex-wrap: nowrap !important;
      flex: 0 1 100% !important;
      overflow-x: auto !important;
      overflow-y: hidden !important;
      overscroll-behavior-inline: contain;
      contain: inline-size;
      max-width: 100%;
      width: 100%;
      min-width: 0;
      gap: 0.5rem !important;
      align-items: stretch !important;
      width: 100%;
      padding: 0.15rem 0 0.5rem 0;
      margin: 0 0 0.25rem 0;
      scrollbar-width: thin;
      -webkit-overflow-scrolling: touch;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) > div[data-testid="stColumn"] {{
      flex: 0 0 auto !important;
      width: auto !important;
      min-width: fit-content !important;
      max-width: none !important;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton,
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button {{
      width: auto !important;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button {{
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--bg-soft);
      color: var(--text);
      font-weight: 600;
      font-size: 0.88rem;
      min-height: 2.75rem;
      padding: 0.5rem 0.95rem;
      white-space: nowrap;
      transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease, filter .18s ease;
      box-shadow: none;
      margin: 0;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button:hover {{
      border-color: rgba(124,58,237,.45);
      color: var(--text);
      transform: translateY(-1px);
      box-shadow: 0 6px 18px rgba(59,130,246,.12);
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button[kind="primary"] {{
      background: linear-gradient(135deg, #3b82f6 0%, #7c3aed 100%) !important;
      color: #fff !important;
      border: 1px solid rgba(124,58,237,.35) !important;
      box-shadow: 0 8px 24px rgba(59,130,246,.28);
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button[kind="primary"]:hover {{
      color: #fff !important;
      filter: brightness(1.04);
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"]) [class*="st-key-top_nav_"] .stButton > button p {{
      margin: 0;
      font-size: inherit;
      font-weight: inherit;
      line-height: 1.2;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"])::-webkit-scrollbar {{
      height: 6px;
    }}
    div[data-testid="stHorizontalBlock"]:has([class*="st-key-top_nav_"])::-webkit-scrollbar-thumb {{
      background: var(--border);
      border-radius: 999px;
    }}

    /* Default controls/content */
    .stButton > button {{
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--bg-soft);
      color: var(--text);
      font-weight: 600;
      min-height: 2.75rem;
      transition: border-color .15s ease, transform .15s ease;
    }}
    .stButton > button:hover {{
      border-color: rgba(59,130,246,.55);
      transform: translateY(-1px);
      color: var(--text);
    }}
    .stButton > button[kind="primary"] {{
      background: linear-gradient(135deg, var(--primary), var(--accent));
      color: white;
      border: none;
      box-shadow: 0 8px 24px rgba(59,130,246,.25);
    }}
    .stButton > button[kind="primary"]:hover {{
      color: white;
      filter: brightness(1.03);
    }}
    .ss-hero {{
      background: var(--hero-gradient);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 2rem;
      box-shadow: var(--shadow);
      margin: 0 0 1rem 0;
    }}
    .ss-hero h1 {{
      margin: 0;
      font-size: clamp(1.8rem, 3vw, 2.4rem);
      line-height: 1.15;
      color: var(--text);
    }}
    .ss-hero p {{
      margin: .65rem 0 0;
      color: var(--muted);
      font-size: 1.02rem;
    }}
    .ss-badge {{
      display: inline-block;
      padding: .2rem .65rem;
      border-radius: 999px;
      background: rgba(59,130,246,.15);
      color: var(--secondary);
      font-size: .78rem;
      margin-right: .35rem;
      border: 1px solid rgba(59,130,246,.25);
    }}
    .ss-card {{
      background: var(--card-glass);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 1rem;
      box-shadow: var(--shadow);
      backdrop-filter: blur(8px);
      transition: transform .15s ease, border-color .15s ease;
    }}
    .ss-card:hover {{
      transform: translateY(-2px);
      border-color: rgba(59,130,246,.45);
    }}
    .ss-muted {{ color: var(--muted); }}
    .ss-price {{ color: var(--secondary); font-weight: 700; font-size: 1.1rem; }}
    .ss-kpi {{ font-size: 1.8rem; font-weight: 700; color: var(--text); }}
    .ss-kpi-label {{ color: var(--muted); font-size: .9rem; }}
    .ss-section-title {{
      font-size: 1.35rem;
      font-weight: 700;
      margin: .25rem 0 .75rem;
      color: var(--text);
    }}
    .stTextInput input, .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {{
      background: var(--input-bg) !important;
      color: var(--text) !important;
      border-color: var(--border) !important;
    }}
    div[data-testid="stMetric"] {{
      background: var(--card-glass);
      border: 1px solid var(--border);
      padding: .75rem;
      border-radius: 14px;
    }}
    div[data-testid="stVerticalBlock"] > div {{
      max-width: 100%;
    }}
    div[data-testid="stImage"] img {{
      border-radius: 12px;
      width: 100%;
      height: 220px;
      object-fit: contain;
    }}
    div[data-testid="stImage"] {{
      width: 100%;
      min-height: 220px;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .ss-footer {{ color: var(--muted); font-size: .85rem; margin-top: 1rem; }}
    .ss-pill {{
      display: inline-block;
      padding: .15rem .55rem;
      border-radius: 999px;
      font-size: .75rem;
      border: 1px solid var(--border);
      color: var(--muted);
      margin-right: .25rem;
    }}

    /* Responsive adjustments */
    @media (max-width: 1200px) {{
      .block-container {{
        max-width: 100%;
        padding-left: 1rem;
        padding-right: 1rem;
      }}
    }}
    @media (max-width: 900px) {{
      .block-container {{
        padding-top: 4rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
      }}
      .ss-topbar {{
        padding: 1rem;
        gap: 0.75rem;
      }}
      .ss-topbar-meta {{
        align-self: center;
      }}
      .ss-brand-name {{
        font-size: 1.45rem;
      }}
      .ss-hero {{
        padding: 1.5rem;
      }}
    }}
    @media (max-width: 600px) {{
      .block-container {{
        padding-left: 0.65rem;
        padding-right: 0.65rem;
      }}
      .ss-topbar {{
        padding: 0.75rem;
      }}
      .ss-brand-mark {{
        width: 40px;
        height: 40px;
        flex-basis: 40px;
        border-radius: 12px;
        font-size: 1.15rem;
      }}
      .ss-topbar-brand {{
        gap: 0.65rem;
      }}
      .ss-brand-name {{
        font-size: 1.18rem;
      }}
      .ss-brand-sub {{
        font-size: 0.78rem;
      }}
      .ss-topbar-meta {{
        font-size: 0.75rem;
        padding: 0.35rem 0.55rem;
      }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def format_price(value: Any, currency: str = "INR") -> str:
    try:
        amount = float(value)
    except Exception:
        return "Price unavailable" if value in (None, "") else str(value)
    if not amount == amount:
        return "Price unavailable"
    if not currency:
        return f"{amount:,.0f}" if amount.is_integer() else f"{amount:,.2f}"
    symbol = "₹" if currency.upper() in ("INR", "RS", "₹") else (currency + " ")
    return f"{symbol}{amount:,.0f}" if amount.is_integer() else f"{symbol}{amount:,.2f}"


def safe_image(url: str, caption: str = "") -> None:
    if (
        not url
        or str(url).strip().lower() in {"nan", "none", ""}
        or "placehold.co" in str(url).lower()
    ):
        st.caption("Image unavailable")
        return
    try:
        st.image(str(url), use_container_width=True)
        if caption:
            st.caption(caption)
    except Exception:
        st.caption("Image unavailable")


def product_badges(product: Dict[str, Any]) -> str:
    badges = []
    avail = str(product.get("Availability", "")).strip()
    if avail:
        badges.append(f"<span class='ss-badge'>{html.escape(avail)}</span>")
    cat = str(product.get("Category", "")).strip()
    if cat:
        badges.append(f"<span class='ss-badge'>{html.escape(CATEGORY_ICONS.get(cat, '🛍️'))} {html.escape(cat)}</span>")
    return "".join(badges)


def render_product_card(product: Dict[str, Any], key_prefix: str, show_actions: bool = True) -> None:
    pid = str(product.get("Product ID", ""))
    with st.container(border=True):
        img_col, body_col = st.columns([1, 2.2], gap="medium")
        with img_col:
            safe_image(str(product.get("Product Image URL", "")))
        with body_col:
            st.markdown(f"### {html.escape(str(product.get('Product Name', 'Unknown Product')))}")
            st.markdown(product_badges(product), unsafe_allow_html=True)
            st.markdown(
                f"<div class='ss-muted'>{html.escape(str(product.get('Brand','')))} • ID: {html.escape(pid)}</div>",
                unsafe_allow_html=True,
            )
            price = format_price(product.get("Price", 0), str(product.get("currency", "INR")))
            rating = product.get("Rating", "N/A")
            st.markdown(f"<div class='ss-price'>{price}</div>", unsafe_allow_html=True)
            original_price = product.get("original_price")
            if original_price not in ("", None) and str(original_price).lower() != "nan":
                st.caption(
                    f"Original price: {format_price(original_price, str(product.get('currency', 'INR')))}"
                )
            if rating not in ("", None, "N/A") and str(rating).lower() != "nan":
                st.caption(f"Rating: {rating}/5")
            desc = str(product.get("Description", "")).strip()
            if desc:
                st.write(desc)
            feats = str(product.get("Features", "")).strip()
            if feats:
                st.caption(f"Key specs/features: {feats}")
            reason = product.get("why_selected")
            if reason:
                st.caption(f"Why selected: {reason}")
            tradeoffs = product.get("potential_tradeoffs") or []
            if tradeoffs:
                st.caption("Potential trade-offs: " + " ".join(str(item) for item in tradeoffs))
            source = str(product.get("retailer") or product.get("source") or "Sample dataset").strip()
            license_name = str(product.get("source_license") or "").strip()
            st.caption(f"Source: {source}" + (f" · License: {license_name}" if license_name else ""))
            review_count = product.get("Review Count")
            if review_count not in ("", None) and str(review_count).lower() != "nan":
                st.caption(f"Reviews: {review_count}")
            product_url = str(product.get("Product URL") or "").strip()
            if product_url:
                st.link_button("View at retailer", product_url, use_container_width=True)
            if show_actions:
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    if st.button("Details", key=f"{key_prefix}_details_{pid}", use_container_width=True):
                        st.session_state["selected_product_id"] = pid
                        record_product_view(pid)
                        st.session_state["nav_page"] = "Product Details"
                        st.rerun()
                with c2:
                    in_cmp = pid in st.session_state.get("compare_selection", [])
                    label = "Remove Compare" if in_cmp else "Compare"
                    if st.button(label, key=f"{key_prefix}_cmp_{pid}", use_container_width=True):
                        toggle_compare(pid)
                        st.rerun()
                with c3:
                    in_wl = pid in st.session_state.get("wishlist", [])
                    label = "Wishlisted" if in_wl else "Wishlist"
                    if st.button(label, key=f"{key_prefix}_wl_{pid}", use_container_width=True):
                        toggle_wishlist(pid)
                        st.rerun()
                with c4:
                    if st.button("Similar", key=f"{key_prefix}_sim_{pid}", use_container_width=True):
                        st.session_state["similar_seed_product_id"] = pid
                        st.session_state["nav_page"] = "Recommendations"
                        st.rerun()


def record_product_view(pid: str) -> None:
    recent = [x for x in st.session_state.get("recently_viewed", []) if x != pid]
    recent.insert(0, pid)
    st.session_state["recently_viewed"] = recent[:10]


def toggle_compare(pid: str) -> None:
    current = list(st.session_state.get("compare_selection", []))
    if pid in current:
        current = [x for x in current if x != pid]
    else:
        if len(current) >= 3:
            st.warning("You can compare up to 3 products at a time.")
            return
        current.append(pid)
    st.session_state["compare_selection"] = current


def toggle_wishlist(pid: str) -> None:
    current = list(st.session_state.get("wishlist", []))
    if pid in current:
        current = [x for x in current if x != pid]
    else:
        current.append(pid)
    st.session_state["wishlist"] = current


def get_products_by_ids(engine, ids: Iterable[str]) -> List[Dict[str, Any]]:
    wanted = [str(x) for x in ids]
    return engine.get_products_by_ids(wanted)
