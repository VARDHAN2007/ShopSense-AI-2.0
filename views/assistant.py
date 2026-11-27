"""AI shopping assistant page."""

from __future__ import annotations

import json

import streamlit as st

from agent.query_processor import merge_requirements, process_query
from utils.app_state import record_search
from utils.ui import render_product_card


SUGGESTED = [
    "I need a gaming laptop under ₹70000",
    "Which one has the best performance?",
    "Compare the top three",
    "Show alternatives under ₹60000",
    "Find wireless headphones with noise cancellation",
]


def render(engine, engine_error):
    st.markdown('<div class="ss-section-title">AI Shopping Assistant</div>', unsafe_allow_html=True)
    if engine_error or engine is None:
        st.error(engine_error or "The recommendation engine is unavailable.")
        return
    st.caption("Conversational recommendations grounded in the loaded product catalog. I won’t invent product specs or prices.")

    c1, c2 = st.columns([4, 1])
    with c2:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.rerun()

    st.write("Suggested questions:")
    cols = st.columns(len(SUGGESTED))
    for i, q in enumerate(SUGGESTED):
        with cols[i]:
            if st.button(q, key=f"suggest_{i}", use_container_width=True):
                st.session_state["pending_chat_query"] = q
                st.rerun()

    for msg in st.session_state.get("chat_messages", []):
        with st.chat_message(msg.get("role", "assistant")):
            st.markdown(msg.get("content", ""))
            products = msg.get("products") or []
            if products:
                with st.expander(f"Recommended products ({len(products)})", expanded=False):
                    for j, p in enumerate(products, 1):
                        render_product_card(p, key_prefix=f"chat_hist_{id(msg)}_{j}")

    pending = st.session_state.pop("pending_chat_query", "")
    prompt = st.chat_input("Ask for recommendations, comparisons, or alternatives...")
    user_text = (pending or prompt or "").strip()
    if not user_text:
        return

    record_search(user_text)
    st.session_state["chat_messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    prefs = st.session_state.get("preferences", {})
    extracted = process_query(user_text, engine.df)
    prefs = merge_requirements(prefs, {k: v for k, v in extracted.items() if k != "intent"})
    st.session_state["preferences"] = prefs

    result = {}
    with st.chat_message("assistant"):
        with st.spinner("Searching catalog and generating a grounded response..."):
            try:
                context = json.dumps({k: v for k, v in prefs.items() if v not in (None, "", [], {})}, ensure_ascii=False)
                result = engine.recommend(query=user_text, session_preferences=prefs, top_k=5, conversation_context=context)
                response_text = result.get("explanation", "")
                products = result.get("products", [])
                if result.get("query_understanding_error"):
                    st.warning(result["query_understanding_error"])
                if result.get("note"):
                    response_text = str(result["note"]) + "\n\n" + response_text
            except Exception as exc:
                response_text = f"I hit an error while processing that request: {exc}"
                products = []
        st.markdown(response_text)
        if products:
            for j, p in enumerate(products, 1):
                render_product_card(p, key_prefix=f"chat_new_{len(st.session_state.get('chat_messages', []))}_{j}")

    st.session_state["chat_messages"].append({"role": "assistant", "content": response_text, "products": products})
    st.session_state["last_value_analysis"] = result.get("value_analysis", {})
    st.session_state["last_query_error"] = result.get("query_understanding_error")
    if products:
        st.session_state["last_recommendations"] = products
        st.session_state["last_explanation"] = response_text
        st.session_state["last_query"] = user_text
