"""Thin service layer wrapping existing engine/data for UI."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def get_categories(df: pd.DataFrame) -> List[str]:
    if df is None or df.empty or "Category" not in df.columns:
        return []
    return sorted([str(c) for c in df["Category"].dropna().unique().tolist() if str(c).strip()])


def get_brands(df: pd.DataFrame) -> List[str]:
    if df is None or df.empty or "Brand" not in df.columns:
        return []
    return sorted([str(b) for b in df["Brand"].dropna().unique().tolist() if str(b).strip()])


def filter_products(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()
    out = df.copy()
    cat = filters.get("category")
    brand = filters.get("brand")
    min_price = filters.get("min_price")
    max_price = filters.get("max_price")
    min_rating = filters.get("min_rating")
    availability = filters.get("availability")
    search = str(filters.get("search") or "").strip().lower()

    if cat and cat != "All":
        out = out[out["Category"].astype(str).str.lower() == str(cat).lower()]
    if brand and brand != "All":
        out = out[out["Brand"].astype(str).str.lower() == str(brand).lower()]
    if min_price is not None:
        out = out[pd.to_numeric(out["Price"], errors="coerce") >= float(min_price)]
    if max_price is not None:
        out = out[pd.to_numeric(out["Price"], errors="coerce") <= float(max_price)]
    if min_rating is not None and float(min_rating) > 0 and "Rating" in out.columns:
        out = out[pd.to_numeric(out["Rating"], errors="coerce") >= float(min_rating)]
    if availability and availability != "All" and "Availability" in out.columns:
        out = out[out["Availability"].astype(str).str.lower() == str(availability).lower()]
    if search:
        mask = pd.Series(False, index=out.index)
        for col in ["Product Name", "Brand", "Category", "Description", "Features"]:
            if col in out.columns:
                mask = mask | out[col].astype(str).str.lower().str.contains(search, na=False)
        out = out[mask]
    return out


def sort_products(df: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy()
    if sort_by == "Price: Low to High":
        if "Price" in out.columns:
            out = out.sort_values(by="Price", ascending=True, na_position="last")
    elif sort_by == "Price: High to Low":
        if "Price" in out.columns:
            out = out.sort_values(by="Price", ascending=False, na_position="last")
    elif sort_by == "Highest Rating":
        if "Rating" in out.columns:
            sort_columns = ["Rating"] + (["Price"] if "Price" in out.columns else [])
            out = out.sort_values(
                by=sort_columns,
                ascending=[False] + ([True] if "Price" in out.columns else []),
                na_position="last",
            )
    elif sort_by == "Best Match":
        if "similarity_score" in out.columns:
            out = out.sort_values(by="similarity_score", ascending=False)
    # Newest Products only when dates are available - sample data has no dates; ignore.
    return out


def get_analytics(df: pd.DataFrame, session_state: Dict[str, Any]) -> Dict[str, Any]:
    total_products = int(len(df)) if df is not None else 0
    total_categories = int(df["Category"].nunique()) if df is not None and "Category" in df.columns else 0
    ratings = pd.to_numeric(df["Rating"], errors="coerce").dropna() if df is not None and "Rating" in df.columns else pd.Series(dtype=float)
    avg_rating = float(ratings.mean()) if not ratings.empty else None
    available_products = int((df["Availability"].astype(str).str.lower() == "in stock").sum()) if df is not None and "Availability" in df.columns else 0
    search_history = session_state.get("search_history", [])
    recent_searches = list(reversed(search_history[-10:]))
    # Most searched categories from search history/preferences snapshots
    cat_counts: Dict[str, int] = {}
    for item in search_history:
        cat = item.get("category")
        if cat and cat != "All":
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
    most_searched_categories = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    return {
        "total_products": total_products,
        "total_categories": total_categories,
        "avg_rating": avg_rating,
        "available_products": available_products,
        "recent_searches": recent_searches,
        "most_searched_categories": most_searched_categories,
    }
