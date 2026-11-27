"""Natural-language query understanding and requirement extraction.

This module extracts structured shopping requirements (budget, category, brand,
and desired features) from a user's query using lightweight heuristics so the
system works even when no LLM API key is configured.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd


CATEGORY_KEYWORDS = {
    "Smartphones": ["smartphone", "smart phone", "phone", "mobile", "android phone", "iphone"],
    "Laptops": ["laptop", "notebook", "macbook", "chromebook", "ultrabook"],
    "Headphones": ["headphone", "headphones", "earphone", "earphones", "earbud", "earbuds", "headset"],
    "Smartwatches": ["smartwatch", "smart watch", "watch", "fitness watch", "tracker watch"],
    "Gaming accessories": ["gaming accessory", "gaming accessories", "mouse", "gamepad", "controller", "gaming headset", "gaming keyboard", "dock"],
    "Speakers": ["speaker", "speakers", "soundbar", "bluetooth speaker", "party speaker"],
    "Keyboards": ["keyboard", "keyboards", "mechanical keyboard", "typing keyboard"],
    "Monitors": ["monitor", "monitors", "display", "screen"],
}


FEATURE_HINTS = [
    "good bass",
    "deep bass",
    "extra bass",
    "noise cancellation",
    "anc",
    "long battery life",
    "battery backup",
    "fast charging",
    "wireless charging",
    "lightweight",
    "portable",
    "gaming",
    "rgb",
    "mechanical",
    "oled",
    "amoled",
    "high refresh rate",
    "144hz",
    "165hz",
    "camera",
    "waterproof",
    "ip67",
    "bluetooth",
    "wifi",
    "gps",
    "comfortable",
    "mic",
    "microphone",
    "programming",
    "camera",
    "battery",
]


def _parse_amount(token: str) -> Optional[float]:
    if token is None:
        return None
    cleaned = token.lower().replace("₹", "").replace("rs.", "").replace("rs", "").replace(",", "").strip()
    cleaned = cleaned.replace("k", "000") if cleaned.endswith("k") and cleaned[:-1].replace(".", "", 1).isdigit() else cleaned
    # handle values like 2.5k converted above? 2.5000 not right; better explicit
    m_k = re.match(r"^\s*(\d+(?:\.\d+)?)\s*k\s*$", token.lower().replace("₹", "").replace("rs", "").replace(",", ""))
    if m_k:
        try:
            return float(m_k.group(1)) * 1000.0
        except ValueError:
            return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_budget(query: str) -> Dict[str, Optional[float]]:
    """Extract min/max budget hints from a natural-language query."""
    q = (query or "").lower()
    min_budget: Optional[float] = None
    max_budget: Optional[float] = None

    # between X and Y
    between = re.search(r"between\s*[₹rs\.]*\s*(\d[\d,\.]*k?)\s*(?:and|to|-)\s*[₹rs\.]*\s*(\d[\d,\.]*k?)", q)
    if between:
        a = _parse_amount(between.group(1))
        b = _parse_amount(between.group(2))
        if a is not None and b is not None:
            min_budget, max_budget = (min(a, b), max(a, b))
            return {"min_budget": min_budget, "max_budget": max_budget}

    # under/below/less than/within/up to X
    under = re.search(r"(?:under|below|less than|within|upto|up to|budget of|max(?:imum)?(?: budget)?(?: of)?|for)\s*[₹rs\.]*\s*(\d[\d,\.]*k?)", q)
    if under:
        max_budget = _parse_amount(under.group(1))

    # above/over/more than/minimum X
    over = re.search(r"(?:above|over|more than|at least|min(?:imum)?(?: budget)?(?: of)?|starting from|from)\s*[₹rs\.]*\s*(\d[\d,\.]*k?)", q)
    if over:
        min_budget = _parse_amount(over.group(1))

    # plain currency amount often implies a max budget in shopping queries (e.g. "headphones ₹2000")
    if max_budget is None and min_budget is None:
        amt = re.search(r"[₹]\s*(\d[\d,\.]*k?)", q)
        if amt:
            max_budget = _parse_amount(amt.group(1))

    if min_budget is not None and max_budget is not None and min_budget > max_budget:
        min_budget, max_budget = max_budget, min_budget

    return {"min_budget": min_budget, "max_budget": max_budget}


def extract_category(query: str, known_categories: Optional[List[str]] = None) -> Optional[str]:
    q = (query or "").lower()
    candidates = known_categories or list(CATEGORY_KEYWORDS.keys())

    # Prefer specific multi-word/longer keywords first to avoid substring collisions
    # (e.g. "phone" inside "headphones").
    keyword_hits: list[tuple[int, str]] = []
    for category, keywords in CATEGORY_KEYWORDS.items():
        if known_categories and category not in known_categories:
            continue
        for kw in keywords:
            kw_l = kw.lower()
            pattern = rf"\b{re.escape(kw_l)}\b"
            if re.search(pattern, q):
                keyword_hits.append((len(kw_l), category))

    if keyword_hits:
        # Longest keyword match wins; deterministic tie-break by category name.
        keyword_hits.sort(key=lambda x: (-x[0], x[1]))
        return keyword_hits[0][1]

    # Fallback: direct category name mention
    for category in candidates:
        cat_l = str(category).lower()
        if re.search(rf"\b{re.escape(cat_l)}\b", q):
            return category
    return None


def extract_brand(query: str, known_brands: Optional[List[str]] = None) -> Optional[str]:
    if not known_brands:
        return None
    q = (query or "").lower()
    # Prefer longer brand names first to avoid partial collisions.
    for brand in sorted(known_brands, key=lambda b: len(str(b)), reverse=True):
        b = str(brand).strip().lower()
        if not b:
            continue
        pattern = rf"\b{re.escape(b)}\b"
        if not re.search(pattern, q):
            continue

        # Avoid common false positive: "noise" brand vs "noise cancellation".
        if b == "noise" and re.search(r"\bnoise\s+cancell?ation\b|\bnoise\s+cancelling\b|\bactive\s+noise\b", q):
            # Only treat as brand if explicitly indicated as brand/product context.
            if not re.search(r"\bbrand\s+noise\b|\bby\s+noise\b|\bnoise\s+brand\b", q):
                continue

        return str(brand)
    return None


def extract_features(query: str) -> List[str]:
    q = (query or "").lower()
    found: List[str] = []
    for hint in FEATURE_HINTS:
        if hint in q and hint not in found:
            found.append(hint)

    # Capture simple descriptive phrases after "with" (e.g. "with good bass and long battery life")
    m = re.search(r"with\s+(.+)$", q)
    if m:
        tail = m.group(1)
        # split on commas/and
        parts = re.split(r",|\band\b|/|\+", tail)
        for part in parts:
            phrase = re.sub(r"[^a-z0-9\s-]", " ", part).strip()
            phrase = re.sub(r"\s+", " ", phrase)
            if 3 <= len(phrase) <= 40 and phrase not in found:
                # avoid budget fragments
                if not re.search(r"\b(under|below|above|over|rupees|rs|inr)\b", phrase) and not re.fullmatch(r"\d+", phrase):
                    found.append(phrase)

    # Deduplicate while preserving order
    deduped = []
    seen = set()
    for f in found:
        key = f.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(f)
    return deduped[:10]


def process_query(query: str, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Return structured requirements extracted from a user query."""
    query = (query or "").strip()
    known_categories = sorted(df["Category"].dropna().unique().tolist()) if df is not None and "Category" in df.columns else None
    known_brands = sorted(df["Brand"].dropna().unique().tolist()) if df is not None and "Brand" in df.columns else None

    budget = extract_budget(query)
    category = extract_category(query, known_categories=known_categories)
    brand = extract_brand(query, known_brands=known_brands)
    features = extract_features(query)
    rating_match = re.search(
        r"(?:at least|minimum(?:\s+rating)?|min\.?(?:\s+rating)?|rating(?:\s+of)?(?:\s+at\s+least)?)"
        r"\s*(?:of\s*)?(\d(?:\.\d+)?)\s*(?:/5|stars?)?",
        query,
        flags=re.IGNORECASE,
    )
    min_rating = float(rating_match.group(1)) if rating_match else None
    if min_rating is not None and not 0 <= min_rating <= 5:
        min_rating = None

    # Lightweight intent hints for UI/conversation
    intent = "recommendation"
    ql = query.lower()
    if any(w in ql for w in ["compare", "difference", "vs", "versus"]):
        intent = "compare"
    elif any(w in ql for w in ["similar", "like this", "alternative"]):
        intent = "similar"

    return {
        "original_query": query,
        "intent": intent,
        "min_budget": budget.get("min_budget"),
        "max_budget": budget.get("max_budget"),
        "category": category,
        "brand": brand,
        "features": features,
        "min_rating": min_rating,
    }


def merge_requirements(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge follow-up requirements into existing session preferences."""
    merged = dict(base or {})
    for key, value in (updates or {}).items():
        if value in (None, "", [], {}):
            continue
        if key == "features":
            existing = merged.get("features") or []
            combined = []
            seen = set()
            for item in list(existing) + list(value):
                k = str(item).lower()
                if k not in seen:
                    seen.add(k)
                    combined.append(item)
            merged[key] = combined
        else:
            merged[key] = value
    if updates.get("original_query"):
        merged["original_query"] = updates["original_query"]
    return merged
