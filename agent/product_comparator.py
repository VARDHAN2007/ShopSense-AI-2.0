"""Product comparison utilities.

Compares up to 3 products side-by-side and uses only fields present in the
selected product records.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


COMPARISON_FIELDS = [
    "Product ID",
    "Product Name",
    "Category",
    "Brand",
    "Price",
    "currency",
    "Features",
    "Description",
    "Availability",
]


def _currency_code(product: Dict[str, Any]) -> str:
    currency = str(product.get("currency") or "").strip().upper()
    return "INR" if currency in {"RS", "RS.", "₹", "RUPEE", "RUPEES"} else currency


def _has_rating(product: Dict[str, Any]) -> bool:
    try:
        return pd.notna(pd.to_numeric(product.get("Rating"), errors="coerce"))
    except (TypeError, ValueError):
        return False


def _comparable_prices(products: List[Dict[str, Any]]) -> bool:
    currencies = {_currency_code(product) for product in products}
    if len(currencies) != 1 or not next(iter(currencies), ""):
        return False
    return all(pd.notna(pd.to_numeric(product.get("Price"), errors="coerce")) for product in products)


def _value_score(product: Dict[str, Any], products: List[Dict[str, Any]]) -> float:
    prices = [float(pd.to_numeric(item.get("Price"), errors="coerce")) for item in products]
    price = float(pd.to_numeric(product.get("Price"), errors="coerce"))
    price_score = 1.0 if max(prices) == min(prices) else 1.0 - (
        (price - min(prices)) / (max(prices) - min(prices))
    )
    information_coverage = (
        int(bool(str(product.get("Features") or "").strip()))
        + int(bool(str(product.get("Description") or "").strip()))
    ) / 2
    rating = pd.to_numeric(product.get("Rating"), errors="coerce")
    if pd.notna(rating):
        return 0.55 * (float(rating) / 5.0) + 0.25 * price_score + 0.20 * information_coverage
    return 0.60 * information_coverage + 0.40 * price_score


def compare_products(products: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare up to 3 products and return structured comparison info."""
    selected = [p for p in (products or []) if p][:3]
    if not selected:
        return {
            "products": [],
            "table": [],
            "best_value": None,
            "summary": "Select at least one product to compare.",
        }

    has_ratings = any(_has_rating(product) for product in selected)
    prices_comparable = _comparable_prices(selected)
    categories = {
        str(product.get("Category") or "").strip().casefold()
        for product in selected
    }
    categories_comparable = len(categories) == 1 and bool(next(iter(categories), ""))
    comparison_fields = COMPARISON_FIELDS + (["Rating"] if has_ratings else [])
    if any(p.get("Review Count") not in (None, "") and str(p.get("Review Count")).lower() != "nan" for p in selected):
        comparison_fields.append("Review Count")
    table_rows = []
    for field in comparison_fields:
        row = {"Attribute": field}
        for p in selected:
            label = str(p.get("Product Name") or p.get("Product ID") or "Product")
            value = (_currency_code(p) or "Not provided") if field == "currency" else p.get(field, "")
            row[label] = value
        table_rows.append(row)

    value_candidates = [
        product for product in selected
        if _has_rating(product)
        or bool(str(product.get("Features") or "").strip())
        or bool(str(product.get("Description") or "").strip())
    ]
    value_candidate_ids = {id(product) for product in value_candidates}
    if prices_comparable and categories_comparable and value_candidates:
        value_row = {"Attribute": "Relative value score"}
        for product in selected:
            label = str(product.get("Product Name") or product.get("Product ID") or "Product")
            value_row[label] = (
                round(_value_score(product, selected), 3)
                if id(product) in value_candidate_ids
                else "Insufficient rating/specification data"
            )
        table_rows.append(value_row)

    summary_lines = [f"Compared {len(selected)} product(s) from the loaded catalog."]
    if prices_comparable and categories_comparable and value_candidates:
        best = max(value_candidates, key=lambda product: _value_score(product, selected))
        summary_lines.append(
            f"Best value-for-money within the selected category (available ratings, relative listed price, and feature/description coverage): "
            f"{best.get('Product Name')}."
        )
    elif prices_comparable:
        best = None
        if not categories_comparable:
            summary_lines.append("Value ranking is unavailable because products are from different or unspecified categories.")
        else:
            summary_lines.append("Value ranking is unavailable because ratings or feature/description details are missing.")
    else:
        best = None
        summary_lines.append("Price ranking is unavailable because prices or a shared currency are missing.")
    if len(selected) > 1:
        if prices_comparable:
            cheapest = min(selected, key=lambda p: float(p["Price"]))
            summary_lines.append(f"Lowest price: {cheapest.get('Product Name')}.")
        rated = [
            product for product in selected if _has_rating(product)
        ]
        if rated:
            highest_rated = max(rated, key=lambda p: float(p["Rating"]))
            summary_lines.append(
                f"Highest rating: {highest_rated.get('Product Name')} ({highest_rated.get('Rating')}/5)."
            )

    return {
        "products": selected,
        "table": table_rows,
        "best_value": best,
        "price_comparable": prices_comparable,
        "summary": " ".join(summary_lines),
    }


def comparison_dataframe(products: List[Dict[str, Any]]) -> pd.DataFrame:
    result = compare_products(products)
    rows = result.get("table", [])
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)
