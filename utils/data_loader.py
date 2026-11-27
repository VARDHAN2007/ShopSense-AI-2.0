"""Utilities for loading and validating the sample product dataset.

The dataset in this project is a static sample CSV used for demonstration.
Prices, ratings, and availability are sample values and should not be treated
as real-time market information.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


REQUIRED_COLUMNS = [
    "Product ID",
    "Product Name",
    "Category",
    "Brand",
    "Price",
    "Rating",
    "Description",
    "Features",
    "Availability",
    "Product Image URL",
]


class DataLoadError(Exception):
    """Raised when the product dataset cannot be loaded or validated."""


def get_project_root() -> Path:
    """Return the project root directory (folder containing app.py)."""
    return Path(__file__).resolve().parents[1]


def resolve_data_path(data_path: Optional[str] = None) -> Path:
    """Resolve dataset path from an explicit path, env-style relative path, or default."""
    root = get_project_root()
    if data_path:
        path = Path(data_path)
        if not path.is_absolute():
            path = root / path
        return path
    return root / "data" / "products.csv"


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Product ID"] = df["Product ID"].astype(str).str.strip()
    df["Product Name"] = df["Product Name"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Brand"] = df["Brand"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Features"] = df["Features"].astype(str).str.strip()
    df["Availability"] = df["Availability"].astype(str).str.strip()
    df["Product Image URL"] = df["Product Image URL"].astype(str).str.strip()

    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    # Fill missing optional-ish text values safely.
    for col in ["Description", "Features", "Availability", "Product Image URL"]:
        df[col] = df[col].fillna("").replace("nan", "")

    # Drop rows with unusable core fields.
    df = df.dropna(subset=["Product ID", "Product Name", "Category", "Brand", "Price", "Rating"])
    df = df[df["Product ID"] != ""]

    # Clamp ratings to a sensible range for sample data.
    df["Rating"] = df["Rating"].clip(lower=0.0, upper=5.0)
    df["Price"] = df["Price"].clip(lower=0.0)
    return df


def validate_products_df(df: pd.DataFrame) -> None:
    """Validate required columns and basic dataset integrity."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataLoadError(f"Dataset is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise DataLoadError("Dataset is empty. Please provide sample products in data/products.csv.")


def load_products(data_path: Optional[str] = None) -> pd.DataFrame:
    """Load and validate the products dataset."""
    path = resolve_data_path(data_path)
    if not path.exists():
        raise DataLoadError(
            f"Product dataset not found at '{path}'. "
            "Ensure data/products.csv exists in the project."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive
        raise DataLoadError(f"Failed to read dataset '{path}': {exc}") from exc

    validate_products_df(df)
    df = _coerce_types(df)
    validate_products_df(df)
    df = df.reset_index(drop=True)
    return df


def get_product_by_id(df: pd.DataFrame, product_id: str) -> Optional[pd.Series]:
    """Return a single product row by Product ID, or None if not found."""
    if df.empty or "Product ID" not in df.columns:
        return None
    match = df[df["Product ID"].astype(str) == str(product_id)]
    if match.empty:
        return None
    return match.iloc[0]


def get_categories(df: pd.DataFrame) -> list[str]:
    if df.empty or "Category" not in df.columns:
        return []
    return sorted([c for c in df["Category"].dropna().unique().tolist() if str(c).strip()])


def get_brands(df: pd.DataFrame, category: Optional[str] = None) -> list[str]:
    if df.empty:
        return []
    scoped = df
    if category and "Category" in df.columns:
        scoped = df[df["Category"].str.lower() == str(category).lower()]
    if "Brand" not in scoped.columns:
        return []
    return sorted([b for b in scoped["Brand"].dropna().unique().tolist() if str(b).strip()])


def get_price_bounds(df: pd.DataFrame) -> tuple[float, float]:
    if df.empty or "Price" not in df.columns:
        return 0.0, 0.0
    prices = pd.to_numeric(df["Price"], errors="coerce").dropna()
    if prices.empty:
        return 0.0, 0.0
    return float(prices.min()), float(prices.max())


def build_product_text(row: pd.Series) -> str:
    """Build the product-name/brand/category/description/specifications embedding text."""
    specifications = row.get("specifications", "")
    if isinstance(specifications, dict):
        specifications = " ".join(
            f"{key} {value}" for key, value in specifications.items()
        )
    parts: Iterable[str] = [
        str(row.get("Product Name", "")),
        str(row.get("Brand", "")),
        str(row.get("Category", "")),
        str(row.get("Description", "")),
        str(row.get("Features", "")),
        str(specifications),
    ]
    return " | ".join([p.strip() for p in parts if p and p.strip() and p.strip().lower() != "nan"]).strip()


def dataframe_to_records(df: pd.DataFrame) -> list[dict]:
    """Convert products dataframe to plain dict records for UI/LLM use."""
    return df.fillna("").to_dict(orient="records")
