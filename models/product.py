"""Normalized product model for user-imported, attributed datasets."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class ProductValidationError(ValueError):
    """Raised when an imported product record is invalid."""


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return " ".join(str(value).strip().split())


def _find(record: Dict[str, Any], *aliases: str) -> Any:
    indexed = {_key(key): value for key, value in record.items()}
    for alias in aliases:
        value = indexed.get(_key(alias))
        if value not in (None, ""):
            return value
    return None


def _number(value: Any, field_name: str, *, integer: bool = False) -> Optional[float] | Optional[int]:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    else:
        text = str(value).strip().replace(",", "")
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            raise ProductValidationError(f"{field_name} must be a numeric value.")
        parsed = float(match.group())
    if not math.isfinite(parsed):
        raise ProductValidationError(f"{field_name} must be finite.")
    if parsed < 0:
        raise ProductValidationError(f"{field_name} cannot be negative.")
    if integer:
        if not parsed.is_integer():
            raise ProductValidationError(f"{field_name} must be a whole number.")
        return int(parsed)
    return parsed


def _normalize_category(value: Any) -> str:
    text = _clean(value)
    if not text:
        return "Uncategorized"
    parts = re.split(r"\s*[>|]\s*|\s*,\s*|\s*\|\s*", text)
    leaf = parts[-1].strip()
    leaf = re.sub(r"^[a-z]{2}:", "", leaf, flags=re.IGNORECASE)
    leaf = leaf.replace("_", " ").strip()
    return leaf.title() if leaf else "Uncategorized"


def _normalize_brand(value: Any) -> str:
    brand = _clean(value)
    if brand.islower() or brand.isupper():
        return brand.title()
    return brand


def _specifications(record: Dict[str, Any]) -> Dict[str, Any]:
    value = _find(record, "specifications", "specs", "features", "attributes")
    specs: Dict[str, Any] = {}
    if isinstance(value, dict):
        specs.update(value)
    elif isinstance(value, (list, tuple)):
        specs["Specifications"] = list(value)
    elif _clean(value):
        specs["Specifications"] = _clean(value)
    for field_name, aliases in {
        "Ingredients": ("ingredients_text", "ingredients", "ingredient list"),
        "Quantity": ("quantity", "net weight", "size"),
        "Nutrition": ("nutrition", "nutrition facts"),
    }.items():
        extra = _find(record, *aliases)
        if extra not in (None, "") and field_name not in specs:
            specs[field_name] = extra
    return specs


@dataclass
class Product:
    source: str
    source_product_id: str
    name: str
    brand: str = ""
    category: str = "Uncategorized"
    description: str = ""
    price: Optional[float] = None
    original_price: Optional[float] = None
    currency: str = ""
    discount: Optional[float] = None
    image_url: str = ""
    product_url: str = ""
    availability: str = "Unknown"
    specifications: Dict[str, Any] = field(default_factory=dict)
    rating: Optional[float] = None
    review_count: Optional[int] = None
    source_url: str = ""
    source_license: str = ""
    source_filename: str = ""
    image_usage_permitted: bool = False
    last_updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    id: str = ""
    created_at: Optional[str] = None

    def to_record(self) -> Dict[str, Any]:
        record = asdict(self)
        record["specifications"] = json.dumps(self.specifications, ensure_ascii=False, sort_keys=True)
        record["image_usage_permitted"] = int(self.image_usage_permitted)
        return record

    def to_catalog_record(self) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "Product ID": self.id or f"{self.source}:{self.source_product_id}",
            "Product Name": self.name,
            "Category": self.category,
            "Brand": self.brand,
            "Price": self.price,
            "Description": self.description,
            "Features": _specification_text(self.specifications),
            "Availability": self.availability,
            "Product Image URL": self.image_url if self.image_usage_permitted else "",
            "Product URL": self.product_url,
            "currency": self.currency,
            "original_price": self.original_price,
            "Discount": self.discount,
            "last_updated": self.last_updated,
            "source": self.source,
            "source_product_id": self.source_product_id,
            "source_url": self.source_url,
            "source_license": self.source_license,
            "source_filename": self.source_filename,
            "image_usage_permitted": self.image_usage_permitted,
            "specifications": self.specifications,
        }
        if self.rating is not None:
            record["Rating"] = self.rating
        if self.review_count is not None:
            record["Review Count"] = self.review_count
        return record


def _specification_text(value: Any) -> str:
    if isinstance(value, dict):
        return "; ".join(
            f"{key}: {text}" for key, item in value.items()
            if (text := _specification_text(item))
        )
    if isinstance(value, (list, tuple)):
        return "; ".join(text for item in value if (text := _specification_text(item)))
    return _clean(value)


def normalize_product(
    record: Dict[str, Any],
    *,
    source: str,
    license_name: str,
    source_url: str = "",
    filename: str = "",
    image_usage_permitted: bool = False,
) -> Product:
    """Normalize common CSV/JSON and Open Food Facts product fields."""
    if not isinstance(record, dict):
        raise ProductValidationError("Each product record must be an object.")
    source = _clean(source)
    license_name = _clean(license_name)
    if not source or not license_name:
        raise ProductValidationError("Dataset source and license attribution are required.")

    name = _clean(_find(record, "product_name", "product_name_en", "name", "title", "product title"))
    if not name:
        raise ProductValidationError("Product name is required.")

    supplied_id = _clean(_find(record, "source_product_id", "product_id", "id", "_id", "asin", "sku", "barcode", "code"))
    source_id = supplied_id or hashlib.sha256(
        json.dumps(record, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()

    current_price = _number(
        _find(record, "price", "current_price", "selling_price", "sale_price", "discounted_price"),
        "price",
    )
    original_price = _number(
        _find(record, "original_price", "list_price", "mrp", "msrp", "maximum_retail_price"),
        "original price",
    )
    rating = _number(_find(record, "rating", "average_rating", "stars"), "rating")
    if rating is not None and rating > 5:
        raise ProductValidationError("Rating must be between 0 and 5.")
    review_count = _number(
        _find(record, "review_count", "reviews_count", "number_of_reviews", "num_reviews"),
        "review count",
        integer=True,
    )
    discount = _number(_find(record, "discount", "discount_percentage"), "discount")

    image = _find(
        record, "image_url", "image", "image_link", "product_image_url",
        "image_front_url", "image_front_small_url",
    )
    if isinstance(image, (list, tuple)):
        image = next((item for item in image if _clean(item)), "")

    availability = _clean(_find(record, "availability", "stock_status", "availability_status")) or "Unknown"
    url = _clean(_find(record, "product_url", "product_link", "permalink", "url"))
    return Product(
        source=source,
        source_product_id=source_id,
        name=name,
        brand=_normalize_brand(_find(record, "brand", "brands", "manufacturer", "vendor")),
        category=_normalize_category(_find(record, "category", "categories", "category_name", "categories_tags")),
        description=_clean(_find(record, "description", "product_description", "short_description", "generic_name")),
        price=current_price,
        original_price=original_price,
        currency=_clean(_find(record, "currency", "currency_code")),
        discount=discount,
        image_url=_clean(image),
        product_url=url,
        availability=availability,
        specifications=_specifications(record),
        rating=rating,
        review_count=review_count,
        source_url=_clean(source_url),
        source_license=license_name,
        source_filename=_clean(filename),
        image_usage_permitted=bool(image_usage_permitted),
    )
