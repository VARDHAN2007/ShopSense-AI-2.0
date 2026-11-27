"""SQLite persistence for imported products and dataset import history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, Optional

import pandas as pd

from models.product import Product
from utils.data_loader import get_project_root


class ProductRepository:
    def __init__(self, database_path: Optional[str | Path] = None):
        path = Path(database_path) if database_path else get_project_root() / "data" / "products.db"
        if not path.is_absolute():
            path = get_project_root() / path
        self.database_path = path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(str(self.database_path), timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    source_product_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    brand TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'Uncategorized',
                    description TEXT NOT NULL DEFAULT '',
                    price REAL,
                    original_price REAL,
                    currency TEXT NOT NULL DEFAULT '',
                    discount REAL,
                    image_url TEXT NOT NULL DEFAULT '',
                    product_url TEXT NOT NULL DEFAULT '',
                    availability TEXT NOT NULL DEFAULT 'Unknown',
                    specifications TEXT NOT NULL DEFAULT '{}',
                    rating REAL,
                    review_count INTEGER,
                    source_url TEXT NOT NULL DEFAULT '',
                    source_license TEXT NOT NULL DEFAULT '',
                    source_filename TEXT NOT NULL DEFAULT '',
                    image_usage_permitted INTEGER NOT NULL DEFAULT 0,
                    last_updated TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(source, source_product_id)
                )
                """
            )
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(products)").fetchall()
            }
            migrations = {
                "rating": "REAL",
                "review_count": "INTEGER",
                "source_url": "TEXT NOT NULL DEFAULT ''",
                "source_license": "TEXT NOT NULL DEFAULT ''",
                "source_filename": "TEXT NOT NULL DEFAULT ''",
                "image_usage_permitted": "INTEGER NOT NULL DEFAULT 0",
            }
            for name, declaration in migrations.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE products ADD COLUMN {name} {declaration}")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_imports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    source TEXT NOT NULL,
                    license TEXT NOT NULL,
                    source_url TEXT NOT NULL DEFAULT '',
                    imported_at TEXT NOT NULL,
                    total_records INTEGER NOT NULL,
                    successful INTEGER NOT NULL,
                    skipped INTEGER NOT NULL,
                    invalid INTEGER NOT NULL,
                    errors TEXT NOT NULL DEFAULT '[]'
                )
                """
            )

    def upsert_products(self, products: Iterable[Product]) -> Dict[str, int]:
        inserted = updated = skipped = 0
        now = datetime.now(timezone.utc).isoformat()
        fields = (
            "name", "brand", "category", "description", "price", "original_price",
            "currency", "discount", "image_url", "product_url", "availability",
            "specifications", "rating", "review_count", "source_url", "source_license",
            "source_filename", "image_usage_permitted",
        )
        with self._connect() as connection:
            for product in products:
                if not product.source or not product.source_product_id or not product.name:
                    skipped += 1
                    continue
                product.id = f"{product.source}:{product.source_product_id}"
                record = product.to_record()
                record["created_at"] = now
                existing = connection.execute(
                    "SELECT * FROM products WHERE source = ? AND source_product_id = ?",
                    (product.source, product.source_product_id),
                ).fetchone()
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO products (
                            id, source, source_product_id, name, brand, category, description,
                            price, original_price, currency, discount, image_url, product_url,
                            availability, specifications, rating, review_count, source_url,
                            source_license, source_filename, image_usage_permitted,
                            last_updated, created_at
                        ) VALUES (
                            :id, :source, :source_product_id, :name, :brand, :category, :description,
                            :price, :original_price, :currency, :discount, :image_url, :product_url,
                            :availability, :specifications, :rating, :review_count, :source_url,
                            :source_license, :source_filename, :image_usage_permitted,
                            :last_updated, :created_at
                        )
                        """,
                        record,
                    )
                    inserted += 1
                    continue

                changed = any(existing[field] != record[field] for field in fields)
                if not changed:
                    skipped += 1
                    continue
                connection.execute(
                    """
                    UPDATE products SET
                        name=:name, brand=:brand, category=:category, description=:description,
                        price=:price, original_price=:original_price, currency=:currency,
                        discount=:discount, image_url=:image_url, product_url=:product_url,
                        availability=:availability, specifications=:specifications,
                        rating=:rating, review_count=:review_count, source_url=:source_url,
                        source_license=:source_license, source_filename=:source_filename,
                        image_usage_permitted=:image_usage_permitted, last_updated=:last_updated
                    WHERE source=:source AND source_product_id=:source_product_id
                    """,
                    record,
                )
                updated += 1
        return {"inserted": inserted, "updated": updated, "skipped": skipped}

    def count_products(self, source: Optional[str] = None) -> int:
        with self._connect() as connection:
            if source:
                row = connection.execute("SELECT COUNT(*) FROM products WHERE source = ?", (source,)).fetchone()
            else:
                row = connection.execute("SELECT COUNT(*) FROM products").fetchone()
        return int(row[0])

    def list_products(self) -> list[Dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM products ORDER BY name").fetchall()
        return [dict(row) for row in rows]

    def get_product(self, product_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        return dict(row) if row else None

    def log_dataset_import(
        self,
        filename: str,
        source: str,
        license_name: str,
        source_url: str,
        total: int,
        successful: int,
        skipped: int,
        invalid: int,
        errors: list[str],
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO dataset_imports (
                    filename, source, license, source_url, imported_at,
                    total_records, successful, skipped, invalid, errors
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename, source, license_name, source_url,
                    datetime.now(timezone.utc).isoformat(), total, successful,
                    skipped, invalid, json.dumps(errors, ensure_ascii=False),
                ),
            )

    def get_dataset_imports(self, limit: int = 20) -> list[Dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM dataset_imports ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        results = []
        for row in rows:
            result = dict(row)
            try:
                result["errors"] = json.loads(result["errors"])
            except (TypeError, ValueError):
                result["errors"] = []
            results.append(result)
        return results

    def to_dataframe(self) -> pd.DataFrame:
        records = []
        for row in self.list_products():
            try:
                specifications = json.loads(row.get("specifications") or "{}")
            except (TypeError, ValueError):
                specifications = {}
            product = Product(
                id=row["id"],
                source=row["source"],
                source_product_id=row["source_product_id"],
                name=row["name"],
                brand=row["brand"],
                category=row["category"],
                description=row["description"],
                price=row["price"],
                original_price=row["original_price"],
                currency=row["currency"],
                discount=row["discount"],
                image_url=row["image_url"],
                product_url=row["product_url"],
                availability=row["availability"],
                specifications=specifications if isinstance(specifications, dict) else {"Specifications": specifications},
                rating=row.get("rating"),
                review_count=row.get("review_count"),
                source_url=row.get("source_url", ""),
                source_license=row.get("source_license", ""),
                source_filename=row.get("source_filename", ""),
                image_usage_permitted=bool(row.get("image_usage_permitted", 0)),
                last_updated=row["last_updated"],
                created_at=row["created_at"],
            )
            records.append(product.to_catalog_record())
        return pd.DataFrame.from_records(records)
