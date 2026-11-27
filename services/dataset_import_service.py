"""Incremental CSV and JSON product dataset import with provenance logging."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, Iterable, Optional, TextIO

from models.product import Product, ProductValidationError, normalize_product
from services.product_repository import ProductRepository


class DatasetImportError(ValueError):
    """Raised when a product dataset cannot be read or imported."""


class DatasetImportService:
    def __init__(self, repository: Optional[ProductRepository] = None, batch_size: int = 500):
        self.repository = repository or ProductRepository()
        self.batch_size = max(1, batch_size)

    def import_csv(
        self,
        file_obj,
        filename: str,
        *,
        source: str,
        license_name: str,
        source_url: str = "",
        image_usage_permitted: bool = False,
    ) -> Dict[str, Any]:
        self._validate_attribution(source, license_name)
        stream: Optional[TextIO] = None
        try:
            file_obj.seek(0)
            stream = io.TextIOWrapper(file_obj, encoding="utf-8-sig", newline="")
            sample = stream.read(8192)
            stream.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(stream, dialect=dialect)
            if not reader.fieldnames:
                raise DatasetImportError("The uploaded CSV has no header row.")
            return self._import_records(
                reader, filename, source, license_name, source_url, image_usage_permitted
            )
        except (UnicodeDecodeError, csv.Error) as exc:
            self._log_failed_import(filename, source, license_name, source_url, str(exc))
            raise DatasetImportError("Could not read the CSV. Use a UTF-8 encoded file with a header row.") from None
        except DatasetImportError:
            self._log_failed_import(filename, source, license_name, source_url, "Invalid CSV format.")
            raise
        finally:
            if stream is not None:
                try:
                    stream.detach()
                except ValueError:
                    pass

    def import_json(
        self,
        file_obj,
        filename: str,
        *,
        source: str,
        license_name: str,
        source_url: str = "",
        image_usage_permitted: bool = False,
    ) -> Dict[str, Any]:
        self._validate_attribution(source, license_name)
        try:
            file_obj.seek(0)
            text = io.TextIOWrapper(file_obj, encoding="utf-8-sig")
            try:
                payload = json.load(text)
            finally:
                text.detach()
            records = self._extract_records(payload)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._log_failed_import(filename, source, license_name, source_url, "Invalid JSON format.")
            raise DatasetImportError("The uploaded JSON is invalid or could not be decoded as UTF-8.") from None
        except DatasetImportError as exc:
            self._log_failed_import(filename, source, license_name, source_url, str(exc))
            raise
        return self._import_records(
            records, filename, source, license_name, source_url, image_usage_permitted
        )

    @staticmethod
    def _extract_records(payload: Any) -> Iterable[Dict[str, Any]]:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("products", "items", "data", "results"):
                value = payload.get(key)
                if isinstance(value, list):
                    return value
            return [payload]
        raise DatasetImportError("JSON must contain a product object or a list of product objects.")

    @staticmethod
    def _validate_attribution(source: str, license_name: str) -> None:
        if not source.strip() or not license_name.strip():
            raise DatasetImportError("Dataset source and license attribution are required.")

    def _import_records(
        self,
        records: Iterable[Dict[str, Any]],
        filename: str,
        source: str,
        license_name: str,
        source_url: str,
        image_usage_permitted: bool,
    ) -> Dict[str, Any]:
        products: list[Product] = []
        seen: set[str] = set()
        total = invalid = duplicate_rows = inserted = updated = unchanged = 0

        def persist_batch() -> None:
            nonlocal inserted, updated, unchanged
            counts = self.repository.upsert_products(products)
            inserted += counts["inserted"]
            updated += counts["updated"]
            unchanged += counts["skipped"]
            products.clear()

        try:
            for record in records:
                total += 1
                if not isinstance(record, dict):
                    invalid += 1
                    continue
                try:
                    product = normalize_product(
                        record,
                        source=source,
                        license_name=license_name,
                        source_url=source_url,
                        filename=filename,
                        image_usage_permitted=image_usage_permitted,
                    )
                except ProductValidationError:
                    invalid += 1
                    continue
                if product.source_product_id in seen:
                    duplicate_rows += 1
                    continue
                seen.add(product.source_product_id)
                products.append(product)
                if len(products) >= self.batch_size:
                    persist_batch()
            if products:
                persist_batch()
        except Exception:
            self.repository.log_dataset_import(
                filename, source, license_name, source_url,
                total, inserted + updated, duplicate_rows + unchanged, invalid + 1,
                ["Import stopped after a storage or file-read error; successfully written products were retained."],
            )
            raise

        skipped = duplicate_rows + unchanged
        summary = {
            "filename": filename,
            "source": source,
            "license": license_name,
            "total": total,
            "successful": inserted + updated,
            "inserted": inserted,
            "updated": updated,
            "skipped": skipped,
            "invalid": invalid,
        }
        self.repository.log_dataset_import(
            filename, source, license_name, source_url, total,
            summary["successful"], skipped, invalid, [],
        )
        return summary

    def _log_failed_import(
        self,
        filename: str,
        source: str,
        license_name: str,
        source_url: str,
        message: str,
    ) -> None:
        self.repository.log_dataset_import(
            filename, source, license_name, source_url, 0, 0, 0, 1, [message]
        )
