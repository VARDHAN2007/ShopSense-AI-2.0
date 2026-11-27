from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from agent.product_comparator import compare_products, comparison_dataframe
from agent.llm_handler import LLMHandler
from agent.query_processor import process_query
from agent.recommendation_engine import RecommendationEngine
from services.dataset_import_service import DatasetImportError, DatasetImportService
from services.product_repository import ProductRepository
from services.product_service import filter_products, get_analytics
from vectorstore.faiss_store import build_faiss_index, search_similar_products


SOURCE = "Open Food Facts"
LICENSE = "ODbL-1.0; contents DbCL; images CC BY-SA 3.0"


class DatasetImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repository = ProductRepository(Path(self.temp_dir.name) / "products.db")
        self.importer = DatasetImportService(self.repository, batch_size=2)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_csv_import_deduplicates_validates_and_hides_unlicensed_images(self) -> None:
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id", "name", "brand", "categories", "price", "original_price",
                "currency", "image_url", "product_url", "rating", "review_count",
                "specifications",
            ]
        )
        valid_row = [
            "sku-1", "Whole Grain Bar", "ACME", "Food > Snacks", "1,234", "1,500",
            "INR", "https://images.example/item.jpg", "https://shop.example/item",
            "4.5", "12", "Protein: 8g",
        ]
        writer.writerow(valid_row)
        writer.writerow(valid_row)
        writer.writerow(["", "", "ACME", "Food > Snacks", "10", "", "INR"])

        result = self.importer.import_csv(
            io.BytesIO(stream.getvalue().encode("utf-8")),
            "foods.csv",
            source=SOURCE,
            license_name=LICENSE,
            source_url="https://world.openfoodfacts.org/data",
            image_usage_permitted=False,
        )

        self.assertEqual(result["total"], 3)
        self.assertEqual(result["successful"], 1)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(self.repository.count_products(), 1)
        catalog = self.repository.to_dataframe()
        product = catalog.iloc[0]
        self.assertEqual(product["Brand"], "Acme")
        self.assertEqual(product["Category"], "Snacks")
        self.assertEqual(product["Price"], 1234)
        self.assertEqual(product["Rating"], 4.5)
        self.assertEqual(product["Review Count"], 12)
        self.assertEqual(product["Product Image URL"], "")
        self.assertEqual(product["source_license"], LICENSE)
        history = self.repository.get_dataset_imports(1)[0]
        self.assertEqual(history["filename"], "foods.csv")
        self.assertEqual(history["invalid"], 1)

    def test_json_import_is_incremental_and_preserves_created_at(self) -> None:
        initial = {
            "products": [
                {
                    "id": "p-1",
                    "product_name": "Oat Drink",
                    "brands": "brand co",
                    "categories_tags": ["en:beverages", "en:oat-drinks"],
                    "price": "2.50",
                    "image_url": "https://images.example/oat.jpg",
                    "url": "https://world.openfoodfacts.org/product/p-1",
                    "ingredients_text": "Oats and water",
                }
            ]
        }
        first = self.importer.import_json(
            io.BytesIO(json.dumps(initial).encode()),
            "products.json",
            source=SOURCE,
            license_name=LICENSE,
            source_url="https://world.openfoodfacts.org/data",
            image_usage_permitted=True,
        )
        original = self.repository.list_products()[0]
        self.assertEqual(first["inserted"], 1)
        self.assertEqual(original["category"], "Oat-Drinks")
        self.assertEqual(original["brand"], "Brand Co")
        self.assertEqual(self.repository.to_dataframe().iloc[0]["Product Image URL"], "https://images.example/oat.jpg")

        unchanged = self.importer.import_json(
            io.BytesIO(json.dumps(initial).encode()),
            "products.json",
            source=SOURCE,
            license_name=LICENSE,
            source_url="https://world.openfoodfacts.org/data",
            image_usage_permitted=True,
        )
        self.assertEqual(unchanged["skipped"], 1)

        updated_payload = {"products": [{**initial["products"][0], "price": "2.75"}]}
        updated = self.importer.import_json(
            io.BytesIO(json.dumps(updated_payload).encode()),
            "products.json",
            source=SOURCE,
            license_name=LICENSE,
            source_url="https://world.openfoodfacts.org/data",
            image_usage_permitted=True,
        )
        current = self.repository.list_products()[0]
        self.assertEqual(updated["updated"], 1)
        self.assertEqual(current["price"], 2.75)
        self.assertEqual(current["created_at"], original["created_at"])

    def test_json_import_keeps_missing_facts_missing_and_counts_invalid_prices(self) -> None:
        payload = [
            {"code": "off-1", "product_name": "Plain Rice", "categories": "en:rice"},
            {"code": "off-2", "product_name": "Bad Price", "price": "-5"},
            {"code": "off-3", "product_name": "", "price": "10"},
        ]
        result = self.importer.import_json(
            io.BytesIO(json.dumps(payload).encode()),
            "minimal.json",
            source=SOURCE,
            license_name=LICENSE,
        )
        self.assertEqual(result["successful"], 1)
        self.assertEqual(result["invalid"], 2)
        catalog = self.repository.to_dataframe()
        self.assertTrue(pd.isna(catalog.iloc[0]["Price"]))
        self.assertNotIn("Rating", catalog.columns)
        self.assertNotIn("Review Count", catalog.columns)

    def test_missing_attribution_is_rejected(self) -> None:
        with self.assertRaises(DatasetImportError):
            self.importer.import_json(
                io.BytesIO(b'{"name":"unattributed"}'),
                "product.json",
                source="",
                license_name="",
            )
        self.assertEqual(self.repository.count_products(), 0)


class ExistingFeatureIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.repository = ProductRepository(Path(self.temp_dir.name) / "products.db")
        self.importer = DatasetImportService(self.repository)
        payload = [
            {
                "id": "low",
                "name": "Whole Grain Snack",
                "brand": "Acme",
                "category": "Snacks",
                "price": 25,
                "description": "Grain and oats",
                "specifications": {"fiber": "5g"},
            },
            {
                "id": "high",
                "name": "Protein Snack",
                "brand": "Other Brand",
                "category": "Snacks",
                "price": 125,
                "description": "Protein blend",
            },
        ]
        self.importer.import_json(
            io.BytesIO(json.dumps(payload).encode()),
            "snacks.json",
            source="Test catalog",
            license_name="CC0",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_search_filters_comparison_and_analytics_use_database_records(self) -> None:
        df = self.repository.to_dataframe()
        filtered = filter_products(
            df,
            {
                "category": "Snacks",
                "brand": "Acme",
                "min_price": 0,
                "max_price": 50,
                "min_rating": 0,
                "availability": "All",
                "search": "grain",
            },
        )
        self.assertEqual(filtered["Product ID"].tolist(), ["Test catalog:low"])

        comparison = comparison_dataframe(self.repository.to_dataframe().to_dict("records"))
        self.assertNotIn("Rating", comparison["Attribute"].tolist())
        analytics = get_analytics(df, {})
        self.assertEqual(analytics["total_products"], 2)
        self.assertIsNone(analytics["avg_rating"])

        engine = RecommendationEngine.__new__(RecommendationEngine)
        engine.df = df
        engine.vector_store = {"index": object(), "product_ids": df["Product ID"].tolist()}

        class StubLLM:
            def generate_recommendation_response(self, query, requirements, products, conversation_context=None):
                if query and requirements is not None and products and (
                    conversation_context is None or isinstance(conversation_context, str)
                ):
                    return "Grounded test response."
                return ""

            @staticmethod
            def status():
                return {"configured": False}

        engine.llm = StubLLM()
        with patch("agent.recommendation_engine.generate_query_embedding", return_value=np.array([1.0, 0.0])):
            with patch(
                "agent.recommendation_engine.search_similar_products",
                return_value=[("Test catalog:low", 0.9), ("Test catalog:high", 0.7)],
            ):
                result = engine.recommend("snacks under 50")
        self.assertEqual([item["Product ID"] for item in result["products"]], ["Test catalog:low"])

    def test_comparison_does_not_rank_prices_across_currencies(self) -> None:
        products = [
            {"Product ID": "usd", "Product Name": "USD item", "Price": 20, "currency": "USD", "Rating": 4.5},
            {"Product ID": "inr", "Product Name": "INR item", "Price": 1000, "currency": "INR", "Rating": 4.0},
        ]
        result = compare_products(products)
        self.assertFalse(result["price_comparable"])
        self.assertIsNone(result["best_value"])
        price_row = next(row for row in result["table"] if row["Attribute"] == "Price")
        currency_row = next(row for row in result["table"] if row["Attribute"] == "currency")
        self.assertEqual(price_row["USD item"], 20)
        self.assertEqual(currency_row["USD item"], "USD")

        fallback = LLMHandler.__new__(LLMHandler)._fallback_comparison(products)
        self.assertIn("A fair value ranking is unavailable", fallback)
        self.assertNotIn("Best value-for-money", fallback)

    def test_comparison_value_score_uses_rating_and_features_not_price_alone(self) -> None:
        products = [
            {
                "Product Name": "Cheaper phone",
                "Category": "Smartphones",
                "Price": 100,
                "currency": "INR",
                "Rating": 2.0,
                "Features": "Basic camera",
                "Description": "Entry model",
            },
            {
                "Product Name": "Higher-rated phone",
                "Category": "Smartphones",
                "Price": 200,
                "currency": "INR",
                "Rating": 5.0,
                "Features": "Camera, battery, display",
                "Description": "More listed features",
            },
        ]
        result = compare_products(products)
        self.assertEqual(result["best_value"]["Product Name"], "Higher-rated phone")
        score_row = next(row for row in result["table"] if row["Attribute"] == "Relative value score")
        self.assertGreater(score_row["Higher-rated phone"], score_row["Cheaper phone"])


class IncrementalEmbeddingTests(unittest.TestCase):
    def test_only_changed_product_text_is_reembedded_and_ids_remain_mapped(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = pd.DataFrame(
                [
                    {
                        "Product ID": "source:1",
                        "Product Name": "Oat Snack",
                        "Brand": "Acme",
                        "Category": "Snacks",
                        "Description": "Oats",
                        "Features": "Fiber 5g",
                        "Price": 20,
                    },
                    {
                        "Product ID": "source:2",
                        "Product Name": "Rice Snack",
                        "Brand": "Other",
                        "Category": "Snacks",
                        "Description": "Rice",
                        "Features": "Baked",
                        "Price": 30,
                    },
                ]
            )
            embedding_calls: list[list[str]] = []

            def fake_embeddings(texts, normalize=True):
                if not normalize:
                    raise AssertionError("Expected normalized embeddings")
                embedding_calls.append(list(texts))
                return np.asarray([[float(len(text)), 1.0] for text in texts], dtype="float32")

            with patch("vectorstore.faiss_store.generate_embeddings", side_effect=fake_embeddings):
                build_faiss_index(frame, index_dir=temp_dir)
                self.assertEqual(len(embedding_calls[-1]), 2)

                price_only = frame.copy()
                price_only.loc[0, "Price"] = 21
                updated_store = build_faiss_index(price_only, index_dir=temp_dir)
                self.assertEqual(len(embedding_calls), 1)
                self.assertEqual(updated_store["product_ids"], ["source:1", "source:2"])

                changed_text = price_only.copy()
                changed_text.loc[0, "Description"] = "Oats and fruit"
                rebuilt_store = build_faiss_index(changed_text, index_dir=temp_dir)
                self.assertEqual(len(embedding_calls[-1]), 1)
                self.assertEqual(rebuilt_store["product_ids"], ["source:1", "source:2"])
                results = search_similar_products(
                    rebuilt_store["index"],
                    np.array([1.0, 0.0], dtype="float32"),
                    rebuilt_store["product_ids"],
                    top_k=2,
                )
                self.assertEqual({product_id for product_id, _ in results}, {"source:1", "source:2"})


class RecommendationEngineBehaviorTests(unittest.TestCase):
    class StubLLM:
        is_configured = False

        def generate_recommendation_response(self, query, requirements, products, conversation_context=None):
            return "Grounded response."

        def generate_comparison_response(self, products, user_goal=""):
            return "Grounded comparison."

        @staticmethod
        def status():
            return {"configured": False}

    def setUp(self) -> None:
        self.df = pd.read_csv(Path(__file__).parents[1] / "data" / "products.csv")
        self.engine = RecommendationEngine.__new__(RecommendationEngine)
        self.engine.df = self.df
        self.engine.vector_store = {
            "index": object(),
            "product_ids": self.df["Product ID"].astype(str).tolist(),
            "metadata": {"dataset_hash": "test-catalog"},
        }
        self.engine.llm = self.StubLLM()
        self.engine._last_error = None
        self.engine._query_embedding_cache = {}
        self.engine._similar_product_cache = {}

    def _search_all(self, *_args, **_kwargs):
        return [
            (str(product_id), 1.0 - index / max(1, len(self.df)))
            for index, product_id in enumerate(self.df["Product ID"].astype(str))
        ]

    def test_requested_searches_keep_catalog_category_and_budget_constraints(self) -> None:
        cases = [
            ("Best laptop under ₹60,000", "Laptops", 60000),
            ("Wireless headphones under ₹2,000", "Headphones", 2000),
            ("Smartphone with a good camera and battery", "Smartphones", None),
            ("Best value-for-money gaming accessories", "Gaming accessories", None),
        ]
        with patch("agent.recommendation_engine.generate_query_embedding", return_value=np.array([1.0, 0.0])):
            with patch("agent.recommendation_engine.search_similar_products", side_effect=self._search_all):
                for query, category, max_budget in cases:
                    result = self.engine.recommend(query, top_k=5)
                    self.assertEqual(result["requirements"]["category"], category)
                    self.assertLessEqual(len(result["products"]), 5)
                    for product in result["products"]:
                        self.assertIn(str(product["Product ID"]), set(self.df["Product ID"].astype(str)))
                        self.assertEqual(product["Category"], category)
                        self.assertTrue(product["why_selected"])
                        if max_budget is not None:
                            self.assertLessEqual(float(product["Price"]), max_budget)

    def test_minimum_rating_and_budget_filters_exclude_out_of_range_products(self) -> None:
        candidates = pd.DataFrame(
            [
                {"Product ID": "a", "Category": "Phones", "Brand": "A", "Price": 100, "Rating": 4.0},
                {"Product ID": "b", "Category": "Phones", "Brand": "B", "Price": 200, "Rating": 4.8},
                {"Product ID": "c", "Category": "Phones", "Brand": "C", "Price": 150, "Rating": None},
            ]
        )
        filtered = self.engine._apply_filters(
            candidates,
            {"min_budget": 100, "max_budget": 175, "min_rating": 4.5},
        )
        self.assertEqual(filtered["Product ID"].tolist(), [])
        filtered = self.engine._apply_filters(
            candidates,
            {"min_budget": 100, "max_budget": 200, "min_rating": 4.5},
        )
        self.assertEqual(filtered["Product ID"].tolist(), ["b"])
        without_prices = self.engine._apply_filters(
            candidates.drop(columns=["Price"]),
            {"max_budget": 200},
        )
        self.assertTrue(without_prices.empty)

    def test_query_understanding_captures_category_budget_and_features(self) -> None:
        requirements = process_query(
            "Best laptop under ₹60,000 with a rating of at least 4.5",
            self.df,
        )
        self.assertEqual(requirements["category"], "Laptops")
        self.assertEqual(requirements["max_budget"], 60000)
        self.assertEqual(requirements["min_rating"], 4.5)

    def test_similar_discovery_excludes_seed_uses_price_and_caches_results(self) -> None:
        seed_id = self.df[self.df["Category"] == "Laptops"].iloc[0]["Product ID"]
        embedding = np.array([1.0, 0.0])
        with patch("agent.recommendation_engine.generate_query_embedding", return_value=embedding) as embed:
            with patch(
                "agent.recommendation_engine.search_similar_products",
                side_effect=self._search_all,
            ) as search:
                first = self.engine.find_similar_products(str(seed_id), top_k=5)
                second = self.engine.find_similar_products(str(seed_id), top_k=5)
        ids = [product["Product ID"] for product in first["products"]]
        self.assertNotIn(str(seed_id), ids)
        self.assertLessEqual(len(ids), 5)
        self.assertEqual(first, second)
        embed.assert_called_once()
        search.assert_called_once()

    def test_selected_preferences_filter_personalized_recommendations(self) -> None:
        preferences = {
            "category": "Smartphones",
            "brand": "Samsung",
            "max_budget": 20000,
            "min_rating": 4.0,
        }
        with patch("agent.recommendation_engine.generate_query_embedding", return_value=np.array([1.0, 0.0])):
            with patch("agent.recommendation_engine.search_similar_products", side_effect=self._search_all):
                result = self.engine.recommend(
                    "Personalized recommendations",
                    session_preferences=preferences,
                )
        self.assertTrue(result["products"])
        for product in result["products"]:
            self.assertEqual(product["Category"], "Smartphones")
            self.assertEqual(product["Brand"], "Samsung")
            self.assertLessEqual(float(product["Price"]), 20000)
            self.assertGreaterEqual(float(product["Rating"]), 4.0)

    def test_two_smartphone_comparison_uses_available_fields_and_stated_goal(self) -> None:
        phones = self.df[self.df["Category"] == "Smartphones"].head(2).to_dict("records")
        comparison = compare_products(phones)
        self.assertEqual(len(comparison["products"]), 2)
        self.assertIn("Category", [row["Attribute"] for row in comparison["table"]])
        self.assertIn("Features", [row["Attribute"] for row in comparison["table"]])

        handler = LLMHandler.__new__(LLMHandler)
        handler._llm = None
        summary = handler.generate_comparison_response(phones, user_goal="camera and battery")
        self.assertIn("camera and battery", summary)
        self.assertIn("fair value ranking is unavailable", summary)

    def test_value_score_can_prefer_a_higher_priced_better_rated_product(self) -> None:
        products = [
            {
                "Product Name": "Cheaper option",
                "Category": "Headphones",
                "Price": 100,
                "currency": "INR",
                "Rating": 2.0,
                "Features": "Basic wired audio",
                "Description": "Entry-level headphones",
            },
            {
                "Product Name": "Higher-rated option",
                "Category": "Headphones",
                "Price": 200,
                "currency": "INR",
                "Rating": 5.0,
                "Features": "Wireless, noise cancellation",
                "Description": "Over-ear headphones",
            },
        ]
        analysis = self.engine.analyze_value(products)
        self.assertEqual(analysis["best_value"]["Product Name"], "Higher-rated option")
        self.assertEqual(analysis["budget_option"]["Product Name"], "Cheaper option")

    def test_llm_query_parser_rejects_catalog_labels_that_do_not_exist(self) -> None:
        handler = LLMHandler.__new__(LLMHandler)
        response = (
            '{"category":"Imaginary Category","brand":"Unknown Brand","max_budget":2000,'
            '"min_rating":4.5,"features":["wireless","battery"],"intent":"recommendation"}'
        )
        with patch.object(handler, "_invoke", return_value=response):
            requirements = handler.understand_query("headphones under 2000", ["Headphones"], ["Acme"])
        self.assertIsNone(requirements["category"])
        self.assertIsNone(requirements["brand"])
        self.assertEqual(requirements["max_budget"], 2000)
        self.assertEqual(requirements["min_rating"], 4.5)
        self.assertEqual(requirements["features"], ["wireless", "battery"])


if __name__ == "__main__":
    unittest.main()
