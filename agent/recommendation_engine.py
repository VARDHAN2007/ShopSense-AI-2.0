"""Core recommendation workflow: query -> retrieval -> filtering -> ranking -> LLM explanation."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agent.llm_handler import LLMHandler
from agent.query_processor import merge_requirements, process_query
from models.embedding_model import generate_query_embedding, get_embedding_model_name
from services.dataset_import_service import DatasetImportService
from services.product_repository import ProductRepository
from utils.data_loader import (
    DataLoadError,
    dataframe_to_records,
    get_product_by_id,
    load_products,
)
from vectorstore.faiss_store import VectorStoreError, build_faiss_index, search_similar_products


class RecommendationEngine:
    """Recommendation engine backed by SQLite products or the explicit sample fallback."""

    def __init__(
        self,
        data_path: Optional[str] = None,
        index_dir: Optional[str] = None,
        database_path: Optional[str] = None,
    ):
        self.data_path = data_path or os.getenv("PRODUCT_DATA_PATH", "data/products.csv")
        self.index_dir = index_dir or os.getenv("FAISS_INDEX_DIR", "vectorstore/faiss_index")
        self.repository = ProductRepository(database_path or os.getenv("PRODUCT_DB_PATH", "data/products.db"))
        self.dataset_import = DatasetImportService(repository=self.repository)
        self.df: pd.DataFrame = pd.DataFrame()
        self.vector_store: Dict[str, Any] = {}
        self.using_sample_data = False
        self.llm = LLMHandler()
        self._last_error: Optional[str] = None
        self._query_embedding_cache: Dict[Tuple[str, str], Any] = {}
        self._similar_product_cache: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
        self._initialize()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _initialize(self) -> None:
        self._load_catalog()
        self.vector_store = build_faiss_index(self.df, index_dir=self.index_dir)

    def refresh(self, force_rebuild_index: bool = False) -> None:
        self._load_catalog()
        self.vector_store = build_faiss_index(self.df, index_dir=self.index_dir, force_rebuild=force_rebuild_index)
        self._similar_product_cache = {}

    def _load_catalog(self) -> None:
        imported = self.repository.to_dataframe()
        if not imported.empty:
            self.df = imported.reset_index(drop=True)
            self.using_sample_data = False
        else:
            self.df = load_products(self.data_path)
            self.using_sample_data = True

    def _row_to_record(self, row: pd.Series, score: Optional[float] = None) -> Dict[str, Any]:
        rec = row.fillna("").to_dict()
        if score is not None:
            rec["similarity_score"] = float(score)
        return rec

    def _query_embedding(self, text: str):
        cache = getattr(self, "_query_embedding_cache", None)
        if cache is None:
            cache = {}
            self._query_embedding_cache = cache
        key = (get_embedding_model_name(), text)
        if key not in cache:
            cache[key] = generate_query_embedding(text)
            if len(cache) > 256:
                cache.pop(next(iter(cache)))
        return cache[key]

    def _apply_filters(
        self,
        df: pd.DataFrame,
        requirements: Dict[str, Any],
        enforce_category: bool = True,
        enforce_budget: bool = True,
    ) -> pd.DataFrame:
        filtered = df.copy()
        if filtered.empty:
            return filtered

        if enforce_category and requirements.get("category"):
            if "Category" not in filtered.columns:
                return filtered.iloc[0:0]
            cat = str(requirements["category"]).lower()
            filtered = filtered[filtered["Category"].astype(str).str.lower() == cat]

        if enforce_budget:
            min_budget = requirements.get("min_budget")
            max_budget = requirements.get("max_budget")
            if min_budget is not None or max_budget is not None:
                if "Price" not in filtered.columns:
                    return filtered.iloc[0:0]
                prices = pd.to_numeric(filtered["Price"], errors="coerce")
                if min_budget is not None:
                    filtered = filtered[prices >= float(min_budget)]
                    prices = pd.to_numeric(filtered["Price"], errors="coerce")
                if max_budget is not None:
                    filtered = filtered[prices <= float(max_budget)]

        min_rating = requirements.get("min_rating")
        if min_rating is not None and "Rating" in filtered.columns:
            filtered = filtered[pd.to_numeric(filtered["Rating"], errors="coerce") >= float(min_rating)]

        if requirements.get("brand"):
            brand = str(requirements["brand"]).lower()
            brand_filtered = filtered[filtered["Brand"].astype(str).str.lower() == brand]
            # Keep brand filter strict only if it leaves results; otherwise let semantic ranking help.
            if not brand_filtered.empty:
                filtered = brand_filtered

        return filtered

    def _rank_candidates(self, candidates: List[Dict[str, Any]], requirements: Dict[str, Any]) -> List[Dict[str, Any]]:
        features = [str(f).lower() for f in (requirements.get("features") or [])]

        def score(item: Dict[str, Any]) -> Tuple[float, float, float]:
            sim = float(item.get("similarity_score", 0.0) or 0.0)
            rating_value = pd.to_numeric(item.get("Rating"), errors="coerce")
            rating = float(rating_value) if pd.notna(rating_value) else 0.0
            price_value = pd.to_numeric(item.get("Price"), errors="coerce")
            price = float(price_value) if pd.notna(price_value) else float("inf")
            text = f"{item.get('Product Name','')} {item.get('Features','')} {item.get('Description','')}".lower()
            feature_hits = sum(1 for f in features if f and f in text)
            # Similarity dominates; feature matches and rating break ties.
            return (sim + 0.03 * feature_hits, rating / 5.0, -price)

        return sorted(candidates, key=score, reverse=True)

    def _annotate_recommendations(
        self,
        products: List[Dict[str, Any]],
        requirements: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        features = [str(feature).strip() for feature in requirements.get("features") or [] if str(feature).strip()]
        for product in products:
            text = f"{product.get('Features', '')} {product.get('Description', '')}".casefold()
            matched = [feature for feature in features if feature.casefold() in text]
            reasons = []
            if requirements.get("category") and str(product.get("Category", "")).casefold() == str(requirements["category"]).casefold():
                reasons.append(f"matches the {requirements['category']} category")
            price = pd.to_numeric(product.get("Price"), errors="coerce")
            if requirements.get("max_budget") is not None and pd.notna(price):
                reasons.append(f"listed price is within the {float(requirements['max_budget']):,.0f} maximum budget")
            if requirements.get("brand") and str(product.get("Brand", "")).casefold() == str(requirements["brand"]).casefold():
                reasons.append(f"matches preferred brand {requirements['brand']}")
            if requirements.get("min_rating") is not None:
                reasons.append(f"meets the minimum rating of {requirements['min_rating']}/5")
            if matched:
                reasons.append("listed information mentions " + ", ".join(matched[:3]))
            if not reasons:
                reasons.append("ranked among the closest catalog matches to the search")
            product["why_selected"] = "; ".join(reasons)

            tradeoffs = []
            if product.get("Rating") in (None, "") or str(product.get("Rating")).casefold() == "nan":
                tradeoffs.append("No rating is supplied in the catalog.")
            if features:
                missing = [feature for feature in features if feature not in matched]
                if missing:
                    tradeoffs.append("Requested details not listed: " + ", ".join(missing[:3]) + ".")
            if not str(product.get("Features") or "").strip() and not str(product.get("Description") or "").strip():
                tradeoffs.append("No feature or description details are supplied.")
            product["potential_tradeoffs"] = tradeoffs
        return products

    def analyze_value(self, products: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Return transparent value, lower-price, and higher-price picks from one result set."""
        candidates = [dict(product) for product in (products or [])]
        priced = [
            product for product in candidates
            if pd.notna(pd.to_numeric(product.get("Price"), errors="coerce"))
        ]
        if not candidates:
            return {"best_value": None, "budget_option": None, "premium_option": None, "note": "No products to analyze."}

        currencies = {
            str(product.get("currency") or "").strip().upper()
            for product in priced
        }
        categories = {
            str(product.get("Category") or "").strip().casefold()
            for product in candidates
        }
        category_comparable = len(categories) == 1 and bool(next(iter(categories), ""))
        currency_comparable = len(currencies) <= 1
        price_values = [float(pd.to_numeric(product["Price"], errors="coerce")) for product in priced]
        min_price = min(price_values) if price_values else None
        max_price = max(price_values) if price_values else None
        scored = []
        for product in candidates:
            price = pd.to_numeric(product.get("Price"), errors="coerce")
            rating = pd.to_numeric(product.get("Rating"), errors="coerce")
            features_present = bool(str(product.get("Features") or "").strip())
            description_present = bool(str(product.get("Description") or "").strip())
            information_coverage = (int(features_present) + int(description_present)) / 2
            price_score = None
            if pd.notna(price) and currency_comparable and min_price is not None:
                price_score = 1.0 if max_price == min_price else 1.0 - (
                    (float(price) - min_price) / (max_price - min_price)
                )

            weighted = []
            if pd.notna(rating):
                weighted.append((0.6, float(rating) / 5.0))
            if price_score is not None and (pd.notna(rating) or features_present or description_present):
                weighted.append((0.25, price_score))
            if features_present or description_present:
                weighted.append((0.15, information_coverage))
            total_weight = sum(weight for weight, _ in weighted)
            product["value_score"] = (
                round(sum(weight * value for weight, value in weighted) / total_weight, 3)
                if total_weight
                else None
            )
            product["value_score_basis"] = (
                "Available rating, relative listed price, and presence of catalog feature/description details; "
                "this is not a performance measurement."
            )
            scored.append(product)

        best_value = None
        if currency_comparable and category_comparable and price_values:
            best_value = max(
                (
                    product for product in scored
                    if product.get("value_score") is not None
                    and pd.notna(pd.to_numeric(product.get("Price"), errors="coerce"))
                ),
                key=lambda product: product["value_score"],
                default=None,
            )
        budget_option = (
            min(priced, key=lambda product: float(pd.to_numeric(product["Price"], errors="coerce")), default=None)
            if currency_comparable and category_comparable
            else None
        )
        premium_option = (
            max(priced, key=lambda product: float(pd.to_numeric(product["Price"], errors="coerce")), default=None)
            if currency_comparable and category_comparable
            else None
        )
        note = (
            "Value scores weigh available ratings (60%), relative listed price (25%), and whether features/descriptions are provided (15%). "
            "Available signals are renormalized when fields are missing. Scores do not measure performance; missing data is not inferred."
        )
        if len(currencies) > 1:
            note += " Prices use different currencies, so the value score excludes price."
            best_value = None
        elif not price_values:
            note += " No listed prices are available, so best value cannot be determined."
        elif currencies == {""}:
            note += " Prices are compared as listed; the catalog does not specify a currency."
        if not category_comparable:
            note += " The result set spans or omits product categories, so category-specific value/budget/premium picks are unavailable."
        return {
            "best_value": best_value,
            "budget_option": budget_option,
            "premium_option": premium_option,
            "note": note,
        }

    def _text_overlap_scores(self, query: str, requirements: Dict[str, Any], df: pd.DataFrame) -> Dict[str, float]:
        ql = (query or "").lower()
        q_tokens = [t for t in ql.replace("₹", " ").replace("/", " ").split() if t]
        feats = [str(f).lower() for f in (requirements.get("features") or [])]
        scores: Dict[str, float] = {}
        for _, row in df.iterrows():
            pid = str(row.get("Product ID"))
            text = (
                f"{row.get('Product Name','')} {row.get('Category','')} {row.get('Brand','')} "
                f"{row.get('Features','')} {row.get('Description','')}"
            ).lower()
            score = 0.0
            for tok in q_tokens:
                if len(tok) > 2 and tok in text:
                    score += 0.08
            for feat in feats:
                if feat and feat in text:
                    score += 0.25
            # Small boosts for explicit matches
            if requirements.get("category") and str(row.get("Category", "")).lower() == str(requirements.get("category")).lower():
                score += 0.15
            if requirements.get("brand") and str(row.get("Brand", "")).lower() == str(requirements.get("brand")).lower():
                score += 0.15
            scores[pid] = float(score)
        return scores

    def recommend(
        self,
        query: str,
        session_preferences: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        search_pool: int = 30,
        conversation_context: Optional[str] = None,
        retrieval_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate top product recommendations for a natural-language query."""
        query = (query or "").strip()
        if not query:
            return {
                "query": query,
                "requirements": session_preferences or {},
                "products": [],
                "explanation": "Please enter a shopping query so I can recommend products from the loaded catalog.",
                "error": "empty_query",
            }

        extracted = process_query(query, self.df)
        query_understanding_error = None
        understand_query = getattr(self.llm, "understand_query", None)
        if getattr(self.llm, "is_configured", False) and callable(understand_query):
            try:
                interpreted = understand_query(
                    query,
                    sorted(self.df["Category"].dropna().astype(str).unique().tolist()) if "Category" in self.df else [],
                    sorted(self.df["Brand"].dropna().astype(str).unique().tolist()) if "Brand" in self.df else [],
                )
                explicit_budget = {
                    key: extracted[key]
                    for key in ("min_budget", "max_budget")
                    if extracted.get(key) is not None
                }
                for key, value in interpreted.items():
                    if value not in (None, "", [], {}):
                        extracted[key] = value
                extracted.update(explicit_budget)
            except Exception as exc:
                query_understanding_error = f"AI query understanding failed; used local query parsing instead: {exc}"
        requirements = merge_requirements(session_preferences or {}, extracted)
        # If the user explicitly set category/budget in this query, prefer them.
        for k in ["category", "min_budget", "max_budget", "brand", "min_rating"]:
            if extracted.get(k) not in (None, "", []):
                requirements[k] = extracted.get(k)
        if extracted.get("features"):
            requirements = merge_requirements(requirements, {"features": extracted["features"]})

        try:
            retrieval_query = " ".join(part for part in (query, retrieval_context or "") if part).strip()
            query_vec = self._query_embedding(retrieval_query)
            raw_results = search_similar_products(
                self.vector_store["index"],
                query_vec,
                self.vector_store["product_ids"],
                top_k=max(search_pool, len(self.df)),
            )
        except Exception as exc:
            raw_results = []
            self._last_error = str(exc)

        id_to_score = {str(pid): float(score) for pid, score in raw_results}
        # Fallback/augmentation: text overlap scores for robustness and for cases
        # where semantic search fails or returns weak ordering.
        overlap_scores = self._text_overlap_scores(
            " ".join(part for part in (query, retrieval_context or "") if part),
            requirements,
            self.df,
        )
        for pid, s in overlap_scores.items():
            if pid not in id_to_score:
                id_to_score[pid] = s
            else:
                # Blend semantic and lexical signals (semantic remains primary).
                id_to_score[pid] = float(id_to_score[pid]) + 0.15 * s

        # Apply explicit budget/category constraints on the full dataset so required
        # filters are honored even if top semantic hits miss in-budget items.
        strict_df = self._apply_filters(self.df, requirements, enforce_category=True, enforce_budget=True)
        used_fallback = False
        fallback_note = None

        if strict_df.empty:
            # Budget/category are explicit constraints; if none match, report clearly.
            if any(requirements.get(key) is not None for key in ("max_budget", "min_budget", "min_rating")) or requirements.get("category"):
                explanation = self.llm.generate_recommendation_response(
                    query=query,
                    requirements=requirements,
                    products=[],
                    conversation_context=conversation_context,
                )
                return {
                    "query": query,
                    "requirements": requirements,
                    "products": [],
                    "explanation": explanation,
                    "llm_status": self.llm.status(),
                    "note":                     "No products matched the requested budget/category/rating filters in the loaded catalog.",
                    "query_understanding_error": query_understanding_error,
                }
            strict_df = self.df.copy()
            used_fallback = True
            fallback_note = "Showing closest matches from the loaded catalog."

        # If a brand was requested but no exact brand matches remain, keep filtered
        # category/budget results (brand is a preference) and let ranking/explanation
        # make the trade-off clear.
        if requirements.get("brand"):
            b = str(requirements["brand"]).lower()
            if not (strict_df["Brand"].astype(str).str.lower() == b).any():
                used_fallback = True
                fallback_note = (
                    "No exact brand match found within the selected filters; "
                    "showing the closest alternatives from the loaded catalog."
                )

        candidate_records: List[Dict[str, Any]] = []
        for _, row in strict_df.iterrows():
            pid = str(row["Product ID"])
            candidate_records.append(self._row_to_record(row, score=id_to_score.get(pid, 0.0)))

        ranked = self._rank_candidates(candidate_records, requirements)[: max(1, top_k)]
        ranked = self._annotate_recommendations(ranked, requirements)
        value_analysis = self.analyze_value(ranked)
        explanation = self.llm.generate_recommendation_response(
            query=query,
            requirements=requirements,
            products=ranked,
            conversation_context=conversation_context,
        )
        if fallback_note and ranked:
            explanation = fallback_note + "\n\n" + explanation

        return {
            "query": query,
            "requirements": requirements,
            "products": ranked,
            "explanation": explanation,
            "llm_status": self.llm.status(),
            "note": fallback_note if used_fallback else None,
            "query_understanding_error": query_understanding_error,
            "value_analysis": value_analysis,
        }

    def find_similar_products(self, product_id: str, top_k: int = 5) -> Dict[str, Any]:
        """Find products similar to a selected product using its embedding/text."""
        row = get_product_by_id(self.df, str(product_id))
        if row is None:
            return {
                "query_product": None,
                "products": [],
                "explanation": f"Product ID '{product_id}' was not found in the loaded catalog.",
                "error": "not_found",
            }

        cache = getattr(self, "_similar_product_cache", None)
        if cache is None:
            cache = {}
            self._similar_product_cache = cache
        dataset_hash = str(self.vector_store.get("metadata", {}).get("dataset_hash", ""))
        cache_key = (dataset_hash, str(product_id), max(1, int(top_k)))
        if cache_key in cache:
            return cache[cache_key]

        try:
            seed_text = " ".join(
                [
                    str(row.get("Product Name", "")),
                    str(row.get("Category", "")),
                    str(row.get("Brand", "")),
                    str(row.get("Description", "")),
                    str(row.get("Features", "")),
                ]
            )
            query_vec = self._query_embedding(seed_text)
            raw_results = search_similar_products(
                self.vector_store["index"],
                query_vec,
                self.vector_store["product_ids"],
                top_k=len(self.vector_store["product_ids"]),
            )
        except Exception as exc:
            return {
                "query_product": row.to_dict(),
                "products": [],
                "explanation": f"Could not perform similarity search: {exc}",
                "error": "search_failed",
            }

        results = []
        seed_price = pd.to_numeric(row.get("Price"), errors="coerce")
        seed_category = str(row.get("Category", "")).casefold()
        seed_brand = str(row.get("Brand", "")).casefold()
        for pid, score in raw_results:
            if str(pid) == str(product_id):
                continue
            match = get_product_by_id(self.df, pid)
            if match is not None:
                record = self._row_to_record(match, score=score)
                candidate_price = pd.to_numeric(match.get("Price"), errors="coerce")
                price_similarity = 0.0
                seed_currency = str(row.get("currency") or "").strip().casefold()
                candidate_currency = str(match.get("currency") or "").strip().casefold()
                if (
                    seed_currency == candidate_currency
                    and pd.notna(seed_price) and seed_price > 0
                    and pd.notna(candidate_price) and candidate_price > 0
                ):
                    price_similarity = math.exp(-abs(math.log(float(candidate_price) / float(seed_price))))
                category_match = str(match.get("Category", "")).casefold() == seed_category
                brand_match = bool(seed_brand) and str(match.get("Brand", "")).casefold() == seed_brand
                record["similarity_score"] = (
                    float(score) + 0.12 * category_match + 0.04 * brand_match + 0.08 * price_similarity
                )
                results.append(record)
        results.sort(key=lambda product: product["similarity_score"], reverse=True)
        results = results[: max(1, int(top_k))]

        requirements = {
            "category": row.get("Category"),
            "brand": None,
            "features": [],
            "intent": "similar",
            "original_query": f"Find products similar to {row.get('Product Name')}",
        }
        explanation = self.llm.generate_recommendation_response(
            query=f"Find products similar to {row.get('Product Name')} ({row.get('Product ID')})",
            requirements=requirements,
            products=results,
            conversation_context=f"Seed product: {row.to_dict()}",
        )
        result = {
            "query_product": row.to_dict(),
            "products": results,
            "explanation": explanation,
            "llm_status": self.llm.status(),
        }
        cache[cache_key] = result
        return result

    def get_products_by_ids(self, product_ids: List[str]) -> List[Dict[str, Any]]:
        records = []
        for pid in product_ids:
            row = get_product_by_id(self.df, str(pid))
            if row is not None:
                records.append(row.fillna("").to_dict())
        return records

    def all_products(self) -> List[Dict[str, Any]]:
        return dataframe_to_records(self.df)


_ENGINE_CACHE: Dict[str, RecommendationEngine] = {}


def get_recommendation_engine(
    data_path: Optional[str] = None,
    index_dir: Optional[str] = None,
    database_path: Optional[str] = None,
) -> RecommendationEngine:
    """Return a cached RecommendationEngine instance for the process/session."""
    key = (
        f"{data_path or os.getenv('PRODUCT_DATA_PATH','data/products.csv')}::"
        f"{index_dir or os.getenv('FAISS_INDEX_DIR','vectorstore/faiss_index')}::"
        f"{database_path or os.getenv('PRODUCT_DB_PATH','data/products.db')}"
    )
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = RecommendationEngine(
            data_path=data_path,
            index_dir=index_dir,
            database_path=database_path,
        )
    return _ENGINE_CACHE[key]
