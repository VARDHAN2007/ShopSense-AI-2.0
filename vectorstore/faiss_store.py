"""FAISS vector store for semantic product search.

Primary backend: FAISS (IndexFlatIP with normalized embeddings for cosine
similarity). If FAISS is unavailable in the runtime (e.g. native DLL blocked),
the module falls back to a NumPy-based index with the same search behavior so
the project remains functional. The index/embeddings are persisted to disk with
metadata (product IDs and dataset hash) to avoid regenerating embeddings when the
dataset has not changed.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - handled at runtime
    faiss = None  # type: ignore

from models.embedding_model import generate_embeddings, get_embedding_model_name
from utils.data_loader import build_product_text, get_project_root


class VectorStoreError(Exception):
    """Raised when the vector store cannot be built, loaded, or queried."""


class NumpyVectorIndex:
    """Minimal FAISS-like index using NumPy cosine similarity (dot product)."""

    def __init__(self, embeddings: np.ndarray):
        self.embeddings = np.asarray(embeddings, dtype="float32")
        if self.embeddings.ndim != 2:
            raise VectorStoreError("Embeddings matrix must be 2-dimensional.")

    @property
    def ntotal(self) -> int:
        return int(self.embeddings.shape[0])

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(queries, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[0] == 0 or self.embeddings.shape[0] == 0:
            scores = np.empty((q.shape[0], 0), dtype="float32")
            indices = np.empty((q.shape[0], 0), dtype="int64")
            return scores, indices

        # Defensive normalization for cosine similarity.
        q_norm = np.linalg.norm(q, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1.0
        q = q / q_norm

        e_norm = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        e_norm[e_norm == 0] = 1.0
        emb = self.embeddings / e_norm

        sims = np.dot(q, emb.T)  # (nq, n_items)
        k = max(1, min(int(k), sims.shape[1]))
        # Top-k indices by similarity (descending)
        idx_part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        row_indices = np.arange(sims.shape[0])[:, None]
        top_scores = sims[row_indices, idx_part]
        order = np.argsort(-top_scores, axis=1)
        sorted_idx = idx_part[row_indices, order]
        sorted_scores = top_scores[row_indices, order]
        return sorted_scores.astype("float32"), sorted_idx.astype("int64")


def _default_index_dir() -> Path:
    root = get_project_root()
    rel = os.getenv("FAISS_INDEX_DIR", "vectorstore/faiss_index")
    path = Path(rel)
    if not path.is_absolute():
        path = root / path
    return path


def _index_paths(index_dir: Path) -> Tuple[Path, Path, Path]:
    # FAISS binary index (when available), NumPy embeddings fallback, metadata.
    return index_dir / "products.index", index_dir / "embeddings.npy", index_dir / "metadata.json"


def _compute_dataset_hash(df: pd.DataFrame) -> str:
    # Hash stable, relevant columns to detect dataset changes.
    cols = [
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
    subset = df[cols].copy() if all(c in df.columns for c in cols) else df.copy()
    payload = subset.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cached_store(index_dir_path: Path, dataset_hash: str, product_ids: List[str]) -> Optional[Dict[str, Any]]:
    index_path, emb_path, meta_path = _index_paths(index_dir_path)
    if not meta_path.exists():
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception:
        return None

    if metadata.get("dataset_hash") != dataset_hash or metadata.get("product_ids") != product_ids:
        return None
    if metadata.get("embedding_model") != get_embedding_model_name():
        return None

    backend = metadata.get("backend")
    # Prefer FAISS when requested/available and index file exists.
    if backend == "faiss" and faiss is not None and index_path.exists():
        try:
            index = faiss.read_index(str(index_path))
            return {
                "index": index,
                "product_ids": product_ids,
                "metadata": metadata,
                "index_dir": str(index_dir_path),
                "loaded_from_cache": True,
            }
        except Exception:
            return None

    # NumPy fallback cache (or environments where FAISS can't load).
    if emb_path.exists():
        try:
            embeddings = np.load(emb_path)
            index = NumpyVectorIndex(embeddings)
            metadata = dict(metadata)
            metadata.setdefault("backend", "numpy")
            metadata.setdefault("index_type", "NumpyCosineIndex")
            return {
                "index": index,
                "product_ids": product_ids,
                "metadata": metadata,
                "index_dir": str(index_dir_path),
                "loaded_from_cache": True,
            }
        except Exception:
            return None

    # If only FAISS index exists but FAISS isn't loadable now, we cannot reuse it safely.
    return None


def build_faiss_index(df: pd.DataFrame, index_dir: Optional[str | Path] = None, force_rebuild: bool = False) -> Dict[str, Any]:
    """Build or load a vector index for the product dataset.

    Uses FAISS when available; otherwise falls back to a NumPy cosine-similarity
    index. Returns a dict containing the index, product_ids order, and metadata.
    """
    if df is None or df.empty:
        raise VectorStoreError("Cannot build a vector index from an empty dataset.")

    index_dir_path = Path(index_dir) if index_dir else _default_index_dir()
    if not index_dir_path.is_absolute():
        index_dir_path = get_project_root() / index_dir_path
    index_dir_path.mkdir(parents=True, exist_ok=True)

    index_path, emb_path, meta_path = _index_paths(index_dir_path)
    dataset_hash = _compute_dataset_hash(df)
    product_ids = df["Product ID"].astype(str).tolist()

    if not force_rebuild:
        cached = _load_cached_store(index_dir_path, dataset_hash, product_ids)
        if cached is not None:
            return cached

    texts = [build_product_text(row) for _, row in df.iterrows()]
    text_signatures = [
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        for text in texts
    ]
    text_signatures_by_id = dict(zip(product_ids, text_signatures))
    embeddings = None
    reused: Dict[str, np.ndarray] = {}
    if not force_rebuild and meta_path.exists() and emb_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                previous_metadata = json.load(f)
            if previous_metadata.get("embedding_model") == get_embedding_model_name():
                previous_embeddings = np.load(emb_path)
                previous_ids = previous_metadata.get("product_ids", [])
                previous_signatures = previous_metadata.get("product_signatures", [])
                if (
                    previous_embeddings.ndim == 2
                    and len(previous_ids) == previous_embeddings.shape[0]
                    and len(previous_signatures) == len(previous_ids)
                ):
                    reused = {
                        str(product_id): previous_embeddings[index]
                        for index, (product_id, signature) in enumerate(zip(previous_ids, previous_signatures))
                        if signature == text_signatures_by_id.get(str(product_id))
                    }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            reused = {}

    changed_indices = [index for index, product_id in enumerate(product_ids) if product_id not in reused]
    new_vectors = (
        generate_embeddings([texts[index] for index in changed_indices], normalize=True)
        if changed_indices
        else np.empty((0, 0), dtype="float32")
    )
    if reused:
        dimension = next(iter(reused.values())).shape[0]
        if new_vectors.size and new_vectors.shape[1] != dimension:
            reused = {}
            changed_indices = list(range(len(texts)))
            new_vectors = generate_embeddings(texts, normalize=True)
    if reused:
        embeddings = np.empty((len(product_ids), dimension), dtype="float32")
        new_index = 0
        for index, product_id in enumerate(product_ids):
            if product_id in reused:
                embeddings[index] = reused[product_id]
            else:
                embeddings[index] = new_vectors[new_index]
                new_index += 1
    else:
        embeddings = new_vectors
    if embeddings.size == 0:
        raise VectorStoreError("Embedding generation returned empty vectors.")

    dim = int(embeddings.shape[1])
    # Always persist embeddings for portability/fallback reuse.
    np.save(emb_path, embeddings.astype("float32"))

    backend = "faiss" if faiss is not None else "numpy"
    index_type = "IndexFlatIP" if faiss is not None else "NumpyCosineIndex"

    if faiss is not None:
        try:
            index = faiss.IndexFlatIP(dim)  # cosine similarity when vectors are normalized
            index.add(embeddings.astype("float32"))
            faiss.write_index(index, str(index_path))
        except Exception:
            # If FAISS exists but fails at runtime, use NumPy index.
            index = NumpyVectorIndex(embeddings)
            backend = "numpy"
            index_type = "NumpyCosineIndex"
            if index_path.exists():
                try:
                    index_path.unlink()
                except Exception:
                    pass
    else:
        index = NumpyVectorIndex(embeddings)
        if index_path.exists():
            try:
                index_path.unlink()
            except Exception:
                pass

    metadata = {
        "dataset_hash": dataset_hash,
        "product_ids": product_ids,
        "product_signatures": text_signatures,
        "embedding_model": get_embedding_model_name(),
        "num_products": len(product_ids),
        "embedding_dim": dim,
        "index_type": index_type,
        "backend": backend,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "index": index,
        "product_ids": product_ids,
        "metadata": metadata,
        "index_dir": str(index_dir_path),
        "loaded_from_cache": False,
    }


def search_similar_products(
    index,
    query_embedding: np.ndarray,
    product_ids: List[str],
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """Search the vector index and return list of (product_id, score)."""
    if index is None:
        raise VectorStoreError("Vector index is not available.")
    if query_embedding is None or getattr(query_embedding, "size", 0) == 0:
        raise VectorStoreError("Query embedding is empty.")

    k = max(1, min(int(top_k), len(product_ids) if product_ids else 0))
    if k == 0:
        return []

    query = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
    # Normalize defensively for cosine/IP search.
    norm = np.linalg.norm(query, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    query = query / norm

    try:
        scores, indices = index.search(query, k)
    except Exception as exc:
        raise VectorStoreError(f"Vector search failed: {exc}") from exc

    results: List[Tuple[str, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0 or idx >= len(product_ids):
            continue
        results.append((str(product_ids[idx]), float(score)))
    return results

