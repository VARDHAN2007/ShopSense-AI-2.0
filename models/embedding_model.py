"""Sentence Transformer embedding utilities.

Uses a lightweight model (default: all-MiniLM-L6-v2) to convert product text
and user queries into numerical vectors for semantic search.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from typing import Iterable, List

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - handled at runtime
    SentenceTransformer = None  # type: ignore


_MODEL_LOCK = threading.Lock()
_MODEL_INSTANCE: SentenceTransformer | None = None
_MODEL_NAME_LOADED: str | None = None


class EmbeddingModelError(Exception):
    """Raised when embeddings cannot be generated."""


def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _load_model_cached(model_name: str):
    if SentenceTransformer is None:
        raise EmbeddingModelError(
            "sentence-transformers is not installed. Install dependencies from requirements.txt."
        )
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingModelError(
            f"Failed to load embedding model '{model_name}'. "
            "Check your internet connection for first-time download or install the model locally. "
            f"Details: {exc}"
        ) from exc


def get_embedding_model(model_name: str | None = None):
    """Return a cached SentenceTransformer model instance."""
    global _MODEL_INSTANCE, _MODEL_NAME_LOADED
    name = model_name or get_embedding_model_name()
    with _MODEL_LOCK:
        if _MODEL_INSTANCE is not None and _MODEL_NAME_LOADED == name:
            return _MODEL_INSTANCE
        model = _load_model_cached(name)
        _MODEL_INSTANCE = model
        _MODEL_NAME_LOADED = name
        return model


def generate_embeddings(
    texts: Iterable[str],
    model_name: str | None = None,
    normalize: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    """Generate embeddings for a list/iterable of texts."""
    items: List[str] = ["" if t is None else str(t) for t in texts]
    if not items:
        return np.empty((0, 0), dtype="float32")

    model = get_embedding_model(model_name)
    try:
        vectors = model.encode(
            items,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
    except Exception as exc:
        raise EmbeddingModelError(f"Failed to generate embeddings: {exc}") from exc

    if vectors.dtype != np.float32:
        vectors = vectors.astype("float32")
    return vectors


def generate_query_embedding(query: str, model_name: str | None = None) -> np.ndarray:
    """Generate a single normalized embedding vector for a user query."""
    if not query or not str(query).strip():
        raise EmbeddingModelError("Cannot generate an embedding for an empty query.")
    vec = generate_embeddings([str(query)], model_name=model_name, normalize=True)
    return vec[0]
