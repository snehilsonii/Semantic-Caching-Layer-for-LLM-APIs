"""
Wraps SentenceTransformer so it is loaded exactly once per process
(at app startup, not per-request) and exposes a small, typed interface.
"""
from __future__ import annotations

import hashlib
import logging
import threading

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingModel:
    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        # SentenceTransformer's encode() is not guaranteed thread-safe
        # for concurrent calls on the same instance in all backends;
        # a lock keeps this correct under FastAPI's threadpool for
        # sync-in-async calls. Throughput can be improved later with
        # request batching if this becomes a bottleneck.
        self._lock = threading.Lock()

    def load(self) -> None:
        logger.info("loading_embedding_model", extra={"model": self._model_name})
        self._model = SentenceTransformer(self._model_name)
        # Warm up so the first real request doesn't pay a cold-start cost.
        self._model.encode("warmup")
        logger.info("embedding_model_ready")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def encode(self, text: str) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("EmbeddingModel.load() must be called before encode()")
        with self._lock:
            return self._model.encode(text).astype(np.float32)


def cache_key_for(query: str) -> str:
    """Normalized so trivially different inputs (casing, whitespace)
    still hit the same cache entry."""
    normalized = query.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
