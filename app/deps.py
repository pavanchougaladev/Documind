"""Singleton wiring of the engine (shared by API, CLI and Celery workers)."""
from __future__ import annotations

import threading
from functools import lru_cache

from .config import Settings, get_settings
from .embeddings import make_embedder
from .llm import make_llm
from .pipeline import DocuMind
from .retrieval import Retriever, make_reranker
from .store import VectorStore


def build_engine(settings: Settings | None = None) -> DocuMind:
    s = settings or get_settings()
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    embedder = make_embedder(s)
    store = VectorStore(s.index_dir, embedder.dim)
    retriever = Retriever(store, embedder, make_reranker(s), s)
    return DocuMind(s, embedder, store, retriever, make_llm(s))


_engine_lock = threading.Lock()


@lru_cache(maxsize=1)
def _build_once() -> DocuMind:
    return build_engine()


def get_engine() -> DocuMind:
    # Serialize first construction: lru_cache alone lets concurrent callers
    # (readiness probes, dashboard polls) each start a full model load.
    with _engine_lock:
        return _build_once()
