"""Embedding backends. `st` = sentence-transformers (BGE by default); `hash` = dependency-free fallback for tests/CI."""
from __future__ import annotations

import re
import zlib
from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    dim: int

    @abstractmethod
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def encode_query(self, text: str) -> np.ndarray: ...


class STEmbedder(BaseEmbedder):
    def __init__(self, model: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        name = model.lower()
        if "bge" in name and "m3" not in name:
            self._q, self._d = "Represent this sentence for searching relevant passages: ", ""
        elif "e5" in name:
            self._q, self._d = "query: ", "passage: "
        else:
            self._q = self._d = ""
        self._cache: dict[str, np.ndarray] = {}

    def _enc(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._enc([self._d + t for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        if text not in self._cache:
            if len(self._cache) > 512:
                self._cache.clear()
            self._cache[text] = self._enc([self._q + text])[0]
        return self._cache[text]


class HashEmbedder(BaseEmbedder):
    """Feature-hashing bag of unigrams+bigrams. Deterministic, no downloads. NOT for production quality."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for g in grams:
            h = zlib.crc32(g.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def make_embedder(settings) -> BaseEmbedder:
    if settings.embed_backend == "hash":
        return HashEmbedder()
    return STEmbedder(settings.embed_model, settings.embed_device)
