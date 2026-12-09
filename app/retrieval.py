"""Hybrid retrieval: dense (+HyDE) and BM25 fused with Reciprocal Rank Fusion, then cross-encoder re-ranking."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .chunking import Chunk


@dataclass
class Hit:
    chunk: Chunk
    relevance: float            # sigmoid(cross-encoder) if mode == "rerank", else dense cosine
    mode: str                   # "rerank" | "dense"
    dense: float
    rrf: float
    vec: np.ndarray = field(repr=False, default=None)


class CrossEncoderReranker:
    def __init__(self, model: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model, device=device)

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        logits = np.asarray(self.model.predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-logits))


def make_reranker(settings):
    if not settings.rerank_enabled or settings.embed_backend == "hash":
        return None
    try:
        return CrossEncoderReranker(settings.rerank_model, settings.embed_device)
    except Exception as e:  # keep the system usable without the reranker
        print(f"[documind] reranker disabled: {e}")
        return None


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, store, embedder, reranker, settings):
        self.store, self.embedder, self.reranker, self.s = store, embedder, reranker, settings

    def retrieve(self, query: str, top_k: int | None = None, docs: list[str] | None = None,
                 hyde_text: str | None = None, rerank: bool = True) -> list[Hit]:
        s = self.s
        top_k = top_k or s.top_k
        self.store.refresh_if_stale()
        if not self.store.chunks:
            return []
        qvec = self.embedder.encode_query(query)
        n_cand = max(s.candidates, top_k)

        rankings = [[i for i, _ in self.store.dense_search(qvec, n_cand, docs)]]
        if hyde_text:
            hvec = self.embedder.encode_docs([hyde_text])[0]
            rankings.append([i for i, _ in self.store.dense_search(hvec, n_cand, docs)])
        rankings.append([i for i, _ in self.store.bm25_search(query, n_cand, docs)])

        fused = rrf_fuse([r for r in rankings if r], s.rrf_k)
        cand = sorted(fused, key=fused.get, reverse=True)[:n_cand]
        if not cand:
            return []
        vecs = self.store.emb[cand]
        dense = vecs @ qvec

        if rerank and self.reranker is not None:
            scores = self.reranker.score(query, [self.store.chunks[i].text for i in cand])
            mode = "rerank"
        else:
            scores, mode = dense, "dense"
        order = np.argsort(-np.asarray(scores))[:top_k]
        return [Hit(self.store.chunks[cand[j]], float(scores[j]), mode, float(dense[j]), fused[cand[j]], vecs[j].copy())
                for j in order]
