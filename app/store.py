"""Persistent hybrid index: dense vectors (FAISS, numpy fallback) + BM25 keyword index, with per-document management."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from .chunking import Chunk

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None

_STOP = set("a an and are as at be by for from has have he in is it its of on or that the this to was were will with".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class VectorStore:
    def __init__(self, index_dir: Path, dim: int):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.RLock()
        self.chunks: list[Chunk] = []
        self.emb = np.zeros((0, dim), dtype=np.float32)
        self.docs: dict[str, dict] = {}
        self._faiss = None
        self._bm25 = None
        self._version = 0
        self.load()

    # ---------------- persistence ----------------
    def _p(self, name: str) -> Path:
        return self.dir / name

    def load(self) -> None:
        with self._lock:
            meta = self._p("meta.json")
            if not meta.exists():
                return
            self._version = json.loads(meta.read_text())["version"]
            self.docs = json.loads(self._p("docs.json").read_text())
            self.chunks = [Chunk.from_dict(json.loads(l)) for l in self._p("chunks.jsonl").read_text().splitlines() if l]
            with open(self._p("emb.npy"), "rb") as f:
                self.emb = np.load(f)
            if self.emb.shape[0] and self.emb.shape[1] != self.dim:
                raise ValueError(f"Index dim {self.emb.shape[1]} != model dim {self.dim}: embedding model changed; re-ingest.")
            self._rebuild()

    def save(self) -> None:
        with self._lock:
            self._version = int(time.time() * 1000)
            tmp = {n: self._p(n + ".tmp") for n in ("docs.json", "chunks.jsonl", "emb.npy", "meta.json")}
            tmp["docs.json"].write_text(json.dumps(self.docs))
            tmp["chunks.jsonl"].write_text("\n".join(json.dumps(c.to_dict()) for c in self.chunks))
            with open(tmp["emb.npy"], "wb") as f:
                np.save(f, self.emb)
            tmp["meta.json"].write_text(json.dumps({"version": self._version}))
            for n in ("docs.json", "chunks.jsonl", "emb.npy", "meta.json"):   # meta last = commit marker
                os.replace(tmp[n], self._p(n))

    def refresh_if_stale(self) -> None:
        """Pick up writes made by another process (e.g. a Celery worker)."""
        meta = self._p("meta.json")
        try:
            v = json.loads(meta.read_text())["version"]
        except Exception:
            return
        if v != self._version:
            self.load()

    # ---------------- indexes ----------------
    def _rebuild(self) -> None:
        self._bm25 = None
        self._faiss = None
        n = len(self.chunks)
        if faiss is not None and n:
            if n > 100_000:
                idx = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
            else:
                idx = faiss.IndexFlatIP(self.dim)
            idx.add(self.emb)
            self._faiss = idx

    def _get_bm25(self):
        if self._bm25 is None and self.chunks:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in self.chunks])
        return self._bm25

    # ---------------- documents ----------------
    def _remove_nolock(self, name: str) -> bool:
        keep = [i for i, c in enumerate(self.chunks) if c.doc != name]
        if len(keep) == len(self.chunks):
            return False
        self.chunks = [self.chunks[i] for i in keep]
        self.emb = self.emb[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        self.docs.pop(name, None)
        return True

    def add_document(self, name: str, info: dict, chunks: list[Chunk], embs: np.ndarray) -> None:
        with self._lock:
            self._remove_nolock(name)
            self.chunks.extend(chunks)
            self.emb = np.vstack([self.emb, embs.astype(np.float32)]) if len(self.emb) else embs.astype(np.float32)
            self.docs[name] = {**info, "chunks": len(chunks), "added": time.strftime("%Y-%m-%d %H:%M:%S")}
            self._rebuild()
            self.save()

    def delete_document(self, name: str) -> bool:
        with self._lock:
            ok = self._remove_nolock(name)
            if ok:
                self._rebuild()
                self.save()
            return ok

    def list_documents(self) -> list[dict]:
        return [{"name": n, **v} for n, v in sorted(self.docs.items())]

    # ---------------- search ----------------
    def _mask_idx(self, docs: list[str] | None) -> np.ndarray:
        names = set(docs or [])
        return np.array([i for i, c in enumerate(self.chunks) if c.doc in names], dtype=np.int64)

    def dense_search(self, qvec: np.ndarray, k: int, docs: list[str] | None = None) -> list[tuple[int, float]]:
        with self._lock:
            n = len(self.chunks)
            if n == 0:
                return []
            if not docs and self._faiss is not None:
                D, I = self._faiss.search(qvec[None].astype(np.float32), min(k, n))
                return [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0]
            idxs = self._mask_idx(docs) if docs else np.arange(n)
            if len(idxs) == 0:
                return []
            sims = self.emb[idxs] @ qvec
            top = np.argsort(-sims)[:k]
            return [(int(idxs[j]), float(sims[j])) for j in top]

    def bm25_search(self, query: str, k: int, docs: list[str] | None = None) -> list[tuple[int, float]]:
        with self._lock:
            bm = self._get_bm25()
            toks = tokenize(query)
            if bm is None or not toks:
                return []
            scores = np.asarray(bm.get_scores(toks))
            if docs:
                allowed = np.zeros(len(scores), dtype=bool)
                allowed[self._mask_idx(docs)] = True
                scores = np.where(allowed, scores, 0.0)
            top = np.argsort(-scores)[:k]
            return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
