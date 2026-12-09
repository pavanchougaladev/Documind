"""Semantic, page-aware chunking.

Sentences are embedded; a chunk boundary is placed where smoothed adjacent-sentence similarity drops below a
percentile threshold (topic shift), or when the size cap is hit (with sentence overlap). Each chunk remembers the
page range it came from so every answer can cite document + page.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

import numpy as np

from .loaders import Page

_SENT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“(\[•-])')


@dataclass
class Chunk:
    id: str
    doc: str
    page_start: int
    page_end: int
    text: str
    idx: int

    @property
    def embed_text(self) -> str:
        # contextual header: lets the embedding know which document the passage belongs to
        return f"Document: {self.doc.rsplit('.', 1)[0]}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    words, out, cur = sentence.split(), [], ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > max_chars:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def _sentences_of(text: str) -> list[str]:
    try:  # prefer NLTK punkt when it is installed and its data is present
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(text)
    except Exception:
        return _SENT.split(text)


def split_sentences(text: str, max_chars: int = 1200) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = " ".join(para.split())
        if not para:
            continue
        for s in _sentences_of(para):
            s = s.strip()
            if not s:
                continue
            out.extend(_hard_split(s, max_chars) if len(s) > max_chars else [s])
    return out


def _semantic_breaks(texts: list[str], embedder, percentile: float) -> set[int]:
    if len(texts) < 4:
        return set()
    e = embedder.encode_docs(texts)
    sims = np.einsum("ij,ij->i", e[:-1], e[1:])
    k = 3
    smooth = np.convolve(np.pad(sims, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    thr = np.percentile(smooth, percentile)
    return {i + 1 for i, v in enumerate(smooth) if v < thr}   # a new chunk may start at sentence i+1


def chunk_pages(pages: list[Page], embedder, s, doc_name: str | None = None) -> list[Chunk]:
    sents: list[tuple[str, int]] = []
    for p in pages:
        for sent in split_sentences(p.text, s.chunk_max_chars):
            sents.append((sent, p.page))
    if not sents:
        return []
    name = doc_name or pages[0].doc
    breaks = _semantic_breaks([x[0] for x in sents], embedder, s.sem_percentile)

    groups: list[list[tuple[str, int]]] = []
    cur: list[tuple[str, int]] = []
    cur_len = 0
    for i, (sent, pg) in enumerate(sents):
        add = len(sent) + 1
        too_big = cur and cur_len + add > s.chunk_max_chars
        topic_shift = cur and i in breaks and cur_len >= s.chunk_min_chars
        if too_big or topic_shift:
            groups.append(cur)
            cur = cur[-s.overlap_sentences:] if (too_big and s.overlap_sentences) else []
            cur_len = sum(len(x[0]) + 1 for x in cur)
        cur.append((sent, pg))
        cur_len += add
    if cur:
        groups.append(cur)
    # fold a tiny trailing chunk into its predecessor
    if len(groups) > 1 and sum(len(x[0]) for x in groups[-1]) < s.chunk_min_chars / 2:
        tail = groups.pop()
        groups[-1] = groups[-1] + [t for t in tail if t not in groups[-1]]

    tag = hashlib.sha1(name.encode()).hexdigest()[:8]
    return [
        Chunk(id=f"{tag}-{i:05d}", doc=name, page_start=min(p for _, p in g), page_end=max(p for _, p in g),
              text=" ".join(t for t, _ in g), idx=i)
        for i, g in enumerate(groups)
    ]
