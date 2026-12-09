"""Evaluate retrieval quality + out-of-scope refusal, and calibrate the grounding threshold.

Dataset (JSON list):
  {"question": "...", "doc": "file.pdf", "pages": [12, 13], "answerable": true}
  {"question": "Who won the 2018 world cup?", "answerable": false}

Usage: python scripts/evaluate.py eval.json [--k 5]
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.deps import get_engine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    e = get_engine()
    data = json.loads(Path(a.dataset).read_text())
    hits_at_k, rr, lat, pos_scores, neg_scores = [], [], [], [], []
    for item in data:
        t = time.time()
        hits = e.retriever.retrieve(item["question"], top_k=a.k)
        lat.append(time.time() - t)
        top = hits[0].relevance if hits else 0.0
        if not item.get("answerable", True):
            neg_scores.append(top)
            continue
        pos_scores.append(top)
        rank = next((i for i, h in enumerate(hits, 1)
                     if h.chunk.doc == item["doc"] and any(h.chunk.page_start <= p <= h.chunk.page_end for p in item["pages"])), None)
        hits_at_k.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
    print(f"answerable: {len(hits_at_k)}  unanswerable: {len(neg_scores)}")
    if hits_at_k:
        print(f"Hit@{a.k}: {sum(hits_at_k) / len(hits_at_k):.3f}   MRR: {st.mean(rr):.3f}")
    print(f"retrieval latency p50 {st.median(lat)*1000:.0f} ms   p95 {sorted(lat)[int(.95 * (len(lat) - 1))]*1000:.0f} ms")
    if pos_scores and neg_scores:
        best = max(((sum(p >= t for p in pos_scores) / len(pos_scores) + sum(n < t for n in neg_scores) / len(neg_scores)) / 2, t)
                   for t in sorted(set(pos_scores + neg_scores)))
        mode = "MIN_RERANK_SCORE" if e.retriever.reranker else "MIN_DENSE_SIM"
        print(f"Suggested {mode}={best[1]:.3f}  (balanced accuracy {best[0]:.3f})")


if __name__ == "__main__":
    main()
