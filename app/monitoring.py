"""Prometheus metrics + live system stats (CPU / RAM) for the dashboard."""
from __future__ import annotations

import os

import psutil
from prometheus_client import Counter, Gauge, Histogram

QUERIES = Counter("documind_queries_total", "Questions asked", ["outcome"])           # answered | refused
STAGE = Histogram("documind_stage_seconds", "Latency per pipeline stage", ["stage"],
                  buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 30, 60))
INGEST = Counter("documind_ingest_total", "Ingestion jobs", ["status"])
DOCS = Gauge("documind_documents", "Indexed documents")
CHUNKS = Gauge("documind_chunks", "Indexed chunks")
CONFIDENCE = Histogram("documind_confidence", "Answer confidence", buckets=(0.1, 0.2, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.0))

_proc = psutil.Process(os.getpid())


def system_stats() -> dict:
    vm = psutil.virtual_memory()
    return {"cpu_percent": psutil.cpu_percent(interval=None), "ram_percent": vm.percent,
            "ram_used_mb": round(vm.used / 2**20), "ram_total_mb": round(vm.total / 2**20),
            "process_rss_mb": round(_proc.memory_info().rss / 2**20)}


def observe_result(result: dict) -> None:
    QUERIES.labels("answered" if result["grounded"] else "refused").inc()
    for stage, sec in result["timings"].items():
        STAGE.labels(stage).observe(sec)
    if result["grounded"]:
        CONFIDENCE.observe(result["confidence"])
