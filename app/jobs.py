"""Async ingestion: in-process thread pool by default, Celery + Redis when USE_CELERY=true."""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .monitoring import INGEST


class JobManager:
    def __init__(self, settings, engine):
        self.s, self.engine = settings, engine
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(self, path: Path, name: str) -> str:
        if self.s.use_celery:
            from .tasks import ingest_task
            return ingest_task.delay(str(path), name).id
        jid = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[jid] = {"id": jid, "name": name, "status": "queued", "stage": "queued", "pct": 0}
        self._pool.submit(self._run, jid, path, name)
        return jid

    def _update(self, jid: str, **kw) -> None:
        with self._lock:
            self._jobs[jid].update(kw)

    def _run(self, jid: str, path: Path, name: str) -> None:
        self._update(jid, status="running")
        try:
            res = self.engine.ingest_file(path, name, lambda stage, pct: self._update(jid, stage=stage, pct=pct))
            self._update(jid, status="done", pct=100, result=res)
            INGEST.labels("ok").inc()
        except Exception as e:  # report to the client instead of killing the worker
            self._update(jid, status="failed", error=str(e))
            INGEST.labels("failed").inc()

    def status(self, jid: str) -> dict | None:
        if self.s.use_celery:
            from celery.result import AsyncResult
            from .tasks import celery_app
            r = AsyncResult(jid, app=celery_app)
            m = {"PENDING": "queued", "STARTED": "running", "PROGRESS": "running", "SUCCESS": "done", "FAILURE": "failed"}
            out = {"id": jid, "status": m.get(r.state, r.state.lower())}
            if r.state == "PROGRESS":
                out.update(r.info or {})
            elif r.state == "SUCCESS":
                out.update(pct=100, result=r.result)
            elif r.state == "FAILURE":
                out["error"] = str(r.result)
            return out
        with self._lock:
            return dict(self._jobs[jid]) if jid in self._jobs else None
