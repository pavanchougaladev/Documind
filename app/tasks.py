"""Celery worker for heavy ingestion. Run: celery -A app.tasks.celery_app worker -l info -c 2"""
from pathlib import Path

from celery import Celery

from .config import get_settings
from .deps import get_engine

_s = get_settings()
celery_app = Celery("documind", broker=_s.redis_url, backend=_s.redis_url)
celery_app.conf.update(task_track_started=True, result_expires=3600)


@celery_app.task(bind=True, name="documind.ingest")
def ingest_task(self, path: str, name: str):
    def cb(stage: str, pct: int):
        self.update_state(state="PROGRESS", meta={"stage": stage, "pct": pct})
    return get_engine().ingest_file(Path(path), name, cb)
