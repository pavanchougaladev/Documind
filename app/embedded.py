"""Run the FastAPI backend in-process for single-service deploys.

Used by the Streamlit dashboard on Streamlit Community Cloud, where only one
process can run: with EMBEDDED_API=true the UI starts uvicorn on a local port
and points API_URL at it. Local development is unaffected — without the flag
this is a no-op and the standalone backend is used.
"""
from __future__ import annotations

import os
import threading
import time

import requests


def start_embedded_api(default_url: str = "http://localhost:8000") -> str:
    """Spawn uvicorn on a loopback port (once per process) and wait until
    /health answers. Returns the base URL the UI should call."""
    if os.getenv("EMBEDDED_API", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return default_url

    import uvicorn

    host, port = "127.0.0.1", int(os.getenv("EMBEDDED_API_PORT", "8000"))
    base = f"http://{host}:{port}"
    health = f"{base}/health"

    from .api import app as api_app

    threading.Thread(
        target=lambda: uvicorn.run(api_app, host=host, port=port, log_level="warning"),
        daemon=True,
    ).start()

    # Single-flight readiness probe: one long request lets the engine warm up
    # inside the handler instead of piling up concurrent /health calls.
    deadline = time.time() + int(os.getenv("EMBEDDED_API_WAIT", "300"))
    while time.time() < deadline:
        try:
            if requests.get(health, timeout=120).ok:
                return base
        except requests.RequestException:
            pass
        time.sleep(2)
    raise RuntimeError(f"embedded API on {base} did not become healthy in time")
