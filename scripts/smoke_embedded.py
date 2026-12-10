# Smoke test for EMBEDDED_API mode: spawns the FastAPI backend in-process
# (the pattern Streamlit Community Cloud uses) and verifies /health answers.
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.update({
    "EMBEDDED_API": "true",
    "EMBEDDED_API_PORT": "8010",
    "API_URL": "http://127.0.0.1:8010",
    "EMBEDDED_API_WAIT": "300",
})

import requests  # noqa: E402

from app.embedded import start_embedded_api  # noqa: E402

t0 = time.time()
url = start_embedded_api(default_url="http://127.0.0.1:8010")
print(f"embedded API ready in {time.time() - t0:.1f}s -> {url}")

h = requests.get(f"{url}/health", timeout=30).json()
print("health:", json.dumps({k: h.get(k) for k in ("status", "documents", "llm", "llm_ready")}))
print("documents list:", requests.get(f"{url}/documents", timeout=30).json())

ok = h.get("status") == "ok" and url == "http://127.0.0.1:8010"
print("EMBEDDED SMOKE:", "PASS" if ok else "FAIL")
