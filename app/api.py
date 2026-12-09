"""FastAPI backend. Run: uvicorn app.api:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import hmac
import json
import re
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .config import get_settings
from .deps import get_engine
from .jobs import JobManager
from .loaders import SUPPORTED_EXT
from .monitoring import CHUNKS, DOCS, observe_result, system_stats

S = get_settings()
app = FastAPI(title="DocuMind API", version="1.0.0")
_jobs: JobManager | None = None


def engine():
    return get_engine()


def jobs() -> JobManager:
    global _jobs
    if _jobs is None:
        _jobs = JobManager(S, engine())
    return _jobs


def auth(x_api_key: str | None = Header(default=None)) -> None:
    if S.api_key and not hmac.compare_digest(x_api_key or "", S.api_key):
        raise HTTPException(401, "Invalid or missing X-API-Key")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", max_length=64, pattern=r"^[\w-]+$")
    docs: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    hyde: bool | None = None
    rerank: bool | None = None
    agentic: bool | None = None
    stream: bool = False


def _safe_name(name: str) -> str:
    name = re.sub(r"[^\w.\- ]", "_", Path(name or "upload").name).strip(". ") or "upload"
    return name[:150]


@app.get("/health")
def health():
    e = engine()
    return {"status": "ok", "llm": e.llm.name, "llm_ready": e.llm.healthy(),
            "reranker": e.retriever.reranker is not None, "documents": len(e.store.docs), "chunks": len(e.store.chunks)}


@app.get("/system", dependencies=[Depends(auth)])
def system():
    return system_stats()


@app.get("/metrics")
def metrics():
    e = engine()
    DOCS.set(len(e.store.docs))
    CHUNKS.set(len(e.store.chunks))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/documents", dependencies=[Depends(auth)], status_code=202)
async def upload(files: list[UploadFile] = File(...)):
    S.upload_dir.mkdir(parents=True, exist_ok=True)
    limit, out = S.max_upload_mb * 2**20, []
    for f in files:
        name = _safe_name(f.filename)
        if Path(name).suffix.lower() not in SUPPORTED_EXT:
            raise HTTPException(415, f"{name}: unsupported type (allowed: {', '.join(sorted(SUPPORTED_EXT))})")
        dest, size = S.upload_dir / name, 0
        with open(dest, "wb") as fh:
            while chunk := await f.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    fh.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"{name} exceeds {S.max_upload_mb} MB")
                fh.write(chunk)
        out.append({"name": name, "job_id": jobs().submit(dest, name)})
    return out


@app.get("/jobs/{job_id}", dependencies=[Depends(auth)])
def job(job_id: str):
    st = jobs().status(job_id)
    if st is None:
        raise HTTPException(404, "Unknown job")
    return st


@app.get("/documents", dependencies=[Depends(auth)])
def list_documents():
    e = engine()
    e.store.refresh_if_stale()
    return e.store.list_documents()


@app.delete("/documents/{name}", dependencies=[Depends(auth)])
def delete_document(name: str):
    if not engine().store.delete_document(name):
        raise HTTPException(404, "Document not found")
    (S.upload_dir / _safe_name(name)).unlink(missing_ok=True)
    return {"deleted": name}


@app.post("/ask", dependencies=[Depends(auth)])
def ask(req: AskRequest):
    opts = dict(docs=req.docs, top_k=req.top_k, hyde=req.hyde, rerank=req.rerank, agentic=req.agentic)
    e = engine()
    if not req.stream:
        res = e.ask(req.question, req.session_id, **opts)
        observe_result(res)
        return res

    def events():
        for ev in e.ask_stream(req.question, req.session_id, **opts):
            if ev["type"] == "final":
                observe_result(ev["result"])
            yield f"data: {json.dumps(ev)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.delete("/sessions/{session_id}", dependencies=[Depends(auth)])
def clear_session(session_id: str):
    engine().clear_session(session_id)
    return {"cleared": session_id}


@app.post("/voice/transcribe", dependencies=[Depends(auth)])
async def voice_transcribe(audio: UploadFile = File(...)):
    from .voice import transcribe
    try:
        return {"text": transcribe(await audio.read(), S.whisper_model)}
    except RuntimeError as e:
        raise HTTPException(501, str(e))


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.post("/voice/speak", dependencies=[Depends(auth)])
def voice_speak(req: SpeakRequest):
    from .voice import speak
    try:
        return Response(speak(req.text), media_type="audio/wav")
    except RuntimeError as e:
        raise HTTPException(501, str(e))
