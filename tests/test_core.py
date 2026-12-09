"""Offline tests: hash embedder + extractive LLM, so no model downloads are needed."""
import dataclasses
import textwrap

import fitz
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_engine

FRAUD = [
    "Fraud detection systems score every card transaction in real time. The model uses XGBoost with SHAP explanations. "
    "Analysts review transactions whose risk score exceeds the decision threshold. False positives frustrate customers.",
    "The inference latency target is under 100 milliseconds per transaction. Models are deployed on AWS Lambda behind API Gateway. "
    "Prometheus and Grafana track drift and latency in production.",
]
PRICING = [
    "Dynamic pricing adjusts product prices using demand forecasts and competitor prices. Reinforcement learning agents learn pricing policies. "
    "Flash sale detection applies emergency multipliers when order spikes occur.",
]


def make_pdf(path, pages):
    doc = fitz.open()
    for body in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 780), textwrap.fill(body, 90), fontsize=11)
    doc.save(path)


@pytest.fixture()
def eng(tmp_path):
    s = dataclasses.replace(Settings.from_env(), data_dir=tmp_path, embed_backend="hash", rerank_enabled=False,
                            llm_provider="extractive", min_dense_sim=0.18, chunk_min_chars=120, chunk_max_chars=500)
    e = build_engine(s)
    make_pdf(tmp_path / "fraud.pdf", FRAUD)
    make_pdf(tmp_path / "pricing.pdf", PRICING)
    for n in ("fraud.pdf", "pricing.pdf"):
        e.ingest_file(tmp_path / n)
    return e


def test_ingest_and_idempotent(eng, tmp_path):
    assert set(eng.store.docs) == {"fraud.pdf", "pricing.pdf"}
    assert eng.ingest_file(tmp_path / "fraud.pdf")["status"] == "unchanged"


def test_answer_cites_correct_doc_and_page(eng):
    r = eng.ask("What is the inference latency target per transaction?")
    assert r["grounded"]
    top = r["citations"][0]
    assert top["doc"] == "fraud.pdf" and top["page_start"] <= 2 <= top["page_end"]


def test_out_of_scope_is_refused(eng):
    r = eng.ask("Who won the football world cup in 2018?")
    assert not r["grounded"] and r["citations"] == []


def test_doc_filter(eng):
    r = eng.ask("flash sale emergency multipliers", docs=["pricing.pdf"])
    assert r["grounded"] and all(c["doc"] == "pricing.pdf" for c in r["sources"])
    assert eng.retriever.retrieve("flash sale", docs=["fraud.pdf"], rerank=False)[0].chunk.doc == "fraud.pdf"


def test_delete_and_persistence(eng, tmp_path):
    assert eng.store.delete_document("pricing.pdf")
    assert [d["name"] for d in eng.store.list_documents()] == ["fraud.pdf"]
    from app.store import VectorStore
    again = VectorStore(eng.s.index_dir, eng.embedder.dim)
    assert len(again.chunks) == len(eng.store.chunks)


def test_empty_index_message(tmp_path):
    s = dataclasses.replace(Settings.from_env(), data_dir=tmp_path, embed_backend="hash", rerank_enabled=False, llm_provider="extractive")
    r = build_engine(s).ask("anything?")
    assert not r["grounded"] and "No documents" in r["answer"]


def test_api_end_to_end(eng, monkeypatch, tmp_path):
    import app.api as api
    monkeypatch.setattr(api, "get_engine", lambda: eng)
    monkeypatch.setattr(api, "S", eng.s)
    api._jobs = None
    c = TestClient(api.app)
    assert c.get("/health").json()["documents"] == 2
    assert c.post("/ask", json={"question": "What are Prometheus and Grafana used for?"}).json()["grounded"]
    assert c.post("/documents", files={"files": ("evil.exe", b"x")}).status_code == 415
    assert "documind_queries_total" in c.get("/metrics").text
    with c.stream("POST", "/ask", json={"question": "latency target", "stream": True}) as r:
        assert '"type": "final"' in "".join(r.iter_text())
