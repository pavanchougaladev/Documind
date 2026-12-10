# DocuMind

**Grounded document intelligence — ask questions about your files, get answers you can verify.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-7%20passed-brightgreen)
![Offline](https://img.shields.io/badge/offline-first-2f6f4e)
![RAG](https://img.shields.io/badge/RAG-no%20LangChain-6c5ce7)

DocuMind is a retrieval-augmented generation (RAG) system built from scratch in plain Python. It ingests PDFs, Word
documents and text files, indexes them semantically, and answers natural-language questions with **page-level
citations** — or refuses to answer when the evidence is weak. Every stage is transparent, testable and swap-able:
no black-box frameworks, no vendor lock-in, and it runs **fully offline**.

---

## Highlights

- **Grounded answers with citations** — every claim is traceable to a document and page; out-of-scope questions are
  refused instead of hallucinated.
- **Hybrid retrieval** — dense vectors (FAISS) + lexical search (BM25) fused with Reciprocal Rank Fusion, then
  re-scored by a cross-encoder.
- **Agentic query planning** — complex questions are decomposed into sub-queries, retrieved separately and merged;
  optional HyDE query expansion.
- **Offline-first** — local GGUF models (llamafile / llama.cpp), Ollama, or a no-LLM extractive fallback;
  Gemini when you choose to use it.
- **Conversational** — session memory with follow-up condensation, streamed token-by-token answers (SSE).
- **Voice in / out** — microphone input and spoken answers (faster-whisper, pyttsx3).
- **Production essentials** — Docker, optional Celery/Redis ingestion workers, API-key auth, Prometheus metrics,
  live CPU/RAM monitoring.

## Architecture

```mermaid
flowchart LR
    subgraph INDEX["Indexing"]
        A[Documents<br/>PDF · DOCX · TXT · MD] --> B[Loaders<br/>OCR · header/footer strip]
        B --> C[Semantic chunking<br/>page-aware]
        C --> D[BGE embeddings]
        D --> E[(FAISS + BM25)]
    end

    subgraph QUERY["Query"]
        Q[Question] --> X[Condense follow-up]
        X --> P[Agentic planner<br/>sub-queries]
        P --> H{HyDE?}
        H --> R[Dense + BM25]
        E --> R
        R --> F[RRF fusion]
        F --> N[Cross-encoder re-rank]
        N --> G{Grounding gate}
        G -- weak --> W[Refuse · NOT_FOUND]
        G -- strong --> L[LLM + numbered sources]
        L --> V[Citation check<br/>+ confidence]
        V --> O[Streamed answer<br/>+ clickable sources]
    end
```

---

## Features

| Area | Capabilities |
|---|---|
| **Ingestion** | PDF (PyMuPDF) with page tracking · scanned-PDF OCR (Tesseract) · DOCX · TXT/MD · header/footer stripping · SHA-256 idempotent re-ingestion |
| **Chunking** | embedding-drift semantic boundaries · NLTK sentence splitting · contextual chunk headers · configurable overlap |
| **Retrieval** | BGE-small dense vectors · BM25 lexical · RRF fusion · cross-encoder re-ranking · HyDE · per-document filters |
| **Generation** | grounding gate (refuses weak evidence) · `NOT_FOUND` contract · numbered-source prompting · invalid-citation stripping · faithfulness-based confidence · follow-up condensation |
| **Interface** | Streamlit dashboard with live metrics · example prompts · confidence badges · collapsible citations · SSE streaming with thinking heartbeats · mic input · read-aloud |
| **Platform** | FastAPI + OpenAPI docs · optional API-key auth · background ingestion jobs (thread pool or Celery/Redis) · Prometheus `/metrics` · CPU/RAM monitoring · Docker Compose · CLI |

### Requirements traceability

| Requirement | Where it lives |
|---|---|
| Answers strictly from documents, refuse out-of-scope | grounding gate + `NOT_FOUND` contract (`app/pipeline.py`) |
| 100+ page PDFs, multiple documents at once | page-aware loaders, per-doc filters (`app/loaders.py`, `app/store.py`) |
| Citation (doc + page) for every answer | `Source.label`; invalid citations stripped |
| Conversational context | session memory + follow-up condensation (`HISTORY_TURNS`) |
| Offline / minimal API use | llamafile GGUF, Ollama, llama.cpp, or extractive mode |
| Semantic chunking | embedding-drift boundaries, NLTK sentences (`app/chunking.py`) |
| BGE embeddings | `BAAI/bge-small-en-v1.5` with correct query prefix (`app/embeddings.py`) |
| Hybrid retrieval FAISS + BM25 | RRF fusion (`app/retrieval.py`) |
| Monitoring (live CPU/RAM) | sidebar widget · `/system` · Prometheus `/metrics` |
| Multi-document support | sidebar checkboxes, `docs` filter in the API |
| Docker | `Dockerfile`, `docker-compose.yml` |
| RAG from scratch (no LangChain) | the entire `app/` package |
| Offline GGUF via llama-cpp-python | `LLM_PROVIDER=llamacpp` |
| Voice in / out | faster-whisper STT, pyttsx3 TTS (`app/voice.py`) |
| Async ingestion (Celery + Redis) | `USE_CELERY=true` + `app/tasks.py` (default: thread pool) |
| Agentic RAG | planner decomposes questions into sub-queries |
| HyDE | UI toggle / `hyde` flag |
| Cross-encoder re-ranking | `ms-marco-MiniLM` (swap to `bge-reranker-base` for accuracy) |

---

## Quick start

### Prerequisites

- Python 3.10+ (tested on 3.13) · `pip install -r requirements.txt`
- Optional extras (OCR, voice, Celery, local llama.cpp, dev tools): `pip install -r requirements-optional.txt`

### 1. Local (default: bundled GGUF model)

```bash
pip install -r requirements.txt
cp .env.example .env          # then review LLM_PROVIDER (defaults to llamafile)
start-llm.bat                 # serves qwen3-4b-thinking-2507.Q4_K_M.gguf at :8080 (downloads the runtime on first run)

uvicorn app.api:app --port 8000        # terminal 1 — API
streamlit run ui/streamlit_app.py      # terminal 2 — dashboard → http://localhost:8501
```

Upload a document in the sidebar, wait for indexing, then ask a question. Other backends:
`LLM_PROVIDER=ollama` (needs `ollama pull llama3.2:3b`), `gemini`, `llamacpp`, or `extractive` (no LLM at all).

<details>
<summary>Running on Linux / macOS</summary>

```bash
curl -LO https://github.com/mozilla-ai/llamafile/releases/download/0.10.7/llamafile-0.10.7-thin
chmod +x llamafile-0.10.7-thin
./llamafile-0.10.7-thin --server --model ./qwen3-4b-thinking-2507.Q4_K_M.gguf -c 8192 --port 8080
```
</details>

### 2. Docker (API + UI + Ollama)

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.2:3b
docker compose --profile celery up --build   # + Redis/Celery ingestion workers
```

### 3. Terminal only

```bash
python -m app.cli ingest report.pdf
python -m app.cli chat
```

---

## Configuration

Everything is read from the environment (or `.env`) by `app/config.py`. Key settings:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `llamafile` · `openai` · `ollama` · `gemini` · `llamacpp` · `extractive` |
| `OPENAI_BASE_URL` | `http://127.0.0.1:8080/v1` | Any OpenAI-compatible server (llamafile, llama.cpp, LM Studio, vLLM) |
| `OPENAI_MODEL` | `local-model` | Model id sent to that server |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model name |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT` | `700` / `120` | Raise for thinking models on CPU (e.g. `1600` / `600`) |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embedding model |
| `RERANK_ENABLED` / `RERANK_MODEL` | `true` / `ms-marco-MiniLM-L-6-v2` | Cross-encoder re-ranking |
| `MIN_RERANK_SCORE` / `MIN_DENSE_SIM` | `0.15` / `0.45` | Grounding-gate thresholds — **calibrate on your corpus** (see below) |
| `TOP_K` / `CANDIDATES` / `RRF_K` | `5` / `30` / `60` | Retrieval breadth and fusion aggressiveness |
| `HYDE_DEFAULT` / `AGENTIC_DEFAULT` | `false` / `true` | Query-expansion strategies |
| `API_KEY` | *(empty)* | Set to require `X-API-Key` on every request |
| `MAX_UPLOAD_MB` / `DATA_DIR` | `50` / `./data` | Upload limit and storage location |
| `USE_CELERY` / `REDIS_URL` | `false` / `redis://localhost:6379/0` | Async ingestion workers |

Full list: [`app/config.py`](app/config.py) · reference copy: [`.env.example`](.env.example).

### Local GGUF model (default)

The default configuration serves `qwen3-4b-thinking-2507.Q4_K_M.gguf` (2.3 GB, in the project root) through
`tools/llamafile.exe` on `http://127.0.0.1:8080/v1`:

```bash
start-llm.bat    # idempotent — downloads the runtime if missing, then serves the model
```

- Qwen3-4B-Thinking **always reasons before answering** (the GGUF template has no thinking switch). Reasoning is
  captured and stripped — only the final answer reaches the UI. On CPU, expect minutes per answer; the API emits
  `thinking` heartbeats every 15 s so streams never stall, and `LLM_TIMEOUT`/`LLM_MAX_TOKENS` should be raised
  accordingly.
- The model file and `tools/` runtime are git-ignored; `start-llm.bat` restores the runtime if deleted.
- To use a different GGUF, change the file name in `start-llm.bat` and `OPENAI_MODEL` in `.env`.

---

## API

Interactive docs at `http://localhost:8000/docs` (OpenAPI).

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload files → `202` + job ids for background indexing |
| `GET` | `/jobs/{id}` | Ingestion progress (`stage`, `pct`, `status`) |
| `GET` | `/documents` | Indexed documents (name, pages, chunks, SHA-256) |
| `DELETE` | `/documents/{name}` | Remove a document and its vectors |
| `POST` | `/ask` | Answer a question — `stream: true` for SSE (`status` → `sources` → `token`* → `final`) |
| `DELETE` | `/sessions/{id}` | Clear conversation history |
| `GET` | `/health` | LLM/backend readiness |
| `GET` | `/system` | Live CPU / RAM / process stats |
| `GET` | `/metrics` | Prometheus metrics |
| `POST` | `/voice/transcribe` · `/voice/speak` | STT / TTS |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings?", "top_k": 5, "stream": false}'
```

## Project structure

```
documind/
├── app/                    # the engine (no web framework leakage)
│   ├── api.py              # FastAPI routes + SSE streaming
│   ├── pipeline.py         # orchestration: plan → retrieve → gate → generate → verify
│   ├── retrieval.py        # dense + BM25 + RRF + cross-encoder re-ranking
│   ├── store.py            # FAISS index (flat → HNSW above 100k chunks)
│   ├── chunking.py         # semantic, page-aware chunking
│   ├── loaders.py          # PDF/DOCX/TXT/MD + OCR
│   ├── embeddings.py       # BGE (or hash fallback for offline tests)
│   ├── llm.py              # provider adapters: llamafile/OpenAI, Ollama, Gemini, llama.cpp, extractive
│   ├── voice.py            # faster-whisper STT + pyttsx3 TTS
│   ├── jobs.py / tasks.py  # thread-pool or Celery ingestion
│   ├── monitoring.py       # /system + Prometheus
│   └── config.py           # environment-driven settings
├── ui/streamlit_app.py     # dashboard
├── tests/test_core.py      # offline test suite
├── scripts/evaluate.py     # Hit@k / MRR / threshold calibration
├── Dockerfile · docker-compose.yml · start-llm.bat
└── requirements.txt · requirements-optional.txt
```

---

## Evaluation & threshold tuning

Grounding thresholds (`MIN_RERANK_SCORE`, `MIN_DENSE_SIM`) are corpus-dependent. Write ~30 questions — including
~10 unanswerable ones — in the format shown in `scripts/evaluate.py`, then run:

```bash
python scripts/evaluate.py eval.json --k 5   # Hit@k, MRR, latency + a suggested threshold
```

## Deployment

### Streamlit Community Cloud (free, one click)

[![Deploy on Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=pavanchougaladev/Documind&branch=main&main-module=ui/streamlit_app.py)

The dashboard runs the API **in-process** on the cloud (`EMBEDDED_API=true`), so one service hosts both tiers.
The local GGUF model can't run there — the cloud build uses **Gemini** for generation. After the app is created,
add these under **App settings → Secrets** (`.streamlit/secrets.toml` format):

```toml
EMBEDDED_API = "true"
LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "your-key-from-aistudio.google.com"
GEMINI_MODEL = "gemini-3-flash-preview"
MIN_RERANK_SCORE = "0.001"
```

Notes: the index starts empty in the cloud (re-upload documents after each redeploy — `data/` is not committed);
voice input needs `faster-whisper` (optional, not installed in the cloud image).

### Other options

An EC2 `t2.micro` cannot host embeddings + reranker + a local LLM together. Practical options:

- **Small instances** — `LLM_PROVIDER=gemini` on `t2.micro`/`t3.small` (embeddings + FAISS fit in ~1.5 GB)
- **GPU instances** — `t3.large`/`g4dn` with Ollama or a local GGUF
- Persist `DATA_DIR` on an EBS volume (or sync `data/uploads` to S3), ship container logs to CloudWatch,
  scrape `/metrics` with Prometheus.

## Testing

```bash
pip install -r requirements-optional.txt   # includes pytest + httpx
pytest -q                                  # 7 tests, fully offline (hash embedder + extractive LLM, no downloads)
```

Covered: ingestion, page-correct citations, out-of-scope refusal, document filtering, index persistence,
the REST API and SSE streaming.

## Known limitations

- **DOCX has no fixed pagination** — "pages" are ~3000-character sections.
- **Confidence is a heuristic** (retrieval strength + answer/evidence similarity), not a calibrated probability.
- **Index scale** — flat FAISS + numpy handles a few hundred thousand chunks; beyond ~100k an HNSW index is
  used (rebuilt on load).
- **Latency is hardware-bound** — retrieval is tens of milliseconds; generation dominates. Local 4B "thinking"
  models on a CPU can take minutes per answer (see the local-GGUF notes above).

---

*Built as a from-scratch RAG system: no LangChain, no vector-database service, no hidden prompts — every stage
above is one readable Python file.*
