"""DocuMind Streamlit UI (talks to the FastAPI backend). Run: streamlit run ui/streamlit_app.py"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests
import streamlit as st

# project root must be importable (app.*) regardless of how streamlit is launched
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Streamlit Community Cloud: expose .streamlit/secrets.toml as environment
# variables before any configuration is read (app.config reads os.getenv).
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(str(_k), str(_v))
except Exception:
    pass  # no secrets file (local run)

API = os.getenv("API_URL", "http://localhost:8000")
HEAD = {"X-API-Key": os.getenv("API_KEY", "")} if os.getenv("API_KEY") else {}


@st.cache_resource(show_spinner=False)
def ensure_api() -> str:
    """Cloud mode (EMBEDDED_API=true): run the FastAPI backend in-process so
    the deployed dashboard is self-contained. Local mode is unchanged: the
    backend already runs on its own port."""
    from app.embedded import start_embedded_api

    return start_embedded_api(API)


API = ensure_api()

st.set_page_config(page_title="DocuMind · Document Intelligence", page_icon="📄", layout="wide",
                   initial_sidebar_state="expanded")
st.session_state.setdefault("sid", uuid.uuid4().hex[:12])
st.session_state.setdefault("messages", [])

EXAMPLES = [
    "What are the key findings in these documents?",
    "Summarize the main points in a few bullets",
    "Which deadlines or dates are mentioned?",
    "What are the requirements or conditions stated?",
]

CONFIDENCE_COLOR = {"high": "#16a34a", "medium": "#d97706", "low": "#dc2626", "none": "#64748b"}

CSS = """
<style>
    :root { --dm-ink:#0f172a; --dm-muted:#64748b; --dm-line:#e2e8f0; --dm-accent:#4f46e5; }
    .stApp { background:linear-gradient(180deg,#f8fafc 0%,#ffffff 320px); }
    header[data-testid="stHeader"] { background:transparent; }
    footer { visibility:hidden; }
    .block-container { padding-top:1.4rem; padding-bottom:4.5rem; max-width:1080px; }

    /* ---- page header ---- */
    .dm-hero { display:flex; align-items:center; gap:.85rem; margin-bottom:.2rem; }
    .dm-hero .dm-logo { font-size:2.1rem; line-height:1; }
    .dm-hero h1 { margin:0; font-size:2rem; font-weight:750; letter-spacing:-.02em; color:var(--dm-ink); }
    .dm-hero p { margin:.1rem 0 0; color:var(--dm-muted); font-size:.95rem; }

    /* ---- metric cards ---- */
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--dm-line); border-radius:14px;
        padding:.85rem 1rem; box-shadow:0 1px 2px rgba(15,23,42,.05); }
    [data-testid="stMetricLabel"] { color:var(--dm-muted); font-size:.72rem; font-weight:600;
        text-transform:uppercase; letter-spacing:.07em; }
    [data-testid="stMetricValue"] { font-weight:700; color:var(--dm-ink); }

    /* ---- sidebar ---- */
    section[data-testid="stSidebar"] { background:#f8fafc; border-right:1px solid var(--dm-line); }
    section[data-testid="stSidebar"] .block-container { padding-top:1.1rem; padding-bottom:2rem; }
    .dm-brand { font-size:1.15rem; font-weight:750; color:var(--dm-ink); letter-spacing:-.01em; }
    .dm-pill { display:inline-block; margin-top:.45rem; padding:.2rem .62rem; border-radius:999px;
        background:#dcfce7; color:#15803d; border:1px solid #bbf7d0; font-size:.74rem; font-weight:650; }
    .dm-section { margin-top:1.35rem; padding-bottom:.35rem; border-bottom:1px solid var(--dm-line);
        color:var(--dm-muted); font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.09em; }
    .dm-hint { color:var(--dm-muted); font-size:.76rem; margin:.1rem 0 .5rem; }
    section[data-testid="stSidebar"] [data-testid="stButton"] button { width:100%; border-radius:10px; }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary { font-weight:600; font-size:.88rem; }

    /* ---- chat ---- */
    .dm-empty { color:var(--dm-muted); font-size:.9rem; margin:.4rem 0 .7rem; }
    [data-testid="stChatMessage"] { background:#fff; border:1px solid var(--dm-line); border-radius:14px;
        padding:.75rem 1rem; margin-bottom:.7rem; box-shadow:0 1px 2px rgba(15,23,42,.04); }
    .dm-meta { display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; margin:.15rem 0 .45rem; }
    .dm-badge { border:1px solid; border-radius:999px; padding:.14rem .6rem; font-size:.7rem;
        font-weight:750; letter-spacing:.06em; text-transform:uppercase; }
    .dm-time { color:var(--dm-muted); font-size:.76rem; }
    .dm-subq { color:var(--dm-muted); font-size:.78rem; margin-top:-.2rem; }
    [data-testid="stButton"] button { border-radius:10px; font-weight:600; }
    [data-testid="stChatInput"] { border-top:1px solid var(--dm-line); }
</style>
"""


def api(method, path, **kw):
    return requests.request(method, f"{API}{path}", headers=HEAD, timeout=kw.pop("timeout", 30), **kw)


def health() -> dict:
    try:
        return api("GET", "/health", timeout=5).json()
    except Exception:
        return {}


H = health()


def section(title: str):
    st.markdown(f'<div class="dm-section">{title}</div>', unsafe_allow_html=True)


def render_answer(res: dict):
    if res["grounded"]:
        label = res["confidence_label"]
        color = CONFIDENCE_COLOR.get(label, CONFIDENCE_COLOR["none"])
        total = res["timings"].get("total", 0)
        st.markdown(
            f'<div class="dm-meta">'
            f'<span class="dm-badge" style="background:{color}14;color:{color};border-color:{color}40">'
            f'{label} · {res["confidence"]:.2f}</span>'
            f'<span class="dm-time">answered in {total:.1f}s</span></div>',
            unsafe_allow_html=True,
        )
    if res.get("warning"):
        st.warning(res["warning"])
    subs = res.get("sub_questions") or []
    if len(subs) > 1:
        st.markdown(f'<div class="dm-subq">Searched for: {" · ".join(subs)}</div>', unsafe_allow_html=True)
    for c in res["citations"]:
        with st.container(border=True):
            st.markdown(f"**[{c['n']}] {c['label']}**")
            st.caption(f"Relevance {c['score']:.2f}")
            st.write(c["text"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="dm-brand">📄 DocuMind</div>', unsafe_allow_html=True)
    if H:
        st.markdown('<div class="dm-pill">● Backend connected</div>', unsafe_allow_html=True)
    else:
        st.error("API offline — start the backend first")
        st.stop()

    section("Documents")
    files = st.file_uploader("PDF, DOCX, TXT, MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if files and st.button("Index uploaded files", type="primary", width="stretch"):
        r = api("POST", "/documents", files=[("files", (f.name, f.getvalue())) for f in files], timeout=300)
        if r.status_code != 202:
            st.error(r.text)
        else:
            bar, label = st.progress(0), st.empty()
            pending = {j["job_id"]: j["name"] for j in r.json()}
            while pending:
                for jid in list(pending):
                    j = api("GET", f"/jobs/{jid}").json()
                    label.write(f"{pending[jid]}: {j.get('stage', j['status'])}")
                    bar.progress(min(100, j.get("pct", 0)))
                    if j["status"] in ("done", "failed"):
                        (st.success if j["status"] == "done" else st.error)(f"{pending[jid]}: {j['status']} {j.get('error', '')}")
                        pending.pop(jid)
                time.sleep(0.7)
            st.rerun()

    docs = api("GET", "/documents").json()
    if not docs:
        st.caption("No documents indexed yet.")
    selected = []
    for d in docs:
        c1, c2 = st.columns([5, 1])
        if c1.checkbox(f"{d['name']} ({d['pages']}p)", value=True, key=f"sel-{d['name']}"):
            selected.append(d["name"])
        if c2.button("🗑", key=f"del-{d['name']}"):
            api("DELETE", f"/documents/{d['name']}")
            st.rerun()

    section("Retrieval")
    st.caption("Applies to your next question")
    top_k = st.slider("Passages (top-k)", 2, 12, 5)
    hyde = st.toggle("HyDE query expansion", False, help="Uses the LLM to imagine an answer, then searches with it")
    rerank = st.toggle("Cross-encoder re-ranking", True)
    agentic = st.toggle("Agentic multi-step planning", True, help="Splits complex questions into sub-queries")
    voice_out = st.toggle("Read answers aloud", False)

    section("System")

    @st.fragment(run_every=3)
    def monitor():
        s = api("GET", "/system", timeout=5).json()
        st.progress(int(s["cpu_percent"]), text=f"CPU {s['cpu_percent']:.0f}%")
        st.progress(int(s["ram_percent"]), text=f"RAM {s['ram_used_mb']}/{s['ram_total_mb']} MB · app {s['process_rss_mb']} MB")
    monitor()

    if st.button("Clear conversation", width="stretch"):
        api("DELETE", f"/sessions/{st.session_state.sid}")
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="dm-hero"><span class="dm-logo">📄</span><div>'
    "<h1>DocuMind</h1><p>Ask anything about your documents — every answer is grounded and cited.</p>"
    "</div></div>",
    unsafe_allow_html=True,
)

mc1, mc2, mc3 = st.columns(3)
mc1.metric("Documents", H.get("documents", 0))
mc2.metric("Indexed chunks", H.get("chunks", 0))
mc3.metric("Retrieval", "Hybrid · re-ranked" if H.get("reranker") else "Hybrid")

if not st.session_state.messages:
    st.markdown('<div class="dm-empty">No conversation yet — type a question, tap 🎤 in the box to speak, '
                'or try one of these:</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, key=f"ex-{i}", width="stretch"):
            st.session_state.pending_q = q

# ---------------------------------------------------------------- chat
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("result"):
            render_answer(m["result"])

prompt = st.chat_input("Ask a question about your documents…", accept_audio=True, audio_sample_rate=16000)
question = None if prompt is None else (prompt if isinstance(prompt, str) else (prompt.text or None))
audio_file = None if isinstance(prompt, (str, type(None))) else prompt.audio
if audio_file is not None and st.session_state.get("last_audio") != audio_file.size:
    st.session_state.last_audio = audio_file.size
    raw = audio_file.getvalue()
    ext = (".wav" if raw[:4] == b"RIFF" else ".webm" if raw[:4] == b"\x1aE\xdf\xa3"
           else ".ogg" if raw[:4] == b"OggS" else ".mp3")
    r = api("POST", "/voice/transcribe", files={"audio": (f"q{ext}", raw)}, timeout=120)
    if r.ok and r.json().get("text"):
        question = r.json()["text"]
    elif not question:
        try:
            msg = r.json().get("detail") or "Could not transcribe audio"
        except Exception:
            msg = "Could not transcribe audio"
        st.toast(msg)

if question is None and st.session_state.get("pending_q"):
    question = st.session_state.pop("pending_q")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        status, box, text, result = st.status("Thinking…"), st.empty(), "", None
        body = {"question": question, "session_id": st.session_state.sid, "docs": selected or None, "top_k": top_k,
                "hyde": hyde, "rerank": rerank, "agentic": agentic, "stream": True}
        with requests.post(f"{API}/ask", json=body, headers=HEAD, stream=True, timeout=(15, 900)) as r:
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:])
                if ev["type"] == "status":
                    status.update(label=ev["stage"].capitalize() + "…")
                elif ev["type"] == "token":
                    text += ev["text"]
                    box.markdown(text + "▌")
                elif ev["type"] == "final":
                    result = ev["result"]
        status.update(label="Done", state="complete", expanded=False)
        box.markdown(result["answer"])
        render_answer(result)
        if voice_out and result["grounded"]:
            v = api("POST", "/voice/speak", json={"text": result["answer"]}, timeout=120)
            if v.ok:
                st.audio(v.content, format="audio/wav")
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
