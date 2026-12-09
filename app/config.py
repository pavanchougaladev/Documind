"""Central configuration. Everything is overridable through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:                       # optional: so a local .env works without --env-file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env(name: str, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass(frozen=True)
class Settings:
    # storage
    data_dir: Path
    # embeddings / reranking
    embed_backend: str          # "st" (sentence-transformers) | "hash" (offline test fallback)
    embed_model: str
    embed_device: str
    rerank_enabled: bool
    rerank_model: str
    # LLM
    llm_provider: str           # ollama | openai | llamacpp | gemini | extractive
    ollama_url: str
    ollama_model: str
    openai_base_url: str        # OpenAI-compatible server (llamafile / llama.cpp / LM Studio / vLLM)
    openai_model: str
    openai_api_key: str
    llm_disable_thinking: bool  # strip Qwen3-style  thinking blocks / ask the template to skip them
    gemini_api_key: str
    gemini_model: str
    llama_cpp_model_path: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: int
    # chunking
    chunk_max_chars: int
    chunk_min_chars: int
    sem_percentile: float
    overlap_sentences: int
    # retrieval
    top_k: int
    candidates: int
    rrf_k: int
    context_chars: int
    min_rerank_score: float     # sigmoid(cross-encoder logit) gate
    min_dense_sim: float        # cosine gate when no reranker is used
    hyde_default: bool
    agentic_default: bool
    history_turns: int
    # serving
    api_key: str
    max_upload_mb: int
    use_celery: bool
    redis_url: str
    whisper_model: str

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(_env("DATA_DIR", "./data")),
            embed_backend=_env("EMBED_BACKEND", "st"),
            embed_model=_env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            embed_device=_env("EMBED_DEVICE", "cpu"),
            rerank_enabled=_env("RERANK_ENABLED", True, bool),
            rerank_model=_env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            llm_provider=_env("LLM_PROVIDER", "ollama"),
            ollama_url=_env("OLLAMA_URL", "http://localhost:11434"),
            ollama_model=_env("OLLAMA_MODEL", "llama3.2:3b"),
            openai_base_url=_env("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"),
            openai_model=_env("OPENAI_MODEL", "local-model"),
            openai_api_key=_env("OPENAI_API_KEY", ""),
            llm_disable_thinking=_env("LLM_DISABLE_THINKING", True, bool),
            gemini_api_key=_env("GEMINI_API_KEY", ""),
            gemini_model=_env("GEMINI_MODEL", "gemini-2.5-flash"),
            llama_cpp_model_path=_env("LLAMA_CPP_MODEL_PATH", ""),
            llm_temperature=_env("LLM_TEMPERATURE", 0.1, float),
            llm_max_tokens=_env("LLM_MAX_TOKENS", 700, int),
            llm_timeout=_env("LLM_TIMEOUT", 120, int),
            chunk_max_chars=_env("CHUNK_MAX_CHARS", 1200, int),
            chunk_min_chars=_env("CHUNK_MIN_CHARS", 350, int),
            sem_percentile=_env("SEM_PERCENTILE", 25.0, float),
            overlap_sentences=_env("OVERLAP_SENTENCES", 1, int),
            top_k=_env("TOP_K", 5, int),
            candidates=_env("CANDIDATES", 30, int),
            rrf_k=_env("RRF_K", 60, int),
            context_chars=_env("CONTEXT_CHARS", 7000, int),
            min_rerank_score=_env("MIN_RERANK_SCORE", 0.15, float),
            min_dense_sim=_env("MIN_DENSE_SIM", 0.45, float),
            hyde_default=_env("HYDE_DEFAULT", False, bool),
            agentic_default=_env("AGENTIC_DEFAULT", True, bool),
            history_turns=_env("HISTORY_TURNS", 6, int),
            api_key=_env("API_KEY", ""),
            max_upload_mb=_env("MAX_UPLOAD_MB", 50, int),
            use_celery=_env("USE_CELERY", False, bool),
            redis_url=_env("REDIS_URL", "redis://localhost:6379/0"),
            whisper_model=_env("WHISPER_MODEL", "base"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
