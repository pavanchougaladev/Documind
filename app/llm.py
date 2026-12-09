"""LLM providers behind one tiny interface. All are optional; `extractive` needs no model at all."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Iterator

import requests


class LLMError(RuntimeError):
    pass


class BaseLLM(ABC):
    is_extractive = False
    name = "base"

    @abstractmethod
    def stream(self, system: str, messages: list[dict], max_tokens: int | None = None) -> Iterator[str]: ...

    def generate(self, system: str, messages: list[dict], max_tokens: int | None = None) -> str:
        return "".join(self.stream(system, messages, max_tokens)).strip()

    def healthy(self) -> bool:
        return True


class OllamaLLM(BaseLLM):
    def __init__(self, url: str, model: str, temperature: float, max_tokens: int, timeout: int):
        self.url, self.model, self.temp, self.max_tokens, self.timeout = url.rstrip("/"), model, temperature, max_tokens, timeout
        self.name = f"ollama:{model}"

    def stream(self, system, messages, max_tokens=None):
        body = {"model": self.model, "stream": True,
                "messages": [{"role": "system", "content": system}, *messages],
                "options": {"temperature": self.temp, "num_predict": max_tokens or self.max_tokens, "num_ctx": 8192}}
        try:
            with requests.post(f"{self.url}/api/chat", json=body, stream=True, timeout=self.timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    if d.get("message", {}).get("content"):
                        yield d["message"]["content"]
                    if d.get("done"):
                        break
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed: {e}") from e

    def healthy(self) -> bool:
        try:
            return requests.get(f"{self.url}/api/tags", timeout=3).ok
        except requests.RequestException:
            return False


class GeminiLLM(BaseLLM):
    BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str, temperature: float, max_tokens: int, timeout: int):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.key, self.model, self.temp, self.max_tokens, self.timeout = api_key, model, temperature, max_tokens, timeout
        self.name = f"gemini:{model}"

    def stream(self, system, messages, max_tokens=None):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages],
            "generationConfig": {"temperature": self.temp, "maxOutputTokens": max_tokens or self.max_tokens},
        }
        url = f"{self.BASE}/{self.model}:streamGenerateContent?alt=sse"
        try:
            with requests.post(url, json=body, headers={"x-goog-api-key": self.key}, stream=True, timeout=self.timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    if line and line.startswith("data:"):
                        d = json.loads(line[5:])
                        for cand in d.get("candidates", []):
                            for part in cand.get("content", {}).get("parts", []):
                                if part.get("text"):
                                    yield part["text"]
        except requests.RequestException as e:
            raise LLMError(f"Gemini request failed: {e}") from e

    def healthy(self) -> bool:
        return bool(self.key)


class LlamaCppLLM(BaseLLM):
    """Fully offline GGUF inference (e.g. Mistral-7B-Instruct) via llama-cpp-python."""

    def __init__(self, model_path: str, temperature: float, max_tokens: int):
        if not model_path:
            raise LLMError("LLAMA_CPP_MODEL_PATH is not set")
        from llama_cpp import Llama
        self.llm = Llama(model_path=model_path, n_ctx=8192, verbose=False)
        self.temp, self.max_tokens = temperature, max_tokens
        self.name = f"llamacpp:{model_path.split('/')[-1]}"

    def stream(self, system, messages, max_tokens=None):
        for ch in self.llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, *messages],
                temperature=self.temp, max_tokens=max_tokens or self.max_tokens, stream=True):
            piece = ch["choices"][0]["delta"].get("content")
            if piece:
                yield piece


_THINK_OPEN, _THINK_CLOSE = chr(60) + "think" + chr(62), chr(60) + "/think" + chr(62)


def _strip_thinking(chunks: Iterator[str]) -> Iterator[str]:
    """Drop Qwen3-style  thinking...</think> blocks, even when split across stream chunks."""
    buf, state = "", "start"      # start -> undecided | think -> inside block | text -> answer
    for chunk in chunks:
        buf += chunk
        while True:
            if state == "start":
                s = buf.lstrip()
                if len(s) < len(_THINK_OPEN) and _THINK_OPEN.startswith(s):
                    break
                if s.startswith(_THINK_OPEN):
                    state, buf = "think", s[len(_THINK_OPEN):]
                    continue
                state = "text"
                continue
            if state == "think":
                end = buf.find(_THINK_CLOSE)
                if end == -1:
                    buf = buf[-len(_THINK_CLOSE) + 1:]
                    break
                buf, state = buf[end + len(_THINK_CLOSE):].lstrip("\n"), "text"
                continue
            out, buf = buf, ""
            if out:
                yield out
            break
    if state != "think" and buf:
        yield buf


class OpenAICompatLLM(BaseLLM):
    """Any OpenAI-compatible /v1 server: llamafile, llama.cpp server, LM Studio, vLLM, ..."""

    def __init__(self, base_url: str, model: str, api_key: str, temperature: float,
                 max_tokens: int, timeout: int, disable_thinking: bool = True):
        self.url, self.model = base_url.rstrip("/"), model or "local-model"
        self.key, self.temp, self.max_tokens, self.timeout = api_key, temperature, max_tokens, timeout
        self.disable_thinking = disable_thinking
        self.name = f"openai:{self.model}"

    def _raw_stream(self, system, messages, max_tokens):
        body = {
            "model": self.model,
            "stream": True,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": self.temp,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.disable_thinking:  # Qwen3-style reasoning otherwise burns tokens/context
            body["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            with requests.post(f"{self.url}/chat/completions", json=body, headers=headers,
                               stream=True, timeout=self.timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue
                    for ch in json.loads(data).get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content")
                        if piece:
                            yield piece
        except requests.RequestException as e:
            raise LLMError(f"OpenAI-compatible request failed ({self.url}): {e}") from e

    def stream(self, system, messages, max_tokens=None):
        return _strip_thinking(self._raw_stream(system, messages, max_tokens))

    def healthy(self) -> bool:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            return requests.get(f"{self.url}/models", headers=headers, timeout=3).ok
        except requests.RequestException:
            return False


class ExtractiveLLM(BaseLLM):
    """No generation: the pipeline answers with the best-matching source sentences (zero hallucination by design)."""
    is_extractive = True
    name = "extractive"

    def stream(self, system, messages, max_tokens=None):
        raise LLMError("extractive mode does not generate text")


def make_llm(s) -> BaseLLM:
    p = s.llm_provider.lower()
    if p == "ollama":
        return OllamaLLM(s.ollama_url, s.ollama_model, s.llm_temperature, s.llm_max_tokens, s.llm_timeout)
    if p == "gemini":
        return GeminiLLM(s.gemini_api_key, s.gemini_model, s.llm_temperature, s.llm_max_tokens, s.llm_timeout)
    if p in ("openai", "llamafile", "llama_cpp_server", "lmstudio", "vllm"):
        return OpenAICompatLLM(s.openai_base_url, s.openai_model, s.openai_api_key,
                               s.llm_temperature, s.llm_max_tokens, s.llm_timeout,
                               s.llm_disable_thinking)
    if p in ("llamacpp", "llama_cpp"):
        return LlamaCppLLM(s.llama_cpp_model_path, s.llm_temperature, s.llm_max_tokens)
    if p == "extractive":
        return ExtractiveLLM()
    raise LLMError(f"Unknown LLM_PROVIDER: {p}")
