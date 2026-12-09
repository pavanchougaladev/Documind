"""Optional voice interface: speech-to-text (faster-whisper) and text-to-speech (pyttsx3). Both run fully offline."""
from __future__ import annotations

import os
import re
import tempfile
from functools import lru_cache


@lru_cache(maxsize=1)
def _whisper(model: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model, device="cpu", compute_type="int8")


def transcribe(audio: bytes, model: str = "base") -> str:
    try:
        w = _whisper(model)
    except ImportError as e:
        raise RuntimeError("Install faster-whisper to enable voice input") from e
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio)
        path = f.name
    try:
        segments, _ = w.transcribe(path, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        os.unlink(path)


def speak(text: str) -> bytes:
    try:
        import pyttsx3
    except ImportError as e:
        raise RuntimeError("Install pyttsx3 (and espeak-ng on Linux) to enable voice output") from e
    text = re.sub(r"\[\d+\]", "", text)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        eng = pyttsx3.init()
        eng.save_to_file(text, path)
        eng.runAndWait()
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        os.unlink(path)
