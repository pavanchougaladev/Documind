"""Document loaders: PDF (with optional OCR), DOCX, TXT/MD -> list[Page]."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXT = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class Page:
    doc: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")                 # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_running_headers(raw_pages: list[str]) -> list[str]:
    """Drop lines that repeat in the first/last 2 lines of >50% of pages (headers/footers/page numbers)."""
    if len(raw_pages) < 4:
        return raw_pages
    def norm(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())
    counts: Counter[str] = Counter()
    for t in raw_pages:
        lines = [l for l in t.splitlines() if l.strip()]
        for l in set(lines[:2] + lines[-2:]):
            counts[norm(l)] += 1
    limit = len(raw_pages) * 0.5
    bad = {k for k, v in counts.items() if v > limit and k}
    out = []
    for t in raw_pages:
        lines = t.splitlines()
        keep = [l for i, l in enumerate(lines) if not (norm(l) in bad and (i < 3 or i >= len(lines) - 3))]
        out.append("\n".join(keep))
    return out


def _ocr_page(page) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    pix = page.get_pixmap(dpi=200)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    try:
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def _load_pdf(path: Path, name: str) -> list[Page]:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24.3
    except ImportError:
        import fitz

    raw: list[str] = []
    with fitz.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDFs are not supported")
        for p in pdf:
            text = p.get_text("text", sort=True)
            if len(text.strip()) < 20:          # scanned page -> try OCR
                text = _ocr_page(p) or text
            raw.append(text)
    raw = _strip_running_headers(raw)
    return [Page(name, i, _clean(t)) for i, t in enumerate(raw, 1) if _clean(t)]


def _virtual_pages(name: str, paragraphs: list[str], page_chars: int = 3000) -> list[Page]:
    pages, buf, n = [], [], 0
    for para in paragraphs:
        buf.append(para)
        n += len(para)
        if n >= page_chars:
            pages.append(Page(name, len(pages) + 1, "\n\n".join(buf)))
            buf, n = [], 0
    if buf:
        pages.append(Page(name, len(pages) + 1, "\n\n".join(buf)))
    return pages


def _load_docx(path: Path, name: str) -> list[Page]:
    import docx

    d = docx.Document(str(path))
    paras = [p.text.strip() for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paras.append(" | ".join(cells))
    return _virtual_pages(name, paras)   # DOCX has no fixed pagination -> ~3000-char "pages"


def _load_text(path: Path, name: str) -> list[Page]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return _virtual_pages(name, [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()])


def load_document(path: Path, display_name: str | None = None) -> list[Page]:
    path = Path(path)
    name = display_name or path.name
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext == ".pdf":
        return _load_pdf(path, name)
    if ext == ".docx":
        return _load_docx(path, name)
    return _load_text(path, name)
