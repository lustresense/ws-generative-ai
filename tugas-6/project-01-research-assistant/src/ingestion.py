"""Document loading and paragraph-aware chunking for Project 01."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber


@dataclass
class DocumentChunk:
    """Single chunk extracted from a document with source and offset metadata."""

    text: str
    source: str
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int
    doc_id: str = field(init=False)

    def __post_init__(self) -> None:
        raw_key = f"{self.source}_{self.chunk_index}"
        self.doc_id = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Extract (text, page_number) tuples from a PDF using pdfplumber."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.stat().st_size == 0:
        raise ValueError(f"Empty or corrupt PDF file: {pdf_path.name}")

    pages: list[tuple[str, int]] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((text, i))
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable PDF '{pdf_path.name}': {exc}") from exc
    return pages


def load_text(path: str | Path) -> list[tuple[str, int]]:
    """Load a plain-text or markdown file as a single page."""
    text_path = Path(path)
    if not text_path.exists():
        raise FileNotFoundError(f"Text file not found: {text_path}")
    text = text_path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, 1)] if text else []


def _split_oversized_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a single paragraph exceeding chunk_size on whitespace boundaries."""
    if len(paragraph) <= chunk_size:
        return [paragraph]

    pieces: list[str] = []
    start = 0
    length = len(paragraph)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = paragraph.rfind(" ", start, end)
            if split_at > start + chunk_size // 2:
                end = split_at
        piece = paragraph[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return pieces


def chunk_page(
    text: str,
    source: str,
    page: int,
    start_index: int = 0,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a page's text into paragraph-aware overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not raw_paragraphs:
        return []

    paragraphs: list[str] = []
    for para in raw_paragraphs:
        paragraphs.extend(_split_oversized_paragraph(para, chunk_size, overlap))

    chunks: list[DocumentChunk] = []
    idx = start_index
    current = ""
    current_start = 0

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) > chunk_size and current:
            chunk_text = current.strip()
            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    source=source,
                    page=page,
                    chunk_index=idx,
                    char_start=current_start,
                    char_end=current_start + len(chunk_text),
                )
            )
            idx += 1
            overlap_text = chunk_text[-overlap:] if len(chunk_text) > overlap else chunk_text
            current_start += max(0, len(chunk_text) - len(overlap_text))
            current = f"{overlap_text}\n\n{para}".strip()
        else:
            current = candidate

    if current.strip():
        chunk_text = current.strip()
        chunks.append(
            DocumentChunk(
                text=chunk_text,
                source=source,
                page=page,
                chunk_index=idx,
                char_start=current_start,
                char_end=current_start + len(chunk_text),
            )
        )

    return chunks


def ingest_file(
    path: str | Path,
    chunk_size: int = 800,
    overlap: int = 100,
    source_name: str | None = None,
) -> list[DocumentChunk]:
    """Load and chunk a .pdf, .txt, or .md file, preserving optional source_name."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        pages = load_pdf(file_path)
    elif suffix in (".txt", ".md"):
        pages = load_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, or .md")

    effective_source = source_name or file_path.name
    all_chunks: list[DocumentChunk] = []
    for page_text, page_num in pages:
        new_chunks = chunk_page(
            text=page_text,
            source=effective_source,
            page=page_num,
            start_index=len(all_chunks),
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(new_chunks)

    return all_chunks
