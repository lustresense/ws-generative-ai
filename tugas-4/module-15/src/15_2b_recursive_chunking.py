"""
Module 15 - RAG Fundamentals
Section 15.2 (Strategy 2): Recursive character splitting

Defines `recursive_split` (reusing `Chunk`) matching the Guide 1:1, plus
a choosing-a-strategy summary by document type.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import load_phase4_module

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
Chunk = _fixed_mod.Chunk


STRATEGY_SUMMARY: list[tuple[str, str]] = [
    ("Technical docs, code, structured text", "Recursive split, chunk_size 400-600"),
    ("Prose, articles, narratives", "Sentence-aware, 4-6 sentences"),
    ("Short Q&A pairs", "Fixed-size, chunk_size 128-256"),
    ("PDFs with headers", "Header-aware splitting (split on \\n# )"),
    ("Code files", "Function/class-aware splitting"),
]


def recursive_split(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """
    Split on natural boundaries (paragraphs -> sentences -> words).
    Preserves semantic units better than fixed-size splitting.
    This is the same logic as LangChain's RecursiveCharacterTextSplitter.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    if not text or not text.strip():
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

    def _split(segment: str, seps: list[str]) -> list[str]:
        if not seps or len(segment) <= chunk_size:
            return [segment]

        sep = seps[0]
        parts = segment.split(sep) if sep else list(segment)

        result: list[str] = []
        current = ""

        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate

        if current:
            result.append(current)

        # Recursively split any chunk still over the limit
        final: list[str] = []
        for chunk in result:
            if len(chunk) > chunk_size:
                if len(seps) > 1:
                    final.extend(_split(chunk, seps[1:]))
                else:
                    for pos in range(0, len(chunk), chunk_size):
                        final.append(chunk[pos : pos + chunk_size])
            else:
                final.append(chunk)
        return final

    raw_chunks = _split(text, separators)

    # Add overlap from previous chunk
    chunks_with_overlap: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk = suffix + chunk
        chunks_with_overlap.append(chunk)

    return [
        Chunk(text=c, doc_id=doc_id, chunk_index=i, char_start=0, char_end=len(c))
        for i, c in enumerate(chunks_with_overlap)
    ]


def print_choosing_strategy() -> None:
    """Print the Guide's choosing-a-strategy summary per document type."""
    print("\n--- Choosing a Chunking Strategy ---")
    print(f"{'Document type':<38} {'Recommended strategy'}")
    print("-" * 76)
    for doc_type, strategy in STRATEGY_SUMMARY:
        print(f"{doc_type:<38} {strategy}")


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.2b - RECURSIVE CHARACTER SPLITTING")
    print("=" * 60)

    text = """
RAG stands for Retrieval-Augmented Generation.

It combines a retriever and a generator. The retriever finds relevant
documents from a knowledge base. The generator uses those documents
to produce a grounded answer.

There are three main variants of RAG: naive RAG, advanced RAG, and
modular RAG. Each offers different trade-offs in complexity and quality.
"""

    chunks = recursive_split(text.strip(), "rag_doc", chunk_size=150, overlap=20)
    for c in chunks:
        preview = c.text[:60].replace("\n", " ")
        print(f"  Chunk {c.chunk_index} ({len(c.text)} chars): {preview}...")

    print_choosing_strategy()


if __name__ == "__main__":
    demo()
