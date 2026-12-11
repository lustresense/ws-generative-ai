"""
Module 15 - RAG Fundamentals
Section 15.2 (Strategy 3): Sentence-aware chunking

Defines `sentence_chunk` (reusing `Chunk`) matching the Guide 1:1, plus the
full document-type chunking strategy guide.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import load_phase4_module

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
Chunk = _fixed_mod.Chunk


DOCUMENT_TYPE_STRATEGY_GUIDE: list[dict[str, str]] = [
    {
        "document_type": "Technical docs, code, structured text",
        "recommended_strategy": "Recursive split, chunk_size 400-600",
        "rationale": "Preserves paragraph and section hierarchy before falling back to sentences/words.",
    },
    {
        "document_type": "Prose, articles, narratives",
        "recommended_strategy": "Sentence-aware, 4-6 sentences",
        "rationale": "Keeps complete thoughts intact without mid-sentence cuts.",
    },
    {
        "document_type": "Short Q&A pairs",
        "recommended_strategy": "Fixed-size, chunk_size 128-256",
        "rationale": "Fast and predictable for compact, uniform records.",
    },
    {
        "document_type": "PDFs with headers",
        "recommended_strategy": "Header-aware splitting (split on \\n# )",
        "rationale": "Prevents merging unrelated sections across markdown/PDF headings.",
    },
    {
        "document_type": "Code files",
        "recommended_strategy": "Function/class-aware splitting",
        "rationale": "Maintains syntactically valid scopes and docstrings together.",
    },
]

_ABBREV_PATTERN = re.compile(
    r"\b(e\.g|i\.e|etc|Dr|Mr|Mrs|Ms|Prof|vs|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.\s+"
)


def sentence_chunk(
    text: str,
    doc_id: str = "doc",
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """
    Group a fixed number of sentences per chunk.
    Best for prose and narrative documents.
    """
    if sentences_per_chunk <= 0:
        raise ValueError("sentences_per_chunk must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be non-negative")
    if not text or not text.strip():
        return []

    masked = _ABBREV_PATTERN.sub(r"\1<DOT> ", text.strip())
    sentences = re.split(r"(?<=[.!?])\s+", masked)
    sentences = [s.replace("<DOT>", ".").strip() for s in sentences if s.strip()]
    if not sentences:
        return []

    chunks: list[Chunk] = []
    step = max(1, sentences_per_chunk - overlap_sentences)

    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(
            Chunk(
                text=text_chunk,
                doc_id=doc_id,
                chunk_index=len(chunks),
                char_start=0,
                char_end=len(text_chunk),
            )
        )
        if i + sentences_per_chunk >= len(sentences):
            break

    return chunks


def print_strategy_guide() -> None:
    """Print the document-type chunking strategy guide."""
    print("\n--- Document-Type Strategy Guide ---")
    for row in DOCUMENT_TYPE_STRATEGY_GUIDE:
        print(f"  - {row['document_type']}: {row['recommended_strategy']}")
        print(f"    Why: {row['rationale']}")


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.2c - SENTENCE-AWARE CHUNKING")
    print("=" * 60)

    doc = """RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time. Those documents are injected
into the context window. The model generates an answer from the context.
This avoids hallucination on factual questions. It also allows the model
to answer about recent events or private data it was not trained on."""

    chunks = sentence_chunk(doc, "rag_intro", sentences_per_chunk=3, overlap_sentences=1)
    for c in chunks:
        print(f"  Chunk {c.chunk_index}: {c.text[:80]}...")

    print_strategy_guide()


if __name__ == "__main__":
    demo()
