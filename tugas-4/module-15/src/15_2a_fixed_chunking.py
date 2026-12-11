"""
Module 15 - RAG Fundamentals
Section 15.2 (Strategy 1): Fixed-size character chunking

Defines `Chunk` and `fixed_char_chunk` matching the Guide 1:1, with input
validation and infinite-loop / duplicate-tail safeguards.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split text into fixed-size character chunks with overlap.
    Fast and predictable, but may cut mid-sentence.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    if not text or not text.strip():
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(
            Chunk(
                text=text[start:end],
                doc_id=doc_id,
                chunk_index=idx,
                char_start=start,
                char_end=end,
            )
        )
        idx += 1
        if end >= text_len:
            break
        start += step

    return chunks


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.2a - FIXED-SIZE CHARACTER CHUNKING")
    print("=" * 60)

    sample = "Large language models have changed AI. " * 20
    chunks = fixed_char_chunk(sample, "doc_001", chunk_size=200, overlap=30)
    print(f"Fixed chunks: {len(chunks)}")
    print(f"  First: {chunks[0].text[:60]}...")
    print(f"  Last:  {chunks[-1].text[:60]}...")
    for c in chunks:
        print(f"  [{c.chunk_index}] chars={c.char_start}-{c.char_end} len={len(c.text)}")


if __name__ == "__main__":
    demo()
