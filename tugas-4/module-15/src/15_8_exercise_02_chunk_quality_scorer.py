"""
Module 15 - RAG Fundamentals
Exercise 2: ChunkQualityScorer

Scores chunk quality based on:
- Sentence length distribution (ideal: 15-25 words)
- Vocabulary richness (unique words / total words)
- Mid-sentence ending penalty
- Paragraph boundary preservation bonus
And filters out chunks scoring below a quality threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ChunkQualityScore:
    chunk_index: int
    text: str
    sentence_length_score: float      # 0-1, ideal ~20 words/sentence
    vocabulary_richness_score: float  # 0-1, type-token ratio
    mid_sentence_penalty: float       # 0-1, penalty for ending mid-sentence
    paragraph_boundary_bonus: float   # 0-1, bonus for clean paragraph breaks
    total_score: float                # Weighted composite


class ChunkQualityScorer:
    """Evaluates chunk quality for RAG retrieval effectiveness and filters low-quality chunks."""

    def __init__(
        self,
        ideal_sentence_length: int = 20,
        sentence_length_tolerance: int = 10,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.ideal_sentence_length = ideal_sentence_length
        self.sentence_length_tolerance = sentence_length_tolerance
        self.weights = weights or {
            "sentence_length": 0.3,
            "vocabulary_richness": 0.3,
            "mid_sentence_penalty": 0.2,
            "paragraph_boundary": 0.2,
        }

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s for s in sentences if s.strip()]

    def _split_words(self, text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def score_sentence_length(self, text: str) -> float:
        """Score based on average sentence length closeness to ideal."""
        sentences = self._split_sentences(text)
        if not sentences:
            return 0.0

        lengths = [len(self._split_words(s)) for s in sentences]
        avg_len = sum(lengths) / len(lengths)

        diff = abs(avg_len - self.ideal_sentence_length)
        if diff <= self.sentence_length_tolerance:
            return 1.0 - (diff / self.sentence_length_tolerance) * 0.5
        return max(0.0, 0.5 - (diff - self.sentence_length_tolerance) * 0.1)

    def score_vocabulary_richness(self, text: str) -> float:
        """Type-token ratio (unique words / total words)."""
        words = self._split_words(text)
        if not words:
            return 0.0
        ttr = len(set(words)) / len(words)
        return min(1.0, ttr / 0.5)

    def score_mid_sentence_penalty(self, text: str) -> float:
        """Penalty for chunks that end mid-sentence (no terminal punctuation)."""
        stripped = text.strip()
        if not stripped:
            return 0.0
        if stripped[-1] in ".!?":
            return 1.0
        return 0.3

    def score_paragraph_boundary(self, text: str) -> float:
        """Bonus for chunks that align cleanly with paragraph boundaries."""
        if not text or not text.strip():
            return 0.0
        starts_clean = not text.startswith("\n") and not text[0].islower()
        ends_clean = not text.endswith("\n") and text.rstrip()[-1] in ".!?"
        para_breaks = text.strip().count("\n\n")

        if starts_clean and ends_clean and para_breaks == 0:
            return 1.0
        if starts_clean and ends_clean:
            return 0.8
        return 0.5

    def score_chunk(self, text: str, chunk_index: int = 0) -> ChunkQualityScore:
        """Compute all quality metrics for a single chunk."""
        sls = self.score_sentence_length(text)
        vrs = self.score_vocabulary_richness(text)
        msp = self.score_mid_sentence_penalty(text)
        pbb = self.score_paragraph_boundary(text)

        total = (
            self.weights["sentence_length"] * sls
            + self.weights["vocabulary_richness"] * vrs
            + self.weights["mid_sentence_penalty"] * msp
            + self.weights["paragraph_boundary"] * pbb
        )

        return ChunkQualityScore(
            chunk_index=chunk_index,
            text=text[:100] + ("..." if len(text) > 100 else ""),
            sentence_length_score=round(sls, 3),
            vocabulary_richness_score=round(vrs, 3),
            mid_sentence_penalty=round(msp, 3),
            paragraph_boundary_bonus=round(pbb, 3),
            total_score=round(total, 3),
        )

    def score_chunks(self, chunks: List[str]) -> List[ChunkQualityScore]:
        """Score multiple chunks."""
        return [self.score_chunk(c, i) for i, c in enumerate(chunks)]

    def score_and_filter(self, chunks: List[str], threshold: float = 0.6) -> List[ChunkQualityScore]:
        """Score chunks and keep only those meeting or exceeding threshold."""
        return [s for s in self.score_chunks(chunks) if s.total_score >= threshold]

    def filter_chunks(self, chunks: List[str], threshold: float = 0.6) -> List[str]:
        """Filter out raw chunk strings scoring below threshold."""
        return [
            chunk
            for i, chunk in enumerate(chunks)
            if self.score_chunk(chunk, i).total_score >= threshold
        ]


def demo():
    print("=" * 60)
    print("EXERCISE 2 - CHUNK QUALITY SCORER DEMO")
    print("=" * 60)

    chunks = [
        "RAG combines retrieval with generation. It retrieves relevant documents from a knowledge base and uses them as context for an LLM.",
        "the three stages are indexing retrieval and generation where indexing loads documents chunks embeds them stores in vector database",
        "Chunking strategies matter. Fixed-size chunking splits documents into equal-length segments, typically 256-1024 tokens with overlap.",
        "vector databases like ChromaDB Pinecone and Weaviate store embeddings and support similarity search with metadata filtering",
    ]

    scorer = ChunkQualityScorer()
    scores = scorer.score_chunks(chunks)

    print(f"\n{'Idx':<4} {'S-Len':<7} {'Vocab':<7} {'MidSent':<8} {'Para':<6} {'Total':<6} Text")
    print("-" * 90)
    for s in scores:
        print(
            f"{s.chunk_index:<4} {s.sentence_length_score:<7} {s.vocabulary_richness_score:<7} "
            f"{s.mid_sentence_penalty:<8} {s.paragraph_boundary_bonus:<6} {s.total_score:<6} {s.text}"
        )

    threshold = 0.78
    kept = scorer.filter_chunks(chunks, threshold=threshold)
    print(f"\nFiltered with threshold={threshold}: kept {len(kept)}/{len(chunks)} chunks")
    for idx, text in enumerate(kept, 1):
        print(f"  [{idx}] {text[:80]}...")

    avg_total = sum(s.total_score for s in scores) / len(scores)
    print(f"\nAverage quality score: {avg_total:.3f}")


if __name__ == "__main__":
    demo()
