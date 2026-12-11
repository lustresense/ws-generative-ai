"""
Module 16 - Advanced RAG Patterns
Section 16.4: Hybrid Search - BM25 + Dense

Defines `HybridDocument`, `tokenize`, and `HybridSearchEngine` matching the Guide 1:1.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class HybridDocument:
    id: str
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridSearchEngine:
    """
    Combines BM25 sparse retrieval with dense embedding retrieval.
    alpha controls the blend: 1.0 = pure dense, 0.0 = pure BM25.
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self._docs: list[HybridDocument] = []
        self._bm25: BM25Okapi | None = None
        self._matrix: np.ndarray | None = None  # (n, dim) normalised embeddings

    def add_documents(self, docs: list[HybridDocument]) -> None:
        if not docs:
            self._docs = []
            self._bm25 = None
            self._matrix = None
            return

        self._docs = list(docs)
        # Build BM25 index
        self._bm25 = BM25Okapi([tokenize(d.text) for d in self._docs])

        # Build dense matrix when embeddings are present
        if all(len(d.embedding) > 0 for d in self._docs):
            embs = np.array([d.embedding for d in self._docs], dtype=np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            self._matrix = embs / np.where(norms == 0, 1, norms)
        else:
            self._matrix = None

    def search(self, query: str, query_embedding: list[float], k: int = 5) -> list[tuple[HybridDocument, float]]:
        if not self._docs or self._bm25 is None:
            raise RuntimeError("No documents indexed.")
        if k <= 0:
            return []

        # BM25 scores - normalise to [0, 1]
        bm25_raw = np.array(self._bm25.get_scores(tokenize(query)), dtype=np.float32)
        bm25_max = float(bm25_raw.max()) if len(bm25_raw) > 0 else 0.0
        bm25_scores = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw

        # Dense scores - cosine similarity (dot product of normalised vectors)
        if self._matrix is not None and len(query_embedding) > 0:
            q_vec = np.array(query_embedding, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec))
            q_vec = q_vec / q_norm if q_norm > 0 else q_vec
            dense_scores = self._matrix @ q_vec
            dense_scores = (dense_scores + 1.0) / 2.0  # shift [-1, 1] -> [0, 1]
        else:
            dense_scores = np.zeros(len(self._docs), dtype=np.float32)

        # Weighted combination
        final_scores = self.alpha * dense_scores + (1.0 - self.alpha) * bm25_scores

        top_idx = np.argsort(final_scores)[::-1][:k]
        return [(self._docs[int(i)], float(final_scores[i])) for i in top_idx]


def demo() -> None:
    print("=" * 60)
    print("MODULE 16.4 - HYBRID SEARCH (BM25 + DENSE) DEMO")
    print("=" * 60)

    rng = np.random.default_rng(42)
    dim = 8  # small for illustration; use 3072 with gemini-embedding-2

    corpus_texts = [
        "RAG combines retrieval and generation for question answering",
        "BM25 is a sparse retrieval algorithm based on term frequency inverse document frequency",
        "Vector databases store dense embeddings for semantic similarity search",
        "Hybrid search blends BM25 keyword matching with dense embedding retrieval",
        "Chunking splits documents into pieces small enough to embed accurately",
    ]

    docs = [
        HybridDocument(
            id=f"d{i}",
            text=text,
            embedding=rng.standard_normal(dim).tolist(),
        )
        for i, text in enumerate(corpus_texts)
    ]

    engine = HybridSearchEngine(alpha=0.4)  # 40% dense, 60% BM25
    engine.add_documents(docs)

    query = "how to blend keyword and semantic search"
    q_embed = rng.standard_normal(dim).tolist()
    results = engine.search(query, q_embed, k=3)

    print("Hybrid search results:")
    for doc, score in results:
        print(f"  [{score:.4f}] {doc.id}: {doc.text}")


if __name__ == "__main__":
    demo()
