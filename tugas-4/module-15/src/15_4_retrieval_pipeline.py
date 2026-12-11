"""
Module 15 - RAG Fundamentals
Section 15.4: The Retrieval Pipeline

Defines `RetrievedChunk` and `RAGRetriever` with cosine distance -> similarity
conversion (`1.0 - dist / 2.0`), metadata pre-filtering, and over-fetching.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import load_phase4_env, load_phase4_module

load_phase4_env()

_indexing_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
embed_texts = _indexing_mod.embed_texts


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict = field(default_factory=dict)


class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search, over-fetching, and metadata pre-filtering.
    """

    def __init__(
        self,
        collection,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self._collection = collection
        self._embed_fn = embed_fn

    def _embed_query(self, query: str) -> list[float]:
        if self._embed_fn is not None:
            return self._embed_fn([query])[0]
        return embed_texts([query])[0]

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
        over_fetch_factor: int = 2,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        total_count = self._collection.count()
        if total_count == 0 or k <= 0:
            return []

        q_embedding = self._embed_query(query)
        n_fetch = min(max(k, k * max(1, over_fetch_factor)), total_count)

        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": n_fetch,
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        docs = (results.get("documents") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        if not docs:
            return []

        chunks: list[RetrievedChunk] = []
        for text, dist, meta in zip(docs, dists, metas):
            meta = meta or {}
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1.0 - float(dist) / 2.0
            score = round(similarity, 4)
            if score >= min_score:
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=str(meta.get("doc_id") or meta.get("source") or ""),
                        chunk_index=int(meta.get("chunk_index", 0) or 0),
                        score=score,
                        metadata=meta,
                    )
                )

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks[:k]

    def close(self) -> None:
        """Release reference held by this retriever instance."""
        self._collection = None


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.4 - RETRIEVAL PIPELINE DEMO")
    print("=" * 60)

    RAGIndexer = _indexing_mod.RAGIndexer
    Chunk = _indexing_mod.Chunk

    indexer = RAGIndexer(collection_name="demo_rag_v2")
    if indexer.count == 0:
        indexer.index_chunks(
            [
                Chunk("RAG combines retrieval with generation for grounded answers.", "rag_intro", 0, 0, 58),
                Chunk("The three stages are indexing, retrieval, and generation.", "rag_intro", 1, 58, 115),
                Chunk("ChromaDB stores dense embeddings with cosine distance.", "vectordb", 0, 0, 53),
            ]
        )

    retriever = RAGRetriever(indexer._collection)
    query = "What are the three stages of RAG?"
    print(f"\nQuery: {query}")

    hits = retriever.retrieve(query, k=3)
    for i, c in enumerate(hits, start=1):
        print(f"  [{i}] score={c.score:.4f} doc_id={c.doc_id} chunk={c.chunk_index} | {c.text[:70]}...")

    filtered = retriever.retrieve(query, k=3, metadata_filter={"doc_id": {"$eq": "rag_intro"}})
    print(f"\nFiltered (doc_id == 'rag_intro'): {len(filtered)} chunks")
    for c in filtered:
        print(f"  score={c.score:.4f} doc_id={c.doc_id} chunk={c.chunk_index}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires ChromaDB + Gemini API]: {e}")
