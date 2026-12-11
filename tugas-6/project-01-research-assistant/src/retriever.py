"""Semantic search retriever over the persistent ResearchIndex."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from openai import OpenAI

from src.indexer import embed_texts, get_embed_client

if TYPE_CHECKING:
    from src.indexer import ResearchIndex


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with similarity score and source metadata."""

    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    """Semantic search over the ResearchIndex."""

    def __init__(
        self,
        index: "ResearchIndex",
        embed_client: OpenAI | None = None,
    ) -> None:
        self._index = index
        self._embed_client = (
            embed_client
            or getattr(index, "_embed_client", None)
            or get_embed_client()
        )

    def _embed(self, text: str) -> list[float]:
        """Generate an embedding vector for a query string."""
        return embed_texts([text], self._embed_client)[0]

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: list[str] | None = None,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Return top-k relevant chunks, optionally filtered by source filename."""
        if not query.strip() or self._index.total_chunks == 0 or k <= 0:
            return []

        q_emb = self._embed(query)
        n = min(k * 2, self._index.total_chunks)

        query_kwargs: dict = {
            "query_embeddings": [q_emb],
            "n_results": n,
            "include": ["documents", "distances", "metadatas"],
        }
        if source_filter:
            query_kwargs["where"] = {"source": {"$in": source_filter}}

        results = self._index._collection.query(**query_kwargs)
        docs = (results.get("documents") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        if not docs:
            return []

        chunks: list[RetrievedChunk] = []
        for text, dist, meta in zip(docs, dists, metas):
            score = round(1.0 - float(dist) / 2.0, 4)
            if score >= min_score:
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        source=meta["source"],
                        page=int(meta.get("page", 0) or 0),
                        chunk_index=int(meta.get("chunk_index", 0) or 0),
                        score=score,
                    )
                )

        return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]
