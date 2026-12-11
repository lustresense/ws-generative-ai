"""
Module 15 - RAG Fundamentals
Section 15.3: Embedding and Indexing Pipeline

Provides `embed_texts` (backed by Gemini OpenAI-compatible embeddings) and
`RAGIndexer` with persistent ChromaDB under `module-15/data/chroma_db`,
batched embeddings, deduplication, `index_chunks`, `delete_document`,
`remove_source`, `indexed_sources`, `count`, and `total_chunks`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_15_DIR,
    embed_texts as _gemini_embed_texts,
    get_chroma_client,
    get_embedding_model,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
Chunk = _fixed_mod.Chunk


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Embed a list of texts via Gemini OpenAI-compatible embeddings (batched at 100)."""
    return _gemini_embed_texts(texts, model=model or get_embedding_model(), batch_size=100)


class RAGIndexer:
    """
    Builds and manages a ChromaDB collection for RAG retrieval.
    Accepts pre-chunked Chunk objects, embeds them, and stores with metadata.
    """

    def __init__(
        self,
        collection_name: str = "rag_index",
        persist_dir: str | Path | None = None,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.collection_name = collection_name
        self.persist_dir = str(persist_dir or (MODULE_15_DIR / "data" / "chroma_db"))
        self._embed_fn = embed_fn
        self._client = get_chroma_client(self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(texts)
        return embed_texts(texts)

    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> int:
        """Embed and store chunks. Skips chunks already present by ID."""
        if not chunks:
            return 0

        existing_ids = set(self._collection.get(include=[])["ids"])
        seen_ids: set[str] = set()
        new_chunks: list[tuple[str, Chunk]] = []
        for chunk in chunks:
            chunk_id = f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            if chunk_id not in existing_ids and chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return 0

        texts = [c.text for _, c in new_chunks]
        embeddings = self._embed(texts)
        ids = [cid for cid, _ in new_chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
                **(extra_metadata or {}),
            }
            for _, c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Indexed {len(new_chunks)} new chunks. Total: {self._collection.count()}")
        return len(new_chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to a document."""
        results = self._collection.get(where={"doc_id": {"$eq": doc_id}}, include=[])
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks for doc '{doc_id}'")
            return len(results["ids"])
        return 0

    def remove_source(self, doc_id: str) -> int:
        """Alias for delete_document supporting source-based removal."""
        return self.delete_document(doc_id)

    def indexed_sources(self) -> list[str]:
        """Return sorted list of unique indexed document IDs / sources."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        sources: set[str] = set()
        for meta in results.get("metadatas") or []:
            if not meta:
                continue
            val = meta.get("doc_id") or meta.get("source")
            if val:
                sources.add(str(val))
        return sorted(sources)

    @property
    def count(self) -> int:
        return self._collection.count()

    @property
    def total_chunks(self) -> int:
        return self._collection.count()

    def close(self) -> None:
        """Release references held by this indexer instance."""
        self._collection = None
        self._client = None


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.3 - EMBEDDING & INDEXING PIPELINE DEMO")
    print("=" * 60)

    chunks = [
        Chunk("RAG combines retrieval with generation for grounded answers.", "rag_intro", 0, 0, 58),
        Chunk("The three stages are indexing, retrieval, and generation.", "rag_intro", 1, 58, 115),
        Chunk("Chunking strategies determine retrieval precision and recall.", "chunking", 0, 0, 59),
    ]

    indexer = RAGIndexer(collection_name="demo_rag_v2")
    print(f"Initial count: {indexer.total_chunks}")
    indexer.index_chunks(chunks)
    indexer.index_chunks(chunks)  # verify dedup
    print(f"Indexed sources: {indexer.indexed_sources()}")

    indexer.remove_source("chunking")
    print(f"After removing 'chunking': total={indexer.total_chunks}, sources={indexer.indexed_sources()}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires ChromaDB + Gemini API]: {e}")
