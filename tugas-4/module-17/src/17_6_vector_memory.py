"""
Module 17 - Memory & State
Section 17.6: Vector Memory

Semantic memory using Gemini embeddings and cosine similarity for recall queries.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    cosine_similarity,
    embed_texts,
    get_embedding_model,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
BaseMemory = _types_mod.BaseMemory
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType
Message = _types_mod.Message


def embed(
    text: str | Sequence[str],
    model: Optional[str] = None,
) -> List[float] | List[List[float]]:
    """Embed a single text string (returns vector) or a list of texts (returns vectors)."""
    target_model = model or get_embedding_model()
    if isinstance(text, str):
        return embed_texts([text], model=target_model)[0]
    return embed_texts(list(text), model=target_model)


@dataclass
class VectorMemoryEntry:
    """Vector memory entry with embedding."""

    id: str
    content: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 1.0


class VectorMemory(BaseMemory):
    """Embedding-based semantic memory using Gemini embeddings and cosine similarity."""

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        embedding_dim: int = 3072,
        top_k: int = 5,
        similarity_threshold: float = 0.3,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        super().__init__(MemoryType.VECTOR)
        self.embedding_model = embedding_model or get_embedding_model()
        self.embedding_dim = embedding_dim
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self._embed_fn = embed_fn

        self.entries: List[VectorMemoryEntry] = []
        self._base_entries: List[MemoryEntry] = []
        self._embeddings_cache: Dict[str, List[float]] = {}

    def _get_embedding(self, text: str) -> List[float]:
        if text in self._embeddings_cache:
            return self._embeddings_cache[text]
        if self._embed_fn is not None:
            embedding = self._embed_fn([text])[0]
        else:
            embedding = embed_texts([text], model=self.embedding_model)[0]
        self._embeddings_cache[text] = embedding
        return embedding

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        return cosine_similarity(a, b)

    def add(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> MemoryEntry:
        """Add content with embedding."""
        embedding = self._get_embedding(content)
        meta = dict(metadata or {})

        vec_entry = VectorMemoryEntry(
            id=f"vec_{len(self.entries)}",
            content=content,
            embedding=embedding,
            metadata=meta,
            importance=importance,
        )
        self.entries.append(vec_entry)

        base_entry = MemoryEntry(
            content=content,
            memory_type=self.memory_type,
            metadata=meta,
            importance=importance,
        )
        self._base_entries.append(base_entry)
        return base_entry

    def add_message(self, message: Message) -> MemoryEntry:
        """Add a Message object to vector memory."""
        content = f"{message.role}: {message.content}"
        return self.add(content, metadata={"role": message.role, **message.metadata}, importance=1.0)

    def add_turn(self, role: str, content: str) -> MemoryEntry:
        """Guide-compatible alias to add a (role, content) turn."""
        return self.add_message(Message(role=role, content=content))

    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        """Retrieve semantically similar entries (or most recent when query is None)."""
        if not self.entries:
            return []
        if query is None:
            return list(reversed(self._base_entries[-limit:]))
        return [entry for entry, _ in self.search(query, k=limit)]

    def search(
        self,
        query: str,
        k: Optional[int] = None,
        role_filter: Optional[str] = None,
    ) -> List[Tuple[MemoryEntry, float]]:
        """Search vector memory with similarity scores."""
        limit = k if k is not None else self.top_k
        if not self.entries or limit <= 0:
            return []

        query_embedding = self._get_embedding(query)
        scored: List[Tuple[float, VectorMemoryEntry]] = []
        for entry in self.entries:
            if role_filter and entry.metadata.get("role") != role_filter:
                continue
            sim = self._cosine_similarity(query_embedding, entry.embedding)
            if sim >= self.similarity_threshold:
                scored.append((sim, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            (
                MemoryEntry(
                    content=vec_entry.content,
                    memory_type=self.memory_type,
                    timestamp=vec_entry.timestamp,
                    metadata={**vec_entry.metadata, "similarity": round(sim, 4)},
                    importance=vec_entry.importance * max(0.0, sim),
                ),
                round(sim, 4),
            )
            for sim, vec_entry in scored[:limit]
        ]

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Guide 17.6 compatible recall returning dicts."""
        return [
            {
                "content": entry.content,
                "role": entry.metadata.get("role", "user"),
                "timestamp": entry.timestamp.timestamp(),
                "relevance": score,
            }
            for entry, score in self.search(query, k=k, role_filter=role_filter)
        ]

    def get_relevant_context(self, current_query: str, k: int = 4) -> str:
        """Format recalled memories chronologically as a context string."""
        memories = self.recall(current_query, k=k)
        if not memories:
            return ""
        memories.sort(key=lambda m: m["timestamp"])
        lines = ["Relevant conversation history:"]
        for m in memories:
            lines.append(f"  {m['content'][:160]}")
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return len(self.entries)

    def clear(self) -> None:
        self.entries.clear()
        self._base_entries.clear()
        self._embeddings_cache.clear()


class HybridVectorMemory(VectorMemory):
    """Vector memory with combined semantic + BM25 keyword scoring."""

    def __init__(self, *args, bm25_weight: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.bm25_weight = bm25_weight
        self._tokenized_docs: List[List[str]] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def add(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> MemoryEntry:
        entry = super().add(content, metadata, importance)
        self._tokenized_docs.append(self._tokenize(content))
        return entry

    def search(
        self,
        query: str,
        k: Optional[int] = None,
        role_filter: Optional[str] = None,
    ) -> List[Tuple[MemoryEntry, float]]:
        if not self.entries:
            return []

        limit = k if k is not None else self.top_k
        query_embedding = self._get_embedding(query)
        query_tokens = self._tokenize(query)

        bm25 = BM25Okapi(self._tokenized_docs)
        bm25_scores = list(bm25.get_scores(query_tokens))
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        norm_bm25 = [s / max_bm25 for s in bm25_scores] if max_bm25 > 0 else [0.0] * len(bm25_scores)

        combined = []
        for i, entry in enumerate(self.entries):
            if role_filter and entry.metadata.get("role") != role_filter:
                continue
            semantic = self._cosine_similarity(query_embedding, entry.embedding)
            keyword = norm_bm25[i] if i < len(norm_bm25) else 0.0
            if semantic >= self.similarity_threshold or keyword > 0:
                score = (1.0 - self.bm25_weight) * semantic + self.bm25_weight * keyword
                combined.append((score, semantic, keyword, entry))

        combined.sort(key=lambda x: x[0], reverse=True)
        return [
            (
                MemoryEntry(
                    content=vec_entry.content,
                    memory_type=self.memory_type,
                    timestamp=vec_entry.timestamp,
                    metadata={
                        **vec_entry.metadata,
                        "similarity": round(semantic, 4),
                        "keyword_score": round(keyword, 4),
                    },
                    importance=vec_entry.importance * max(0.0, combined_score),
                ),
                round(combined_score, 4),
            )
            for combined_score, semantic, keyword, vec_entry in combined[:limit]
        ]

    def clear(self) -> None:
        super().clear()
        self._tokenized_docs.clear()


def demo():
    print("=" * 60)
    print("MODULE 17.6 - VECTOR MEMORY DEMO (Gemini Embeddings)")
    print("=" * 60)

    vm = VectorMemory(similarity_threshold=0.2)
    texts = [
        "RAG combines retrieval with generation for better answers.",
        "Chunking strategies: fixed-size, recursive, sentence-aware.",
        "Vector databases: ChromaDB, Pinecone, Weaviate store embeddings.",
        "OpenAI text-embedding-3-small produces 1536-dim vectors.",
        "Evaluation metrics: faithfulness, answer relevance, context recall.",
    ]

    print("\nAdding texts to vector memory...")
    for text in texts:
        vm.add(text, importance=1.0)
        print(f"  Added: {text[:50]}...")

    print(f"\nTotal entries: {vm.size}")
    for query in ["What is RAG?", "How to split documents?", "Which vector DB to use?"]:
        print(f"\nQuery: {query}")
        for entry, score in vm.search(query, k=3):
            print(f"  [{score:.3f}] {entry.content[:80]}...")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
