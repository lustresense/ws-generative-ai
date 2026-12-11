"""
Module 17 - Memory & State
Exercise 3: PersistentSession.search_history (Cosine Similarity in Python)

Extends PersistentSession with search_history(query: str) -> list[dict],
embedding the query and past SQLite messages and ranking via cosine similarity
computed directly in Python (no additional vector database needed).
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import load_phase4_env, load_phase4_module

load_phase4_env()

_session_mod = load_phase4_module("module-17/src/17_5_persistent_session.py")
_vector_mod = load_phase4_module("module-17/src/17_6_vector_memory.py")

PersistentSession = _session_mod.PersistentSession
VectorMemory = _vector_mod.VectorMemory
embed = _vector_mod.embed
embed_texts = _vector_mod.embed_texts


@dataclass
class SearchRecord:
    """A single search query and its results."""

    query: str
    results: List[Dict[str, Any]]
    timestamp: datetime = field(default_factory=datetime.now)
    session_id: str = "default"


class SearchHistoryMemory:
    """In-memory vector wrapper over past search queries and results."""

    def __init__(
        self,
        similarity_threshold: float = 0.3,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.vector_memory = VectorMemory(
            similarity_threshold=similarity_threshold,
            embed_fn=embed_fn,
        )
        self.records: List[SearchRecord] = []

    def add_search(self, query: str, results: List[Dict], session_id: str = "default") -> None:
        record = SearchRecord(query=query, results=results, session_id=session_id)
        self.records.append(record)
        result_summaries = " | ".join(
            f"{r.get('source', 'unknown')}: {r.get('text', '')[:100]}"
            for r in results[:3]
        )
        content = f"Query: {query}\nResults: {result_summaries}"
        self.vector_memory.add(
            content=content,
            metadata={
                "query": query,
                "num_results": len(results),
                "session_id": session_id,
                "timestamp": record.timestamp.isoformat(),
            },
            importance=1.0,
        )

    def find_similar_searches(self, query: str, k: int = 5) -> List[tuple[Dict, float]]:
        results = self.vector_memory.search(query, k=k)
        return [
            ({**entry.metadata, "content": entry.content, "similarity": score}, score)
            for entry, score in results
        ]

    def get_recent_searches(self, limit: int = 10) -> List[SearchRecord]:
        return self.records[-limit:]

    def get_search_stats(self) -> Dict[str, Any]:
        return {
            "total_searches": len(self.records),
            "unique_queries": len({r.query for r in self.records}),
            "sessions": sorted({r.session_id for r in self.records}),
        }


def demo():
    print("=" * 60)
    print("EXERCISE 3 - PERSISTENT SESSION.search_history DEMO")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "search_history.db")
        session = PersistentSession(db_path=db_path, session_id="alice_001")

        turns = [
            ("user", "I am building a RAG pipeline using ChromaDB for local vector storage."),
            ("assistant", "ChromaDB works well locally with hnsw cosine distance."),
            ("user", "What chunking size should we use for dense technical documentation?"),
            ("assistant", "Use recursive character splitting around 400 characters with 50 overlap."),
            ("user", "How do we evaluate hallucinations in generated answers?"),
            ("assistant", "Measure faithfulness with an LLM-as-judge checking claims against retrieved sources."),
        ]
        for role, content in turns:
            session.add_message(role, content)

        for query in [
            "Which vector database did we choose?",
            "How do we check for hallucinations?",
        ]:
            print(f"\nQuery: {query}")
            hits = session.search_history(query, k=3)
            for i, hit in enumerate(hits, 1):
                print(f"  [{i}] sim={hit['similarity']:.4f} ({hit['role']}) {hit['content'][:80]}")

        session.close()


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
