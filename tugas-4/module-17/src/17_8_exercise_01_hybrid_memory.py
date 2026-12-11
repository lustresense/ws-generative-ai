"""
Module 17 - Memory & State
Exercise 1: HybridMemory (WindowMemory + VectorMemory with Deduplication)

Combines WindowMemory (for recency) and VectorMemory (for long-term semantic relevance).
When building context for an LLM call, merges the recent window with the top-k (default 3)
semantically relevant past turns, deduplicating any overlap.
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

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
_window_mod = load_phase4_module("module-17/src/17_2_window_memory.py")
_vector_mod = load_phase4_module("module-17/src/17_6_vector_memory.py")

Message = _types_mod.Message
WindowMemory = _window_mod.WindowMemory
VectorMemory = _vector_mod.VectorMemory


@dataclass
class HybridMemoryResult:
    window_context: str
    vector_context: str
    combined_context: str
    window_turns: List[str] = field(default_factory=list)
    recalled_turns: List[str] = field(default_factory=list)
    duplicates_removed: int = 0


class HybridMemory:
    """
    Hybrid memory combining WindowMemory (recency) and VectorMemory (long-term relevance),
    deduplicating overlapping turns between recent window and semantic recall.
    """

    def __init__(
        self,
        window_size: int = 4,
        vector_top_k: int = 3,
        similarity_threshold: float = 0.0,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.window = WindowMemory(max_messages=window_size)
        self.vector = VectorMemory(
            top_k=vector_top_k,
            similarity_threshold=similarity_threshold,
            embed_fn=embed_fn,
        )
        self.vector_top_k = vector_top_k

    def add_turn(self, role: str, content: str) -> None:
        """Add a conversation turn to both WindowMemory and VectorMemory."""
        msg = Message(role=role, content=content)
        self.add_message(msg)

    def add_message(self, message: Message) -> None:
        """Add a Message object to both WindowMemory and VectorMemory."""
        self.window.add_message(message)
        self.vector.add_message(message)

    def get_context(
        self,
        query: Optional[str] = None,
        max_tokens: int = 2000,
        vector_k: Optional[int] = None,
    ) -> HybridMemoryResult:
        """
        Build combined context from recent window + top-k semantically relevant past turns,
        deduplicating any overlap with the recent window.
        """
        top_k = vector_k if vector_k is not None else self.vector_top_k
        window_msgs = self.window.get_messages()
        window_turns = [f"{m.role}: {m.content}" for m in window_msgs]
        seen_normalized = {turn.strip().lower() for turn in window_turns}
        window_context = "\n".join(window_turns)

        recalled_turns: List[str] = []
        duplicates_removed = 0

        if query:
            # Over-fetch slightly so deduplication can surface non-window past turns when available
            candidates = self.vector.search(query, k=max(top_k + len(window_turns), top_k))
            for entry, _score in candidates:
                norm = entry.content.strip().lower()
                if norm in seen_normalized:
                    duplicates_removed += 1
                    continue
                seen_normalized.add(norm)
                recalled_turns.append(entry.content)
                if len(recalled_turns) >= top_k:
                    break

        vector_context = "\n".join(recalled_turns)

        parts: List[str] = []
        tokens_used = 0.0

        if recalled_turns:
            rec_block = f"=== RELEVANT PAST TURNS ===\n{vector_context}"
            rec_tokens = len(rec_block.split()) * 1.3
            if tokens_used + rec_tokens <= max_tokens:
                parts.append(rec_block)
                tokens_used += rec_tokens

        if window_turns:
            win_block = f"=== RECENT WINDOW ===\n{window_context}"
            win_tokens = len(win_block.split()) * 1.3
            if tokens_used + win_tokens <= max_tokens:
                parts.append(win_block)

        combined_context = "\n\n".join(parts)
        return HybridMemoryResult(
            window_context=window_context,
            vector_context=vector_context,
            combined_context=combined_context,
            window_turns=window_turns,
            recalled_turns=recalled_turns,
            duplicates_removed=duplicates_removed,
        )


def demo():
    print("=" * 60)
    print("EXERCISE 1 - HYBRID MEMORY (Window + Vector + Dedup)")
    print("=" * 60)

    hm = HybridMemory(window_size=4, vector_top_k=3, similarity_threshold=0.2)
    turns = [
        ("user", "I am building a RAG assistant for enterprise legal documents."),
        ("assistant", "We recommend recursive chunking at 400 chars and ChromaDB for local prototyping."),
        ("user", "What embedding model should we pick?"),
        ("assistant", "gemini-embedding-2 produces 3072-dimensional embeddings via OpenAI-compatible API."),
        ("user", "What about hybrid search?"),
        ("assistant", "Combine BM25 sparse keyword scores with dense cosine similarity using RRF."),
        ("user", "How should we evaluate faithfulness?"),
        ("assistant", "Use LLM-as-judge to check whether every claim is grounded in retrieved chunks."),
    ]

    print(f"\nAdding {len(turns)} turns (window keeps last 4 messages)...")
    for role, content in turns:
        hm.add_turn(role, content)

    query = "Remind me what chunking size and database we recommended?"
    result = hm.get_context(query=query, max_tokens=1500, vector_k=3)

    print(f"\nQuery: {query}")
    print(f"Window turns:       {len(result.window_turns)}")
    print(f"Recalled past turns:{len(result.recalled_turns)}")
    print(f"Duplicates removed: {result.duplicates_removed}")
    print(f"\n{result.combined_context}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
