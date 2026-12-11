"""
Module 17 - Memory & State
Section 17.7: Memory Strategy Selector

Provides both:
- recommend_memory_strategy() decision helper (Guide 17.7)
- Strategy / MemoryStrategy / AutoMemoryStrategy orchestrator
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import chat_completion, get_openai_model, load_phase4_env, load_phase4_module, parse_json_response

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
_window_mod = load_phase4_module("module-17/src/17_2_window_memory.py")
_summary_mod = load_phase4_module("module-17/src/17_3_summary_memory.py")
_entity_mod = load_phase4_module("module-17/src/17_4_entity_memory.py")
_vector_mod = load_phase4_module("module-17/src/17_6_vector_memory.py")

BaseMemoryManager = _types_mod.MemoryManager
Message = _types_mod.Message
WindowMemory = _window_mod.WindowMemory
SummaryMemory = _summary_mod.SummaryMemory
EntityMemory = _entity_mod.EntityMemory
VectorMemory = _vector_mod.VectorMemory


def recommend_memory_strategy(
    expected_turns_per_session: int,
    sessions_per_user: int,
    needs_entity_tracking: bool,
    privacy_sensitive: bool,
) -> Dict[str, Any]:
    """Decision helper for choosing a memory architecture (Guide 17.7)."""
    recommendations: List[Dict[str, str]] = []

    if expected_turns_per_session <= 20:
        primary = "WindowMemory"
        reason = "Short sessions fit entirely in window; simplest approach."
    elif expected_turns_per_session <= 100:
        primary = "SummaryMemory"
        reason = "Medium sessions benefit from compression of older context."
    else:
        primary = "VectorMemory"
        reason = "Long sessions need semantic retrieval to avoid context overflow."

    recommendations.append({"strategy": primary, "reason": reason})

    if needs_entity_tracking:
        recommendations.append(
            {
                "strategy": "EntityMemory (add-on)",
                "reason": "Extract and track structured facts about people, products, and concepts.",
            }
        )

    if sessions_per_user > 1:
        recommendations.append(
            {
                "strategy": "PersistentSession (SQLite or PostgreSQL)",
                "reason": "Cross-session persistence required for returning users.",
            }
        )

    if privacy_sensitive:
        recommendations.append(
            {
                "note": "Use local storage only (SQLite, local ChromaDB). Avoid hosted vector DBs."
            }
        )

    return {
        "primary": primary,
        "all_strategies": recommendations,
        "session_turns": expected_turns_per_session,
        "multi_session": sessions_per_user > 1,
    }


class Strategy(Enum):
    SHORT_TERM = "short_term"
    BALANCED = "balanced"
    LONG_TERM = "long_term"
    FACTUAL = "factual"
    CONVERSATIONAL = "conversational"


@dataclass
class MemoryConfig:
    strategy: Strategy
    window_size: int = 10
    summary_update_freq: int = 5
    vector_threshold: float = 0.3
    enable_entity: bool = True
    enable_vector: bool = True
    enable_persistent: bool = False


class MemoryStrategy:
    """Selects and configures memory types based on Strategy."""

    STRATEGY_CONFIGS = {
        Strategy.SHORT_TERM: MemoryConfig(
            strategy=Strategy.SHORT_TERM,
            window_size=10,
            enable_entity=False,
            enable_vector=False,
        ),
        Strategy.BALANCED: MemoryConfig(
            strategy=Strategy.BALANCED,
            window_size=15,
            summary_update_freq=5,
            enable_entity=True,
            enable_vector=True,
        ),
        Strategy.LONG_TERM: MemoryConfig(
            strategy=Strategy.LONG_TERM,
            window_size=20,
            summary_update_freq=5,
            enable_entity=True,
            enable_vector=True,
        ),
        Strategy.FACTUAL: MemoryConfig(
            strategy=Strategy.FACTUAL,
            window_size=5,
            enable_entity=True,
            enable_vector=True,
            enable_persistent=True,
        ),
        Strategy.CONVERSATIONAL: MemoryConfig(
            strategy=Strategy.CONVERSATIONAL,
            window_size=20,
            summary_update_freq=10,
            enable_entity=False,
            enable_vector=False,
        ),
    }

    def __init__(
        self,
        strategy: Strategy = Strategy.BALANCED,
        auto_extract: bool = True,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.config = self.STRATEGY_CONFIGS[strategy]
        self.auto_extract = auto_extract
        self._embed_fn = embed_fn
        self.manager = BaseMemoryManager()
        self._setup_memories()

    def _setup_memories(self) -> None:
        self.window = WindowMemory(max_messages=self.config.window_size)
        self.manager.register(self.window)

        self.summary = SummaryMemory(update_frequency=self.config.summary_update_freq)
        self.manager.register(self.summary)

        if self.config.enable_entity:
            self.entity = EntityMemory(auto_extract=self.auto_extract)
            self.manager.register(self.entity)

        if self.config.enable_vector:
            self.vector = VectorMemory(
                similarity_threshold=self.config.vector_threshold,
                embed_fn=self._embed_fn,
            )
            self.manager.register(self.vector)

    def add_message(self, message: Message) -> None:
        self.window.add_message(message)
        self.summary.add_message(message)
        if self.config.enable_entity:
            self.entity.add(content=message.content, metadata={"role": message.role})
        if self.config.enable_vector:
            self.vector.add_message(message)

    def get_context(self, query: Optional[str] = None, max_tokens: int = 2000) -> str:
        return self.manager.get_context_string(query, max_tokens)

    def get_context_for_strategy(self, query: Optional[str] = None) -> Dict[str, Any]:
        results = self.manager.retrieve(query, limit=5)
        return {mt.value: entries for mt, entries in results.items()}


class AutoMemoryStrategy:
    """Automatically selects strategy based on conversation analysis."""

    STRATEGY_SELECTION_PROMPT = """Analyze the conversation and recommend a memory strategy.

Conversation:
{conversation}

Strategies:
- short_term: Simple chat, no long-term facts needed
- balanced: General conversation with some facts
- long_term: Complex multi-session tasks, many facts
- factual: Q&A, fact retrieval, knowledge base
- conversational: Casual chat, relationship building

Return ONLY valid JSON: {{"strategy": "...", "reason": "..."}}"""

    def __init__(self, model: Optional[str] = None):
        self.model = model or get_openai_model()
        self.current_strategy = Strategy.BALANCED
        self.memory_strategy = MemoryStrategy(self.current_strategy)

    def analyze_and_select(self, messages: List[Message]) -> Strategy:
        conversation_text = "\n".join(f"{m.role}: {m.content}" for m in messages[-20:])
        prompt = self.STRATEGY_SELECTION_PROMPT.format(conversation=conversation_text)

        try:
            raw = chat_completion(
                prompt=prompt,
                system="Return only valid JSON.",
                model=self.model,
                temperature=0.0,
                max_tokens=200,
                json_mode=True,
            )
            result = parse_json_response(raw)
            self.current_strategy = Strategy(result.get("strategy", "balanced"))
        except Exception:
            self.current_strategy = Strategy.BALANCED

        self.memory_strategy = MemoryStrategy(self.current_strategy)
        for msg in messages[-self.memory_strategy.config.window_size :]:
            self.memory_strategy.add_message(msg)
        return self.current_strategy

    def add_message(self, message: Message) -> None:
        self.memory_strategy.add_message(message)

    def get_context(self, query: Optional[str] = None) -> str:
        return self.memory_strategy.get_context(query)


def demo():
    print("=" * 60)
    print("MODULE 17.7 - MEMORY STRATEGY DEMO")
    print("=" * 60)

    print("\n--- Decision Helper (Guide 17.7) ---")
    examples = [
        (8, 1, False, False),
        (50, 5, True, False),
        (500, 20, True, True),
    ]
    for turns, sessions, entities, private in examples:
        rec = recommend_memory_strategy(turns, sessions, entities, private)
        print(f"Turns={turns}, Sessions={sessions}, Entities={entities}, Private={private}")
        print(f"  -> Primary: {rec['primary']}")
        for item in rec["all_strategies"]:
            if "strategy" in item:
                print(f"     + {item['strategy']}: {item['reason']}")
            elif "note" in item:
                print(f"     * Note: {item['note']}")

    print("\n--- Strategy Configurations ---")
    for strategy in Strategy:
        cfg = MemoryStrategy.STRATEGY_CONFIGS[strategy]
        print(
            f"  {strategy.value:<15} window={cfg.window_size:<3} "
            f"entity={cfg.enable_entity} vector={cfg.enable_vector}"
        )


if __name__ == "__main__":
    demo()
