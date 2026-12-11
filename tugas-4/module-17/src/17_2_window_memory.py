"""
Module 17 - Memory & State
Section 17.2: Window Memory

Fixed-size sliding window of recent messages. Simple, fast,
maintains only the most recent conversation context.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import load_phase4_module

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
BaseMemory = _types_mod.BaseMemory
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType
Message = _types_mod.Message


class WindowMemory(BaseMemory):
    """Sliding window memory - keeps only the last N messages."""

    def __init__(self, max_messages: int = 10, max_turns: Optional[int] = None):
        super().__init__(MemoryType.WINDOW)
        if max_turns is not None:
            max_messages = max_turns * 2
        if max_messages <= 0:
            raise ValueError("max_messages must be positive")
        self.max_messages = max_messages
        self.max_turns = max_turns if max_turns is not None else max(1, max_messages // 2)
        self.messages: List[Message] = []

    def add_message(self, message: Message) -> None:
        """Add a Message object to the sliding window."""
        self.messages.append(message)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]

    def add_turn(self, role: str, content: str) -> None:
        """Guide-compatible helper adding (role, content) directly."""
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unsupported role: {role!r}")
        self.add_message(Message(role=role, content=content))

    def add(
        self,
        content: str,
        metadata: Optional[Dict | str] = None,
        importance: float = 1.0,
    ) -> MemoryEntry:
        """Add a (role, content) turn or a generic BaseMemory content entry."""
        if content in ("user", "assistant", "system") and isinstance(metadata, str):
            self.add_turn(content, metadata)
            return MemoryEntry(
                content=metadata,
                memory_type=self.memory_type,
                metadata={"role": content},
                importance=importance,
            )

        entry = MemoryEntry(
            content=content,
            memory_type=self.memory_type,
            metadata=metadata if isinstance(metadata, dict) else {},
            importance=importance,
        )
        self.entries.append(entry)
        if len(self.entries) > self.max_messages:
            self.entries = self.entries[-self.max_messages :]
        return entry

    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        """Get recent entries (newest first)."""
        if self.entries:
            return list(reversed(self.entries[-limit:]))
        return [
            MemoryEntry(
                content=f"{m.role}: {m.content}",
                memory_type=self.memory_type,
                timestamp=m.timestamp,
                metadata={"role": m.role, **m.metadata},
            )
            for m in reversed(self.messages[-limit:])
        ]

    def get_messages(self, limit: Optional[int] = None, system_prompt: Optional[str] = None) -> List[Message]:
        """Get recent Message objects."""
        msgs = self.messages[-limit:] if limit else list(self.messages)
        if system_prompt:
            return [Message(role="system", content=system_prompt)] + msgs
        return msgs

    def get_api_messages(self, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
        """Return messages formatted as OpenAI/Anthropic role-content dicts."""
        result: List[Dict[str, str]] = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend({"role": m.role, "content": m.content} for m in self.messages)
        return result

    def token_estimate(self, chars_per_token: float = 4.0) -> int:
        total_chars = sum(len(m.content) for m in self.messages)
        return int(total_chars / chars_per_token)

    def clear(self) -> None:
        self.messages.clear()
        self.entries.clear()

    def __len__(self) -> int:
        return len(self.messages) if self.messages else len(self.entries)

    def __repr__(self) -> str:
        return f"WindowMemory(turns={len(self.messages)//2}, max={self.max_turns})"

    def format_for_prompt(self, max_messages: Optional[int] = None) -> str:
        """Format recent messages for an LLM prompt."""
        msgs = self.get_messages(max_messages)
        return "\n".join(f"{msg.role}: {msg.content}" for msg in msgs)


class TokenWindowMemory(WindowMemory):
    """Window memory bounded by estimated token count instead of message count."""

    def __init__(self, max_tokens: int = 3000, token_estimator=None):
        super().__init__(max_messages=100)
        self.max_tokens = max_tokens
        self.token_estimator = token_estimator or (lambda text: len(text.split()) * 1.3)

    def add_message(self, message: Message) -> None:
        super().add_message(message)
        self._trim_by_tokens()

    def _trim_by_tokens(self) -> None:
        total_tokens = sum(self.token_estimator(m.content) for m in self.messages)
        while total_tokens > self.max_tokens and len(self.messages) > 1:
            removed = self.messages.pop(0)
            total_tokens -= self.token_estimator(removed.content)


def demo():
    print("=" * 60)
    print("MODULE 17.2 - WINDOW MEMORY DEMO")
    print("=" * 60)

    print("\n--- Basic WindowMemory (max_messages=3) ---")
    wm = WindowMemory(max_messages=3)

    msgs = [
        Message("user", "What is RAG?"),
        Message("assistant", "RAG combines retrieval with generation."),
        Message("user", "What are the stages?"),
        Message("assistant", "Three stages: indexing, retrieval, generation."),
        Message("user", "Tell me about chunking."),
    ]

    for msg in msgs:
        wm.add_message(msg)

    print(f"Messages in window: {len(wm.messages)}")
    print("Recent messages:")
    for m in wm.get_messages():
        print(f"  {m.role}: {m.content[:50]}...")

    print(f"\nFormatted for prompt:\n{wm.format_for_prompt()}")
    print(f"Token estimate: ~{wm.token_estimate()} tokens")

    print("\n--- TokenWindowMemory (max_tokens=20) ---")
    twm = TokenWindowMemory(max_tokens=20)
    for msg in msgs:
        twm.add_message(msg)
    print(f"Messages retained: {len(twm.messages)}")
    for m in twm.get_messages():
        print(f"  {m.role}: {m.content[:50]}...")


if __name__ == "__main__":
    demo()
