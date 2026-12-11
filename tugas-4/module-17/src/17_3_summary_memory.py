"""
Module 17 - Memory & State
Section 17.3: Summary Memory

Compresses conversation history into a running summary using LLM
(supporting both Anthropic SDK / Nemotron and OpenAI SDK via 9Router).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    chat_completion,
    get_anthropic_model,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
BaseMemory = _types_mod.BaseMemory
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType
Message = _types_mod.Message


class SummaryMemory(BaseMemory):
    """Maintains a compressed running summary of older conversation turns."""

    SUMMARY_PROMPT = """Update the conversation summary with the new messages.
Keep the summary concise (2-4 sentences) while preserving key facts, decisions, and preferences.

Current Summary:
{current_summary}

New Messages:
{new_messages}

Updated Summary:"""

    INITIAL_SUMMARY_PROMPT = """Create a concise summary (2-4 sentences) of the following conversation.
Preserve key facts, topics discussed, and any decisions made.

Conversation:
{conversation}

Summary:"""

    def __init__(
        self,
        model: Optional[str] = None,
        update_frequency: int = 5,
        max_summary_tokens: int = 512,
        summarize_fn: Optional[Callable[[str], str]] = None,
        max_recent_turns: Optional[int] = None,
    ):
        super().__init__(MemoryType.SUMMARY)
        self.model = model or get_anthropic_model()
        if max_recent_turns is not None:
            update_frequency = max_recent_turns * 2
        self.update_frequency = update_frequency
        self.max_recent = max_recent_turns if max_recent_turns is not None else max(1, update_frequency // 2)
        self.max_summary_tokens = max(512, max_summary_tokens)
        self._summarize_fn = summarize_fn
        self.summary = ""
        self.message_buffer: List[Message] = []
        self.total_messages = 0

    def add(
        self,
        content: str,
        metadata: Optional[Dict | str] = None,
        importance: float = 1.0,
    ) -> MemoryEntry:
        """Add a (role, content) turn or BaseMemory content to buffer and compress on threshold."""
        if content in ("user", "assistant", "system") and isinstance(metadata, str):
            msg = Message(role=content, content=metadata)
            self.add_message(msg)
            entry = MemoryEntry(
                content=metadata,
                memory_type=self.memory_type,
                metadata={"role": content},
                importance=importance,
            )
            self.entries.append(entry)
            return entry

        meta_dict = metadata if isinstance(metadata, dict) else {}
        role = meta_dict.get("role", "user")
        self.message_buffer.append(Message(role=role, content=content, metadata=meta_dict))
        self.total_messages += 1

        if len(self.message_buffer) >= self.update_frequency:
            self._update_summary()

        entry = MemoryEntry(
            content=content,
            memory_type=self.memory_type,
            metadata=meta_dict,
            importance=importance,
        )
        self.entries.append(entry)
        return entry

    def add_message(self, message: Message) -> None:
        """Add a Message object directly."""
        self.message_buffer.append(message)
        self.total_messages += 1

        if len(self.message_buffer) >= self.update_frequency:
            self._update_summary()

    def _update_summary(self) -> None:
        """Generate updated summary using LLM (or injected summarize_fn)."""
        if not self.message_buffer:
            return

        new_messages_text = "\n".join(f"{m.role}: {m.content}" for m in self.message_buffer)
        if self.summary:
            prompt = self.SUMMARY_PROMPT.format(
                current_summary=self.summary,
                new_messages=new_messages_text,
            )
        else:
            prompt = self.INITIAL_SUMMARY_PROMPT.format(conversation=new_messages_text)

        if self._summarize_fn is not None:
            self.summary = self._summarize_fn(prompt).strip()
            self.message_buffer.clear()
            return

        try:
            updated = chat_completion(
                prompt=prompt,
                model=self.model,
                temperature=0.2,
                max_tokens=self.max_summary_tokens,
            )
            if updated:
                self.summary = updated
                self.message_buffer.clear()
        except Exception as e:
            print(f"Summary update failed (preserving buffer): {e}")

    def force_update(self) -> None:
        """Force summary update with current buffer."""
        self._update_summary()

    def get_summary(self) -> str:
        """Get current summary including any unsummarized recent messages."""
        if self.message_buffer:
            unsummarized = "\n".join(f"{m.role}: {m.content}" for m in self.message_buffer)
            if self.summary:
                return f"{self.summary}\n\nRecent:\n{unsummarized}"
            return unsummarized
        return self.summary

    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        """Return summary as a single MemoryEntry if non-empty."""
        text = self.get_summary()
        if text:
            return [MemoryEntry(content=text, memory_type=self.memory_type, importance=1.0)]
        return []

    def get_messages(self, system_prompt: str = "") -> List[Dict[str, str]]:
        """Build API message list with summary prepended to system prompt."""
        result: List[Dict[str, str]] = []
        effective_system = system_prompt
        if self.summary:
            effective_system += f"\n\nConversation summary so far:\n{self.summary}"
        if effective_system.strip():
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend({"role": m.role, "content": m.content} for m in self.message_buffer)
        return result

    def stats(self) -> Dict[str, object]:
        return {
            "recent_messages": len(self.message_buffer),
            "summary_chars": len(self.summary),
            "has_summary": bool(self.summary),
        }

    def clear(self) -> None:
        self.summary = ""
        self.message_buffer.clear()
        self.entries.clear()
        self.total_messages = 0


def demo():
    print("=" * 60)
    print("MODULE 17.3 - SUMMARY MEMORY DEMO (Anthropic SDK -> 9Router)")
    print("=" * 60)

    sm = SummaryMemory(update_frequency=3, max_summary_tokens=512)

    messages = [
        Message("user", "What is RAG?"),
        Message("assistant", "RAG is Retrieval-Augmented Generation. It combines retrieval with text generation."),
        Message("user", "What are the three stages?"),
        Message("assistant", "The three stages are: 1) Indexing, 2) Retrieval, 3) Generation."),
        Message("user", "Tell me about chunking strategies."),
        Message("assistant", "Chunking strategies include fixed-size, recursive character, and sentence-aware splitting."),
        Message("user", "Which vector databases are popular?"),
    ]

    print(f"\nModel: {sm.model}")
    print("Adding messages...")
    for msg in messages:
        sm.add_message(msg)
        print(f"  Added: {msg.role} - {msg.content[:50]}")
        if sm.summary:
            print(f"  Running summary: {sm.summary[:100]}...")

    print(f"\nFinal Summary:\n{sm.get_summary()}")
    print(f"\nTotal messages processed: {sm.total_messages}")
    print(f"Buffered (unsummarized): {len(sm.message_buffer)}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
