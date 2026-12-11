"""
Module 17 - Memory & State
Section 17.1: Memory Types Overview

Defines base classes for different memory types:
- Short-term (window) memory
- Long-term (summary, entity, vector) memory
- Persistent session storage
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryType(Enum):
    WINDOW = "window"           # Fixed-size recent messages
    SUMMARY = "summary"         # Compressed conversation summary
    ENTITY = "entity"           # Extracted entities/facts
    VECTOR = "vector"           # Embedding-based semantic memory
    PERSISTENT = "persistent"   # Database-backed session storage


@dataclass
class MemoryEntry:
    """Single memory entry."""

    content: str
    memory_type: MemoryType
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    importance: float = 1.0  # 0-1, for prioritization


@dataclass
class Message:
    """Chat message."""

    role: str  # user, assistant, system
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseMemory(ABC):
    """Abstract base class for all memory types."""

    def __init__(self, memory_type: MemoryType):
        self.memory_type = memory_type
        self.entries: List[MemoryEntry] = []

    @abstractmethod
    def add(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> MemoryEntry:
        """Add a new memory entry."""

    @abstractmethod
    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        """Retrieve relevant memories."""

    @abstractmethod
    def clear(self) -> None:
        """Clear all memories."""

    def __len__(self) -> int:
        return len(self.entries)


class MemoryManager:
    """Coordinates multiple memory types for a conversation."""

    def __init__(self):
        self.memories: Dict[MemoryType, BaseMemory] = {}

    def register(self, memory: BaseMemory) -> None:
        """Register a memory instance."""
        self.memories[memory.memory_type] = memory

    def add_to_all(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> None:
        """Add content to all registered memories."""
        for memory in self.memories.values():
            memory.add(content, metadata, importance)

    def retrieve(
        self,
        query: Optional[str],
        memory_types: Optional[List[MemoryType]] = None,
        limit: int = 5,
    ) -> Dict[MemoryType, List[MemoryEntry]]:
        """Retrieve from specified memory types."""
        if memory_types is None:
            memory_types = list(self.memories.keys())

        results = {}
        for mtype in memory_types:
            if mtype in self.memories:
                results[mtype] = self.memories[mtype].get(query, limit)
        return results

    def get_context_string(self, query: Optional[str] = None, max_tokens: int = 2000) -> str:
        """Build context string from all memories within a token budget."""
        all_entries: List[MemoryEntry] = []
        for memory in self.memories.values():
            all_entries.extend(memory.get(query, limit=10))

        all_entries.sort(key=lambda e: (e.importance, e.timestamp.timestamp()), reverse=True)

        context_parts = []
        estimated_tokens = 0.0
        for entry in all_entries:
            part = f"[{entry.memory_type.value}] {entry.content}"
            part_tokens = len(part.split()) * 1.3
            if estimated_tokens + part_tokens > max_tokens:
                break
            context_parts.append(part)
            estimated_tokens += part_tokens

        return "\n\n".join(context_parts)


def demo():
    print("=" * 60)
    print("MODULE 17.1 - MEMORY TYPES OVERVIEW")
    print("=" * 60)

    print("\nMemory Types:")
    for mt in MemoryType:
        print(f"  - {mt.value}: {mt.name}")

    print("\nBase Classes:")
    print("  - MemoryEntry: Single memory unit with content, type, timestamp, metadata")
    print("  - Message: Chat message with role, content, timestamp")
    print("  - BaseMemory: Abstract base for all memory implementations")
    print("  - MemoryManager: Coordinates multiple memory types")

    print("\nUsage Pattern:")
    print("  manager = MemoryManager()")
    print("  manager.register(WindowMemory(max_messages=10))")
    print("  manager.register(SummaryMemory())")
    print("  manager.add_to_all('User asked about RAG')")
    print("  context = manager.get_context_string('RAG')")


if __name__ == "__main__":
    demo()
