"""
Module 17 - Memory & State
Section 17.4: Entity Memory

Extracts and stores key entities, facts, and relationships from conversation.
Enables structured recall of specific information.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    chat_completion,
    get_openai_model,
    load_phase4_env,
    load_phase4_module,
    parse_json_response,
)

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
BaseMemory = _types_mod.BaseMemory
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType


@dataclass
class Entity:
    """Extracted entity with attributes."""

    name: str
    type: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    mentions: int = 1
    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)

    def update(self, new_attributes: Dict[str, Any]) -> None:
        self.mentions += 1
        self.last_seen = datetime.now()
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory(BaseMemory):
    """Extracts and stores structured entity facts from conversation turns."""

    ENTITY_EXTRACTION_PROMPT = """Extract key entities and their concrete attributes from this text.
Return ONLY valid JSON matching:
{{
  "entities": [
    {{"name": "string", "type": "PERSON|ORG|PRODUCT|TECHNOLOGY|CONCEPT|METRIC", "attributes": {{"key": "value"}}}}
  ]
}}
Only include entities with at least one concrete attribute.

Text: {text}"""

    def __init__(
        self,
        model: Optional[str] = None,
        auto_extract: bool = True,
        extract_fn: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    ):
        super().__init__(MemoryType.ENTITY)
        self.model = model or get_openai_model()
        self.auto_extract = auto_extract
        self._extract_fn = extract_fn
        self.entities: Dict[str, Entity] = {}

    def add(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> MemoryEntry:
        """Add content and optionally extract entities."""
        if self.auto_extract:
            self.extract_entities(content)

        entry = MemoryEntry(
            content=content,
            memory_type=self.memory_type,
            metadata=metadata or {},
            importance=importance,
        )
        self.entries.append(entry)
        return entry

    def extract_and_update(self, text: str, role: str = "user") -> List[str]:
        """Extract entities from a message/exchange and return updated entity names."""
        if self._extract_fn is not None:
            entities_data = self._extract_fn(text)
            return self._update_registry(entities_data)

        prompt = self.ENTITY_EXTRACTION_PROMPT.format(text=text[:2000])
        try:
            raw = chat_completion(
                prompt=prompt,
                system="Return only valid JSON.",
                model=self.model,
                temperature=0.0,
                max_tokens=512,
                json_mode=True,
            )
            result = parse_json_response(raw)
            if isinstance(result, list):
                entities_data = result
            else:
                entities_data = result.get("entities", [])
            if not isinstance(entities_data, list):
                entities_data = []
            return self._update_registry(entities_data)
        except Exception as e:
            print(f"Entity extraction failed: {e}")
            return []

    def extract_entities(self, text: str) -> List[str]:
        """Alias for extract_and_update."""
        return self.extract_and_update(text)

    def _update_registry(self, entities_data: List[Dict[str, Any]]) -> List[str]:
        updated: List[str] = []
        for ent_data in entities_data:
            name = str(ent_data.get("name", "")).strip()
            if not name:
                continue

            ent_type = str(ent_data.get("type", "OTHER"))
            attributes = ent_data.get("attributes") or {}
            if not isinstance(attributes, dict):
                attributes = {}

            existing = self.get_entity(name)
            if existing is not None:
                existing.update(attributes)
                updated.append(existing.name)
            else:
                self.entities[name] = Entity(name=name, type=ent_type, attributes=attributes)
                updated.append(name)
        return updated

    def get_entity(self, name: str) -> Optional[Entity]:
        """Get entity by name (case-insensitive)."""
        for key, entity in self.entities.items():
            if key.lower() == name.lower():
                return entity
        return None

    def search_entities(self, query: str, limit: int = 10) -> List[Entity]:
        """Search entities by name or attribute values."""
        query_lower = query.lower()
        matches = []
        for entity in self.entities.values():
            score = 0
            if query_lower in entity.name.lower():
                score += 10
            for attr_key, attr_val in entity.attributes.items():
                if query_lower in str(attr_key).lower() or query_lower in str(attr_val).lower():
                    score += 5
            if score > 0:
                matches.append((score, entity))

        matches.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in matches[:limit]]

    def get_relevant_context(self, text: str) -> str:
        """Return formatted facts for entities mentioned in the query/text."""
        if not self.entities:
            return ""
        text_lower = text.lower()
        mentioned = [
            entity
            for entity in self.entities.values()
            if entity.name.lower() in text_lower
        ]
        if not mentioned:
            return ""
        lines = ["Known context:"]
        for entity in mentioned:
            lines.append(f"  - {entity.to_context_string()}")
        return "\n".join(lines)

    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        """Get entities relevant to query."""
        if query:
            entities = self.search_entities(query, limit)
        else:
            entities = sorted(self.entities.values(), key=lambda e: e.mentions, reverse=True)[:limit]

        return [
            MemoryEntry(
                content=e.to_context_string(),
                memory_type=self.memory_type,
                metadata={"entity_name": e.name, "mentions": e.mentions},
                importance=min(1.0, e.mentions / 10.0),
            )
            for e in entities
        ]

    def get_all_entities(self) -> Dict[str, Entity]:
        return self.entities.copy()

    def format_for_prompt(self) -> str:
        """Format all stored entities for LLM context."""
        if not self.entities:
            return "No entities stored."
        lines = ["Known Entities:"]
        for entity in sorted(self.entities.values(), key=lambda e: e.mentions, reverse=True):
            lines.append(f"  - {entity.to_context_string()}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.entities.clear()
        self.entries.clear()


def demo():
    print("=" * 60)
    print("MODULE 17.4 - ENTITY MEMORY DEMO")
    print("=" * 60)

    em = EntityMemory(auto_extract=True)

    texts = [
        "Alice Chen is an ML engineer building a RAG system with ChromaDB.",
        "Alice prefers gemini-embedding-2 for dense embeddings.",
        "DataFlow AI is a 12-person startup focused on enterprise RAG solutions.",
    ]

    print("\nExtracting entities...")
    for text in texts:
        updated = em.extract_and_update(text, role="user")
        print(f"  Updated: {updated}")

    query = "What does Alice Chen use at DataFlow AI?"
    print(f"\nEntity context for query:\n{em.get_relevant_context(query)}")
    print(f"\nAll entities:\n{em.format_for_prompt()}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
