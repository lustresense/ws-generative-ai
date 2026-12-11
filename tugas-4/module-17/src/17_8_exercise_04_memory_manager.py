"""
Module 17 - Memory & State
Exercise 4: Multi-User MemoryManager & AdvancedMemoryManager

Provides:
- MemoryManager (Guide 17.8.4): routes to PersistentSession by user_id,
  enforces a maximum history cap per user (deleting oldest messages when exceeded),
  and supports export_session(user_id) -> JSON string.
- AdvancedMemoryManager: coordinates Window, Summary, Entity, Vector, and Persistent storage.
"""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import MODULE_17_DIR, load_phase4_env, load_phase4_module

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
_window_mod = load_phase4_module("module-17/src/17_2_window_memory.py")
_summary_mod = load_phase4_module("module-17/src/17_3_summary_memory.py")
_entity_mod = load_phase4_module("module-17/src/17_4_entity_memory.py")
_session_mod = load_phase4_module("module-17/src/17_5_persistent_session.py")
_vector_mod = load_phase4_module("module-17/src/17_6_vector_memory.py")

BaseMemoryManager = _types_mod.MemoryManager
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType
Message = _types_mod.Message
WindowMemory = _window_mod.WindowMemory
SummaryMemory = _summary_mod.SummaryMemory
EntityMemory = _entity_mod.EntityMemory
PersistentSession = _session_mod.PersistentSession
PersistentSessionStore = _session_mod.PersistentSessionStore
VectorMemory = _vector_mod.VectorMemory


class MemoryManager:
    """
    Multi-user persistent memory manager (Guide 17.8 Exercise 4):
    - Routes to PersistentSession by user_id
    - Enforces max_history messages per user (deletes oldest when exceeded)
    - Exports full session state via export_session(user_id) -> JSON
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        max_history: int = 20,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        self.db_path = str(db_path or (MODULE_17_DIR / "data" / "multi_user_sessions.db"))
        self.max_history = max_history
        self._embed_fn = embed_fn
        self._sessions: Dict[str, PersistentSession] = {}

    def get_session(self, user_id: str) -> PersistentSession:
        """Route to the PersistentSession for user_id."""
        if not user_id or not user_id.strip():
            raise ValueError("user_id must be non-empty")
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_window=self.max_history,
                embed_fn=self._embed_fn,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> int:
        """Add message for user_id and prune oldest messages if exceeding max_history."""
        session = self.get_session(user_id)
        session.add_message(role, content)
        session.enforce_max_history(self.max_history)
        return session.message_count()

    def get_messages(self, user_id: str, limit: Optional[int] = None) -> List[Dict[str, str]]:
        session = self.get_session(user_id)
        return session.get_recent_messages(n=limit or self.max_history)

    def upsert_entity(self, user_id: str, name: str, entity_type: str, attributes: Dict[str, Any]) -> None:
        self.get_session(user_id).upsert_entity(name, entity_type, attributes)

    def save_summary(self, user_id: str, summary: str) -> None:
        self.get_session(user_id).save_summary(summary)

    def export_session(self, user_id: str) -> str:
        """Export user session messages, entities, and summary as formatted JSON."""
        session = self.get_session(user_id)
        payload = {
            "user_id": user_id,
            "max_history": self.max_history,
            "message_count": session.message_count(),
            "messages": session.get_all_messages(),
            "entities": session.get_entities(),
            "summary": session.load_summary(),
            "exported_at": datetime.now().isoformat(),
        }
        return json.dumps(payload, indent=2)

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


@dataclass
class ConversationTurn:
    """Single turn in conversation."""

    user_message: str
    assistant_message: str
    timestamp: Optional[datetime] = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class AdvancedMemoryManager:
    """Coordinated multi-memory manager combining Window, Summary, Entity, Vector, and SQLite."""

    def __init__(
        self,
        session_id: str = "default",
        window_size: int = 10,
        summary_update_freq: int = 5,
        vector_threshold: float = 0.3,
        persist_path: Optional[str] = None,
        enable_persistent: bool = True,
        auto_extract: bool = True,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.session_id = session_id
        self.enable_persistent = enable_persistent
        self.manager = BaseMemoryManager()

        self.window = WindowMemory(max_messages=window_size)
        self.summary = SummaryMemory(update_frequency=summary_update_freq)
        self.entity = EntityMemory(auto_extract=auto_extract)
        self.vector = VectorMemory(similarity_threshold=vector_threshold, embed_fn=embed_fn)

        self.manager.register(self.window)
        self.manager.register(self.summary)
        self.manager.register(self.entity)
        self.manager.register(self.vector)

        if enable_persistent:
            db_path = persist_path or str(MODULE_17_DIR / "data" / "sessions.db")
            self.store = PersistentSessionStore(db_path)
            self.session = self.store.create_session(session_id)
        else:
            self.store = None
            self.session = None

        self.turns: List[ConversationTurn] = []

    def add_turn(self, user_msg: str, assistant_msg: str) -> None:
        turn = ConversationTurn(user_msg, assistant_msg)
        self.turns.append(turn)

        user_message = Message("user", user_msg, timestamp=turn.timestamp)
        assistant_message = Message("assistant", assistant_msg, timestamp=turn.timestamp)

        self.window.add_message(user_message)
        self.window.add_message(assistant_message)

        self.summary.add_message(user_message)
        self.summary.add_message(assistant_message)

        self.entity.add(content=user_msg, metadata={"role": "user", "turn": len(self.turns)})
        self.entity.add(content=assistant_msg, metadata={"role": "assistant", "turn": len(self.turns)})

        self.vector.add_message(user_message)
        self.vector.add_message(assistant_message)

        if self.store:
            self.store.add_message(self.session_id, user_message)
            self.store.add_message(self.session_id, assistant_message)

    def get_context(self, query: Optional[str] = None, max_tokens: int = 2000) -> str:
        return self.manager.get_context_string(query, max_tokens)

    def search_entities(self, query: str, limit: int = 5) -> List[Dict]:
        return [
            {"name": e.name, "type": e.type, "attributes": e.attributes, "mentions": e.mentions}
            for e in self.entity.search_entities(query, limit)
        ]

    def search_history(self, query: str, k: int = 5) -> List[tuple[MemoryEntry, float]]:
        return self.vector.search(query, k)

    def get_summary(self) -> str:
        return self.summary.get_summary()

    def get_recent_messages(self, limit: int = 10) -> List[Message]:
        return self.window.get_messages(limit)

    def get_stats(self) -> Dict[str, Any]:
        stats = {
            "session_id": self.session_id,
            "turns": len(self.turns),
            "window_messages": len(self.window.messages),
            "entities": len(self.entity.entities),
            "vector_entries": len(self.vector.entries),
            "summary_length": len(self.summary.get_summary()),
        }
        if self.store:
            stats["persistent"] = True
        return stats

    def save_checkpoint(self) -> None:
        if self.store:
            self.summary.force_update()
            self.store.update_session(self.session_id, {"last_checkpoint": datetime.now().isoformat()})

    def load_from_persistent(self, session_id: str) -> bool:
        if not self.store:
            return False
        session = self.store.get_session(session_id)
        if not session:
            return False

        self.session_id = session_id
        self.session = session
        messages = self.store.get_messages(session_id, limit=self.window.max_messages)
        for msg in messages:
            self.window.add_message(msg)
            self.summary.add_message(msg)
        return True


def demo():
    print("=" * 60)
    print("EXERCISE 4 - MULTI-USER MEMORY MANAGER DEMO")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "multi_user.db")
        mgr = MemoryManager(db_path=db_file, max_history=4)

        for i in range(6):
            mgr.add_message("alice", "user", f"Alice message {i+1}")
        mgr.upsert_entity("alice", "Alice", "PERSON", {"stack": "ChromaDB + Gemini"})
        mgr.save_summary("alice", "Alice discussed RAG stack and chunking.")

        mgr.add_message("bob", "user", "Bob prefers Weaviate for hybrid search.")
        mgr.add_message("bob", "assistant", "Noted, Weaviate supports BM25 + dense vectors.")

        print(f"Alice messages kept (max_history=4): {len(mgr.get_messages('alice'))}")
        print(f"Bob messages kept:                   {len(mgr.get_messages('bob'))}")
        print("\nAlice exported JSON:")
        print(mgr.export_session("alice"))
        mgr.close()


if __name__ == "__main__":
    demo()
