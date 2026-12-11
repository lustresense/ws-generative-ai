"""
Module 17 - Memory & State
Section 17.5: Cross-Session Persistent Session Storage (SQLite)

Provides both:
- PersistentSession (Guide 17.5 API + search_history cosine search)
- PersistentSessionStore & PersistentSessionMemory (multi-table BaseMemory adapter)
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_17_DIR,
    cosine_similarity,
    embed_texts,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_types_mod = load_phase4_module("module-17/src/17_1_memory_types.py")
BaseMemory = _types_mod.BaseMemory
MemoryEntry = _types_mod.MemoryEntry
MemoryType = _types_mod.MemoryType
Message = _types_mod.Message


@dataclass
class Session:
    """Conversation session metadata."""

    id: str
    created_at: datetime
    updated_at: datetime
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class PersistentSession:
    """
    SQLite-backed session memory store (Guide 17.5).
    Stores message history, entity facts, and session summaries across restarts,
    and supports semantic search_history() using cosine similarity in Python.
    """

    def __init__(
        self,
        db_path: str,
        session_id: str,
        max_window: int = 20,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.max_window = max_window
        self._embed_fn = embed_fn
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT    NOT NULL,
                role        TEXT    NOT NULL,
                content     TEXT    NOT NULL,
                timestamp   REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entities (
                session_id  TEXT NOT NULL,
                name        TEXT NOT NULL,
                type        TEXT NOT NULL,
                attributes  TEXT NOT NULL,
                updated_at  REAL NOT NULL,
                PRIMARY KEY (session_id, name)
            );

            CREATE TABLE IF NOT EXISTS summaries (
                session_id  TEXT PRIMARY KEY,
                content     TEXT NOT NULL,
                updated_at  REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, timestamp);
            """
        )
        self._conn.commit()

    def add_message(self, role: str, content: str) -> int:
        cur = self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
            (self.session_id, role, content, time.time()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_recent_messages(self, n: Optional[int] = None) -> List[Dict[str, str]]:
        limit = n if n is not None else self.max_window
        rows = self._conn.execute(
            """SELECT role, content FROM messages
               WHERE session_id=?
               ORDER BY id DESC LIMIT ?""",
            (self.session_id, limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def get_all_messages(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            """SELECT id, role, content, timestamp FROM messages
               WHERE session_id=?
               ORDER BY id ASC""",
            (self.session_id,),
        ).fetchall()
        return [
            {"id": r[0], "role": r[1], "content": r[2], "timestamp": r[3]}
            for r in rows
        ]

    def enforce_max_history(self, max_messages: int) -> int:
        """Delete oldest messages when message count exceeds max_messages. Returns deleted count."""
        if max_messages < 0:
            raise ValueError("max_messages must be non-negative")
        total = self.message_count()
        excess = total - max_messages
        if excess <= 0:
            return 0
        self._conn.execute(
            """DELETE FROM messages WHERE id IN (
                   SELECT id FROM messages
                   WHERE session_id=?
                   ORDER BY id ASC LIMIT ?
               )""",
            (self.session_id, excess),
        )
        self._conn.commit()
        return excess

    def message_count(self) -> int:
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id=?",
                (self.session_id,),
            ).fetchone()[0]
        )

    def upsert_entity(self, name: str, entity_type: str, attributes: Dict[str, Any]) -> None:
        existing = self._conn.execute(
            "SELECT attributes FROM entities WHERE session_id=? AND name=?",
            (self.session_id, name),
        ).fetchone()
        if existing:
            merged = json.loads(existing[0])
            merged.update(attributes)
        else:
            merged = dict(attributes)

        self._conn.execute(
            """INSERT OR REPLACE INTO entities
               (session_id, name, type, attributes, updated_at)
               VALUES (?,?,?,?,?)""",
            (self.session_id, name, entity_type, json.dumps(merged), time.time()),
        )
        self._conn.commit()

    def get_entities(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT name, type, attributes FROM entities WHERE session_id=?",
            (self.session_id,),
        ).fetchall()
        return [
            {"name": r[0], "type": r[1], "attributes": json.loads(r[2])}
            for r in rows
        ]

    def save_summary(self, summary: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO summaries (session_id, content, updated_at) VALUES (?,?,?)",
            (self.session_id, summary, time.time()),
        )
        self._conn.commit()

    def load_summary(self) -> Optional[str]:
        row = self._conn.execute(
            "SELECT content FROM summaries WHERE session_id=?",
            (self.session_id,),
        ).fetchone()
        return row[0] if row else None

    def search_history(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Embed query and past messages, then rank by cosine similarity computed in Python
        (no extra vector database required).
        """
        if k <= 0:
            return []
        messages = self.get_all_messages()
        if not messages:
            return []

        embedder = self._embed_fn or embed_texts
        texts = [query] + [m["content"] for m in messages]
        vectors = embedder(texts)
        q_vec = vectors[0]
        msg_vecs = vectors[1:]

        scored: List[Dict[str, Any]] = []
        for msg, vec in zip(messages, msg_vecs):
            sim = cosine_similarity(q_vec, vec)
            scored.append(
                {
                    "role": msg["role"],
                    "content": msg["content"],
                    "timestamp": msg["timestamp"],
                    "similarity": round(sim, 6),
                }
            )

        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:k]

    def close(self) -> None:
        self._conn.close()


class PersistentSessionStore:
    """SQLite-backed store supporting sessions, Message objects, and BaseMemory entries."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        metadata TEXT
    );

    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        metadata TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE TABLE IF NOT EXISTS memory_entries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        memory_type TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        metadata TEXT,
        importance REAL DEFAULT 1.0,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
    CREATE INDEX IF NOT EXISTS idx_memory_session ON memory_entries(session_id);
    CREATE INDEX IF NOT EXISTS idx_memory_type ON memory_entries(memory_type);
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or (MODULE_17_DIR / "data" / "sessions.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(self.SCHEMA)

    def create_session(self, session_id: str, metadata: Optional[Dict] = None) -> Session:
        """Create a session or return existing one if already present."""
        existing = self.get_session(session_id)
        if existing is not None:
            return existing

        now = datetime.now().isoformat()
        session = Session(
            id=session_id,
            created_at=datetime.fromisoformat(now),
            updated_at=datetime.fromisoformat(now),
            metadata=metadata or {},
        )
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions (id, created_at, updated_at, metadata) VALUES (?, ?, ?, ?)",
                (
                    session.id,
                    session.created_at.isoformat(),
                    session.updated_at.isoformat(),
                    json.dumps(session.metadata),
                ),
            )
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row:
                return Session(
                    id=row["id"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    metadata=json.loads(row["metadata"]) if row["metadata"] else {},
                )
        return None

    def update_session(self, session_id: str, metadata: Optional[Dict] = None) -> None:
        now = datetime.now().isoformat()
        with self._conn() as conn:
            if metadata is not None:
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, metadata = ? WHERE id = ?",
                    (now, json.dumps(metadata), session_id),
                )
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    def list_sessions(self, limit: int = 50) -> List[Session]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                Session(
                    id=r["id"],
                    created_at=datetime.fromisoformat(r["created_at"]),
                    updated_at=datetime.fromisoformat(r["updated_at"]),
                    metadata=json.loads(r["metadata"]) if r["metadata"] else {},
                )
                for r in rows
            ]

    def delete_session(self, session_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM memory_entries WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def add_message(self, session_id: str, message: Message) -> int:
        with self._conn() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, metadata) VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    message.role,
                    message.content,
                    message.timestamp.isoformat(),
                    json.dumps(message.metadata),
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (datetime.now().isoformat(), session_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, session_id: str, limit: int = 100) -> List[Message]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
            return [
                Message(
                    role=r["role"],
                    content=r["content"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    metadata=json.loads(r["metadata"]) if r["metadata"] else {},
                )
                for r in reversed(rows)
            ]

    def add_memory_entry(self, session_id: str, entry: MemoryEntry) -> int:
        with self._conn() as conn:
            cursor = conn.execute(
                "INSERT INTO memory_entries (session_id, memory_type, content, timestamp, metadata, importance) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    entry.memory_type.value,
                    entry.content,
                    entry.timestamp.isoformat(),
                    json.dumps(entry.metadata),
                    entry.importance,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (datetime.now().isoformat(), session_id),
            )
            return int(cursor.lastrowid)

    def get_memory_entries(
        self,
        session_id: str,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
    ) -> List[MemoryEntry]:
        query = "SELECT * FROM memory_entries WHERE session_id = ?"
        params: List[Any] = [session_id]
        if memory_type:
            query += " AND memory_type = ?"
            params.append(memory_type.value)
        query += " ORDER BY importance DESC, id DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                MemoryEntry(
                    content=r["content"],
                    memory_type=MemoryType(r["memory_type"]),
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                    metadata=json.loads(r["metadata"]) if r["metadata"] else {},
                    importance=r["importance"],
                )
                for r in rows
            ]

    def clear_session_memory(self, session_id: str, memory_type: Optional[MemoryType] = None) -> None:
        with self._conn() as conn:
            if memory_type:
                conn.execute(
                    "DELETE FROM memory_entries WHERE session_id = ? AND memory_type = ?",
                    (session_id, memory_type.value),
                )
            else:
                conn.execute("DELETE FROM memory_entries WHERE session_id = ?", (session_id,))


class PersistentSessionMemory(BaseMemory):
    """BaseMemory implementation backed by PersistentSessionStore."""

    def __init__(self, store: PersistentSessionStore, session_id: str, memory_type: MemoryType):
        super().__init__(memory_type)
        self.store = store
        self.session_id = session_id

    def add(self, content: str, metadata: Optional[Dict] = None, importance: float = 1.0) -> MemoryEntry:
        entry = MemoryEntry(
            content=content,
            memory_type=self.memory_type,
            metadata=metadata or {},
            importance=importance,
        )
        self.store.add_memory_entry(self.session_id, entry)
        self.entries.append(entry)
        return entry

    def get(self, query: Optional[str] = None, limit: int = 10) -> List[MemoryEntry]:
        entries = self.store.get_memory_entries(self.session_id, self.memory_type, limit)
        self.entries = entries
        return entries

    def clear(self) -> None:
        self.store.clear_session_memory(self.session_id, self.memory_type)
        self.entries.clear()


def demo():
    import tempfile

    print("=" * 60)
    print("MODULE 17.5 - PERSISTENT SESSION STORAGE DEMO")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = str(Path(tmpdir) / "session_memory.db")

        # Session 1 - simulate first process
        s1 = PersistentSession(db_file, session_id="user_alice_001")
        s1.add_message("user", "I'm building a RAG pipeline with LangChain.")
        s1.add_message("assistant", "Great! What vector database are you planning to use?")
        s1.add_message("user", "ChromaDB for local development and Pinecone for production.")
        s1.upsert_entity("Alice", "PERSON", {"project": "RAG pipeline", "stack": "LangChain"})
        s1.save_summary("Alice is building a RAG pipeline with LangChain, ChromaDB, and Pinecone.")
        s1.close()

        # Session 2 - reopen from SQLite
        s2 = PersistentSession(db_file, session_id="user_alice_001")
        print(f"Messages restored: {s2.message_count()}")
        print(f"Summary restored:  {s2.load_summary()}")
        print(f"Entities restored: {s2.get_entities()}")
        print(f"Recent messages:   {len(s2.get_recent_messages(n=4))}")
        s2.close()

        # PersistentSessionStore demo
        store = PersistentSessionStore(str(Path(tmpdir) / "store.db"))
        session = store.create_session("session_001", {"user": "demo", "topic": "RAG"})
        store.add_message(session.id, Message("user", "What is RAG?"))
        store.add_message(session.id, Message("assistant", "RAG is Retrieval-Augmented Generation."))
        print(f"\nStore sessions: {[s.id for s in store.list_sessions()]}")
        print(f"Store messages: {len(store.get_messages(session.id))}")


if __name__ == "__main__":
    demo()
