"""SQLite session history and notes persistence for Project 02."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sessions.db"


class SessionMemoryStore:
    """SQLite-backed storage for session notes and conversation history."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_notes_session ON notes(session_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)"
            )

    def save_note(self, session_id: str, title: str, content: str) -> dict:
        """Persist a note for session_id and return the stored record."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO notes (session_id, title, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, title, content, created_at),
            )
            note_id = cursor.lastrowid
        return {
            "id": note_id,
            "session_id": session_id,
            "title": title,
            "content": content,
            "created_at": created_at,
        }

    def get_notes(self, session_id: str) -> list[dict]:
        """Return all notes saved for session_id in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, session_id, title, content, created_at "
                "FROM notes WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: Optional[list[dict]] = None,
    ) -> dict:
        """Persist a conversation message for session_id."""
        created_at = datetime.now(timezone.utc).isoformat()
        serialized_tools = json.dumps(tool_calls or [])
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, serialized_tools, created_at),
            )
            msg_id = cursor.lastrowid
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "created_at": created_at,
        }

    def get_history(self, session_id: str, limit: int = 50) -> list[dict]:
        """Return recent messages for session_id in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, session_id, role, content, tool_calls, created_at "
                "FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        items = []
        for row in reversed(rows):
            item = dict(row)
            try:
                item["tool_calls"] = json.loads(item["tool_calls"] or "[]")
            except json.JSONDecodeError:
                item["tool_calls"] = []
            items.append(item)
        return items

    def clear_session(self, session_id: str) -> None:
        """Delete notes and messages for a given session_id."""
        with self._connect() as conn:
            conn.execute("DELETE FROM notes WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))


_default_store: Optional[SessionMemoryStore] = None


def get_default_store(db_path: str | Path | None = None) -> SessionMemoryStore:
    """Return the shared SessionMemoryStore (reinitializing if db_path overrides it)."""
    global _default_store
    if db_path is not None:
        _default_store = SessionMemoryStore(db_path=db_path)
    elif _default_store is None:
        _default_store = SessionMemoryStore()
    return _default_store


def save_note(title: str, content: str, session_id: str = "default") -> dict:
    """Persist a note in the default SQLite store."""
    return get_default_store().save_note(
        session_id=session_id,
        title=title,
        content=content,
    )


def get_notes(session_id: str = "default") -> list[dict]:
    """Read notes for session_id from the default SQLite store."""
    return get_default_store().get_notes(session_id=session_id)


def save_message(
    session_id: str,
    role: str,
    content: str,
    tool_calls: Optional[list[dict]] = None,
) -> dict:
    """Persist a message in the default SQLite store."""
    return get_default_store().save_message(
        session_id=session_id,
        role=role,
        content=content,
        tool_calls=tool_calls,
    )


def get_history(session_id: str = "default", limit: int = 50) -> list[dict]:
    """Read conversation history for session_id from the default SQLite store."""
    return get_default_store().get_history(session_id=session_id, limit=limit)
