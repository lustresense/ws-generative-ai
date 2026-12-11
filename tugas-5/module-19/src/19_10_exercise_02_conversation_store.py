"""
Module 19 - FastAPI
Exercise 2: Conversation Persistence (ConversationStore)

SQLite-backed ConversationStore with `GET /v1/sessions/{session_id}` and chat persistence.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
from typing import Any, List, Optional
import uuid

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    ensure_parent_dir,
    get_openai_config,
    make_async_openai_client,
    module_data_dir,
    sanitize_error,
)

_, _, MODEL = get_openai_config()
DEFAULT_DB_PATH = str(module_data_dir("module-19") / "conversations.db")


class ConversationStore:
    """SQLite-backed session and message store."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = str(ensure_parent_dir(db_path))
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    role TEXT,
                    content TEXT,
                    timestamp TEXT,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                )
                """
            )
            conn.commit()

    def create_session(
        self, session_id: Optional[str] = None, title: Optional[str] = None
    ) -> dict[str, Any]:
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        now = datetime.now().isoformat()
        sess_title = title or f"Session {sid}"
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, sess_title, now, now),
            )
            conn.commit()
        return self.get_session(sid)  # type: ignore[return-value]

    def ensure_session(
        self, session_id: str, title: Optional[str] = None
    ) -> dict[str, Any]:
        existing = self.get_session(session_id)
        if existing is not None:
            return existing
        return self.create_session(session_id=session_id, title=title)

    def add_message(self, session_id: str, role: str, content: str) -> dict[str, Any]:
        self.ensure_session(session_id)
        now = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            conn.commit()
        return {"session_id": session_id, "role": role, "content": content, "timestamp": now}

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, timestamp FROM messages WHERE conversation_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None
            msgs = conn.execute(
                "SELECT role, content, timestamp FROM messages WHERE conversation_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return {
            "session_id": row["id"],
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": [dict(m) for m in msgs],
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
        sessions = []
        for row in rows:
            sess = self.get_session(row["id"])
            if sess is not None:
                sessions.append(sess)
        return sessions

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur1 = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?", (session_id,)
            )
            cur2 = conn.execute(
                "DELETE FROM conversations WHERE id = ?", (session_id,)
            )
            conn.commit()
        return (cur1.rowcount + cur2.rowcount) > 0


openai_client = None
store = ConversationStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client
    openai_client = make_async_openai_client()
    app.state.store = store
    yield
    if openai_client is not None:
        await openai_client.close()


app = FastAPI(title="Conversation Store API", lifespan=lifespan)


async def get_client():
    return openai_client or make_async_openai_client()


def get_store() -> ConversationStore:
    return getattr(app.state, "store", None) or store


class Message(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1)


class SessionChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1)
    model: Optional[str] = None


class ConversationCreate(BaseModel):
    session_id: Optional[str] = None
    title: Optional[str] = None
    messages: List[Message] = []


class SessionResponse(BaseModel):
    session_id: str
    id: str
    title: Optional[str]
    created_at: str
    updated_at: str
    messages: List[dict]


@app.get("/v1/sessions/{session_id}", response_model=SessionResponse)
async def get_session_v1(session_id: str, conv_store: ConversationStore = Depends(get_store)):
    """Retrieve a session's full message history from SQLite."""
    session = conv_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return SessionResponse(**session)


@app.post("/v1/chat")
async def session_chat(
    request: SessionChatRequest,
    client=Depends(get_client),
    conv_store: ConversationStore = Depends(get_store),
):
    """Persist user and assistant turns to ConversationStore."""
    conv_store.add_message(request.session_id, "user", request.message)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in conv_store.get_messages(request.session_id)
    ]
    try:
        resp = await client.chat.completions.create(
            model=request.model or MODEL,
            messages=history,
            temperature=0.7,
            max_tokens=1024,
        )
        answer = resp.choices[0].message.content or ""
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))

    conv_store.add_message(request.session_id, "assistant", answer)
    return {
        "session_id": request.session_id,
        "response": answer,
        "message_count": len(conv_store.get_messages(request.session_id)),
    }


@app.post("/conversations", response_model=SessionResponse)
async def create_conversation(
    data: ConversationCreate,
    conv_store: ConversationStore = Depends(get_store),
):
    sess = conv_store.create_session(session_id=data.session_id, title=data.title)
    for msg in data.messages:
        conv_store.add_message(sess["session_id"], msg.role, msg.content)
    return SessionResponse(**conv_store.get_session(sess["session_id"]))  # type: ignore[arg-type]


@app.get("/conversations", response_model=List[SessionResponse])
async def list_conversations(conv_store: ConversationStore = Depends(get_store)):
    return [SessionResponse(**s) for s in conv_store.list_sessions()]


@app.get("/conversations/{conv_id}", response_model=SessionResponse)
async def get_conversation(
    conv_id: str,
    conv_store: ConversationStore = Depends(get_store),
):
    return await get_session_v1(conv_id, conv_store)


@app.post("/conversations/{conv_id}/messages")
async def add_message(
    conv_id: str,
    message: Message,
    client=Depends(get_client),
    conv_store: ConversationStore = Depends(get_store),
):
    if conv_store.get_session(conv_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv_store.add_message(conv_id, message.role, message.content)
    api_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in conv_store.get_messages(conv_id)
    ]
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=api_messages,
            temperature=0.7,
            max_tokens=1024,
        )
        ai_response = resp.choices[0].message.content or ""
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))

    conv_store.add_message(conv_id, "assistant", ai_response)
    return {"user_message": message.content, "assistant_response": ai_response}


@app.delete("/conversations/{conv_id}")
async def delete_conversation(
    conv_id: str,
    conv_store: ConversationStore = Depends(get_store),
):
    conv_store.delete_session(conv_id)
    return {"deleted": conv_id}
