"""
Module 19 - FastAPI
Section 19.7: Background Task Logging

FastAPI background tasks for non-blocking SQLite and in-memory interaction logging.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import logging
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query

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
DB_PATH = str(module_data_dir("module-19") / "interactions.db")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

openai_client = None
request_logs: list[Dict[str, Any]] = []


def log_to_db(
    session_id: str,
    query: str,
    response: str,
    tokens: int,
    latency_ms: float,
    db_path: str = DB_PATH,
) -> None:
    """Write interaction log to SQLite in a background thread."""
    ensure_parent_dir(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS logs "
            "(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)"
        )
        conn.execute(
            "INSERT INTO logs VALUES (?,?,?,?,?,?)",
            (session_id, query[:500], response[:500], int(tokens), float(latency_ms), time.time()),
        )
        conn.commit()
    finally:
        conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client
    openai_client = make_async_openai_client()
    yield
    if openai_client is not None:
        await openai_client.close()


app = FastAPI(title="Background Tasks API", lifespan=lifespan)


async def get_client():
    return openai_client or make_async_openai_client()


async def log_request(request_data: Dict[str, Any]):
    await asyncio.sleep(0)
    log_entry = {"timestamp": datetime.now().isoformat(), **request_data}
    request_logs.append(log_entry)
    logger.info("Logged request: %s", log_entry["endpoint"])


async def log_response(response_data: Dict[str, Any]):
    await asyncio.sleep(0)
    logger.info("Response metrics: %s", response_data)


@app.post("/chat")
async def chat_with_logging(
    message: str = Query(..., min_length=1),
    background_tasks: BackgroundTasks = None,
    session_id: str = "default",
    client=Depends(get_client),
):
    """Chat endpoint with non-blocking SQLite and structured background logging."""
    start_time = time.perf_counter()

    if background_tasks is not None:
        background_tasks.add_task(
            log_request,
            {"endpoint": "/chat", "message_length": len(message), "model": MODEL},
        )

    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": message}],
            temperature=0.7,
            max_tokens=1024,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))

    response_text = resp.choices[0].message.content or ""
    latency = round((time.perf_counter() - start_time) * 1000, 2)
    usage = getattr(resp, "usage", None)
    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))

    if background_tasks is not None:
        background_tasks.add_task(
            log_response,
            {"endpoint": "/chat", "latency_ms": latency, "tokens": t_tok},
        )
        background_tasks.add_task(
            log_to_db, session_id, message, response_text, t_tok, latency
        )

    return {
        "response": response_text,
        "latency_ms": latency,
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": t_tok,
        },
    }


@app.get("/logs")
async def get_logs(limit: int = 50):
    """Get recent request logs."""
    return {"logs": request_logs[-limit:]}
