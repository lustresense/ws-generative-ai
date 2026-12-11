"""FastAPI backend for Project 02 — Autonomous AI Agent with SSE streaming."""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

from backend.agent import (
    extract_final_answer,
    extract_tool_calls,
    get_default_model,
    make_agent,
)
from backend.memory import get_default_store
from backend.models import (
    HealthResponse,
    HistoryResponse,
    NotesResponse,
    QueryRequest,
    QueryResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize LangGraph agent, MemorySaver checkpointer, and SQLite memory store."""
    default_model = get_default_model()
    agent, checkpointer = make_agent(model=default_model)
    app.state.default_model = default_model
    app.state.agent = agent
    app.state.checkpointer = checkpointer
    app.state.agents_by_model = {default_model: agent}
    app.state.memory_store = get_default_store()
    app.state.start_time = time.time()
    yield


app = FastAPI(title="Autonomous Agent API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_agent(model: str | None):
    """Return app.state.agent by default, or compile/cache a model-specific agent sharing checkpointer."""
    default_model = getattr(app.state, "default_model", None)
    if not model or model == default_model:
        return app.state.agent
    cache = getattr(app.state, "agents_by_model", None)
    if cache is None:
        cache = {}
        app.state.agents_by_model = cache
    if model not in cache:
        agent, _ = make_agent(model=model, checkpointer=app.state.checkpointer)
        cache[model] = agent
    return cache[model]


@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(req: QueryRequest) -> QueryResponse:
    """Run the LangGraph ReAct agent and return the complete response."""
    start = time.perf_counter()
    agent = _resolve_agent(req.model)
    store = app.state.memory_store
    config = {"configurable": {"thread_id": req.session_id}}

    store.save_message(req.session_id, "user", req.query)

    initial_state = {
        "messages": [{"role": "user", "content": req.query}],
        "iteration": 0,
        "session_id": req.session_id,
    }
    result = agent.invoke(initial_state, config=config)
    messages = result.get("messages", [])
    answer = extract_final_answer(messages)
    tool_calls = extract_tool_calls(messages, current_turn_only=True)

    store.save_message(req.session_id, "assistant", answer, tool_calls=tool_calls)

    return QueryResponse(
        answer=answer,
        tool_calls=tool_calls,
        iterations=int(result.get("iteration", 0)),
        session_id=req.session_id,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


async def run_agent_stream(
    query: str,
    session_id: str,
    model: str | None = None,
) -> AsyncGenerator[str, None]:
    """Run the LangGraph ReAct agent and stream SSE progress events."""
    agent = _resolve_agent(model)
    store = app.state.memory_store
    config = {"configurable": {"thread_id": session_id}}

    store.save_message(session_id, "user", query)

    initial_state = {
        "messages": [{"role": "user", "content": query}],
        "iteration": 0,
        "session_id": session_id,
    }

    seen_tools: list[dict] = []
    try:
        async for event in agent.astream(
            initial_state,
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_output in event.items():
                if node_name == "llm":
                    for msg in node_output.get("messages", []):
                        content = msg.get("content", [])
                        if isinstance(content, list):
                            for block in content:
                                if not isinstance(block, dict):
                                    continue
                                if block.get("type") == "tool_use":
                                    seen_tools.append(
                                        {
                                            "tool": block["name"],
                                            "input": block.get("input", {}),
                                        }
                                    )
                                    payload = {
                                        "type": "tool_call",
                                        "tool": block["name"],
                                        "input": block.get("input", {}),
                                    }
                                    yield f"data: {json.dumps(payload)}\n\n"
                                elif block.get("type") == "text" and block.get("text"):
                                    payload = {
                                        "type": "thinking",
                                        "text": block["text"][:200],
                                    }
                                    yield f"data: {json.dumps(payload)}\n\n"

                elif node_name == "tools":
                    for msg in node_output.get("messages", []):
                        for result_block in (msg.get("content") or []):
                            if (
                                isinstance(result_block, dict)
                                and result_block.get("type") == "tool_result"
                            ):
                                payload = {
                                    "type": "tool_result",
                                    "content": str(result_block.get("content", ""))[:300],
                                }
                                yield f"data: {json.dumps(payload)}\n\n"

        final_state = agent.get_state(config)
        values = getattr(final_state, "values", {}) or {}
        answer = extract_final_answer(values.get("messages", []))
        store.save_message(session_id, "assistant", answer, tool_calls=seen_tools)
        yield f"data: {json.dumps({'type': 'done', 'answer': answer})}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest) -> StreamingResponse:
    """Stream agent reasoning and tool events as Server-Sent Events."""
    return StreamingResponse(
        run_agent_stream(req.query, req.session_id, req.model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/agent/sessions/{session_id}/notes", response_model=NotesResponse)
async def get_session_notes(session_id: str) -> NotesResponse:
    """Return notes saved by the agent in SQLite for this session."""
    notes = app.state.memory_store.get_notes(session_id)
    return NotesResponse(session_id=session_id, notes=notes)


@app.get("/agent/sessions/{session_id}/history", response_model=HistoryResponse)
async def get_session_history(session_id: str, limit: int = 50) -> HistoryResponse:
    """Return persisted conversation messages for this session."""
    messages = app.state.memory_store.get_history(session_id, limit=limit)
    return HistoryResponse(session_id=session_id, messages=messages)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        uptime_s=round(time.time() - app.state.start_time, 1),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
