"""Pydantic request and response models for Project 02 — Autonomous AI Agent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming query payload for synchronous or streaming agent execution."""

    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    model: Optional[str] = Field(default=None, max_length=200)


class QueryResponse(BaseModel):
    """Complete agent response returned by POST /agent/query."""

    answer: str
    tool_calls: list[dict]
    iterations: int
    session_id: str
    latency_ms: float


class NotesResponse(BaseModel):
    """Session notes response returned by GET /agent/sessions/{session_id}/notes."""

    session_id: str
    notes: list[dict]


class HistoryResponse(BaseModel):
    """Session message history response returned by GET /agent/sessions/{session_id}/history."""

    session_id: str
    messages: list[dict]


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str
    uptime_s: float
