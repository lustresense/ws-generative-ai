"""
Module 19 - FastAPI
Section 19.2: Pydantic Models

Request/response models for the GenAI & RAG API.
"""

from datetime import datetime
from enum import Enum
import os
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

ALLOWED_MODELS = {
    "cx/gpt-6-luna",
    "nvidia/nvidia/nemotron-3-ultra-550b-a55b",
}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=100)
    model: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        env_allowed = {
            m
            for m in (
                os.environ.get("OPENAI_MODEL", ""),
                os.environ.get("ANTHROPIC_MODEL", ""),
            )
            if m
        }
        allowed = ALLOWED_MODELS | env_allowed
        if v not in allowed:
            raise ValueError(f"Unsupported model '{v}'. Allowed: {sorted(allowed)}")
        return v


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]
    session_id: Optional[str] = None
    latency_ms: Optional[float] = None


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)
    model: Optional[str] = None


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimensions: int
    usage: Dict[str, int]


# RAG-specific models
class DocumentChunk(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    page: int = Field(default=1, ge=1)
    chunk_index: int = Field(..., ge=0)
    char_start: Optional[int] = None
    char_end: Optional[int] = None


class IndexRequest(BaseModel):
    documents: List[DocumentChunk] = Field(..., min_length=1)


class IndexResponse(BaseModel):
    added: int
    total: int
    sources: List[str]


class RetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.3, ge=0.0, le=1.0)
    source_filter: Optional[List[str]] = None


class RetrievedChunk(BaseModel):
    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class RetrievalResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]
    total_results: int


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.3, ge=0.0, le=1.0)
    model: Optional[str] = None
    temperature: float = Field(default=0.3, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=1, le=4096)
    stream: bool = False


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: List[RetrievedChunk]
    model: str
    usage: Dict[str, int]


# Health/Metrics models
class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str = "1.0.0"
    dependencies: Dict[str, str]


class StatsResponse(BaseModel):
    total_chunks: int
    total_sources: int
    collections: List[str]


if __name__ == "__main__":
    req = ChatRequest(messages=[ChatMessage(role=MessageRole.USER, content="What is RAG?")])
    ret = RetrievalRequest(query="vector search", top_k=4, min_score=0.3)
    health = HealthResponse(status="healthy", timestamp=datetime.now(), dependencies={"chroma": "ok"})
    print("ChatRequest validated:", req.model_dump())
    print("RetrievalRequest validated:", ret.model_dump())
    print("HealthResponse validated:", health.model_dump(mode="json"))
