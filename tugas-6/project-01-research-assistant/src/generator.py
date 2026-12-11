"""RAG prompt builder and Anthropic SDK streaming answer generator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import anthropic
from dotenv import load_dotenv

from src.retriever import RetrievedChunk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

DEFAULT_ANTHROPIC_MODEL = "nvidia/nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_NINEROUTER_URL = "https://9router.momominum.tech/v1"

SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLY
the provided source excerpts. Every factual claim must be followed by a citation in the
format [Source N] corresponding to the numbered sources below.

Rules:
- Only use information from the provided sources.
- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."
- Never fabricate citations or facts.
- Be thorough but concise."""


def get_anthropic_base_url() -> str:
    """Return 9Router base URL without trailing /v1 for the Anthropic SDK."""
    raw = os.environ.get("NINEROUTER_BASE_URL", DEFAULT_NINEROUTER_URL).rstrip("/")
    if raw.endswith("/v1"):
        return raw[:-3]
    return raw


def get_default_model() -> str:
    """Return the configured Anthropic-compatible model name."""
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)


def get_anthropic_client() -> anthropic.Anthropic:
    """Create an Anthropic SDK client configured for 9Router."""
    return anthropic.Anthropic(
        api_key=os.environ["NINEROUTER_API_KEY"],
        base_url=get_anthropic_base_url(),
    )


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered sources for the RAG prompt."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source {i}] {chunk.source}"
        if chunk.page:
            header += f", page {chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict] | None = None,
    model: str | None = None,
    max_tokens: int = 1536,
    temperature: float = 0.3,
    client: anthropic.Anthropic | None = None,
) -> Generator[str, None, None]:
    """Stream the LLM answer token by token using Anthropic messages.stream."""
    active_client = client or get_anthropic_client()
    active_model = model or get_default_model()
    effective_max_tokens = max(1024, max_tokens)

    context = build_context(chunks)
    user_content = f"Sources:\n{context}\n\n---\n\nQuestion: {question}"

    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    messages.append({"role": "user", "content": user_content})

    with active_client.messages.stream(
        model=active_model,
        max_tokens=effective_max_tokens,
        temperature=temperature,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
