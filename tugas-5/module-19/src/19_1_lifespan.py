"""
Module 19 - FastAPI
Section 19.1: Lifespan Events

Application startup and shutdown handlers for resource management.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import time

import chromadb
from fastapi import FastAPI
from openai import AsyncOpenAI

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    GeminiEmbeddingFunction,
    make_async_gemini_embed_client,
    make_async_openai_client,
    module_data_dir,
)

CHROMA_PATH = str(module_data_dir("module-19") / "chroma_db")

# Global resources
openai_client: AsyncOpenAI | None = None
embed_client: AsyncOpenAI | None = None
chroma_client: chromadb.ClientAPI | None = None
collection = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global openai_client, embed_client, chroma_client, collection

    openai_client = make_async_openai_client()
    embed_client = make_async_gemini_embed_client()
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(
        name="rag_docs",
        embedding_function=GeminiEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )

    app.state.openai = openai_client
    app.state.embed_client = embed_client
    app.state.chroma_client = chroma_client
    app.state.collection = collection
    app.state.start_time = time.time()

    yield

    if openai_client is not None:
        await openai_client.close()
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="RAG API", lifespan=lifespan)


@app.get("/")
async def root():
    return {"message": "RAG API is running", "status": "healthy"}


@app.get("/health")
async def health():
    return {"status": "ok"}


def get_openai_client() -> AsyncOpenAI:
    return openai_client


def get_embed_client() -> AsyncOpenAI:
    return embed_client


def get_collection():
    return collection
