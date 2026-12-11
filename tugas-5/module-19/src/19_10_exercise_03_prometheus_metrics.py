"""
Module 19 - FastAPI
Exercise 3: Prometheus Metrics with prometheus-fastapi-instrumentator

Tracks http_requests_total, http_request_duration_seconds, and custom llm_tokens_total at /metrics.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
import time

import chromadb
from fastapi import Depends, FastAPI, HTTPException, Query
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    GeminiEmbeddingFunction,
    embed_texts_async,
    get_gemini_embed_config,
    get_openai_config,
    make_async_gemini_embed_client,
    make_async_openai_client,
    module_data_dir,
    sanitize_error,
)

_, _, MODEL = get_openai_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-19") / "chroma_db")
COLLECTION_NAME = "rag_docs"

# Required custom LLM tokens counter (Guide 19.10 #3)
LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total LLM tokens consumed across endpoints",
    ["model", "type"],  # prompt, completion, total
)

RAG_REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total RAG requests",
    ["endpoint", "status"],
)
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds",
    "Document retrieval latency",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
)
GENERATION_LATENCY = Histogram(
    "rag_generation_duration_seconds",
    "LLM generation latency",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
)
INDEX_SIZE = Gauge("rag_index_size_chunks", "Total chunks in vector index")

openai_client = None
embed_client = None
chroma_client = None
collection = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client, embed_client, chroma_client, collection
    openai_client = make_async_openai_client()
    embed_client = make_async_gemini_embed_client()
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=GeminiEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )
    INDEX_SIZE.set(collection.count())
    yield
    if openai_client is not None:
        await openai_client.close()
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="RAG API with Prometheus Instrumentator", lifespan=lifespan)

# Instrument http_requests_total & http_request_duration_seconds and expose /metrics
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


async def get_client():
    return openai_client or make_async_openai_client()


async def get_embed_client():
    return embed_client or make_async_gemini_embed_client()


def get_collection():
    global chroma_client, collection
    if collection is None:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=GeminiEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
    return collection


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/rag")
async def rag_query(
    query: str = Query(..., min_length=1),
    client=Depends(get_client),
    emb_client=Depends(get_embed_client),
):
    """Instrumented RAG endpoint updating `llm_tokens_total` and retrieval metrics."""
    start_total = time.perf_counter()
    RAG_REQUESTS_TOTAL.labels(endpoint="/rag", status="started").inc()
    try:
        coll = get_collection()
        contexts: list[str] = []
        with RETRIEVAL_LATENCY.time():
            count = coll.count()
            if count > 0:
                q_emb = (await embed_texts_async([query], client=emb_client))[0]
                results = coll.query(
                    query_embeddings=[q_emb],
                    n_results=min(4, count),
                    include=["documents", "metadatas"],
                )
                for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                    contexts.append(f"[Source: {meta.get('source', 'unknown')}] {doc}")

        context_str = (
            "\n\n".join(contexts) if contexts else "No relevant documents found."
        )
        with GENERATION_LATENCY.time():
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": f"Answer based on context:\n{context_str}"},
                    {"role": "user", "content": query},
                ],
                temperature=0.3,
                max_tokens=512,
            )

        answer = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or max(1, len(query) // 4))
        c_tok = int(getattr(usage, "completion_tokens", 0) or max(1, len(answer) // 4))
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))

        LLM_TOKENS_TOTAL.labels(model=MODEL, type="prompt").inc(p_tok)
        LLM_TOKENS_TOTAL.labels(model=MODEL, type="completion").inc(c_tok)
        LLM_TOKENS_TOTAL.labels(model=MODEL, type="total").inc(t_tok)
        RAG_REQUESTS_TOTAL.labels(endpoint="/rag", status="success").inc()

        return {
            "query": query,
            "answer": answer,
            "sources": len(contexts),
            "tokens": t_tok,
            "latency_ms": round((time.perf_counter() - start_total) * 1000, 2),
        }
    except Exception as e:
        RAG_REQUESTS_TOTAL.labels(endpoint="/rag", status="error").inc()
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.get("/metrics/summary")
async def metrics_summary():
    return {
        "prometheus_endpoint": "/metrics",
        "tracked_metrics": [
            "http_requests_total",
            "http_request_duration_seconds",
            "llm_tokens_total",
            "rag_requests_total",
            "rag_retrieval_duration_seconds",
            "rag_generation_duration_seconds",
            "rag_index_size_chunks",
        ],
    }
