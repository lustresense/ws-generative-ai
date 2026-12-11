"""
Module 19 - FastAPI
Section 19.9: Health Check + Prometheus Metrics

Health endpoints and Prometheus metrics exposition.
"""

from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import chromadb
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    GeminiEmbeddingFunction,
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

REQUEST_COUNT = Counter(
    "m19_9_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "m19_9_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
)
ACTIVE_REQUESTS = Gauge(
    "m19_9_http_requests_active",
    "Active HTTP requests",
    ["method", "endpoint"],
)
RAG_QUERIES = Counter(
    "m19_9_rag_queries_total",
    "Total RAG queries",
    ["status"],
)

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
    app.state.start_time = time.time()
    yield
    if openai_client is not None:
        await openai_client.close()
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="RAG API with Metrics", lifespan=lifespan)


@app.middleware("http")
async def metrics_middleware(request, call_next):
    method = request.method
    endpoint = request.url.path
    ACTIVE_REQUESTS.labels(method=method, endpoint=endpoint).inc()
    start = time.time()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        duration = time.time() - start
        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status).inc()
        REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(duration)
        ACTIVE_REQUESTS.labels(method=method, endpoint=endpoint).dec()


@app.get("/health")
async def health():
    """Basic health check."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/health/ready")
async def readiness():
    """Readiness check verifying 9Router OpenAI and ChromaDB connectivity."""
    checks: dict[str, str] = {}
    try:
        client = openai_client or make_async_openai_client()
        await client.models.list()
        checks["openai"] = "ok"
    except Exception as e:
        checks["openai"] = f"error: {sanitize_error(e)}"

    try:
        coll = collection or chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=GeminiEmbeddingFunction(),
        )
        coll.count()
        checks["chromadb"] = "ok"
    except Exception as e:
        checks["chromadb"] = f"error: {sanitize_error(e)}"

    all_ok = all(v == "ok" for v in checks.values())
    status_code = 200 if all_ok else 503
    payload = {
        "status": "ready" if all_ok else "not_ready",
        "checks": checks,
    }
    return Response(
        content=json.dumps(payload),
        status_code=status_code,
        media_type="application/json",
    )


@app.get("/health/live")
async def liveness():
    return {"status": "alive"}


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/data")
async def get_data():
    RAG_QUERIES.labels(status="success").inc()
    return {"data": "example"}


@app.get("/metrics/summary")
async def metrics_summary():
    return {
        "uptime_seconds": round(
            time.time() - getattr(app.state, "start_time", time.time()), 2
        ),
        "embedding_model": EMBED_MODEL,
        "metrics_endpoint": "/metrics",
    }
