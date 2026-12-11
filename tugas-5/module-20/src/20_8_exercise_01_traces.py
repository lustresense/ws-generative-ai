"""
Module 20 - Evaluation & Observability
Exercise 1: Request Tracing in FastAPI RAG Endpoint

Integrates Tracer from `20_3_request_tracing.py` and JSON logging from
`20_2_structured_logging.py` into a FastAPI RAG endpoint emitting JSON trace logs
with separate spans for:
  1. embedding
  2. retrieval
  3. reranking
  4. generation
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sys
import time
from typing import Any, Optional
import uuid

import chromadb
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_async,
    get_gemini_embed_config,
    get_openai_config,
    load_module_from_path,
    make_async_gemini_embed_client,
    make_async_openai_client,
    module_data_dir,
    sanitize_error,
)

_logs_mod = load_module_from_path(
    Path(__file__).with_name("20_2_structured_logging.py"), "mod20_structured_logging"
)
_tracer_mod = load_module_from_path(
    Path(__file__).with_name("20_3_request_tracing.py"), "mod20_request_tracing"
)

configure_logging = _logs_mod.configure_logging
safe_log_extra = _logs_mod.safe_log_extra
Tracer = _tracer_mod.Tracer

_, _, MODEL = get_openai_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-20") / "chroma_db")
COLLECTION_NAME = "rag_traced_docs"

configure_logging("INFO")
trace_log = logging.getLogger("traced_rag_api")
tracer = Tracer()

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
        metadata={"hnsw:space": "cosine"},
    )
    yield
    if openai_client is not None:
        await openai_client.close()
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="Traced RAG API", lifespan=lifespan)


async def get_openai_client():
    return openai_client or make_async_openai_client()


async def get_embed_client():
    return embed_client or make_async_gemini_embed_client()


def get_collection():
    global chroma_client, collection
    if collection is None:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return collection


class TracedRAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=4, ge=1, le=20)
    model: Optional[str] = None


def simple_rerank(
    query: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Lightweight keyword-overlap + vector similarity reranker."""
    q_terms = {w.lower() for w in query.split() if len(w) > 2}
    scored = []
    for item in candidates:
        doc_terms = {w.lower().strip(".,!?:;") for w in item["text"].split()}
        overlap = len(q_terms & doc_terms) / max(1, len(q_terms))
        combined_score = round(0.7 * float(item["score"]) + 0.3 * overlap, 4)
        scored.append({**item, "rerank_score": combined_score})
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored


@app.post("/rag")
@app.post("/rag/query")
async def traced_rag_endpoint(
    request: TracedRAGRequest,
    client=Depends(get_openai_client),
    emb_client=Depends(get_embed_client),
    coll=Depends(get_collection),
):
    """Execute traced RAG pipeline with embedding, retrieval, reranking, and generation spans."""
    trace_id = uuid.uuid4().hex[:12]
    chosen_model = request.model or MODEL

    try:
        with tracer.span(
            "rag_request",
            trace_id=trace_id,
            query=request.query[:80],
            top_k=request.top_k,
        ) as root:
            # 1. Embedding span
            with tracer.span(
                "embedding",
                trace_id=trace_id,
                parent_id=root.span_id,
                model=EMBED_MODEL,
            ) as emb_span:
                q_vector = (
                    await embed_texts_async([request.query], client=emb_client)
                )[0]
                emb_span.set("dimensions", len(q_vector))

            # 2. Retrieval span
            with tracer.span(
                "retrieval",
                trace_id=trace_id,
                parent_id=root.span_id,
                collection=COLLECTION_NAME,
            ) as ret_span:
                count = coll.count()
                candidates: list[dict[str, Any]] = []
                if count > 0:
                    res = coll.query(
                        query_embeddings=[q_vector],
                        n_results=min(request.top_k, count),
                        include=["documents", "metadatas", "distances"],
                    )
                    for doc, meta, dist in zip(
                        res["documents"][0],
                        res["metadatas"][0],
                        res["distances"][0],
                    ):
                        candidates.append(
                            {
                                "text": doc,
                                "source": (meta or {}).get("source", "unknown"),
                                "score": round(1.0 - float(dist), 4),
                            }
                        )
                ret_span.set("candidates_returned", len(candidates))

            # 3. Reranking span
            with tracer.span(
                "reranking",
                trace_id=trace_id,
                parent_id=root.span_id,
            ) as rerank_span:
                reranked = simple_rerank(request.query, candidates)
                rerank_span.set("reranked_count", len(reranked))
                rerank_span.set(
                    "top_score",
                    reranked[0]["rerank_score"] if reranked else 0.0,
                )

            # 4. Generation span
            with tracer.span(
                "generation",
                trace_id=trace_id,
                parent_id=root.span_id,
                model=chosen_model,
            ) as gen_span:
                context_str = (
                    "\n\n".join(
                        f"[Source: {c['source']}] {c['text']}" for c in reranked
                    )
                    if reranked
                    else "No local documents indexed."
                )
                resp = await client.chat.completions.create(
                    model=chosen_model,
                    messages=[
                        {
                            "role": "system",
                            "content": f"Answer concisely based on context:\n{context_str}",
                        },
                        {"role": "user", "content": request.query},
                    ],
                    temperature=0.3,
                    max_tokens=512,
                )
                answer = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
                gen_span.set("prompt_tokens", p_tok)
                gen_span.set("completion_tokens", c_tok)
                gen_span.set("total_tokens", t_tok)
                gen_span.set("answer_chars", len(answer))

            root.set("total_tokens", t_tok)

        spans = tracer.get_trace_dicts(trace_id)
        trace_log.info(
            "Trace summary",
            extra=safe_log_extra(
                {
                    "trace_id": trace_id,
                    "span_names": [s["name"] for s in spans],
                    "span_count": len(spans),
                }
            ),
        )
        return {
            "trace_id": trace_id,
            "query": request.query,
            "answer": answer,
            "sources": reranked,
            "tokens": t_tok,
            "spans": spans,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.get("/traces/{trace_id}")
async def get_trace(trace_id: str):
    spans = tracer.get_trace_dicts(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
    return {"trace_id": trace_id, "spans": spans}


@app.get("/health")
async def health():
    return {"status": "healthy"}
