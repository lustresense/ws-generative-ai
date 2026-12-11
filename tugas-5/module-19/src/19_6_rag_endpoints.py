"""
Module 19 - FastAPI
Section 19.6: RAG Endpoints

Complete RAG API with indexing, retrieval, and generation using Gemini embeddings.
"""

from contextlib import asynccontextmanager
from datetime import datetime
import json
from pathlib import Path
import sys

import chromadb
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse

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

_models = load_module_from_path(
    Path(__file__).with_name("19_2_pydantic_models.py"), "mod19_pydantic_models"
)
IndexRequest = _models.IndexRequest
IndexResponse = _models.IndexResponse
RetrievalRequest = _models.RetrievalRequest
RetrievalResponse = _models.RetrievalResponse
RetrievedChunk = _models.RetrievedChunk
RAGRequest = _models.RAGRequest
RAGResponse = _models.RAGResponse
HealthResponse = _models.HealthResponse

_, _, MODEL = get_openai_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-19") / "chroma_db")
COLLECTION_NAME = "rag_docs"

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
    app.state.openai = openai_client
    app.state.embed_client = embed_client
    app.state.chroma_client = chroma_client
    app.state.collection = collection
    yield
    if openai_client is not None:
        await openai_client.close()
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="RAG API", lifespan=lifespan)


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


@app.post("/index", response_model=IndexResponse)
async def index_documents(
    request: IndexRequest,
    emb_client=Depends(get_embed_client),
):
    """Add documents to the ChromaDB vector index using Gemini embeddings."""
    try:
        coll = get_collection()
        documents = [d.text for d in request.documents]
        embeddings = await embed_texts_async(documents, client=emb_client)
        ids = [f"{d.source}_{d.chunk_index}" for d in request.documents]
        metadatas = [
            {"source": d.source, "page": d.page, "chunk_index": d.chunk_index}
            for d in request.documents
        ]
        coll.upsert(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )
        sources = sorted({d.source for d in request.documents})
        return IndexResponse(
            added=len(documents),
            total=coll.count(),
            sources=sources,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.post("/retrieve", response_model=RetrievalResponse)
async def retrieve(
    request: RetrievalRequest,
    emb_client=Depends(get_embed_client),
):
    """Retrieve relevant chunks for a query using Gemini embeddings."""
    try:
        coll = get_collection()
        count = coll.count()
        if count == 0:
            return RetrievalResponse(query=request.query, results=[], total_results=0)

        q_vector = (await embed_texts_async([request.query], client=emb_client))[0]
        where = (
            {"source": {"$in": request.source_filter}}
            if request.source_filter
            else None
        )
        results = coll.query(
            query_embeddings=[q_vector],
            n_results=min(request.top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1.0 - dist
            if score >= request.min_score:
                retrieved.append(
                    RetrievedChunk(
                        text=doc,
                        source=meta.get("source", "unknown"),
                        page=int(meta.get("page", 1)),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        score=round(score, 4),
                    )
                )

        return RetrievalResponse(
            query=request.query,
            results=retrieved,
            total_results=len(retrieved),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.post("/rag", response_model=RAGResponse)
@app.post("/v1/rag/query", response_model=RAGResponse)
async def rag_query(
    request: RAGRequest,
    client=Depends(get_openai_client),
    emb_client=Depends(get_embed_client),
):
    """RAG query with Gemini embedding retrieval and 9Router generation."""
    try:
        coll = get_collection()
        count = coll.count()
        contexts: list[str] = []
        sources: list[RetrievedChunk] = []

        if count > 0:
            q_vector = (await embed_texts_async([request.query], client=emb_client))[0]
            results = coll.query(
                query_embeddings=[q_vector],
                n_results=min(request.top_k, count),
                include=["documents", "metadatas", "distances"],
            )
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                score = 1.0 - dist
                if score >= request.min_score:
                    src = meta.get("source", "unknown")
                    contexts.append(f"[Source: {src}] {doc}")
                    sources.append(
                        RetrievedChunk(
                            text=doc,
                            source=src,
                            page=int(meta.get("page", 1)),
                            chunk_index=int(meta.get("chunk_index", 0)),
                            score=round(score, 4),
                        )
                    )

        context_str = (
            "\n\n".join(contexts) if contexts else "No relevant documents found."
        )
        system_prompt = (
            "Answer based on the provided context.\n"
            "If the answer isn't in the context, say so.\n\n"
            f"Context:\n{context_str}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.query},
        ]

        resp = await client.chat.completions.create(
            model=request.model or MODEL,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
        )
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))

        return RAGResponse(
            query=request.query,
            answer=resp.choices[0].message.content or "",
            sources=sources,
            model=getattr(resp, "model", request.model or MODEL) or (request.model or MODEL),
            usage={
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.post("/rag/stream")
async def rag_stream(
    rag_request: RAGRequest,
    client=Depends(get_openai_client),
    emb_client=Depends(get_embed_client),
):
    """Streaming RAG response via SSE."""

    async def generate():
        try:
            coll = get_collection()
            count = coll.count()
            contexts: list[str] = []
            if count > 0:
                q_vector = (
                    await embed_texts_async([rag_request.query], client=emb_client)
                )[0]
                results = coll.query(
                    query_embeddings=[q_vector],
                    n_results=min(rag_request.top_k, count),
                    include=["documents", "metadatas", "distances"],
                )
                for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                ):
                    score = 1.0 - dist
                    if score >= rag_request.min_score:
                        contexts.append(
                            f"[Source: {meta.get('source', 'unknown')}] {doc}"
                        )

            context_str = (
                "\n\n".join(contexts) if contexts else "No relevant documents found."
            )
            system_prompt = (
                "Answer based on the provided context.\n"
                "If the answer isn't in the context, say so.\n\n"
                f"Context:\n{context_str}"
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": rag_request.query},
            ]

            stream = await client.chat.completions.create(
                model=rag_request.model or MODEL,
                messages=messages,
                temperature=rag_request.temperature,
                max_tokens=rag_request.max_tokens,
                stream=True,
            )

            parts: list[str] = []
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    text = chunk.choices[0].delta.content
                    parts.append(text)
                    yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"

            in_tok = max(1, len(rag_request.query) // 4)
            out_tok = max(1, len("".join(parts)) // 4)
            yield f"data: {json.dumps({'type': 'done', 'input_tokens': in_tok, 'output_tokens': out_tok, 'total_tokens': in_tok + out_tok})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': sanitize_error(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    get_collection()
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        dependencies={
            "chroma": "connected",
            "openai": "configured",
            "gemini_embeddings": EMBED_MODEL,
        },
    )


@app.get("/stats")
async def stats():
    coll = get_collection()
    count = coll.count()
    if count == 0:
        return {"total_chunks": 0, "total_sources": 0, "sources": []}
    results = coll.get(include=["metadatas"])
    sources = sorted({m.get("source", "unknown") for m in results["metadatas"]})
    return {
        "total_chunks": count,
        "total_sources": len(sources),
        "sources": sources,
    }
