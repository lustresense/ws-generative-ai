"""
Module 19 - FastAPI
Exercise 1: Embedding Endpoint

Exposes `POST /v1/embed` (max 100 items validation) backed by Gemini OpenAI-compatible embeddings.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    get_gemini_embed_config,
    make_async_gemini_embed_client,
    sanitize_error,
)

_, _, EMBED_MODEL = get_gemini_embed_config()

embed_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embed_client
    embed_client = make_async_gemini_embed_client()
    app.state.embed_client = embed_client
    yield
    if embed_client is not None:
        await embed_client.close()


app = FastAPI(title="Gemini Embedding API", lifespan=lifespan)


async def get_client():
    return embed_client or make_async_gemini_embed_client()


class V1EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=100)
    model: Optional[str] = None


class V1EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimensions: int
    usage: dict


class EmbedRequest(BaseModel):
    input: List[str] = Field(..., min_length=1, max_length=100)
    model: Optional[str] = None


class EmbedResponse(BaseModel):
    object: str = "list"
    data: List[dict]
    model: str
    usage: dict


@app.post("/v1/embed", response_model=V1EmbedResponse)
async def embed_v1(request: V1EmbedRequest, client=Depends(get_client)):
    """Generate Gemini embeddings for up to 100 texts."""
    chosen_model = request.model or EMBED_MODEL
    try:
        resp = await client.embeddings.create(model=chosen_model, input=request.texts)
        vectors = [list(d.embedding) for d in sorted(resp.data, key=lambda x: x.index)]
        dims = len(vectors[0]) if vectors else 0
        usage_obj = getattr(resp, "usage", None)
        p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        t_tok = int(getattr(usage_obj, "total_tokens", 0) or p_tok)
        return V1EmbedResponse(
            embeddings=vectors,
            model=getattr(resp, "model", chosen_model) or chosen_model,
            dimensions=dims,
            usage={"prompt_tokens": p_tok, "total_tokens": t_tok},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.post("/embeddings", response_model=EmbedResponse)
async def create_embeddings(request: EmbedRequest, client=Depends(get_client)):
    """OpenAI-style embeddings endpoint backed by Gemini embeddings."""
    chosen_model = request.model or EMBED_MODEL
    try:
        resp = await client.embeddings.create(model=chosen_model, input=request.input)
        usage_obj = getattr(resp, "usage", None)
        p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        t_tok = int(getattr(usage_obj, "total_tokens", 0) or p_tok)
        return EmbedResponse(
            object=getattr(resp, "object", "list") or "list",
            data=[
                {
                    "object": getattr(d, "object", "embedding"),
                    "index": d.index,
                    "embedding": list(d.embedding),
                }
                for d in sorted(resp.data, key=lambda x: x.index)
            ],
            model=getattr(resp, "model", chosen_model) or chosen_model,
            usage={"prompt_tokens": p_tok, "total_tokens": t_tok},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


@app.post("/embeddings/single")
async def single_embedding(
    text: str = Query(..., min_length=1),
    client=Depends(get_client),
):
    """Convenience endpoint for single text embedding."""
    try:
        resp = await client.embeddings.create(model=EMBED_MODEL, input=[text])
        usage_obj = getattr(resp, "usage", None)
        t_tok = int(getattr(usage_obj, "total_tokens", 0) or 0)
        return {
            "embedding": list(resp.data[0].embedding),
            "model": EMBED_MODEL,
            "tokens": t_tok,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))
