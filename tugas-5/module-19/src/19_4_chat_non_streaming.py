"""
Module 19 - FastAPI
Section 19.4: Non-Streaming Chat Endpoint

Chat completion endpoint with X-API-Key auth, Pydantic validation, and sanitized errors.
"""

from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
import sys
import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security import APIKeyHeader

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    extract_anthropic_text,
    get_anthropic_config,
    get_openai_config,
    is_anthropic_model,
    load_module_from_path,
    make_async_anthropic_client,
    make_async_openai_client,
    sanitize_error,
)

_models = load_module_from_path(
    Path(__file__).with_name("19_2_pydantic_models.py"), "mod19_pydantic_models"
)
ChatRequest = _models.ChatRequest
ChatResponse = _models.ChatResponse

_, _, MODEL = get_openai_config()
_, _, ANT_MODEL = get_anthropic_config()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate X-API-Key against `API_KEYS` environment variable (constant-time)."""
    if not api_key:
        raise HTTPException(status_code=403, detail="Not authenticated")
    raw_keys = os.environ.get("API_KEYS", "")
    valid_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
    if not valid_keys:
        raise HTTPException(
            status_code=503,
            detail="API authentication keys are not configured on the server.",
        )
    if not any(hmac.compare_digest(api_key, expected) for expected in valid_keys):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


openai_client = None
anthropic_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global openai_client, anthropic_client
    openai_client = make_async_openai_client()
    anthropic_client = make_async_anthropic_client()
    app.state.openai = openai_client
    app.state.anthropic = anthropic_client
    yield
    if openai_client is not None:
        await openai_client.close()
    if anthropic_client is not None:
        await anthropic_client.close()


app = FastAPI(title="Chat API", lifespan=lifespan)


async def get_client():
    if openai_client is None:
        return make_async_openai_client()
    return openai_client


async def get_anthropic_client():
    if anthropic_client is None:
        return make_async_anthropic_client()
    return anthropic_client


@app.post("/chat", response_model=ChatResponse)
@app.post("/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    api_key: str = Depends(verify_api_key),
    client=Depends(get_client),
    ant_client=Depends(get_anthropic_client),
):
    """Non-streaming chat completion supporting 9Router OpenAI & Anthropic models."""
    start = time.perf_counter()
    chosen_model = request.model or MODEL
    try:
        messages = [
            {"role": m.role.value, "content": m.content} for m in request.messages
        ]

        if is_anthropic_model(chosen_model):
            ant_messages = [m for m in messages if m["role"] != "system"]
            sys_parts = [m["content"] for m in messages if m["role"] == "system"]
            if request.system_prompt:
                sys_parts.insert(0, request.system_prompt)
            kwargs = {
                "model": chosen_model,
                "max_tokens": max(512, request.max_tokens),
                "messages": ant_messages or [{"role": "user", "content": "Hello"}],
            }
            if sys_parts:
                kwargs["system"] = "\n\n".join(sys_parts)
            resp = await ant_client.messages.create(**kwargs)
            content_text = extract_anthropic_text(resp)
            in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
            return ChatResponse(
                id=getattr(resp, "id", f"msg_{uuid.uuid4().hex[:12]}"),
                created=int(time.time()),
                model=chosen_model,
                choices=[
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content_text},
                        "finish_reason": getattr(resp, "stop_reason", "stop"),
                    }
                ],
                usage={
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
                session_id=request.session_id,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        oai_messages = list(messages)
        if request.system_prompt:
            oai_messages.insert(0, {"role": "system", "content": request.system_prompt})

        resp = await client.chat.completions.create(
            model=chosen_model,
            messages=oai_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=False,
        )
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
        return ChatResponse(
            id=getattr(resp, "id", f"chat_{uuid.uuid4().hex[:12]}"),
            created=int(getattr(resp, "created", time.time()) or time.time()),
            model=getattr(resp, "model", chosen_model) or chosen_model,
            choices=[
                {
                    "index": c.index,
                    "message": {
                        "role": c.message.role,
                        "content": c.message.content,
                    },
                    "finish_reason": c.finish_reason,
                }
                for c in resp.choices
            ],
            usage={
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
            },
            session_id=request.session_id,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


chat_completion = chat


@app.post("/chat/simple")
async def simple_chat(
    message: str = Query(..., min_length=1),
    api_key: str = Depends(verify_api_key),
    client=Depends(get_client),
):
    """Simple single-message authenticated chat."""
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": message}],
            temperature=0.7,
            max_tokens=1024,
        )
        return {"response": resp.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))
