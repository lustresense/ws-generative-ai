"""
Module 19 - FastAPI
Section 19.5: SSE Streaming Chat Endpoint

Server-Sent Events for streaming chat responses with done/token telemetry.
"""

from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import sys
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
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

_, _, MODEL = get_openai_config()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate X-API-Key against `API_KEYS` environment variable."""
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


app = FastAPI(title="Streaming Chat API", lifespan=lifespan)


async def get_client():
    if openai_client is None:
        return make_async_openai_client()
    return openai_client


async def get_anthropic_client():
    if anthropic_client is None:
        return make_async_anthropic_client()
    return anthropic_client


async def stream_generator(
    request: ChatRequest,
    client,
    ant_client=None,
) -> AsyncGenerator[str, None]:
    """Yield SSE token events followed by a `done` usage event and `[DONE]`."""
    chosen_model = request.model or MODEL
    messages = [{"role": m.role.value, "content": m.content} for m in request.messages]
    prompt_chars = sum(len(m["content"]) for m in messages) + len(
        request.system_prompt or ""
    )
    generated_parts: list[str] = []
    input_tokens = 0
    output_tokens = 0

    try:
        if is_anthropic_model(chosen_model):
            ant = ant_client or make_async_anthropic_client()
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
            async with ant.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    generated_parts.append(text)
                    payload = {"type": "token", "content": text}
                    yield f"data: {json.dumps(payload)}\n\n"
                if hasattr(stream, "get_final_message"):
                    final = await stream.get_final_message()
                    usage = getattr(final, "usage", None)
                    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        else:
            oai_messages = list(messages)
            if request.system_prompt:
                oai_messages.insert(
                    0, {"role": "system", "content": request.system_prompt}
                )
            stream = await client.chat.completions.create(
                model=chosen_model,
                messages=oai_messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
            )
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    input_tokens = int(getattr(usage, "prompt_tokens", 0) or input_tokens)
                    output_tokens = int(
                        getattr(usage, "completion_tokens", 0) or output_tokens
                    )
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    delta_text = chunk.choices[0].delta.content
                    generated_parts.append(delta_text)
                    payload = {
                        "type": "token",
                        "content": delta_text,
                        "id": getattr(chunk, "id", "chunk"),
                        "object": "chat.completion.chunk",
                        "created": getattr(chunk, "created", 0),
                        "model": getattr(chunk, "model", chosen_model),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": delta_text},
                                "finish_reason": chunk.choices[0].finish_reason,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"

        generated_text = "".join(generated_parts)
        if input_tokens <= 0:
            input_tokens = max(1, prompt_chars // 4)
        if output_tokens <= 0:
            output_tokens = max(1, len(generated_text) // 4)
        total_tokens = input_tokens + output_tokens

        done_event = {
            "type": "done",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
        yield f"data: {json.dumps(done_event)}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        error_data = {"type": "error", "error": sanitize_error(e)}
        yield f"data: {json.dumps(error_data)}\n\n"


async def stream_chat_response(
    client,
    messages: list[dict],
    model: str,
    max_tokens: int,
    system_prompt: str | None = None,
) -> AsyncGenerator[str, None]:
    """Guide 19.5 SSE stream helper supporting Anthropic and OpenAI async clients."""
    try:
        if is_anthropic_model(model):
            async with client.messages.stream(
                model=model,
                max_tokens=max(512, int(max_tokens)),
                messages=messages,
                **({"system": system_prompt} if system_prompt else {}),
            ) as stream:
                async for text in stream.text_stream:
                    event = json.dumps({"type": "token", "content": text})
                    yield f"data: {event}\n\n"
                final = await stream.get_final_message()
                usage = getattr(final, "usage", None)
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        else:
            oai_msgs = (
                [{"role": "system", "content": system_prompt}] + list(messages)
                if system_prompt
                else list(messages)
            )
            stream = await client.chat.completions.create(
                model=model,
                messages=oai_msgs,
                max_tokens=max_tokens,
                stream=True,
            )
            in_tok, out_tok = 0, 0
            parts: list[str] = []
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    text = chunk.choices[0].delta.content
                    parts.append(text)
                    yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"
            in_tok = max(1, sum(len(m.get("content", "")) for m in oai_msgs) // 4)
            out_tok = max(1, len("".join(parts)) // 4)

        done_event = json.dumps(
            {
                "type": "done",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            }
        )
        yield f"data: {done_event}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'detail': sanitize_error(e)})}\n\n"


@app.post("/chat/stream")
@app.post("/v1/chat/stream")
async def chat_stream(
    chat_request: ChatRequest,
    api_key: str = Depends(verify_api_key),
    client=Depends(get_client),
    ant_client=Depends(get_anthropic_client),
) -> StreamingResponse:
    """SSE streaming chat endpoint."""
    return StreamingResponse(
        stream_generator(chat_request, client, ant_client),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/chat/stream/simple")
async def simple_stream(
    message: str = Query(..., min_length=1),
    api_key: str = Depends(verify_api_key),
    client=Depends(get_client),
) -> StreamingResponse:
    """Simple SSE streaming for a single message."""

    async def generate():
        generated_parts: list[str] = []
        try:
            stream = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": message}],
                temperature=0.7,
                max_tokens=1024,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    text = chunk.choices[0].delta.content
                    generated_parts.append(text)
                    yield f"data: {json.dumps({'type': 'token', 'content': text})}\n\n"

            in_tok = max(1, len(message) // 4)
            out_tok = max(1, len("".join(generated_parts)) // 4)
            yield f"data: {json.dumps({'type': 'done', 'input_tokens': in_tok, 'output_tokens': out_tok, 'total_tokens': in_tok + out_tok})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': sanitize_error(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
