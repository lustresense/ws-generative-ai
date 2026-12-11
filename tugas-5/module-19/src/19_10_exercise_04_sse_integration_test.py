"""
Module 19 - FastAPI
Exercise 4: SSE Integration Test

Integration check against 19_5_sse_streaming.app using httpx.AsyncClient + ASGITransport.
Asserts:
  (a) valid SSE format for every chunk,
  (b) a `done` event arrives at the end,
  (c) total token count in the `done` event is positive.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import httpx

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import load_module_from_path

_sse_mod = load_module_from_path(
    Path(__file__).with_name("19_5_sse_streaming.py"), "mod19_sse_streaming"
)


class _MockAsyncStream:
    """MOCK OpenAI async chat stream yielding deterministic tokens + usage."""

    def __init__(self, chunks: list[Any]) -> None:
        self._iter = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class _MockOpenAIClient:
    """MOCK OpenAI client for offline SSE ASGI integration checks."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs):
        chunks = [
            SimpleNamespace(
                id="mock_1",
                created=1,
                model=kwargs.get("model", "cx/gpt-6-luna"),
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="Hello "),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                id="mock_2",
                created=1,
                model=kwargs.get("model", "cx/gpt-6-luna"),
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="SSE world!"),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4),
            ),
            # Empty choices final chunk (like some OpenAI-compatible providers emit)
            SimpleNamespace(
                id="mock_3",
                created=1,
                model=kwargs.get("model", "cx/gpt-6-luna"),
                choices=[],
                usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4),
            ),
        ]
        return _MockAsyncStream(chunks)


async def run_sse_integration_checks(use_mock: bool = True) -> dict[str, Any]:
    """Run SSE assertions via httpx.AsyncClient ASGI transport against 19_5_sse_streaming."""
    app = _sse_mod.app
    prev_api_keys = os.environ.get("API_KEYS")
    os.environ["API_KEYS"] = prev_api_keys or "sse-test-key"
    test_api_key = os.environ["API_KEYS"].split(",")[0].strip()

    if use_mock:
        mock_client = _MockOpenAIClient()
        app.dependency_overrides[_sse_mod.get_client] = lambda: mock_client

    events: list[dict[str, Any]] = []
    saw_done_sentinel = False
    done_event: dict[str, Any] | None = None

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=30.0
        ) as client:
            async with client.stream(
                "POST",
                "/chat/stream",
                headers={"X-API-Key": test_api_key},
                json={
                    "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200, f"Expected 200, got {response.status_code}"
                ctype = response.headers.get("content-type", "")
                assert "text/event-stream" in ctype, f"Unexpected content-type: {ctype}"

                async for raw_line in response.aiter_lines():
                    if not raw_line:
                        continue
                    assert raw_line.startswith("data: "), f"Invalid SSE line: {raw_line!r}"
                    payload_str = raw_line[6:]
                    if payload_str == "[DONE]":
                        saw_done_sentinel = True
                        break
                    parsed = json.loads(payload_str)
                    events.append(parsed)
                    if parsed.get("type") == "done":
                        done_event = parsed

        assert events, "Expected at least one SSE JSON event"
        assert done_event is not None, "Expected final 'done' SSE event"
        assert saw_done_sentinel, "Expected final [DONE] SSE sentinel"
        total_tokens = int(
            done_event.get("total_tokens")
            or (
                int(done_event.get("input_tokens", 0))
                + int(done_event.get("output_tokens", 0))
            )
        )
        assert total_tokens > 0, f"Expected positive total tokens, got {done_event}"

        return {
            "mode": "MOCK" if use_mock else "LIVE",
            "events_count": len(events),
            "done_event": done_event,
            "total_tokens": total_tokens,
            "saw_done_sentinel": saw_done_sentinel,
        }
    finally:
        app.dependency_overrides.clear()
        if prev_api_keys is None:
            os.environ.pop("API_KEYS", None)
        else:
            os.environ["API_KEYS"] = prev_api_keys


async def main() -> None:
    parser = argparse.ArgumentParser(description="SSE Integration Test")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call live 9Router endpoint instead of MOCK ASGI stream",
    )
    args = parser.parse_args()
    result = await run_sse_integration_checks(use_mock=not args.live)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
