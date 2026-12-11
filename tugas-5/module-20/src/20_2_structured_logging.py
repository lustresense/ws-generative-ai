"""
Module 20 - Evaluation & Observability
Section 20.2: Structured Logging

Single-line JSON logging (`JSONFormatter`, `configure_logging`) and FastAPI
request logging middleware (`log_requests`) with safe LogRecord handling and
secret redaction.
"""

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Callable
import uuid

from fastapi import FastAPI, Request, Response

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import sanitize_error

_RESERVED_LOG_RECORD_ATTRS = {
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "name",
    "message",
    "taskName",
    "asctime",
}

_SENSITIVE_PARAM_KEYS = {"api_key", "key", "token", "secret", "password"}


def safe_log_extra(extra: dict[str, Any]) -> dict[str, Any]:
    """Remap reserved LogRecord keys so `logger.info(..., extra=...)` never raises KeyError."""
    safe: dict[str, Any] = {}
    for k, v in extra.items():
        if k == "name":
            safe["span_name"] = v
        elif k in _RESERVED_LOG_RECORD_ATTRS:
            safe[f"attr_{k}"] = v
        else:
            safe[k] = v
    return safe


def _redact_query_params(params: dict[str, str]) -> dict[str, str]:
    return {
        k: ("[REDACTED]" if k.lower() in _SENSITIVE_PARAM_KEYS else v)
        for k, v in params.items()
    }


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)

        for k, v in record.__dict__.items():
            if k not in _RESERVED_LOG_RECORD_ATTRS:
                base[k] = v

        return json.dumps(base, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger to emit single-line JSON to stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


log = logging.getLogger("ai_backend")


async def log_requests(request: Request, call_next: Callable) -> Response:
    """FastAPI HTTP middleware logging request start/completion as structured JSON."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    log.info(
        "Request started",
        extra=safe_log_extra(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "query_params": _redact_query_params(dict(request.query_params)),
            }
        ),
    )

    try:
        response = await call_next(request)
    except Exception as e:
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        log.error(
            "Request failed",
            extra=safe_log_extra(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "error_type": type(e).__name__,
                    "error_message": sanitize_error(e),
                    "latency_ms": elapsed,
                }
            ),
        )
        raise

    elapsed = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "Request completed",
        extra=safe_log_extra(
            {
                "request_id": request_id,
                "status_code": response.status_code,
                "latency_ms": elapsed,
            }
        ),
    )
    response.headers["X-Request-ID"] = request_id
    return response


app = FastAPI(title="Structured Logging & Request Middleware Demo")
app.middleware("http")(log_requests)


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/api/data")
async def get_data():
    return {"data": [1, 2, 3, 4, 5]}


@app.post("/api/echo")
async def echo(data: dict):
    return {"echo": data}


if __name__ == "__main__":
    from fastapi.testclient import TestClient

    configure_logging("INFO")
    log.info(
        "Structured logging initialized",
        extra=safe_log_extra({"version": "1.0.0", "model": "cx/gpt-6-luna"}),
    )
    client = TestClient(app)
    r1 = client.get("/")
    r2 = client.get("/api/data?api_key=should-be-redacted")
    r3 = client.post("/api/echo", json={"hello": "world"})
    log.info(
        "Middleware demo finished",
        extra=safe_log_extra({"statuses": [r1.status_code, r2.status_code, r3.status_code]}),
    )
