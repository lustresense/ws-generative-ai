"""
Module 19 - FastAPI
Section 19.3: CORS Middleware

Configure Cross-Origin Resource Sharing for frontend integration.
"""

import logging
import os
from pathlib import Path
import sys
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import load_phase5_env, sanitize_error

load_phase5_env()
log = logging.getLogger("ai_backend")

app = FastAPI(title="RAG API with CORS")

# Default to local Streamlit origins unless explicitly configured
_raw_origins = os.environ.get(
    "ALLOWED_ORIGINS", "http://127.0.0.1:8501,http://localhost:8501"
)
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    max_age=3600,
)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception", extra={"path": request.url.path})
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": sanitize_error(exc)},
    )


@app.get("/")
async def root():
    return {"message": "CORS enabled API"}


@app.get("/api/data")
async def get_data():
    return {"data": "This endpoint supports CORS"}
