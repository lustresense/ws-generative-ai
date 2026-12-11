"""
Module 19 - FastAPI
Section 19.8: Rate Limiting Middleware

Thread/async-safe token bucket rate limiting protected with asyncio.Lock.
"""

import asyncio
from collections import defaultdict
from pathlib import Path
import sys
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import load_phase5_env

load_phase5_env()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Async-safe sliding-window token bucket rate limiter middleware."""

    def __init__(self, app, requests_per_minute: int = 60, window: int = 60):
        super().__init__(app)
        self.rate_limit = requests_per_minute
        self.window = window
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def dispatch(self, request: Request, call_next):
        client_ip = request.client.host if request.client else "unknown"

        async with self._lock:
            now = time.time()
            cutoff = now - self.window
            bucket = [t for t in self._buckets[client_ip] if t > cutoff]
            self._buckets[client_ip] = bucket

            if len(bucket) >= self.rate_limit:
                oldest = bucket[0]
                retry_in = max(1, int(round(self.window - (now - oldest))))
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded. Retry after {retry_in}s."},
                    headers={"Retry-After": str(retry_in)},
                )

            bucket.append(now)
            remaining = max(0, self.rate_limit - len(bucket))
            reset_at = int(now + self.window)

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.rate_limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_at)
        return response


class RateLimiter:
    """Dependency-based token-bucket rate limiter guarded by asyncio.Lock."""

    def __init__(self, requests_per_minute: int = 10, window: int = 60):
        self.rpm = requests_per_minute
        self.window = window
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            cutoff = now - self.window
            self._buckets[key] = [t for t in self._buckets[key] if t > cutoff]

            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(max(0.1, self.window - (now - oldest)), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )

            self._buckets[key].append(now)

    async def __call__(self, request: Request) -> None:
        client_ip = request.client.host if request.client else "unknown"
        await self.check(client_ip)


app = FastAPI(title="Rate Limited API")
app.add_middleware(RateLimitMiddleware, requests_per_minute=10)

strict_limiter = RateLimiter(requests_per_minute=5, window=60)
rate_limiter = RateLimiter(requests_per_minute=60, window=60)


async def rate_limit_dep(req: Request) -> str:
    """Guide 19.7 dependency helper enforcing rate limit by X-API-Key or client IP."""
    key = req.headers.get("X-API-Key") or (req.client.host if req.client else "unknown")
    await rate_limiter.check(key)
    return key


@app.get("/")
async def root():
    return {"message": "Rate limited API (10 req/min)"}


@app.get("/strict")
async def strict_endpoint(request: Request, _=Depends(strict_limiter)):
    return {"message": "Strict rate limited (5 req/min)"}


@app.get("/unlimited")
async def unlimited_endpoint():
    return {"message": "Unlimited demo endpoint (middleware limit still applies)"}
