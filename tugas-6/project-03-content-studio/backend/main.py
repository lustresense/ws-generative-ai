"""FastAPI backend with async job queue and SSE streaming for Project 03."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

from backend.crew import ContentBrief
from backend.jobs import JobManager, JobStatus


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the in-memory JobManager on startup."""
    app.state.jobs = JobManager()
    yield


app = FastAPI(title="Content Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ContentRequest(BaseModel):
    """Request payload for starting a multi-agent content job."""

    topic: str = Field(..., min_length=3, max_length=200)
    audience: str = Field(default="software developers", min_length=2, max_length=120)
    tone: str = Field(default="professional", min_length=2, max_length=60)
    target_words: int = Field(default=800, ge=300, le=3000)
    primary_keyword: str = Field(..., min_length=2, max_length=100)
    model: Optional[str] = Field(default=None, max_length=200)


@app.post("/jobs", status_code=202)
async def create_job(
    req: ContentRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """Create a content generation job and enqueue execution in BackgroundTasks."""
    brief = ContentBrief(
        topic=req.topic,
        audience=req.audience,
        tone=req.tone,
        target_words=req.target_words,
        primary_keyword=req.primary_keyword,
    )
    job_id = app.state.jobs.create_job(brief, model=req.model)
    background_tasks.add_task(app.state.jobs.run_job, job_id)
    return {"job_id": job_id, "status": "pending", "message": "Job started."}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    """Poll job status, progress messages, and final result."""
    job = app.state.jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.id,
        "status": job.status.value,
        "progress": job.progress,
        "result": job.result,
        "error": job.error,
        "elapsed_s": round((job.ended_at or time.time()) - job.created_at, 1),
    }


@app.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str) -> StreamingResponse:
    """Stream job progress events as SSE until completion or failure."""

    async def event_generator():
        job = app.state.jobs.get_job(job_id)
        if not job:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Job not found'})}\n\n"
            return

        sent_lines = 0
        while True:
            progress = job.progress
            for line in progress[sent_lines:]:
                yield f"data: {json.dumps({'type': 'progress', 'message': line})}\n\n"
                sent_lines += 1

            if job.status == JobStatus.COMPLETED:
                yield f"data: {json.dumps({'type': 'done', 'result': job.result})}\n\n"
                break
            if job.status == JobStatus.FAILED:
                yield f"data: {json.dumps({'type': 'error', 'message': job.error})}\n\n"
                break

            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
