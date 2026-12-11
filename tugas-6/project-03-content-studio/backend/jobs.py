"""Async in-memory job manager for Project 03 — Content Studio."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    """Lifecycle status of a content studio job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """In-memory job state for a CrewAI content generation run."""

    id: str
    brief: ContentBrief
    model: Optional[str] = None
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None


class JobManager:
    """In-memory async job manager executing CrewAI pipelines in a worker pool."""

    def __init__(self, stage_interval_s: float = 3.0) -> None:
        self._jobs: dict[str, Job] = {}
        self._stage_interval_s = stage_interval_s

    def create_job(
        self,
        brief: ContentBrief,
        model: Optional[str] = None,
    ) -> str:
        """Create a new PENDING job and return its unique job_id."""
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        """Return Job for job_id or None if unknown."""
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str) -> None:
        """Run the CrewAI pipeline in a thread executor while tracking stage progress."""
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        job.progress.append(
            f"[{self._ts()}] Starting content pipeline for: {job.brief.topic}"
        )

        stages = [
            "🔍 Researcher gathering facts and statistics…",
            "✍️ Writer drafting the article…",
            "📝 Editor polishing content and improving flow…",
            "🎯 SEO Specialist optimising for search…",
        ]

        async def progress_updater() -> None:
            for stage in stages:
                await asyncio.sleep(self._stage_interval_s)
                job.progress.append(f"[{self._ts()}] {stage}")

        progress_task = asyncio.create_task(progress_updater())
        try:
            loop = asyncio.get_running_loop()
            crew = build_crew(job.brief, model=job.model)
            result = await loop.run_in_executor(None, crew.kickoff)

            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ✅ Content pipeline completed.")
        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error = str(exc)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ❌ Failed: {exc}")
        finally:
            if not progress_task.done():
                progress_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await progress_task

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")
