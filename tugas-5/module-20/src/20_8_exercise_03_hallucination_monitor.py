"""
Module 20 - Evaluation & Observability
Exercise 3: Hallucination Monitor

Implements:
  (a) 10% random sampling of production responses,
  (b) hallucination evaluation via Anthropic SDK (Nemotron) or OpenAI SDK,
  (c) SQLite persistence of sampled evaluations,
  (d) FastAPI endpoint `GET /monitoring/hallucination-rate` returning 7-day rolling rate.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import json
from pathlib import Path
import random
import sqlite3
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    ensure_parent_dir,
    extract_anthropic_text,
    get_anthropic_config,
    is_anthropic_model,
    load_module_from_path,
    make_async_anthropic_client,
    make_async_openai_client,
    module_data_dir,
    parse_json_lenient,
    sanitize_error,
)

_judge_mod = load_module_from_path(
    Path(__file__).with_name("20_4_llm_as_judge.py"),
    "mod20_llm_as_judge",
)
eval_hallucination = _judge_mod.eval_hallucination

_, _, JUDGE_MODEL = get_anthropic_config()
DEFAULT_DB_PATH = str(module_data_dir("module-20") / "hallucination_monitor.db")


class HallucinationSeverity(Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class HallucinationAlert:
    query_id: str
    timestamp: str
    severity: HallucinationSeverity
    score: float  # 0.0 = grounded, 1.0 = fully hallucinated
    hallucinated: bool
    details: Dict[str, Any]
    flagged_spans: List[str]


HALLUCINATION_PROMPT = """You are a hallucination detector. Analyze the ANSWER against the CONTEXT.

CONTEXT:
{context}

ANSWER:
{answer}

Return strictly valid JSON:
{{
  "overall_score": float (0.0 = no hallucination, 1.0 = fully hallucinated),
  "severity": "NONE|LOW|MEDIUM|HIGH|CRITICAL",
  "issues": [
    {{"span": "text", "type": "hallucination|contradiction|overstatement", "severity": "...", "explanation": "..."}}
  ]
}}"""


async def detect_hallucination(
    context: str,
    answer: str,
    query_id: Optional[str] = None,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
    threshold: float = 0.3,
) -> HallucinationAlert:
    """Detect hallucinations in answer vs context via Anthropic or OpenAI SDK."""
    chosen_model = model or JUDGE_MODEL
    prompt = HALLUCINATION_PROMPT.format(context=context, answer=answer)

    if is_anthropic_model(chosen_model):
        client = ant_client or make_async_anthropic_client()
        owns = ant_client is None
        try:
            resp = await client.messages.create(
                model=chosen_model,
                max_tokens=512,
                system="Return only valid JSON matching the requested schema.",
                messages=[{"role": "user", "content": prompt}],
            )
            raw_text = extract_anthropic_text(resp)
        finally:
            if owns and hasattr(client, "close"):
                await client.close()
    else:
        client = oai_client or make_async_openai_client()
        owns = oai_client is None
        try:
            resp = await client.chat.completions.create(
                model=chosen_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            raw_text = resp.choices[0].message.content or "{}"
        finally:
            if owns and hasattr(client, "close"):
                await client.close()

    result = parse_json_lenient(raw_text)
    severity_map = {
        "NONE": HallucinationSeverity.NONE,
        "LOW": HallucinationSeverity.LOW,
        "MEDIUM": HallucinationSeverity.MEDIUM,
        "HIGH": HallucinationSeverity.HIGH,
        "CRITICAL": HallucinationSeverity.CRITICAL,
    }
    score = max(0.0, min(1.0, float(result.get("overall_score", 0.0))))
    sev = severity_map.get(
        str(result.get("severity", "NONE")).upper(), HallucinationSeverity.NONE
    )
    flagged = [str(issue.get("span", "")) for issue in result.get("issues", []) if isinstance(issue, dict)]

    return HallucinationAlert(
        query_id=query_id or f"q_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        timestamp=datetime.now().isoformat(),
        severity=sev,
        score=score,
        hallucinated=score >= threshold,
        details=result,
        flagged_spans=flagged,
    )


class HallucinationMonitor:
    """10% sampled hallucination monitor backed by SQLite storage."""

    def __init__(
        self,
        sample_rate: float = 0.10,
        threshold: float = 0.3,
        db_path: str | Path = DEFAULT_DB_PATH,
        rng: Optional[random.Random] = None,
        eval_fn: Optional[Any] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.db_path = str(ensure_parent_dir(db_path))
        self.rng = rng or random.Random()
        self.eval_fn = eval_fn or detect_hallucination
        self.alerts: List[HallucinationAlert] = []
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hallucination_checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    sampled INTEGER NOT NULL,
                    hallucinated INTEGER NOT NULL,
                    score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    flagged_spans_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def should_sample(self) -> bool:
        return self.rng.random() < self.sample_rate

    def _record_to_db(self, alert: HallucinationAlert, sampled: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hallucination_checks
                (query_id, timestamp, sampled, hallucinated, score, severity, flagged_spans_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.query_id,
                    alert.timestamp,
                    1 if sampled else 0,
                    1 if alert.hallucinated else 0,
                    float(alert.score),
                    alert.severity.value,
                    json.dumps(alert.flagged_spans),
                ),
            )
            conn.commit()

    async def check(
        self,
        context: str,
        answer: str,
        query_id: Optional[str] = None,
    ) -> HallucinationAlert:
        """Run hallucination detection and persist result to SQLite."""
        alert = await self.eval_fn(
            context, answer, query_id=query_id, threshold=self.threshold
        )
        self._record_to_db(alert, sampled=True)
        if alert.hallucinated:
            self.alerts.append(alert)
            await self._send_mock_alert(alert)
        return alert

    async def maybe_check(
        self,
        context: str,
        answer: str,
        query_id: Optional[str] = None,
        force: bool = False,
    ) -> Optional[HallucinationAlert]:
        """Evaluate only when selected by 10% random sampling (or `force=True`)."""
        if not force and not self.should_sample():
            return None
        return await self.check(context, answer, query_id=query_id)

    async def _send_mock_alert(self, alert: HallucinationAlert) -> Dict[str, Any]:
        """Local MOCK alert logger (never makes outbound webhook requests)."""
        print(
            f"[MOCK HALLUCINATION ALERT] severity={alert.severity.value} "
            f"query_id={alert.query_id} score={alert.score:.2f}"
        )
        return {"mode": "MOCK", "query_id": alert.query_id, "score": alert.score}

    def get_rolling_rate(self, days: int = 7) -> Dict[str, Any]:
        """Compute rolling hallucination rate over the last `days` days from SQLite."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT hallucinated, score, severity FROM hallucination_checks WHERE timestamp >= ?",
                (cutoff,),
            ).fetchall()

        total = len(rows)
        hall_count = sum(int(r["hallucinated"]) for r in rows)
        rate = round(hall_count / total, 4) if total > 0 else 0.0
        avg_score = round(sum(float(r["score"]) for r in rows) / total, 4) if total > 0 else 0.0
        by_severity: dict[str, int] = {}
        for r in rows:
            sev = str(r["severity"])
            by_severity[sev] = by_severity.get(sev, 0) + 1

        return {
            "window_days": days,
            "sample_rate": self.sample_rate,
            "total_sampled": total,
            "hallucinated_count": hall_count,
            "hallucination_rate": rate,
            "avg_score": avg_score,
            "by_severity": by_severity,
        }


monitor = HallucinationMonitor(sample_rate=0.10, threshold=0.3)
app = FastAPI(title="Hallucination Monitoring API")


class MonitorCheckRequest(BaseModel):
    context: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    query_id: Optional[str] = None
    force: bool = False


@app.get("/monitoring/hallucination-rate")
async def get_hallucination_rate(days: int = Query(7, ge=1, le=90)):
    """Return 7-day rolling hallucination rate from SQLite."""
    return monitor.get_rolling_rate(days=days)


@app.post("/monitoring/check")
async def check_response(request: MonitorCheckRequest):
    """Sample (10%) or force-evaluate a response for hallucinations."""
    try:
        alert = await monitor.maybe_check(
            context=request.context,
            answer=request.answer,
            query_id=request.query_id,
            force=request.force,
        )
        if alert is None:
            return {"sampled": False, "sample_rate": monitor.sample_rate}
        return {
            "sampled": True,
            "query_id": alert.query_id,
            "score": alert.score,
            "hallucinated": alert.hallucinated,
            "severity": alert.severity.value,
            "flagged_spans": alert.flagged_spans,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error(e))


if __name__ == "__main__":
    print("7-day rolling rate:", json.dumps(monitor.get_rolling_rate(days=7), indent=2))
