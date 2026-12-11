"""
Module 20 - Evaluation & Observability
Exercise 4: Cost Attribution

Instruments LLM calls to record model, input/output tokens, and session ID.
Pricing is strictly configurable via `COST_PRICING_JSON` (marked `ESTIMATED_CONFIGURABLE`)
or marked `UNCONFIGURED` when no official rate table is supplied.
Exposes `GET /analytics/cost?session_id=X` and `GET /analytics/cost/daily`.
"""

from collections import defaultdict
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import ensure_parent_dir, load_phase5_env, module_data_dir

load_phase5_env()
DEFAULT_STORAGE_PATH = str(module_data_dir("module-20") / "cost_data.json")


def load_configurable_pricing() -> Dict[str, Dict[str, float]]:
    """
    Load optional per-1K-token pricing from `COST_PRICING_JSON` env var.
    Returns empty dict (`UNCONFIGURED`) unless explicitly provided by the operator.
    """
    raw = os.environ.get("COST_PRICING_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {}


@dataclass
class UsageRecord:
    timestamp: str
    user_id: str
    session_id: str
    model: str
    feature: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    latency_ms: int
    pricing_status: str = "UNCONFIGURED"
    conversation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class CostTracker:
    """Track and attribute token usage and configurable costs per session/user/day."""

    def __init__(
        self,
        pricing: Optional[Dict[str, Dict[str, float]]] = None,
        storage_path: str | Path = DEFAULT_STORAGE_PATH,
    ) -> None:
        self.pricing = pricing if pricing is not None else load_configurable_pricing()
        self.storage_path = ensure_parent_dir(storage_path)
        self.records: List[UsageRecord] = []
        self._load()

    def _load(self) -> None:
        if self.storage_path.exists():
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            loaded: list[UsageRecord] = []
            for r in data:
                if "session_id" not in r:
                    r["session_id"] = r.get("conversation_id") or "default"
                loaded.append(UsageRecord(**r))
            self.records = loaded

    def _save(self) -> None:
        self.storage_path.write_text(
            json.dumps([asdict(r) for r in self.records], indent=2),
            encoding="utf-8",
        )

    def calculate_cost(
        self, model: str, prompt_tokens: int, completion_tokens: int
    ) -> tuple[float, str]:
        """Return `(cost_usd, pricing_status)` without inventing unverified rates."""
        rates = self.pricing.get(model)
        if not rates:
            return 0.0, "UNCONFIGURED"
        input_cost = (prompt_tokens / 1000.0) * float(rates.get("input", 0.0))
        output_cost = (completion_tokens / 1000.0) * float(rates.get("output", 0.0))
        return round(input_cost + output_cost, 6), "ESTIMATED_CONFIGURABLE"

    def record_usage(
        self,
        user_id: str,
        model: str,
        feature: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int = 0,
        session_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UsageRecord:
        sid = session_id or conversation_id or "default"
        total_tokens = int(prompt_tokens) + int(completion_tokens)
        cost, status = self.calculate_cost(
            model, int(prompt_tokens), int(completion_tokens)
        )

        record = UsageRecord(
            timestamp=datetime.now().isoformat(),
            user_id=user_id,
            session_id=sid,
            conversation_id=sid,
            model=model,
            feature=feature,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=total_tokens,
            cost_usd=cost,
            latency_ms=int(latency_ms),
            pricing_status=status,
            metadata=metadata or {},
        )
        self.records.append(record)
        self._save()
        return record

    def _aggregate(self, records: List[UsageRecord]) -> Dict[str, Any]:
        if not records:
            return {
                "total_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_cost_usd": 0.0,
                "total_cost": 0.0,
                "requests": 0,
                "pricing_status": "ESTIMATED_CONFIGURABLE" if self.pricing else "UNCONFIGURED",
                "pricing_note": (
                    "Computed using configured COST_PRICING_JSON rates (ESTIMATED_CONFIGURABLE)."
                    if self.pricing
                    else "Provider billing rates are UNCONFIGURED; set COST_PRICING_JSON to estimate USD cost."
                ),
                "by_model": {},
                "by_feature": {},
            }

        input_tokens = sum(r.prompt_tokens for r in records)
        output_tokens = sum(r.completion_tokens for r in records)
        total_tokens = sum(r.total_tokens for r in records)
        total_cost = round(sum(r.cost_usd for r in records), 6)
        statuses = {r.pricing_status for r in records}
        overall_status = (
            "ESTIMATED_CONFIGURABLE"
            if statuses == {"ESTIMATED_CONFIGURABLE"}
            else ("MIXED" if len(statuses) > 1 else next(iter(statuses)))
        )

        by_model = defaultdict(lambda: {"tokens": 0, "cost_usd": 0.0, "requests": 0})
        by_feature = defaultdict(lambda: {"tokens": 0, "cost_usd": 0.0, "requests": 0})

        for r in records:
            by_model[r.model]["tokens"] += r.total_tokens
            by_model[r.model]["cost_usd"] = round(
                by_model[r.model]["cost_usd"] + r.cost_usd, 6
            )
            by_model[r.model]["requests"] += 1
            by_feature[r.feature]["tokens"] += r.total_tokens
            by_feature[r.feature]["cost_usd"] = round(
                by_feature[r.feature]["cost_usd"] + r.cost_usd, 6
            )
            by_feature[r.feature]["requests"] += 1

        return {
            "total_tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_cost_usd": total_cost,
            "total_cost": total_cost,
            "requests": len(records),
            "pricing_status": overall_status,
            "pricing_note": (
                "Computed from operator-configured rates (not official provider billing)."
                if overall_status != "UNCONFIGURED"
                else "Model pricing is UNCONFIGURED; cost_usd is 0.0 until COST_PRICING_JSON is set."
            ),
            "by_model": dict(by_model),
            "by_feature": dict(by_feature),
        }

    def get_session_costs(self, session_id: str) -> Dict[str, Any]:
        sess_records = [
            r
            for r in self.records
            if r.session_id == session_id or r.conversation_id == session_id
        ]
        summary = self._aggregate(sess_records)
        summary["session_id"] = session_id
        return summary

    def get_user_costs(self, user_id: str, days: int = 30) -> Dict[str, Any]:
        cutoff = datetime.now() - timedelta(days=days)
        user_records = [
            r
            for r in self.records
            if r.user_id == user_id and datetime.fromisoformat(r.timestamp) > cutoff
        ]
        return self._aggregate(user_records)

    def get_conversation_costs(self, conversation_id: str) -> Dict[str, Any]:
        return self.get_session_costs(conversation_id)

    def get_daily_costs(self, days: int = 30) -> List[Dict[str, Any]]:
        cutoff = datetime.now() - timedelta(days=days)
        recent = [
            r for r in self.records if datetime.fromisoformat(r.timestamp) > cutoff
        ]
        by_day = defaultdict(
            lambda: {
                "tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "requests": 0,
            }
        )
        for r in recent:
            day = r.timestamp[:10]
            by_day[day]["tokens"] += r.total_tokens
            by_day[day]["input_tokens"] += r.prompt_tokens
            by_day[day]["output_tokens"] += r.completion_tokens
            by_day[day]["cost_usd"] = round(by_day[day]["cost_usd"] + r.cost_usd, 6)
            by_day[day]["requests"] += 1
        return [{"date": k, **v} for k, v in sorted(by_day.items())]

    def export_csv(self, filepath: str | Path, days: int = 30) -> None:
        out_path = ensure_parent_dir(filepath)
        cutoff = datetime.now() - timedelta(days=days)
        recent = [
            r for r in self.records if datetime.fromisoformat(r.timestamp) > cutoff
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp",
                    "user_id",
                    "session_id",
                    "model",
                    "feature",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "cost_usd",
                    "pricing_status",
                    "latency_ms",
                ]
            )
            for r in recent:
                writer.writerow(
                    [
                        r.timestamp,
                        r.user_id,
                        r.session_id,
                        r.model,
                        r.feature,
                        r.prompt_tokens,
                        r.completion_tokens,
                        r.total_tokens,
                        r.cost_usd,
                        r.pricing_status,
                        r.latency_ms,
                    ]
                )


def instrument_llm_call(
    tracker: CostTracker,
    *,
    session_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    user_id: str = "anonymous",
    feature: str = "chat",
    latency_ms: int = 0,
) -> UsageRecord:
    """Instrument an LLM response with session, model, and token attribution."""
    return tracker.record_usage(
        user_id=user_id,
        session_id=session_id,
        model=model,
        feature=feature,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
    )


tracker = CostTracker()
app = FastAPI(title="Cost Attribution API")


class RecordCostRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    user_id: str = "anonymous"
    feature: str = "chat"
    latency_ms: int = Field(default=0, ge=0)


@app.get("/analytics/cost")
async def get_session_cost(session_id: str = Query(..., min_length=1)):
    """Return attributed token & cost totals for `session_id`."""
    return tracker.get_session_costs(session_id)


@app.get("/analytics/cost/daily")
async def get_daily_cost(days: int = Query(30, ge=1, le=365)):
    """Return per-day token & cost totals for the last `days` days (default 30)."""
    return {
        "days": days,
        "pricing_status": "ESTIMATED_CONFIGURABLE" if tracker.pricing else "UNCONFIGURED",
        "daily": tracker.get_daily_costs(days=days),
    }


@app.post("/analytics/cost/record")
async def record_cost(request: RecordCostRequest):
    rec = instrument_llm_call(
        tracker,
        session_id=request.session_id,
        model=request.model,
        prompt_tokens=request.input_tokens,
        completion_tokens=request.output_tokens,
        user_id=request.user_id,
        feature=request.feature,
        latency_ms=request.latency_ms,
    )
    return asdict(rec)


if __name__ == "__main__":
    print(
        "Cost tracker initialized:",
        json.dumps(tracker.get_daily_costs(days=30), indent=2),
    )
