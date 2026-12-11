"""
Module 20 - Evaluation & Observability
Exercise 2: Nightly Evaluation

Loads 50 stored conversation pairs from SQLite (auto-seeding sample pairs if empty),
runs evaluation suite (faithfulness, answer relevance, hallucination), saves dated JSON,
and sends a MOCK Slack alert (or explicitly opted-in webhook) if any score drops < 0.75.
"""

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Callable, Dict, List, Optional

import httpx
import schedule

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    ensure_parent_dir,
    load_module_from_path,
    module_data_dir,
    sanitize_error,
)

_judge_mod = load_module_from_path(
    Path(__file__).with_name("20_4_llm_as_judge.py"),
    "mod20_llm_as_judge",
)
eval_faithfulness = _judge_mod.eval_faithfulness
eval_answer_relevance = _judge_mod.eval_answer_relevance
eval_hallucination = _judge_mod.eval_hallucination

DEFAULT_DB_PATH = str(module_data_dir("module-20") / "nightly_eval_conversations.db")
DEFAULT_EVAL_DIR = str(module_data_dir("module-20") / "eval_runs")
ALERT_THRESHOLD = 0.75


@dataclass
class EvalCase:
    id: str
    query: str
    expected_answer: str
    context: str
    category: str
    stored_answer: str = ""


@dataclass
class EvalResult:
    case_id: str
    query: str
    generated_answer: str
    faithfulness: float
    answer_relevance: float
    hallucination: float
    quality: float
    overall: float
    passed: bool
    timestamp: str
    latency_ms: int


def init_eval_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    path = ensure_parent_dir(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversation_pairs (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                context TEXT NOT NULL,
                answer TEXT NOT NULL,
                expected_answer TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return path


def seed_sample_conversations(
    db_path: str | Path = DEFAULT_DB_PATH,
    count: int = 50,
) -> int:
    """Seed `count` sample conversation pairs into SQLite if table is empty."""
    path = init_eval_db(db_path)
    with sqlite3.connect(str(path)) as conn:
        existing = conn.execute("SELECT COUNT(*) FROM conversation_pairs").fetchone()[0]
        if existing > 0:
            return existing

        topics = [
            ("RAG", "Retrieval-Augmented Generation combines vector search with LLM generation.", "technical"),
            ("Chunking", "Overlapping text chunks preserve boundary context during indexing.", "technical"),
            ("Embeddings", "Dense vector embeddings map semantic similarity into cosine space.", "technical"),
            ("FastAPI", "FastAPI supports async endpoints, Pydantic validation, and SSE streaming.", "backend"),
            ("Observability", "Structured logs, spans, and evaluation metrics provide system visibility.", "ops"),
        ]
        now = datetime.now().isoformat()
        rows = []
        for i in range(1, count + 1):
            topic, fact, cat = topics[(i - 1) % len(topics)]
            q = f"[{i:02d}] What is {topic} used for?"
            rows.append((f"pair_{i:03d}", q, fact, fact, fact, cat, now))

        conn.executemany(
            "INSERT INTO conversation_pairs (id, question, context, answer, expected_answer, category, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return count


def load_conversation_pairs(
    db_path: str | Path = DEFAULT_DB_PATH,
    limit: int = 50,
    auto_seed: bool = True,
) -> List[EvalCase]:
    """Load up to `limit` conversation pairs from SQLite (auto-seeding 50 if empty)."""
    if auto_seed:
        seed_sample_conversations(db_path=db_path, count=limit)
    path = init_eval_db(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, question, context, answer, expected_answer, category "
            "FROM conversation_pairs ORDER BY id LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        EvalCase(
            id=r["id"],
            query=r["question"],
            expected_answer=r["expected_answer"],
            context=r["context"],
            category=r["category"],
            stored_answer=r["answer"],
        )
        for r in rows
    ]


def send_slack_alert(
    summary: Dict[str, Any],
    threshold: float = ALERT_THRESHOLD,
    webhook_url: Optional[str] = None,
    allow_live_webhook: bool = False,
) -> Dict[str, Any]:
    """
    Send Slack alert when any evaluation metric falls below `threshold`.
    Uses a local MOCK handler by default; outbound POST only occurs on explicit opt-in.
    """
    watched_metrics = ("avg_faithfulness", "avg_relevance", "avg_hallucination", "avg_overall")
    breaches = {
        m: summary[m]
        for m in watched_metrics
        if m in summary and summary[m] < threshold
    }
    if not breaches:
        return {"triggered": False, "sent": False, "mode": "NONE", "breaches": {}}

    payload = {
        "text": (
            f"[Nightly Eval Alert] Metrics below {threshold:.2f}: "
            + ", ".join(f"{k}={v:.3f}" for k, v in breaches.items())
        ),
        "breaches": breaches,
        "total_cases": summary.get("total_cases", 0),
    }

    env_enabled = os.environ.get("SLACK_WEBHOOK_ENABLED", "").lower() == "true"
    target_url = webhook_url or os.environ.get("SLACK_WEBHOOK_URL", "")
    if allow_live_webhook and env_enabled and target_url:
        try:
            resp = httpx.post(target_url, json={"text": payload["text"]}, timeout=10.0)
            return {
                "triggered": True,
                "sent": resp.is_success,
                "mode": "LIVE_WEBHOOK",
                "status_code": resp.status_code,
                "breaches": breaches,
                "payload": payload,
            }
        except Exception as e:
            return {
                "triggered": True,
                "sent": False,
                "mode": "LIVE_WEBHOOK_ERROR",
                "error": sanitize_error(e),
                "breaches": breaches,
                "payload": payload,
            }

    # Default safe local MOCK alert handler
    print(f"[MOCK SLACK ALERT] {payload['text']}")
    return {
        "triggered": True,
        "sent": True,
        "mode": "MOCK",
        "breaches": breaches,
        "payload": payload,
    }


class NightlyEvaluator:
    """Nightly evaluation runner reading SQLite pairs and saving dated JSON reports."""

    def __init__(
        self,
        rag_fn: Optional[Callable],
        judge_fn: Callable,
        cases: Optional[List[EvalCase]] = None,
        output_dir: str | Path = DEFAULT_EVAL_DIR,
        db_path: str | Path = DEFAULT_DB_PATH,
        threshold: float = ALERT_THRESHOLD,
    ) -> None:
        self.rag_fn = rag_fn
        self.judge_fn = judge_fn
        self.db_path = str(db_path)
        self.cases = cases if cases is not None else load_conversation_pairs(self.db_path, limit=50)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold

    async def run_evaluation(self) -> List[EvalResult]:
        results: List[EvalResult] = []
        for case in self.cases:
            start = datetime.now()
            try:
                if case.stored_answer and self.rag_fn is None:
                    answer = case.stored_answer
                elif self.rag_fn is not None:
                    rag_result = await self.rag_fn(case.query)
                    answer = rag_result.get("answer", case.stored_answer)
                else:
                    answer = case.stored_answer

                latency = int((datetime.now() - start).total_seconds() * 1000)
                eval_result = await self.judge_fn(case.query, answer, case.context)

                faith = float(eval_result.get("faithfulness", {}).get("score", 0.0))
                rel_dict = eval_result.get("answer_relevance") or eval_result.get("relevance") or {}
                rel = float(rel_dict.get("score", 0.0))
                hall = float(eval_result.get("hallucination", {}).get("score", faith))
                qual = float(eval_result.get("quality", {}).get("score", (faith + rel + hall) / 3))
                overall = float(
                    eval_result.get("overall_score", round((faith + rel + hall) / 3, 3))
                )

                result = EvalResult(
                    case_id=case.id,
                    query=case.query,
                    generated_answer=answer,
                    faithfulness=faith,
                    answer_relevance=rel,
                    hallucination=hall,
                    quality=qual,
                    overall=overall,
                    passed=overall >= self.threshold,
                    timestamp=datetime.now().isoformat(),
                    latency_ms=latency,
                )
            except Exception as e:
                result = EvalResult(
                    case_id=case.id,
                    query=case.query,
                    generated_answer="",
                    faithfulness=0.0,
                    answer_relevance=0.0,
                    hallucination=0.0,
                    quality=0.0,
                    overall=0.0,
                    passed=False,
                    timestamp=datetime.now().isoformat(),
                    latency_ms=0,
                )
                print(f"Error evaluating {case.id}: {sanitize_error(e)}")
            results.append(result)
        return results

    def _summary(self, results: List[EvalResult]) -> Dict[str, Any]:
        if not results:
            return {"total_cases": 0}
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        return {
            "total_cases": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total, 3),
            "avg_faithfulness": round(sum(r.faithfulness for r in results) / total, 3),
            "avg_relevance": round(sum(r.answer_relevance for r in results) / total, 3),
            "avg_hallucination": round(sum(r.hallucination for r in results) / total, 3),
            "avg_quality": round(sum(r.quality for r in results) / total, 3),
            "avg_overall": round(sum(r.overall for r in results) / total, 3),
            "avg_latency_ms": round(sum(r.latency_ms for r in results) / total, 1),
        }

    def save_results(self, results: List[EvalResult], alert_info: Optional[dict] = None) -> Path:
        date_stamp = datetime.now().strftime("%Y%m%d")
        filepath = self.output_dir / f"eval_{date_stamp}.json"
        data = {
            "timestamp": datetime.now().isoformat(),
            "summary": self._summary(results),
            "alert": alert_info or {},
            "results": [asdict(r) for r in results],
        }
        filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")
        (self.output_dir / "eval_latest.json").write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        return filepath

    async def run_and_report(self, allow_live_webhook: bool = False) -> Dict[str, Any]:
        results = await self.run_evaluation()
        summary = self._summary(results)
        alert_info = send_slack_alert(
            summary,
            threshold=self.threshold,
            allow_live_webhook=allow_live_webhook,
        )
        saved_path = self.save_results(results, alert_info=alert_info)
        return {
            "summary": summary,
            "alert": alert_info,
            "saved_path": str(saved_path),
            "results": results,
        }


async def mock_rag(query: str) -> Dict[str, Any]:
    """MOCK RAG generator for offline nightly eval demo."""
    return {"answer": f"[MOCK] Grounded response for: {query}"}


async def mock_judge(question: str, answer: str, context: str) -> Dict[str, Any]:
    """MOCK judge function for offline nightly eval demo."""
    return {
        "faithfulness": {"score": 0.88, "reasoning": "MOCK grounded", "passed": True},
        "answer_relevance": {"score": 0.90, "reasoning": "MOCK relevant", "passed": True},
        "hallucination": {"score": 0.92, "reasoning": "MOCK no hallucination", "passed": True},
        "quality": {"score": 0.87, "reasoning": "MOCK good", "passed": True},
        "overall_score": 0.89,
    }


async def live_judge(question: str, answer: str, context: str) -> Dict[str, Any]:
    """Run live LLM-as-judge metrics from `20_4_llm_as_judge.py` in threads."""
    f_res, r_res, h_res = await asyncio.gather(
        asyncio.to_thread(eval_faithfulness, answer, context),
        asyncio.to_thread(eval_answer_relevance, question, answer),
        asyncio.to_thread(eval_hallucination, answer, context),
    )
    overall = round((f_res.score + r_res.score + h_res.score) / 3, 3)
    return {
        "faithfulness": {"score": f_res.score, "reasoning": f_res.reasoning, "passed": f_res.passed},
        "answer_relevance": {"score": r_res.score, "reasoning": r_res.reasoning, "passed": r_res.passed},
        "hallucination": {"score": h_res.score, "reasoning": h_res.reasoning, "passed": h_res.passed},
        "quality": {"score": overall, "reasoning": "Average of core RAG metrics", "passed": overall >= 0.7},
        "overall_score": overall,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Nightly Evaluation Job")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live LLM-as-judge (`20_4_llm_as_judge.py`) instead of MOCK judge",
    )
    args, _ = parser.parse_known_args()
    cases = load_conversation_pairs(DEFAULT_DB_PATH, limit=50)
    judge_fn = live_judge if args.live else mock_judge
    evaluator = NightlyEvaluator(mock_rag, judge_fn, cases=cases)
    report = await evaluator.run_and_report()
    print(f"Evaluated {report['summary']['total_cases']} SQLite pairs -> {report['saved_path']}")
    print("Summary:", json.dumps(report["summary"], indent=2))
    print("Alert:", json.dumps(report["alert"], indent=2))


def schedule_nightly(evaluator: NightlyEvaluator, time_str: str = "02:00") -> None:
    schedule.every().day.at(time_str).do(lambda: asyncio.run(evaluator.run_and_report()))
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    asyncio.run(main())
