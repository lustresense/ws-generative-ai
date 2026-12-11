"""
Module 20 - Evaluation & Observability
Section 20.5: Automated Regression Testing

Implements `RegressionTestCase`, `RegressionSuite`, and `run_regression_check`
matching Guide 20.5, with an offline runnable clearly-labeled `MOCK` default
pipeline (and optional `--live` mode using `20_4_llm_as_judge.run_eval_suite`).
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable, Optional

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import load_module_from_path, module_data_dir

_judge_mod = load_module_from_path(
    Path(__file__).with_name("20_4_llm_as_judge.py"),
    "mod20_llm_as_judge",
)
RAGEvalCase = _judge_mod.RAGEvalCase
run_eval_suite = _judge_mod.run_eval_suite

DEFAULT_BASELINE_PATH = str(
    module_data_dir("module-20") / "baselines" / "eval_baseline.json"
)


@dataclass
class RegressionTestCase:
    id: str
    input: dict
    expected: dict
    eval_fns: list[str]


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str = DEFAULT_BASELINE_PATH):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text(encoding="utf-8"))
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        self._baseline = results
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(self, current: dict, threshold: float = 0.05) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append(
                    {
                        "metric": metric,
                        "baseline": baseline_score,
                        "current": current_score,
                        "drop": round(drop, 4),
                    }
                )
        return regressions


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
    eval_suite_fn: Optional[Callable[[list[RAGEvalCase]], dict]] = None,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(
            RAGEvalCase(
                question=tc["question"],
                context=context or tc.get("context", ""),
                answer=result.get("answer", ""),
                ground_truth=tc["ground_truth"],
            )
        )

    evaluator = eval_suite_fn or run_eval_suite
    current_results = evaluator(eval_cases)
    regressions = suite.compare_to_baseline(current_results)

    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(
                f"  {r['metric']}: {r['baseline']:.3f} -> {r['current']:.3f} (drop: {r['drop']:.3f})"
            )
        return False

    print(f"No regressions. Scores: {current_results['summary']}")
    return True


def mock_rag_pipeline(question: str) -> dict:
    """MOCK RAG pipeline for offline regression testing."""
    knowledge = {
        "What is RAG?": (
            "RAG combines vector retrieval with LLM generation.",
            "RAG (Retrieval-Augmented Generation) combines vector retrieval with LLM generation.",
        ),
        "How does chunking work?": (
            "Chunking splits documents into overlapping character chunks.",
            "Chunking splits documents into overlapping windows to preserve boundary context.",
        ),
        "What is the capital of France?": (
            "Paris is the capital of France.",
            "Paris is the capital city of France.",
        ),
    }
    ans, src = knowledge.get(
        question,
        ("[MOCK] Grounded response.", "[MOCK] Grounded reference context."),
    )
    return {
        "answer": ans,
        "sources": [{"text": src, "source": "mock_kb.md"}],
    }


def mock_eval_suite(cases: list[RAGEvalCase]) -> dict:
    """MOCK offline scorer approximating faithfulness/relevance/hallucination."""
    results = []
    for case in cases:
        ans_words = {w.lower().strip(".,?!") for w in case.answer.split() if len(w) > 2}
        ctx_words = {w.lower().strip(".,?!") for w in case.context.split() if len(w) > 2}
        q_words = {w.lower().strip(".,?!") for w in case.question.split() if len(w) > 2}
        overlap_ctx = len(ans_words & ctx_words) / max(1, len(ans_words))
        overlap_q = len(ans_words & q_words) / max(1, len(q_words))
        faith = round(min(1.0, 0.7 + 0.3 * overlap_ctx), 4)
        rel = round(min(1.0, 0.75 + 0.25 * overlap_q), 4)
        hall = round(min(1.0, 0.75 + 0.25 * overlap_ctx), 4)
        results.append(
            {
                "question": case.question,
                "faithfulness": faith,
                "answer_relevance": rel,
                "hallucination": hall,
            }
        )
    n = len(results)
    summary = {
        m: round(sum(r[m] for r in results) / n, 4) if n else 0.0
        for m in ("faithfulness", "answer_relevance", "hallucination")
    }
    summary["n"] = n
    return {"summary": summary, "results": results}


DEFAULT_EVAL_CASES = [
    {
        "question": "What is RAG?",
        "context": "RAG combines vector retrieval with LLM generation.",
        "ground_truth": "RAG combines retrieval and generation.",
    },
    {
        "question": "How does chunking work?",
        "context": "Chunking splits documents into overlapping windows.",
        "ground_truth": "Chunking splits documents with overlap.",
    },
    {
        "question": "What is the capital of France?",
        "context": "Paris is the capital city of France.",
        "ground_truth": "Paris.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Regression Testing (Guide 20.5)")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live LLM judge (`run_eval_suite`) instead of MOCK offline evaluator",
    )
    args = parser.parse_args()

    suite = RegressionSuite(DEFAULT_BASELINE_PATH)
    eval_fn = run_eval_suite if args.live else mock_eval_suite
    if not suite._baseline:
        seed_cases = [
            RAGEvalCase(
                question=tc["question"],
                context=tc["context"],
                answer=mock_rag_pipeline(tc["question"])["answer"],
                ground_truth=tc["ground_truth"],
            )
            for tc in DEFAULT_EVAL_CASES
        ]
        suite.save_baseline(eval_fn(seed_cases))

    ok = run_regression_check(
        mock_rag_pipeline,
        DEFAULT_EVAL_CASES,
        suite,
        eval_suite_fn=eval_fn,
    )
    print(f"Regression check passed ({'LIVE' if args.live else 'MOCK'}): {ok}")


if __name__ == "__main__":
    main()
