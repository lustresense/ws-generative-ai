"""
Module 16 - Advanced RAG Patterns
Exercise 4: RAGEvalDashboard - 20 test cases -> CSV + report table

Uses Section 16.6 (`RAGEvalResult`, `evaluate_faithfulness`, `evaluate_answer_relevance`,
`evaluate_context_recall`, `print_eval_report`) and Section 15.7 (`RAGPipeline`)
on the 20 test cases in `module-16/data/eval_test_cases.json`.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_16_DIR,
    ensure_corpus_collection,
    load_phase4_env,
    load_phase4_module,
    load_qa_pairs,
)

load_phase4_env()

_idx_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_ret_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_pipe_mod = load_phase4_module("module-15/src/15_7_rag_pipeline.py")
_eval_mod = load_phase4_module("module-16/src/16_6_rag_evaluation.py")

RAGIndexer = _idx_mod.RAGIndexer
RAGRetriever = _ret_mod.RAGRetriever
RAGPipeline = _pipe_mod.RAGPipeline
RAGEvalResult = _eval_mod.RAGEvalResult
evaluate_faithfulness = _eval_mod.evaluate_faithfulness
evaluate_answer_relevance = _eval_mod.evaluate_answer_relevance
evaluate_context_recall = _eval_mod.evaluate_context_recall
print_eval_report = _eval_mod.print_eval_report


@dataclass
class TestCase:
    id: str
    question: str
    relevant_sources: List[str]
    category: str
    ground_truth: str = ""


def load_test_cases() -> List[TestCase]:
    cases_path = MODULE_16_DIR / "data" / "eval_test_cases.json"
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    gt_lookup = {item["question"]: item.get("ground_truth", "") for item in load_qa_pairs()}
    cases: List[TestCase] = []
    for item in raw:
        gt = item.get("ground_truth") or gt_lookup.get(item["question"]) or f"Key facts from {', '.join(item['relevant_sources'])} answering: {item['question']}"
        cases.append(
            TestCase(
                id=item["id"],
                question=item["question"],
                relevant_sources=item["relevant_sources"],
                category=item["category"],
                ground_truth=gt,
            )
        )
    return cases


TEST_CASES = load_test_cases()


class RAGEvalDashboard:
    """Evaluation dashboard for RAG systems built on Guide 16.6 primitives."""

    def __init__(
        self,
        retriever: RAGRetriever,
        indexer: Optional[RAGIndexer] = None,
        output_dir: Optional[str] = None,
        model: Optional[str] = None,
        pipeline: Optional[RAGPipeline] = None,
        judge_fn: Optional[Callable[[str], float]] = None,
    ):
        self.retriever = retriever
        self.model = model
        self._judge_fn = judge_fn
        self.pipeline = (
            pipeline
            if pipeline is not None
            else RAGPipeline(indexer=indexer, retriever=retriever, final_k=4)
        )
        self.output_dir = Path(output_dir) if output_dir else (MODULE_16_DIR / "output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.last_eval_results: List[RAGEvalResult] = []

    def run_evaluation(self, test_cases: List[TestCase], k: int = 4) -> List[Dict]:
        """Run Guide 16.6 evaluation across all test cases."""
        results: List[Dict] = []
        eval_results: List[RAGEvalResult] = []
        original_final_k = getattr(self.pipeline, "final_k", k)
        self.pipeline.final_k = k

        try:
            for tc in test_cases:
                print(f"[{tc.id}] {tc.question}")
                output = self.pipeline.query(tc.question, model=self.model)
                answer = output["answer"]
                contexts = output.get("contexts") or []
                context_str = "\n\n".join(contexts) if contexts else "\n\n".join(
                    s.get("doc_id", "") for s in output.get("sources", [])
                )

                faithfulness = evaluate_faithfulness(
                    answer, context_str, model=self.model, judge_fn=self._judge_fn
                )
                answer_relevance = evaluate_answer_relevance(
                    tc.question, answer, model=self.model, judge_fn=self._judge_fn
                )
                context_recall = evaluate_context_recall(
                    context_str, tc.ground_truth, model=self.model, judge_fn=self._judge_fn
                )

                retrieved_sources = [s.get("doc_id", "") for s in output.get("sources", [])]
                if not retrieved_sources:
                    retrieved = self.retriever.retrieve(tc.question, k=k)
                    retrieved_sources = [c.doc_id for c in retrieved]

                hits = sum(1 for src in retrieved_sources if src in tc.relevant_sources)
                precision = hits / len(retrieved_sources) if retrieved_sources else 0.0

                eval_res = RAGEvalResult(
                    question=tc.question,
                    answer=answer,
                    context=context_str,
                    ground_truth=tc.ground_truth,
                    faithfulness=faithfulness,
                    answer_relevance=answer_relevance,
                    context_recall=context_recall,
                )
                eval_results.append(eval_res)

                results.append(
                    {
                        "id": tc.id,
                        "question": tc.question,
                        "category": tc.category,
                        "answer": answer,
                        "contexts": contexts,
                        "ground_truth": tc.ground_truth,
                        "faithfulness": faithfulness,
                        "answer_relevance": answer_relevance,
                        "context_recall": context_recall,
                        "retrieval_precision": round(precision, 3),
                    }
                )
                print(
                    f"  Faith={faithfulness:.2f} | Rel={answer_relevance:.2f} "
                    f"| Recall={context_recall:.2f} | P@{k}={precision:.2f}"
                )
        finally:
            self.pipeline.final_k = original_final_k

        self.last_eval_results = eval_results
        return results

    def print_report_table(self, results: List[Dict]) -> None:
        """Print per-question score table and aggregate statistics to stdout."""
        if not results:
            print("No evaluation results to report.")
            return

        print("\n" + "=" * 92)
        print(f"{'ID':<6} {'Category':<12} {'Faith':>7} {'Rel':>7} {'Recall':>7} {'P@k':>7}  {'Question'}")
        print("-" * 92)
        for r in results:
            q_short = r["question"][:42] + ("..." if len(r["question"]) > 42 else "")
            print(
                f"{r['id']:<6} {r['category']:<12} "
                f"{r['faithfulness']:>7.3f} {r['answer_relevance']:>7.3f} "
                f"{r['context_recall']:>7.3f} {r['retrieval_precision']:>7.3f}  {q_short}"
            )

        print("\n" + "=" * 54)
        print("AGGREGATE STATISTICS")
        print("-" * 54)
        if self.last_eval_results:
            print_eval_report(self.last_eval_results)
            prec_vals = [r["retrieval_precision"] for r in results]
            print(
                f"{'retrieval_precision':<22}{sum(prec_vals)/len(prec_vals):>8.3f}"
                f"{min(prec_vals):>8.3f}{max(prec_vals):>8.3f}"
            )
        else:
            print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
            print("-" * 50)
            for key in ["faithfulness", "answer_relevance", "context_recall", "retrieval_precision"]:
                vals = [r[key] for r in results]
                print(f"{key:<22}{sum(vals)/len(vals):>8.3f}{min(vals):>8.3f}{max(vals):>8.3f}")

    def save_csv(self, results: List[Dict], filename: Optional[str] = None) -> Path:
        """Save evaluation results to CSV."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rag_eval_{timestamp}.csv"

        filepath = self.output_dir / filename
        fieldnames = [
            "id",
            "question",
            "category",
            "faithfulness",
            "answer_relevance",
            "context_recall",
            "retrieval_precision",
            "ground_truth",
            "answer",
            "contexts",
        ]

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                row = {k: r.get(k, "") for k in fieldnames}
                row["contexts"] = " | ".join(r.get("contexts", []))
                writer.writerow(row)

        print(f"\nCSV saved: {filepath}")
        return filepath

    def generate_report(self, results: List[Dict], filename: Optional[str] = None) -> Path:
        """Generate markdown evaluation report."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"rag_eval_report_{timestamp}.md"

        filepath = self.output_dir / filename
        n = max(1, len(results))
        avg_faith = sum(r["faithfulness"] for r in results) / n
        avg_rel = sum(r["answer_relevance"] for r in results) / n
        avg_recall = sum(r["context_recall"] for r in results) / n
        avg_prec = sum(r["retrieval_precision"] for r in results) / n

        cats: Dict[str, List[Dict]] = {}
        for r in results:
            cats.setdefault(r["category"], []).append(r)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("# RAG Evaluation Report\n\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Test Cases:** {len(results)}\n\n")
            f.write("## Overall Scores\n\n")
            f.write("| Metric | Average |\n|--------|---------|\n")
            f.write(f"| Faithfulness | {avg_faith:.2%} |\n")
            f.write(f"| Answer Relevance | {avg_rel:.2%} |\n")
            f.write(f"| Context Recall | {avg_recall:.2%} |\n")
            f.write(f"| Retrieval Precision | {avg_prec:.2%} |\n\n")

            f.write("## By Category\n\n")
            for cat, cat_results in cats.items():
                nc = len(cat_results)
                f.write(f"### {cat} ({nc} cases)\n\n")
                f.write("| Metric | Average |\n|--------|---------|\n")
                f.write(f"| Faithfulness | {sum(r['faithfulness'] for r in cat_results)/nc:.2%} |\n")
                f.write(f"| Answer Relevance | {sum(r['answer_relevance'] for r in cat_results)/nc:.2%} |\n")
                f.write(f"| Context Recall | {sum(r['context_recall'] for r in cat_results)/nc:.2%} |\n")
                f.write(f"| Retrieval Precision | {sum(r['retrieval_precision'] for r in cat_results)/nc:.2%} |\n\n")

            f.write("## Detailed Results\n\n")
            for r in results:
                f.write(f"### {r['id']}: {r['question']}\n\n")
                f.write(f"**Category:** {r['category']}\n\n")
                f.write(f"**Answer:** {r['answer'][:300]}...\n\n")
                f.write(
                    f"**Scores:** Faith={r['faithfulness']:.2f} | Rel={r['answer_relevance']:.2f} "
                    f"| Recall={r['context_recall']:.2f} | P@k={r['retrieval_precision']:.2f}\n\n"
                )
                f.write("---\n\n")

        print(f"Report saved: {filepath}")
        return filepath


def run_dashboard():
    print("=" * 60)
    print("EXERCISE 4 - RAG EVAL DASHBOARD (20 cases)")
    print("=" * 60)

    retriever = ensure_corpus_collection()
    dashboard = RAGEvalDashboard(retriever)

    results = dashboard.run_evaluation(TEST_CASES)
    dashboard.print_report_table(results)
    dashboard.save_csv(results)
    dashboard.generate_report(results)

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    try:
        run_dashboard()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
