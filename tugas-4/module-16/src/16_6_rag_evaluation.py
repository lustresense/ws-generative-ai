"""
Module 16 - Advanced RAG Patterns
Section 16.6: RAG Evaluation Framework

Defines `RAGEvalResult`, `evaluate_faithfulness`, `evaluate_answer_relevance`,
`evaluate_context_recall`, `run_rag_eval`, and `print_eval_report` matching
the Guide 1:1.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_15_DIR,
    chat_completion,
    get_openai_model,
    load_corpus_documents,
    load_phase4_env,
    load_phase4_module,
    load_qa_pairs,
    parse_json_response,
)

load_phase4_env()

_idx_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_ret_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_pipe_mod = load_phase4_module("module-15/src/15_7_rag_pipeline.py")

RAGIndexer = _idx_mod.RAGIndexer
RAGRetriever = _ret_mod.RAGRetriever
RAGPipeline = _pipe_mod.RAGPipeline


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float       # 0-1: answer supported by context
    answer_relevance: float   # 0-1: answer addresses the question
    context_recall: float     # 0-1: context contains ground truth info


def _judge_score(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    judge_fn: Optional[Callable[[str], float]] = None,
) -> float:
    if judge_fn is not None:
        return max(0.0, min(1.0, float(judge_fn(f"{system_prompt}\n\n{user_prompt}"))))

    raw = chat_completion(
        prompt=user_prompt,
        system=system_prompt,
        model=model or get_openai_model(),
        temperature=0.0,
        max_tokens=512,
        json_mode=True,
    )
    data = parse_json_response(raw)
    score = float(data.get("score", 0.0))
    if score > 1.0:
        score = score / 10.0
    return max(0.0, min(1.0, round(score, 4)))


def evaluate_faithfulness(
    answer: str,
    context: str,
    model: str | None = None,
    judge_fn: Optional[Callable[[str], float]] = None,
) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    system_prompt = """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}"""
    user_prompt = f"Context:\n{context}\n\nAnswer:\n{answer}"
    return _judge_score(system_prompt, user_prompt, model=model, judge_fn=judge_fn)


def evaluate_answer_relevance(
    question: str,
    answer: str,
    model: str | None = None,
    judge_fn: Optional[Callable[[str], float]] = None,
) -> float:
    """Score how well the answer addresses the question."""
    system_prompt = 'Score how well the answer addresses the question. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}'
    user_prompt = f"Question: {question}\n\nAnswer: {answer}"
    return _judge_score(system_prompt, user_prompt, model=model, judge_fn=judge_fn)


def evaluate_context_recall(
    context: str,
    ground_truth: str,
    model: str | None = None,
    judge_fn: Optional[Callable[[str], float]] = None,
) -> float:
    """Score whether the context contains the key information from ground truth."""
    system_prompt = 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}'
    user_prompt = f"Ground truth: {ground_truth}\n\nContext: {context}"
    return _judge_score(system_prompt, user_prompt, model=model, judge_fn=judge_fn)


def run_rag_eval(
    test_cases: list[dict],
    pipeline: RAGPipeline,
    model: str | None = None,
    judge_fn: Optional[Callable[[str], float]] = None,
) -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results: list[RAGEvalResult] = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        if output.get("contexts"):
            context = "\n\n".join(output["contexts"])
        else:
            context = "\n\n".join(c.get("doc_id", "") for c in output.get("sources", []))

        faithfulness = evaluate_faithfulness(output["answer"], context, model=model, judge_fn=judge_fn)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"], model=model, judge_fn=judge_fn)
        context_recall = evaluate_context_recall(context, case["ground_truth"], model=model, judge_fn=judge_fn)

        results.append(
            RAGEvalResult(
                question=case["question"],
                answer=output["answer"],
                context=context,
                ground_truth=case["ground_truth"],
                faithfulness=faithfulness,
                answer_relevance=answer_relevance,
                context_recall=context_recall,
            )
        )

    return results


def print_eval_report(results: list[RAGEvalResult]) -> None:
    if not results:
        print("No evaluation results to display.")
        return
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


def demo() -> None:
    print("=" * 60)
    print("MODULE 16.6 - RAG EVALUATION FRAMEWORK DEMO")
    print("=" * 60)

    db_dir = str(MODULE_15_DIR / "data" / "chroma_db")
    indexer = RAGIndexer(collection_name="corpus_rag", persist_dir=db_dir)
    retriever = RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer=indexer, retriever=retriever, final_k=3)

    if indexer.count == 0:
        docs = load_corpus_documents()
        pipeline.add_documents([t for _, t in docs], [d for d, _ in docs], strategy="recursive", chunk_size=400, overlap=50)

    test_cases = load_qa_pairs()[:3]
    results = run_rag_eval(test_cases, pipeline)
    for r in results:
        print(f"\nQ: {r.question}")
        print(f"  Faithfulness={r.faithfulness:.3f} Relevance={r.answer_relevance:.3f} Recall={r.context_recall:.3f}")
    print("\n" + "=" * 50)
    print_eval_report(results)


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
