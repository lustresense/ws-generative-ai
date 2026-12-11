"""
Module 16 - Advanced RAG Patterns
Exercise 1: HyDE Comparison on 10 Queries

Compares standard retrieval vs HyDE (`use_both=False`) vs HyDE+Original (`use_both=True`)
using `hyde_retrieve` from `16_1_hyde.py` and `RAGRetriever` from `15_4_retrieval_pipeline.py`
on the 10 labeled queries in `module-15/data/qa_pairs.json`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import ensure_corpus_collection, load_phase4_env, load_phase4_module, load_qa_pairs

load_phase4_env()

_retrieval_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_hyde_mod = load_phase4_module("module-16/src/16_1_hyde.py")

RetrievedChunk = _retrieval_mod.RetrievedChunk
hyde_retrieve = _hyde_mod.hyde_retrieve


@dataclass
class QAPair:
    question: str
    relevant_sources: List[str]


def get_qa_pairs() -> List[QAPair]:
    return [QAPair(item["question"], item["relevant_sources"]) for item in load_qa_pairs()]


def compute_precision_at_k(
    results: List[RetrievedChunk],
    relevant_sources: List[str],
    k: int = 3,
) -> float:
    """Compute Precision@k (fraction of top-k retrieved chunks from relevant sources)."""
    top = results[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if r.doc_id in relevant_sources)
    return hits / len(top)


def run_comparison():
    print("=" * 60)
    print("EXERCISE 1 - HYDE vs STANDARD COMPARISON (10 queries)")
    print("=" * 60)

    qa_pairs = get_qa_pairs()
    retriever = ensure_corpus_collection()

    results = {
        "standard": [],
        "hyde_only": [],
        "hyde_both": [],
    }

    for qa in qa_pairs:
        print(f"\nQuery: {qa.question}")

        std_results = retriever.retrieve(qa.question, k=3)
        std_p = compute_precision_at_k(std_results, qa.relevant_sources, 3)
        results["standard"].append(std_p)
        print(f"  Standard:       P@3={std_p:.2f}")

        hyde_only = hyde_retrieve(qa.question, retriever, k=3, use_both=False)
        hyde_p = compute_precision_at_k(hyde_only, qa.relevant_sources, 3)
        results["hyde_only"].append(hyde_p)
        print(f"  HyDE only:      P@3={hyde_p:.2f}")

        hyde_both = hyde_retrieve(qa.question, retriever, k=3, use_both=True)
        both_p = compute_precision_at_k(hyde_both, qa.relevant_sources, 3)
        results["hyde_both"].append(both_p)
        print(f"  HyDE + Orig:    P@3={both_p:.2f}")

    print(f"\n{'='*60}")
    print("SUMMARY - Average Precision@3")
    print(f"{'='*60}")
    for method, scores in results.items():
        avg = sum(scores) / len(scores) if scores else 0.0
        print(f"  {method:<12}: {avg:.2%}")
    return results


if __name__ == "__main__":
    try:
        run_comparison()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
