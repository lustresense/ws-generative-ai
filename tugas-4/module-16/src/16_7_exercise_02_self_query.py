"""
Module 16 - Advanced RAG Patterns
Exercise 2: Self-Query with 5 metadata fields + 15 test queries

Uses `MetadataFilter`, `ParsedQuery`, `self_query_parse`, and `apply_filters_to_chroma`
from `16_2_self_query.py` on the 15 queries in `module-16/data/self_query_cases.json`.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import MODULE_16_DIR, load_phase4_env, load_phase4_module

load_phase4_env()

_self_query_mod = load_phase4_module("module-16/src/16_2_self_query.py")
MetadataFilter = _self_query_mod.MetadataFilter
ParsedQuery = _self_query_mod.ParsedQuery
self_query_parse = _self_query_mod.self_query_parse
apply_filters_to_chroma = _self_query_mod.apply_filters_to_chroma


METADATA_SCHEMA: dict[str, str] = {
    "source": "Source filename string (e.g. doc1_rag_basics.txt, doc2_chunking.txt, doc3_vectordb.txt, doc4_embeddings.txt)",
    "page": "Page number as integer (e.g. 1, 2)",
    "chunk_index": "Zero-based chunk index integer (e.g. 0, 3)",
    "category": "Document category string: tutorial, reference, benchmark",
    "difficulty": "Content difficulty string: beginner, intermediate, advanced",
}


@dataclass
class QAPair:
    question: str
    expected_filters: Dict[str, Any]


def load_test_queries() -> List[QAPair]:
    cases_path = MODULE_16_DIR / "data" / "self_query_cases.json"
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    return [QAPair(item["question"], item["expected_filters"]) for item in raw]


def normalize_chroma_where(where_clause: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Flatten single-level $and ChromaDB where dicts into {field: op_dict} for comparison."""
    if not where_clause:
        return {}
    if "$and" in where_clause and isinstance(where_clause["$and"], list):
        merged: Dict[str, Any] = {}
        for item in where_clause["$and"]:
            if isinstance(item, dict):
                merged.update(item)
        return merged
    return dict(where_clause)


def filters_match(expected: Dict[str, Any], actual: Dict[str, Any]) -> float:
    """Compute filter matching score (0.0-1.0)."""
    if not expected and not actual:
        return 1.0
    if not expected or not actual:
        return 0.0
    matches = sum(1 for key, exp_val in expected.items() if actual.get(key) == exp_val)
    return matches / max(len(expected), len(actual))


def run_evaluation(
    parse_fn: Optional[Callable[[str, dict[str, str]], dict[str, Any]]] = None,
) -> List[float]:
    print("=" * 60)
    print("EXERCISE 2 - SELF-QUERY EVALUATION (5 fields, 15 queries)")
    print("=" * 60)
    for field_name, desc in METADATA_SCHEMA.items():
        print(f"  - {field_name}: {desc}")

    qa_pairs = load_test_queries()
    scores: List[float] = []

    for i, qa in enumerate(qa_pairs, 1):
        parsed: ParsedQuery = self_query_parse(qa.question, METADATA_SCHEMA, parse_fn=parse_fn)
        chroma_where = apply_filters_to_chroma(parsed.filters)
        actual_filters = normalize_chroma_where(chroma_where)
        score = filters_match(qa.expected_filters, actual_filters)
        scores.append(score)

        status = "PASS" if score == 1.0 else "FAIL" if score == 0.0 else "PARTIAL"
        print(f"\n[{i:02d} {status}] Query: {qa.question}")
        print(f"  Semantic:  {parsed.semantic_query}")
        print(f"  Expected:  {qa.expected_filters}")
        print(f"  Actual:    {actual_filters}")
        print(f"  Where:     {chroma_where}")
        print(f"  Score:     {score:.2f}")

    avg_score = sum(scores) / len(scores) if scores else 0.0
    perfect = sum(1 for s in scores if s == 1.0)
    print(f"\n{'='*60}")
    print(f"SUMMARY: {perfect}/{len(qa_pairs)} exact matches, Average: {avg_score:.2%}")
    return scores


if __name__ == "__main__":
    try:
        run_evaluation()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
