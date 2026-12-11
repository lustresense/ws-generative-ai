"""
Module 15 - RAG Fundamentals
Exercise 4: LLM Query Expansion (3 paraphrases + original) -> RRF Merge

Generates 3 paraphrases of the query using an LLM, retrieves for all 4 versions,
and merges results using Reciprocal Rank Fusion (`reciprocal_rank_fusion`).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    chat_completion,
    ensure_corpus_collection,
    get_openai_model,
    load_phase4_env,
    load_phase4_module,
    parse_json_response,
)

load_phase4_env()

_retrieval_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_rrf_mod = load_phase4_module("module-16/src/16_3_rrf.py")

RAGRetriever = _retrieval_mod.RAGRetriever
RetrievedChunk = _retrieval_mod.RetrievedChunk
RankedResult = _rrf_mod.RankedResult
reciprocal_rank_fusion = _rrf_mod.reciprocal_rank_fusion


@dataclass
class ExpandedQuery:
    original: str
    paraphrases: List[str]


class QueryExpander:
    """Expands a query into 3 semantically distinct paraphrases using an LLM."""

    EXPANSION_PROMPT = """Generate 3 semantically different paraphrases of the following query.
Each paraphrase should preserve the core intent while varying phrasing and vocabulary.
Return ONLY valid JSON matching:
{{"paraphrases": ["paraphrase 1", "paraphrase 2", "paraphrase 3"]}}

Query: {query}"""

    def __init__(self, model: Optional[str] = None):
        self.model = model or get_openai_model()

    def expand(self, query: str) -> ExpandedQuery:
        """Generate 3 paraphrases for the query."""
        prompt = self.EXPANSION_PROMPT.format(query=query)

        try:
            raw = chat_completion(
                prompt=prompt,
                system="Return only valid JSON.",
                model=self.model,
                temperature=0.7,
                max_tokens=256,
                json_mode=True,
            )
            result = parse_json_response(raw)
            if isinstance(result, list):
                paraphrases = [str(p) for p in result]
            elif isinstance(result, dict):
                paraphrases = result.get("paraphrases") or next(
                    (v for v in result.values() if isinstance(v, list)),
                    [],
                )
                paraphrases = [str(p) for p in paraphrases]
            else:
                paraphrases = []
            paraphrases = paraphrases[:3]
        except Exception:
            paraphrases = []

        if len(paraphrases) < 3:
            fallbacks = [
                f"What is {query.lower().rstrip('?')}?",
                f"Explain {query.lower().rstrip('?')}",
                f"Overview of {query.lower().rstrip('?')}",
            ]
            for fb in fallbacks:
                if len(paraphrases) >= 3:
                    break
                if fb not in paraphrases:
                    paraphrases.append(fb)

        return ExpandedQuery(original=query, paraphrases=paraphrases[:3])


def run_query_expansion_rrf() -> List[RankedResult]:
    print("=" * 60)
    print("EXERCISE 4 - QUERY EXPANSION + RRF DEMO")
    print("=" * 60)

    retriever = ensure_corpus_collection()
    expander = QueryExpander()

    query = "What are the three stages of RAG?"
    print(f"\nOriginal query: {query}")

    expanded = expander.expand(query)
    all_queries = [expanded.original] + expanded.paraphrases
    print(f"\nExpanded queries ({len(all_queries)}):")
    for i, q in enumerate(all_queries, 1):
        print(f"  {i}. {q}")

    ranked_lists: List[List[RankedResult]] = []
    chunk_lookup: dict[str, RetrievedChunk] = {}

    for q in all_queries:
        results = retriever.retrieve(q, k=5, min_score=0.0)
        ranked: List[RankedResult] = []
        for r in results:
            rid = f"{r.doc_id}_chunk_{r.chunk_index}"
            chunk_lookup[rid] = r
            ranked.append(RankedResult(id=rid, text=r.text, score=r.score))
        ranked_lists.append(ranked)

        print(f"\n  Query: {q}")
        for r in results[:3]:
            print(f"    [{r.score:.3f}] {r.doc_id} chunk={r.chunk_index}")

    print("\n--- RRF Merged Results (k=60) ---")
    merged = reciprocal_rank_fusion(ranked_lists, k=60, top_n=5)
    for i, item in enumerate(merged, 1):
        c = chunk_lookup.get(item.id)
        doc_label = f"{c.doc_id} chunk={c.chunk_index}" if c else item.id
        print(f"  [{i}] RRF={item.score:.6f} {doc_label}")
        print(f"      {item.text[:80]}...")

    print("\n--- Original Only (top 5) ---")
    original_results = retriever.retrieve(query, k=5, min_score=0.0)
    for i, chunk in enumerate(original_results, 1):
        print(f"  [{i}] vec={chunk.score:.3f} {chunk.doc_id} chunk={chunk.chunk_index}")

    return merged


if __name__ == "__main__":
    try:
        run_query_expansion_rrf()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
