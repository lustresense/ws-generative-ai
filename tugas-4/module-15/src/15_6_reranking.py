"""
Module 15 - RAG Fundamentals
Section 15.6: Reranking

Defines `llm_rerank` and `retrieve_and_rerank` matching the Guide 1:1,
adapted to the verified 9Router OpenAI-compatible model (`cx/gpt-6-luna`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional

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
RAGRetriever = _retrieval_mod.RAGRetriever
RetrievedChunk = _retrieval_mod.RetrievedChunk


def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
    model: str | None = None,
    score_fn: Optional[Callable[[str, list[RetrievedChunk]], list[float]]] = None,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks or top_k <= 0:
        return []

    if score_fn is not None:
        scores = [float(s) for s in score_fn(query, chunks)]
    else:
        candidate_texts = "\n\n".join(
            f"[Candidate {i+1}]\n{chunk.text}"
            for i, chunk in enumerate(chunks)
        )

        prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY valid JSON with a "scores" array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: {{"scores": [score1, score2, ...]}}"""

        try:
            raw_text = chat_completion(
                prompt=prompt,
                system="Return only valid JSON.",
                model=model or get_openai_model(),
                temperature=0.0,
                max_tokens=256,
                json_mode=True,
            )
            raw = parse_json_response(raw_text)
            # Handle both {"scores": [...]} and [...] formats
            scores_raw = raw if isinstance(raw, list) else list(raw.values())[0]
            scores = [float(s) for s in scores_raw]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError, Exception):
            # Fall back to original order if parsing or API fails
            return chunks[:top_k]

    if len(scores) < len(chunks):
        scores.extend(c.score * 10.0 for c in chunks[len(scores) :])

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked: list[RetrievedChunk] = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = round(max(0.0, min(1.0, llm_score / 10.0)), 4)
        reranked.append(chunk)

    return reranked


def retrieve_and_rerank(
    query: str,
    retriever: RAGRetriever,
    first_pass_k: int = 10,
    final_k: int = 3,
    score_fn: Optional[Callable[[str, list[RetrievedChunk]], list[float]]] = None,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k, score_fn=score_fn)


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.6 - LLM RERANKING DEMO")
    print("=" * 60)

    retriever = ensure_corpus_collection()
    query = "What are the three stages of RAG?"
    reranked = retrieve_and_rerank(query, retriever, first_pass_k=6, final_k=3)
    print(f"Query: {query}")
    for i, c in enumerate(reranked, start=1):
        print(f"  [{i}] rerank_score={c.score:.4f} doc_id={c.doc_id} chunk={c.chunk_index}")
        print(f"      {c.text[:90]}...")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires ChromaDB + API]: {e}")
