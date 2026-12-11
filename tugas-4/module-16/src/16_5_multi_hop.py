"""
Module 16 - Advanced RAG Patterns
Section 16.5: Multi-Hop Reasoning

Defines `extract_follow_up_queries` and `multi_hop_rag` matching the Guide 1:1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Optional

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


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str | None = None,
) -> dict[str, Any]:
    """
    After a first retrieval round, ask the LLM if additional queries
    are needed to fully answer the question.
    """
    system_prompt = """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.

Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}"""

    user_prompt = f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?"""

    try:
        raw = chat_completion(
            prompt=user_prompt,
            system=system_prompt,
            model=model or get_openai_model(),
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
        )
        data = parse_json_response(raw)
        if not isinstance(data, dict):
            return {"needs_more": False, "follow_up_queries": []}
        return {
            "needs_more": bool(data.get("needs_more", False)),
            "follow_up_queries": [str(q) for q in (data.get("follow_up_queries") or []) if str(q).strip()],
        }
    except Exception:
        return {"needs_more": False, "follow_up_queries": []}


def multi_hop_rag(
    question: str,
    retriever: RAGRetriever,
    max_hops: int = 3,
    k_per_hop: int = 3,
    check_fn: Optional[Callable[[str, str, str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.

    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        if check_fn is not None:
            check = check_fn(question, context_so_far[:2000], "[not yet generated]")
        else:
            check = extract_follow_up_queries(
                original_question=question,
                retrieved_context=context_so_far[:2000],
                answer_so_far="[not yet generated]",
            )

        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break

        next_query = str(check["follow_up_queries"][0]).strip()
        if not next_query or next_query in queries_used:
            break
        queries_used.append(next_query)
        print(f"  Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


def demo() -> None:
    print("=" * 60)
    print("MODULE 16.5 - MULTI-HOP REASONING DEMO")
    print("=" * 60)

    retriever = ensure_corpus_collection()
    question = "How do embeddings and chunking strategies interact with vector database retrieval?"
    print(f"Question: {question}")

    result = multi_hop_rag(question, retriever, max_hops=3, k_per_hop=2)
    print(f"\nHops used:    {result['hops']}")
    print(f"Queries used: {result['queries_used']}")
    print(f"Chunks total: {len(result['chunks'])}")
    for i, c in enumerate(result["chunks"], 1):
        print(f"  [{i}] {c.doc_id} chunk={c.chunk_index} score={c.score:.4f}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
