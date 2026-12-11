"""
Module 16 - Advanced RAG Patterns
Section 16.1: HyDE - Hypothetical Document Embeddings

Defines `generate_hypothetical_document` and `hyde_retrieve` matching the Guide 1:1,
using `RAGRetriever` from `15_4_retrieval_pipeline.py`, Gemini embeddings, and
9Router Anthropic/OpenAI clients via `common_phase4`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    chat_completion,
    ensure_corpus_collection,
    extract_anthropic_text,
    get_anthropic_client,
    get_anthropic_model,
    is_anthropic_model,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_indexing_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_retrieval_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")

embed_texts = _indexing_mod.embed_texts
RAGRetriever = _retrieval_mod.RAGRetriever
RetrievedChunk = _retrieval_mod.RetrievedChunk

HYDE_SYSTEM_PROMPT = """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content."""


def generate_hypothetical_document(query: str, model: str | None = None) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    target_model = model or get_anthropic_model()
    if is_anthropic_model(target_model):
        anthropic_client = get_anthropic_client()
        response = anthropic_client.messages.create(
            model=target_model,
            max_tokens=512,
            system=HYDE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Question: {query}"}],
        )
        return extract_anthropic_text(response)

    return chat_completion(
        prompt=f"Question: {query}",
        system=HYDE_SYSTEM_PROMPT,
        model=target_model,
        max_tokens=512,
    )


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    k: int = 5,
    use_both: bool = True,
    generate_fn: Optional[Callable[[str], str]] = None,
    embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
) -> list[RetrievedChunk]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding

    If use_both=True, also retrieve with the original query and merge results.
    """
    total_count = retriever._collection.count()
    if total_count == 0 or k <= 0:
        return []

    n_results = min(k, total_count)

    # Generate hypothesis
    hypothesis = generate_fn(query) if generate_fn is not None else generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis (and original query) for retrieval
    active_embed = embed_fn or getattr(retriever, "_embed_fn", None) or embed_texts
    embeddings = active_embed([hypothesis, query])
    h_embedding = embeddings[0]
    q_embedding = embeddings[1]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        (h_results.get("documents") or [[]])[0],
        (h_results.get("distances") or [[]])[0],
        (h_results.get("metadatas") or [[]])[0],
    ):
        meta = meta or {}
        doc_id = str(meta.get("doc_id") or meta.get("source") or "")
        chunk_id = f"{doc_id}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=doc_id,
                    chunk_index=int(meta.get("chunk_index", 0) or 0),
                    score=round(1.0 - float(dist) / 2.0, 4),
                    metadata=meta,
                )
            )

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=n_results,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            (q_results.get("documents") or [[]])[0],
            (q_results.get("distances") or [[]])[0],
            (q_results.get("metadatas") or [[]])[0],
        ):
            meta = meta or {}
            doc_id = str(meta.get("doc_id") or meta.get("source") or "")
            chunk_id = f"{doc_id}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(
                    RetrievedChunk(
                        text=text,
                        doc_id=doc_id,
                        chunk_index=int(meta.get("chunk_index", 0) or 0),
                        score=round(1.0 - float(dist) / 2.0, 4),
                        metadata=meta,
                    )
                )

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


def demo() -> None:
    print("=" * 60)
    print("MODULE 16.1 - HyDE DEMO")
    print("=" * 60)

    retriever = ensure_corpus_collection()
    query = "What are the three stages of RAG?"
    print(f"\nQuery: {query}")

    print("\n--- Standard Retrieval ---")
    for i, c in enumerate(retriever.retrieve(query, k=3), 1):
        print(f"  [{i}] score={c.score:.4f} doc_id={c.doc_id} chunk={c.chunk_index}")

    print("\n--- HyDE Retrieval (use_both=True) ---")
    hyde_hits = hyde_retrieve(query, retriever, k=3, use_both=True)
    for i, c in enumerate(hyde_hits, 1):
        print(f"  [{i}] score={c.score:.4f} doc_id={c.doc_id} chunk={c.chunk_index}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
