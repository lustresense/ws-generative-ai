"""
Module 15 - RAG Fundamentals
Exercise 3: Compare chunk sizes (256, 512, 1024 characters) on 5 docs + 10 QA pairs
Compute Precision@3 and Hit@3 for each chunk size.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import MODULE_15_DIR, load_corpus_documents, load_phase4_module, load_qa_pairs

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
_indexer_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_retriever_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")

Chunk = _fixed_mod.Chunk
fixed_char_chunk = _fixed_mod.fixed_char_chunk
RAGIndexer = _indexer_mod.RAGIndexer
RAGRetriever = _retriever_mod.RAGRetriever


@dataclass
class QAPair:
    question: str
    relevant_sources: List[str]


def get_corpus_and_qa() -> Tuple[List[Tuple[str, str]], List[QAPair]]:
    docs = load_corpus_documents()
    qa_raw = load_qa_pairs()
    qa_pairs = [QAPair(item["question"], item["relevant_sources"]) for item in qa_raw]
    return docs, qa_pairs


def create_chunks_for_size(
    documents: List[Tuple[str, str]],
    chunk_size: int,
    overlap: int = 50,
) -> List[Chunk]:
    """Create Chunk objects for all documents at a given chunk size."""
    all_chunks: List[Chunk] = []
    for doc_id, text in documents:
        all_chunks.extend(fixed_char_chunk(text, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap))
    return all_chunks


def compute_precision_at_k(
    retriever: RAGRetriever,
    qa_pairs: List[QAPair],
    k: int = 3,
) -> Tuple[float, float, Dict[str, float]]:
    """Compute mean Precision@k (relevant chunks in top-k / k) and Hit@k."""
    if not qa_pairs:
        return 0.0, 0.0, {}

    precisions: List[float] = []
    hits = 0
    per_query: Dict[str, float] = {}

    for qa in qa_pairs:
        results = retriever.retrieve(qa.question, k=k, min_score=0.0)
        denom = min(k, len(results)) if results else k
        relevant_in_top = sum(1 for r in results[:k] if r.doc_id in qa.relevant_sources)
        p_at_k = relevant_in_top / denom if denom > 0 else 0.0
        precisions.append(p_at_k)
        if relevant_in_top > 0:
            hits += 1
        per_query[qa.question] = round(p_at_k, 4)

    return sum(precisions) / len(qa_pairs), hits / len(qa_pairs), per_query


def run_comparison(persist_dir: Optional[str] = None):
    print("=" * 60)
    print("EXERCISE 3 - CHUNK SIZE COMPARISON (Precision@3)")
    print("=" * 60)

    documents, qa_pairs = get_corpus_and_qa()
    db_dir = persist_dir or str(MODULE_15_DIR / "data" / "chroma_db")
    chunk_sizes = [256, 512, 1024]
    overlap = 50
    results = {}

    for size in chunk_sizes:
        print(f"\n--- Testing chunk_size={size}, overlap={overlap} ---")
        collection_name = f"test_chunks_{size}"
        indexer = RAGIndexer(collection_name=collection_name, persist_dir=db_dir)
        try:
            indexer._client.delete_collection(collection_name)
        except Exception:
            pass
        indexer = RAGIndexer(collection_name=collection_name, persist_dir=db_dir)

        chunks = create_chunks_for_size(documents, size, overlap)
        added = indexer.index_chunks(chunks)
        print(f"  Indexed {added} chunks from {len(documents)} documents")

        retriever = RAGRetriever(indexer._collection)
        precision, hit_rate, per_query = compute_precision_at_k(retriever, qa_pairs, k=3)
        results[size] = {
            "chunks": added,
            "precision": precision,
            "hit_rate": hit_rate,
            "per_query": per_query,
        }

        print(f"  Precision@3: {precision:.2%} | Hit@3: {hit_rate:.2%}")
        for q, p in per_query.items():
            status = "PASS" if p > 0 else "MISS"
            print(f"    [{status}] P@3={p:.2f} | {q[:50]}")

    print(f"\n{'='*60}")
    print("SUMMARY - Precision@3 by Chunk Size")
    print(f"{'='*60}")
    print(f"{'Chunk Size':<12} {'Chunks':<8} {'Precision@3':<14} {'Hit@3':<10}")
    print("-" * 46)
    for size in chunk_sizes:
        r = results[size]
        print(f"{size:<12} {r['chunks']:<8} {r['precision']:<14.2%} {r['hit_rate']:<10.2%}")

    best = max(chunk_sizes, key=lambda s: (results[s]["precision"], results[s]["hit_rate"]))
    print(f"\nBest chunk size: {best} (Precision@3 = {results[best]['precision']:.2%})")
    return results


if __name__ == "__main__":
    try:
        run_comparison()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
