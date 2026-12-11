"""
Module 16 - Advanced RAG Patterns
Exercise 3: RRF over BM25 + Dense + HyDE vs Individual Precision@3

Uses `HybridDocument` & `HybridSearchEngine` (`16_4_hybrid_search.py`),
`RAGRetriever` (`15_4_retrieval_pipeline.py`), `embed_texts` (`15_3_embedding_indexing.py`),
`hyde_retrieve` (`16_1_hyde.py`), and `RankedResult` / `reciprocal_rank_fusion` (`16_3_rrf.py`).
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

_idx_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_ret_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_hyde_mod = load_phase4_module("module-16/src/16_1_hyde.py")
_rrf_mod = load_phase4_module("module-16/src/16_3_rrf.py")
_hybrid_mod = load_phase4_module("module-16/src/16_4_hybrid_search.py")

embed_texts = _idx_mod.embed_texts
RetrievedChunk = _ret_mod.RetrievedChunk
hyde_retrieve = _hyde_mod.hyde_retrieve
RankedResult = _rrf_mod.RankedResult
reciprocal_rank_fusion = _rrf_mod.reciprocal_rank_fusion
HybridDocument = _hybrid_mod.HybridDocument
HybridSearchEngine = _hybrid_mod.HybridSearchEngine


@dataclass
class QAPair:
    question: str
    relevant_sources: List[str]


def get_qa_pairs() -> List[QAPair]:
    return [QAPair(item["question"], item["relevant_sources"]) for item in load_qa_pairs()]


def compute_precision_at_k(
    doc_ids: List[str],
    relevant_sources: List[str],
    k: int = 3,
) -> float:
    top = doc_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant_sources)
    return hits / len(top)


def build_hybrid_engines(retriever) -> tuple[HybridSearchEngine, HybridSearchEngine, dict[str, str]]:
    """Load chunks from ChromaDB into pure-BM25 (alpha=0.0) and Hybrid (alpha=0.5) engines."""
    stored = retriever._collection.get(include=["documents", "metadatas", "embeddings"])
    docs_texts = stored.get("documents") or []
    metas = stored.get("metadatas") or []
    embeddings = stored.get("embeddings")
    if embeddings is None:
        embeddings = embed_texts(docs_texts)

    hybrid_docs: List[HybridDocument] = []
    id_to_doc: dict[str, str] = {}

    for text, meta, emb in zip(docs_texts, metas, embeddings):
        meta = meta or {}
        doc_id = str(meta.get("doc_id") or meta.get("source") or "")
        chunk_idx = int(meta.get("chunk_index", 0) or 0)
        rid = f"{doc_id}_chunk_{chunk_idx}"
        id_to_doc[rid] = doc_id
        hybrid_docs.append(
            HybridDocument(
                id=rid,
                text=text,
                embedding=list(emb),
                metadata={"doc_id": doc_id, "chunk_index": chunk_idx, **meta},
            )
        )

    bm25_engine = HybridSearchEngine(alpha=0.0)
    bm25_engine.add_documents(hybrid_docs)

    hybrid_engine = HybridSearchEngine(alpha=0.5)
    hybrid_engine.add_documents(hybrid_docs)
    return bm25_engine, hybrid_engine, id_to_doc


def run_comparison():
    print("=" * 60)
    print("EXERCISE 3 - HYBRID BM25+DENSE+HYDE RRF vs INDIVIDUAL")
    print("=" * 60)

    qa_pairs = get_qa_pairs()
    retriever = ensure_corpus_collection()
    bm25_engine, hybrid_engine, id_to_doc = build_hybrid_engines(retriever)

    results = {
        "bm25": [],
        "dense": [],
        "hyde": [],
        "hybrid_alpha_0.5": [],
        "rrf_all": [],
    }

    for qa in qa_pairs:
        print(f"\nQuery: {qa.question}")
        q_emb = embed_texts([qa.question])[0]

        # (a) BM25 via HybridSearchEngine(alpha=0.0)
        bm25_hits = bm25_engine.search(qa.question, q_emb, k=10)
        bm25_doc_ids = [d.metadata["doc_id"] for d, _ in bm25_hits]
        bm25_ranked = [RankedResult(id=d.id, text=d.text, score=s) for d, s in bm25_hits]
        bm25_p = compute_precision_at_k(bm25_doc_ids, qa.relevant_sources, 3)
        results["bm25"].append(bm25_p)

        # (b) Dense via RAGRetriever
        dense_hits = retriever.retrieve(qa.question, k=10)
        dense_doc_ids = [c.doc_id for c in dense_hits]
        dense_ranked = [
            RankedResult(id=f"{c.doc_id}_chunk_{c.chunk_index}", text=c.text, score=c.score)
            for c in dense_hits
        ]
        dense_p = compute_precision_at_k(dense_doc_ids, qa.relevant_sources, 3)
        results["dense"].append(dense_p)

        # (c) HyDE via hyde_retrieve
        hyde_hits = hyde_retrieve(qa.question, retriever, k=10, use_both=True)
        hyde_doc_ids = [c.doc_id for c in hyde_hits]
        hyde_ranked = [
            RankedResult(id=f"{c.doc_id}_chunk_{c.chunk_index}", text=c.text, score=c.score)
            for c in hyde_hits
        ]
        hyde_p = compute_precision_at_k(hyde_doc_ids, qa.relevant_sources, 3)
        results["hyde"].append(hyde_p)

        # Hybrid (alpha=0.5)
        hybrid_hits = hybrid_engine.search(qa.question, q_emb, k=10)
        hybrid_p = compute_precision_at_k(
            [d.metadata["doc_id"] for d, _ in hybrid_hits],
            qa.relevant_sources,
            3,
        )
        results["hybrid_alpha_0.5"].append(hybrid_p)

        # RRF fusion of BM25 + Dense + HyDE
        rrf_merged = reciprocal_rank_fusion([bm25_ranked, dense_ranked, hyde_ranked], k=60, top_n=10)
        rrf_doc_ids = [id_to_doc.get(r.id, r.id.split("_chunk_")[0]) for r in rrf_merged]
        rrf_p = compute_precision_at_k(rrf_doc_ids, qa.relevant_sources, 3)
        results["rrf_all"].append(rrf_p)

        print(f"  BM25:        P@3={bm25_p:.2f}")
        print(f"  Dense:       P@3={dense_p:.2f}")
        print(f"  HyDE:        P@3={hyde_p:.2f}")
        print(f"  Hybrid(0.5): P@3={hybrid_p:.2f}")
        print(f"  RRF(all):    P@3={rrf_p:.2f}")

    print(f"\n{'='*60}")
    print("SUMMARY - Average Precision@3")
    print(f"{'='*60}")
    for method, scores in results.items():
        avg = sum(scores) / len(scores) if scores else 0.0
        print(f"  {method:<20}: {avg:.2%}")
    return results


if __name__ == "__main__":
    try:
        run_comparison()
    except Exception as e:
        print(f"[SKIPPED - requires indexed data + API]: {e}")
