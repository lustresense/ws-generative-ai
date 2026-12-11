"""
Module 15 - RAG Fundamentals
Section 15.7: End-to-End RAG Pipeline

Defines `RAGPipeline` matching the Guide 1:1, routed via `common_phase4`
to the configured 9Router Anthropic (`ANTHROPIC_MODEL`) and OpenAI (`OPENAI_MODEL`)
endpoints.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_15_DIR,
    extract_anthropic_text,
    get_anthropic_client,
    get_anthropic_model,
    get_openai_client,
    is_anthropic_model,
    load_corpus_documents,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
_rec_mod = load_phase4_module("module-15/src/15_2b_recursive_chunking.py")
_sent_mod = load_phase4_module("module-15/src/15_2c_sentence_chunking.py")
_idx_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")
_ret_mod = load_phase4_module("module-15/src/15_4_retrieval_pipeline.py")
_prompt_mod = load_phase4_module("module-15/src/15_5_context_prompt_builder.py")
_rerank_mod = load_phase4_module("module-15/src/15_6_reranking.py")

Chunk = _fixed_mod.Chunk
fixed_char_chunk = _fixed_mod.fixed_char_chunk
recursive_split = _rec_mod.recursive_split
sentence_chunk = _sent_mod.sentence_chunk
RAGIndexer = _idx_mod.RAGIndexer
RAGRetriever = _ret_mod.RAGRetriever
RAGPromptBuilder = _prompt_mod.RAGPromptBuilder
retrieve_and_rerank = _rerank_mod.retrieve_and_rerank


class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
        answer_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k
        self._answer_fn = answer_fn

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)

        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str | None = None,
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question,
                k=self.final_k,
                metadata_filter=metadata_filter,
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        target_model = model or get_anthropic_model()
        if self._answer_fn is not None:
            answer = self._answer_fn(system, user)
        elif is_anthropic_model(target_model):
            anthropic_client = get_anthropic_client()
            response = anthropic_client.messages.create(
                model=target_model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            answer = extract_anthropic_text(response)
        else:
            openai_client = get_openai_client()
            response = openai_client.chat.completions.create(
                model=target_model,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            answer = (response.choices[0].message.content or "").strip()

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "contexts": [c.text for c in chunks],
            "chunks_used": len(chunks),
        }


def demo() -> None:
    print("=" * 60)
    print("MODULE 15.7 - END-TO-END RAG PIPELINE DEMO")
    print("=" * 60)

    db_dir = str(MODULE_15_DIR / "data" / "chroma_db")
    indexer = RAGIndexer(collection_name="corpus_rag", persist_dir=db_dir)
    retriever = RAGRetriever(indexer._collection)
    pipeline = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=False, final_k=3)

    if indexer.count == 0:
        docs = load_corpus_documents()
        pipeline.add_documents(
            texts=[t for _, t in docs],
            doc_ids=[doc_id for doc_id, _ in docs],
            strategy="recursive",
            chunk_size=400,
            overlap=50,
        )

    question = "What are the three stages of RAG?"
    result = pipeline.query(question)
    print(f"Question:    {result['question']}")
    print(f"Chunks used: {result['chunks_used']}")
    print(f"Sources:     {result['sources']}")
    print(f"Answer:\n{result['answer']}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires ChromaDB + API]: {e}")
