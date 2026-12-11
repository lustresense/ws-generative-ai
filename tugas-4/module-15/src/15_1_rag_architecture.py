"""
Module 15 - RAG Fundamentals
Section 15.1: The Full RAG Architecture

RAG has three distinct stages:
1. INDEXING (offline):   Raw documents -> Chunk -> Embed -> Store in vector database
2. RETRIEVAL (online):   Query -> Embed query -> Search -> Rerank -> Select top-k
3. GENERATION (online):  [System + Retrieved context + Query] -> LLM -> Answer

This script demonstrates the 3-stage architecture and the 4 common failure modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


RAG_ARCHITECTURE_DIAGRAM = """
+--------------------------------------------------------------+
|                     INDEXING (offline)                       |
|  Raw documents -> Chunk -> Embed -> Store in vector database |
+--------------------------------------------------------------+
                               |
                               v
+--------------------------------------------------------------+
|                     RETRIEVAL (online)                       |
|  Query -> Embed query -> Search -> Rerank -> Select top-k    |
+--------------------------------------------------------------+
                               |
                               v
+--------------------------------------------------------------+
|                    GENERATION (online)                       |
|  [System + Retrieved context + Query] -> LLM -> Answer       |
+--------------------------------------------------------------+
"""


@dataclass(frozen=True)
class RAGFailureMode:
    stage: str
    name: str
    symptom: str
    root_cause: str
    mitigation: str


FAILURE_MODES: List[RAGFailureMode] = [
    RAGFailureMode(
        stage="Retrieval",
        name="Retrieval failure",
        symptom="The right document is not returned in top-k results.",
        root_cause="Wrong chunk size, poor embedding model, or missing metadata filter.",
        mitigation="Tune chunk size/overlap, add metadata pre-filtering, and use hybrid/reranking.",
    ),
    RAGFailureMode(
        stage="Retrieval -> Generation",
        name="Context too long",
        symptom="Retrieved chunks overflow the context window or dilute key facts.",
        root_cause="Setting k too large without a character/token budget or reranker.",
        mitigation="Enforce max_context_chars budget (RAGPromptBuilder) and rerank top-k.",
    ),
    RAGFailureMode(
        stage="Generation",
        name="Hallucination",
        symptom="The LLM ignores the retrieved context and answers from training weights.",
        root_cause="Weak system prompt grounding or missing abstention instruction.",
        mitigation="Require context-only answers, citations, and explicit 'I don't know' fallback.",
    ),
    RAGFailureMode(
        stage="Indexing",
        name="Stale index",
        symptom="Answers cite outdated policies or miss newly added documents.",
        root_cause="Vector store was not updated or old chunks were not deleted on doc updates.",
        mitigation="Deduplicate by doc_id and call delete_document(doc_id) before re-indexing.",
    ),
]


def print_architecture_overview() -> None:
    """Print the 3-stage RAG architecture diagram."""
    print("=" * 64)
    print("MODULE 15.1 - THE FULL RAG ARCHITECTURE")
    print("=" * 64)
    print(RAG_ARCHITECTURE_DIAGRAM.strip("\n"))


def demonstrate_failure_modes() -> List[RAGFailureMode]:
    """Print and return the four most common RAG failure modes."""
    print("\n--- Common RAG Failure Modes ---")
    for i, mode in enumerate(FAILURE_MODES, start=1):
        print(f"\n[{i}] {mode.name} (Stage: {mode.stage})")
        print(f"    Symptom:    {mode.symptom}")
        print(f"    Root cause: {mode.root_cause}")
        print(f"    Mitigation: {mode.mitigation}")
    return FAILURE_MODES


def demo() -> None:
    print_architecture_overview()
    demonstrate_failure_modes()


if __name__ == "__main__":
    demo()
