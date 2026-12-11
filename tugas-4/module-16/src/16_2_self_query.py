"""
Module 16 - Advanced RAG Patterns
Section 16.2: Self-Query Retrieval

Defines `MetadataFilter`, `ParsedQuery`, `self_query_parse`, and
`apply_filters_to_chroma` matching the Guide 1:1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    chat_completion,
    get_openai_model,
    load_phase4_env,
    parse_json_response,
)

load_phase4_env()


class MetadataFilter(BaseModel):
    field: str = Field(description="Metadata field name to filter on")
    operator: str = Field(description="Comparison operator: eq, ne, gt, gte, lt, lte, in")
    value: Any = Field(description="Value to compare against")


class ParsedQuery(BaseModel):
    semantic_query: str = Field(description="The core semantic search query, stripped of filter conditions")
    filters: list[MetadataFilter] = Field(
        default_factory=list,
        description="Metadata filters to apply before semantic search",
    )
    explanation: str = Field(
        default="",
        description="Brief explanation of what was extracted",
    )


def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
    model: str | None = None,
    parse_fn: Optional[Callable[[str, dict[str, str]], dict[str, Any]]] = None,
) -> ParsedQuery:
    """
    Parse a natural language query into a semantic query + metadata filters.

    Args:
        natural_language_query: The user's raw query
        available_metadata_fields: Dict of {field_name: description}
    """
    if parse_fn is not None:
        data = parse_fn(natural_language_query, available_metadata_fields)
        return ParsedQuery(**data)

    fields_desc = "\n".join(
        f"  - {name}: {desc}" for name, desc in available_metadata_fields.items()
    )
    system_prompt = f"""You parse natural language queries into structured search queries.
Extract the core semantic intent and any metadata filters.

Available metadata fields:
{fields_desc}

Return JSON matching this schema:
{{
  "semantic_query": "string - the core topic to search for",
  "filters": [
    {{"field": "field_name", "operator": "eq|ne|gt|gte|lt|lte|in", "value": <value>}}
  ],
  "explanation": "string - what you extracted"
}}"""

    raw = chat_completion(
        prompt=natural_language_query,
        system=system_prompt,
        model=model or get_openai_model(),
        temperature=0.0,
        max_tokens=512,
        json_mode=True,
    )
    data = parse_json_response(raw)
    return ParsedQuery(**data)


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    """Convert ParsedQuery filters to ChromaDB where clause."""
    if not filters:
        return None

    op_map = {
        "eq": "$eq",
        "ne": "$ne",
        "gt": "$gt",
        "gte": "$gte",
        "lt": "$lt",
        "lte": "$lte",
        "in": "$in",
    }

    if len(filters) == 1:
        f = filters[0]
        op = op_map.get(f.operator.lower(), f.operator if f.operator.startswith("$") else "$eq")
        return {f.field: {op: f.value}}

    return {
        "$and": [
            {
                f.field: {
                    op_map.get(f.operator.lower(), f.operator if f.operator.startswith("$") else "$eq"): f.value
                }
            }
            for f in filters
        ]
    }


METADATA_FIELDS = {
    "category": "Document category: tutorial, reference, case_study, benchmark",
    "year": "Publication year as integer (e.g. 2024)",
    "language": "Programming language: python, javascript, rust, etc.",
    "difficulty": "Content difficulty: beginner, intermediate, advanced",
}


def demo() -> None:
    print("=" * 60)
    print("MODULE 16.2 - SELF-QUERY RETRIEVAL DEMO")
    print("=" * 60)

    queries = [
        "Find Python tutorials about RAG from 2024",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner-friendly introduction to vector databases",
    ]

    for query in queries:
        parsed = self_query_parse(query, METADATA_FIELDS)
        chroma_filter = apply_filters_to_chroma(parsed.filters)
        print(f"Query:         {query}")
        print(f"Semantic:      {parsed.semantic_query}")
        print(f"Chroma filter: {chroma_filter}")
        print(f"Explanation:   {parsed.explanation}\n")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
