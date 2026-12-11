"""Citation extraction and markdown formatting for Project 01."""

from __future__ import annotations

import re

from src.retriever import RetrievedChunk

CITATION_PATTERN = re.compile(r"\[Source\s*(\d+)\]")


def extract_cited_sources(
    answer: str,
    chunks: list[RetrievedChunk],
) -> list[dict]:
    """Parse [Source N] / [SourceN] markers and return unique cited source dicts."""
    cited_indices: list[int] = []
    for match in CITATION_PATTERN.finditer(answer):
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(chunks) and idx not in cited_indices:
            cited_indices.append(idx)

    return [
        {
            "number": idx + 1,
            "source": chunks[idx].source,
            "page": chunks[idx].page,
            "score": chunks[idx].score,
            "excerpt": (
                chunks[idx].text[:200]
                + ("..." if len(chunks[idx].text) > 200 else "")
            ),
        }
        for idx in cited_indices
    ]


def format_sources_for_display(cited: list[dict]) -> str:
    """Format cited sources as a readable markdown bullet list."""
    if not cited:
        return ""
    lines = ["\n\n**Sources used:**"]
    for c in cited:
        page_info = f", p.{c['page']}" if c.get("page") else ""
        lines.append(
            f"- **[Source {c['number']}]** {c['source']}{page_info} "
            f"(relevance: {c['score']:.2f})"
        )
    return "\n".join(lines)
