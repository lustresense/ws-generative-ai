"""Custom CrewAI BaseTool implementations for Project 03 — Content Studio."""

from __future__ import annotations

import json
import re
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class WordCountInput(BaseModel):
    """Input schema for WordCountTool."""

    text: str = Field(..., description="Text to analyse")


class WordCountTool(BaseTool):
    """Count words, sentences, paragraphs, and estimated reading time."""

    name: str = "Word and Readability Analyser"
    description: str = (
        "Count words, sentences, and estimate reading time for a piece of text."
    )
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        stripped = text.strip()
        words = len(stripped.split()) if stripped else 0
        sentences = max(1, len(re.findall(r"[.!?]+", stripped))) if stripped else 0
        paragraphs = (
            len([p for p in stripped.split("\n\n") if p.strip()]) if stripped else 0
        )
        avg_words_per_sentence = round(words / sentences, 1) if sentences else 0.0
        read_time_min = round(words / 200, 1)
        return json.dumps(
            {
                "word_count": words,
                "sentence_count": sentences,
                "paragraph_count": paragraphs,
                "avg_words_per_sentence": avg_words_per_sentence,
                "estimated_read_time_min": read_time_min,
                "assessment": (
                    "good" if 15 <= avg_words_per_sentence <= 25 else "needs adjustment"
                ),
            }
        )


class SEOAnalyserInput(BaseModel):
    """Input schema for SEOAnalyserTool."""

    text: str = Field(..., description="Article content to analyse")
    primary_keyword: str = Field(..., description="Primary target keyword or phrase")


class SEOAnalyserTool(BaseTool):
    """Analyse keyword density, markdown heading structure, and SEO readiness."""

    name: str = "SEO Keyword Analyser"
    description: str = (
        "Analyse keyword density, heading structure, and SEO readiness of content."
    )
    args_schema: Type[BaseModel] = SEOAnalyserInput

    def _run(self, text: str, primary_keyword: str) -> str:
        words = text.lower().split()
        kw = primary_keyword.strip().lower()
        kw_count = (
            len(re.findall(re.escape(kw), text.lower())) if kw else 0
        )
        density = round(kw_count / max(len(words), 1) * 100, 2)

        h1_count = len(re.findall(r"^#\s", text, re.MULTILINE))
        h2_count = len(re.findall(r"^##\s", text, re.MULTILINE))
        h3_count = len(re.findall(r"^###\s", text, re.MULTILINE))

        has_intro = len([p for p in text.split("\n\n") if p.strip()]) >= 2
        has_bullets = bool(re.search(r"^[-*]\s", text, re.MULTILINE))
        has_numbered = bool(re.search(r"^\d+\.\s", text, re.MULTILINE))

        score = 0
        score += 25 if 0.5 <= density <= 3.0 else 0
        score += 20 if h1_count == 1 else 0
        score += 20 if h2_count >= 2 else (10 if h2_count >= 1 else 0)
        score += 15 if has_intro else 0
        score += 10 if (has_bullets or has_numbered) else 0
        score += 10 if len(words) >= 500 else 5

        return json.dumps(
            {
                "primary_keyword": primary_keyword,
                "occurrences": kw_count,
                "keyword_density_pct": density,
                "h1_count": h1_count,
                "h2_count": h2_count,
                "h3_count": h3_count,
                "has_lists": has_bullets or has_numbered,
                "word_count": len(words),
                "seo_score_out_of_100": score,
                "recommendation": (
                    "publish-ready" if score >= 70 else "needs improvement"
                ),
            }
        )


class ResearchSummaryInput(BaseModel):
    """Input schema for ResearchSummaryTool."""

    topic: str = Field(..., description="Topic to research")
    audience: str = Field(..., description="Target audience for the content")


class ResearchSummaryTool(BaseTool):
    """
    MOCK research tool returning structured topic talking points.
    Replace with a live web search API (Brave, Serper, Tavily) for production.
    """

    name: str = "Research Topic Summariser"
    description: str = (
        "MOCK research tool: gather simulated key facts, statistics, and talking "
        "points about a topic for content creation."
    )
    args_schema: Type[BaseModel] = ResearchSummaryInput

    def _run(self, topic: str, audience: str) -> str:
        """Return simulated research brief data explicitly tagged as MOCK."""
        return json.dumps(
            {
                "mock": True,
                "source": "MOCK",
                "note": (
                    "MOCK research output. Replace with a real search API "
                    "(Brave, Serper, Tavily) for production use."
                ),
                "topic": topic,
                "audience": audience,
                "key_facts": [
                    f"{topic} is a rapidly evolving area with significant practical applications.",
                    f"Surveys show growing adoption of {topic} across enterprise and startup teams.",
                    "Common challenges include integration complexity and measuring ROI.",
                    "Best practices emphasise iterative development and continuous evaluation.",
                ],
                "statistics": [
                    "78% of organisations report productivity gains from AI implementations (MOCK benchmark)",
                    "Typical time-to-value for focused AI workflows: 6-18 months depending on scope",
                    "Top barrier: data quality and governance (cited by 64% of practitioners)",
                ],
                "recommended_angle": (
                    f"Practical guide for {audience} implementing {topic} — "
                    "focus on actionable steps over theory."
                ),
                "competitor_gaps": (
                    "Most existing content is either too theoretical or vendor-specific. "
                    "Opportunity for a balanced, practitioner-focused guide."
                ),
            }
        )
