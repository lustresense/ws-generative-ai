"""CrewAI 4-agent sequential content pipeline for Project 03."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv

from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

DEFAULT_OPENAI_MODEL = "cx/gpt-6-luna"
DEFAULT_NINEROUTER_URL = "https://9router.momominum.tech/v1"


@dataclass
class ContentBrief:
    """Parameters defining a multi-agent content generation request."""

    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str


def get_default_openai_model() -> str:
    """Return the configured OpenAI-compatible model for CrewAI."""
    return os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)


def build_crewai_llm(model: Optional[str] = None) -> LLM:
    """Create a CrewAI LLM prefixed with openai/ pointing at 9Router."""
    raw_model = model or get_default_openai_model()
    llm_model = raw_model if raw_model.startswith("openai/") else f"openai/{raw_model}"
    return LLM(
        model=llm_model,
        base_url=os.environ.get("NINEROUTER_BASE_URL", DEFAULT_NINEROUTER_URL),
        api_key=os.environ["NINEROUTER_API_KEY"],
        temperature=0.2,
    )


def build_crew(brief: ContentBrief, model: Optional[str] = None) -> Crew:
    """Assemble a 4-agent sequential CrewAI pipeline for a given content brief."""
    llm = build_crewai_llm(model=model)

    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    researcher = Agent(
        role="Senior Content Researcher",
        goal=(
            f"Research '{brief.topic}' thoroughly for a {brief.audience} audience "
            "and produce a structured research brief."
        ),
        backstory=(
            "You are a meticulous researcher with a talent for finding relevant facts, "
            "statistics, and practical angles tailored to specific reader expectations."
        ),
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=(
            f"Write a {brief.target_words}-word {brief.tone} article about "
            f"'{brief.topic}' for {brief.audience}."
        ),
        backstory=(
            "You are an experienced technical writer who transforms research briefs "
            "into engaging, structured markdown articles hitting word count targets."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal=(
            "Edit the article for clarity, accuracy, flow, and audience fit. "
            "Produce a polished draft."
        ),
        backstory=(
            "You are a sharp editor who tightens prose, closes logical gaps, "
            "and preserves the author's voice while eliminating repetition."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=(
            f"Optimise the article for search engines targeting the keyword "
            f"'{brief.primary_keyword}'."
        ),
        backstory=(
            "You improve content discoverability through strong H1/H2 structure, "
            "natural keyword placement, and concise meta descriptions without stuffing."
        ),
        llm=llm,
        tools=[seo_tool, word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    research_task = Task(
        description=(
            f'Research the topic: "{brief.topic}"\n\n'
            f"Target audience: {brief.audience}\n"
            f"Primary keyword: {brief.primary_keyword}\n\n"
            "Use the Research Topic Summariser tool, then expand on its output with "
            "your own analysis. Produce a structured research brief including core "
            "concepts, key statistics, common misconceptions, practical angles, and "
            "a recommended outline with 4-6 H2 sections."
        ),
        expected_output=(
            "A comprehensive research brief in markdown format with an executive "
            "summary, core concepts, data points, and a 4-6 section H2 outline."
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Write a complete article based on the research brief provided.\n\n"
            f"Topic: {brief.topic}\n"
            f"Audience: {brief.audience}\n"
            f"Tone: {brief.tone}\n"
            f"Target word count: {brief.target_words} words (+/-10%)\n"
            f"Primary keyword: {brief.primary_keyword}\n\n"
            "Requirements: follow the recommended outline, include an H1 title, "
            "H2/H3 sections, at least 2 practical examples, a clear conclusion, and "
            "verify word count using the Word and Readability Analyser tool."
        ),
        expected_output=(
            f"A complete, well-structured article of ~{brief.target_words} words in markdown."
        ),
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            "Edit the article for publication quality. Improve opening hook, flow, "
            "clarity, factual grounding, conciseness, and consistent formatting. "
            "Use the Word and Readability Analyser tool to verify readability metrics."
        ),
        expected_output=(
            "The polished, edited article in markdown format plus a brief 3-5 bullet "
            "editor's note summarising key improvements."
        ),
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=(
            "Optimise the edited article for SEO.\n\n"
            f'Primary keyword: "{brief.primary_keyword}"\n\n'
            "Tasks:\n"
            "1. Run the SEO Keyword Analyser tool on the article.\n"
            "2. Ensure the H1 includes the primary keyword naturally.\n"
            "3. Ensure the keyword appears within the first 100 words.\n"
            "4. Add 2-3 semantic keyword variations naturally.\n"
            "5. Suggest a 150-160 character meta description.\n"
            "6. Add a Key Takeaways section near the top if missing.\n"
            "7. Append the final SEO score report and remaining suggestions."
        ),
        expected_output=(
            "The SEO-optimised article in markdown format followed by a suggested "
            "meta description and SEO analysis report."
        ),
        agent=seo_specialist,
        context=[editing_task],
    )

    return Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )
