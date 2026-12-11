"""
Module 20 - Evaluation & Observability
Section 20.4: LLM-as-Judge Evaluation

Implements `EvalScore`, `judge`, `eval_faithfulness`, `eval_answer_relevance`,
`eval_hallucination`, `eval_conciseness`, `RAGEvalCase`, and `run_eval_suite`
matching Guide 20.4 while supporting both Anthropic (`ANTHROPIC_MODEL`) and
OpenAI (`OPENAI_MODEL`) via 9Router with `parse_json_lenient`.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Optional

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    extract_anthropic_text,
    get_anthropic_config,
    get_openai_config,
    is_anthropic_model,
    make_anthropic_client,
    make_openai_client,
    parse_json_lenient,
)

_, _, OPENAI_MODEL = get_openai_config()
_, _, JUDGE_MODEL = get_anthropic_config()


@dataclass
class EvalScore:
    score: float
    reasoning: str
    passed: bool


def judge(
    system: str,
    user: str,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> EvalScore:
    """Call the judge LLM and parse a structured `EvalScore`."""
    chosen_model = model or JUDGE_MODEL
    if is_anthropic_model(chosen_model):
        client = ant_client or make_anthropic_client()
        resp = client.messages.create(
            model=chosen_model,
            max_tokens=512,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        raw_text = extract_anthropic_text(resp)
    else:
        client = oai_client or make_openai_client()
        resp = client.chat.completions.create(
            model=chosen_model,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        raw_text = resp.choices[0].message.content or "{}"

    data = parse_json_lenient(raw_text)
    score = max(0.0, min(1.0, float(data.get("score", 0.0))))
    return EvalScore(
        score=score,
        reasoning=str(data.get("reasoning", "")),
        passed=score >= 0.7,
    )


def eval_faithfulness(
    answer: str,
    context: str,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system=(
            "Score whether the answer is fully grounded in the context.\n"
            "1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.\n"
            'Return JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        model=model,
        ant_client=ant_client,
        oai_client=oai_client,
    )


def eval_answer_relevance(
    question: str,
    answer: str,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system=(
            "Score how well the answer addresses the question.\n"
            "1.0 = completely and directly answers. 0.0 = irrelevant or evasive.\n"
            'Return JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Question: {question}\n\nAnswer: {answer}",
        model=model,
        ant_client=ant_client,
        oai_client=oai_client,
    )


def eval_hallucination(
    answer: str,
    context: str,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system=(
            "Check whether the answer introduces facts NOT present in the context.\n"
            "1.0 = no hallucination detected. 0.0 = clear hallucination found.\n"
            'Return JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}'
        ),
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        model=model,
        ant_client=ant_client,
        oai_client=oai_client,
    )


def eval_conciseness(
    question: str,
    answer: str,
    ideal_words: int = 100,
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=(
            "Score the answer's conciseness for the question.\n"
            f"Ideal length is around {ideal_words} words.\n"
            "1.0 = perfectly concise. 0.0 = extremely verbose or padded.\n"
            'Return JSON: {"score": float, "reasoning": "one sentence"}'
        ),
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
        model=model,
        ant_client=ant_client,
        oai_client=oai_client,
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(
        score=round(combined, 3),
        reasoning=llm_score.reasoning,
        passed=combined >= 0.7,
    )


@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str = ""


def run_eval_suite(
    cases: list[RAGEvalCase],
    model: Optional[str] = None,
    ant_client: Any = None,
    oai_client: Any = None,
) -> dict:
    """Evaluate faithfulness, answer relevance, and hallucination across cases."""
    results = []
    for case in cases:
        result = {
            "question": case.question,
            "faithfulness": eval_faithfulness(
                case.answer,
                case.context,
                model=model,
                ant_client=ant_client,
                oai_client=oai_client,
            ).score,
            "answer_relevance": eval_answer_relevance(
                case.question,
                case.answer,
                model=model,
                ant_client=ant_client,
                oai_client=oai_client,
            ).score,
            "hallucination": eval_hallucination(
                case.answer,
                case.context,
                model=model,
                ant_client=ant_client,
                oai_client=oai_client,
            ).score,
        }
        results.append(result)

    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    n = len(results)
    summary = {
        m: round(sum(r[m] for r in results) / n, 4) if n else 0.0
        for m in metrics
    }
    summary["n"] = n
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    sample_cases = [
        RAGEvalCase(
            question="What is RAG?",
            context="RAG (Retrieval-Augmented Generation) combines vector retrieval with LLM generation.",
            answer="RAG combines vector retrieval with LLM generation to ground responses.",
            ground_truth="RAG combines retrieval and generation.",
        )
    ]
    report = run_eval_suite(sample_cases)
    print(json.dumps(report, indent=2))
