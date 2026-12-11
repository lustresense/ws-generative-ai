"""
Module 18 - Building AI Apps with Streamlit
Section 18.7 Exercise 1: Two-Model Comparison

Concurrent side-by-side comparison of OpenAI SDK (`cx/gpt-6-luna`) and
Anthropic SDK (`nvidia/nvidia/nemotron-3-ultra-550b-a55b`) using `asyncio.gather` in a thread.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
from typing import Any

import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    extract_anthropic_text,
    get_anthropic_config,
    get_openai_config,
    make_async_anthropic_client,
    make_async_openai_client,
    sanitize_error,
)

_, _, MODEL_A = get_openai_config()
_, _, MODEL_B = get_anthropic_config()


async def call_openai_model(
    prompt: str,
    client: Any = None,
    model: str = MODEL_A,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Call OpenAI SDK model and return text, latency, and token metrics."""
    oai = client or make_async_openai_client()
    owns_client = client is None
    start = time.perf_counter()
    try:
        resp = await oai.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=max_tokens,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        usage = getattr(resp, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens)
        )
        text = resp.choices[0].message.content if resp.choices else ""
        return {
            "model": model,
            "sdk": "openai",
            "response": text or "",
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "error": None,
        }
    except Exception as e:
        return {
            "model": model,
            "sdk": "openai",
            "response": "",
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "error": sanitize_error(e),
        }
    finally:
        if owns_client and hasattr(oai, "close"):
            await oai.close()


async def call_anthropic_model(
    prompt: str,
    client: Any = None,
    model: str = MODEL_B,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Call Anthropic SDK model (`max_tokens >= 512`, extract `text` blocks)."""
    ant = client or make_async_anthropic_client()
    owns_client = client is None
    effective_max_tokens = max(512, int(max_tokens))
    start = time.perf_counter()
    try:
        resp = await ant.messages.create(
            model=model,
            max_tokens=effective_max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        usage = getattr(resp, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        return {
            "model": model,
            "sdk": "anthropic",
            "response": extract_anthropic_text(resp),
            "latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "error": None,
        }
    except Exception as e:
        return {
            "model": model,
            "sdk": "anthropic",
            "response": "",
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "error": sanitize_error(e),
        }
    finally:
        if owns_client and hasattr(ant, "close"):
            await ant.close()


async def compare_models_async(
    prompt: str,
    oai_client: Any = None,
    ant_client: Any = None,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run OpenAI and Anthropic model calls concurrently with `asyncio.gather`."""
    res_a, res_b = await asyncio.gather(
        call_openai_model(prompt, client=oai_client, max_tokens=max_tokens),
        call_anthropic_model(prompt, client=ant_client, max_tokens=max_tokens),
    )
    return res_a, res_b


def run_comparison_in_thread(
    prompt: str,
    oai_client: Any = None,
    ant_client: Any = None,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute concurrent `asyncio.gather` comparison inside a worker thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            asyncio.run,
            compare_models_async(
                prompt,
                oai_client=oai_client,
                ant_client=ant_client,
                max_tokens=max_tokens,
            ),
        )
        return future.result()


def render_app() -> None:
    st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
    st.title("⚖️ Two-Model Comparison (Concurrent)")
    st.markdown(
        f"Compare **{MODEL_A}** (OpenAI SDK) vs **{MODEL_B}** (Anthropic SDK) concurrently via `asyncio.gather`."
    )

    prompt = st.text_area("Prompt", "Explain RAG in 3 concise bullet points.", height=100)
    max_tokens = st.number_input("Max Tokens", min_value=512, max_value=4096, value=768, step=64)

    if st.button("Compare Both Models Concurrently", type="primary") and prompt.strip():
        with st.spinner("Calling both models concurrently..."):
            res_a, res_b = run_comparison_in_thread(
                prompt.strip(), max_tokens=int(max_tokens)
            )
            st.session_state.comparison_results = (res_a, res_b)

    if "comparison_results" in st.session_state:
        res_a, res_b = st.session_state.comparison_results
        col1, col2 = st.columns(2)
        for col, res in ((col1, res_a), (col2, res_b)):
            with col:
                st.subheader(f"{res['model']} ({res['sdk'].upper()} SDK)")
                m1, m2, m3 = st.columns(3)
                m1.metric("Latency", f"{res['latency_ms']:.0f} ms")
                m2.metric("Input Tokens", res["input_tokens"])
                m3.metric("Output Tokens", res["output_tokens"])
                st.caption(f"Total tokens: {res['total_tokens']}")
                if res["error"]:
                    st.error(f"Error: {res['error']}")
                else:
                    st.markdown(res["response"])


if __name__ == "__main__":
    render_app()
