"""
Module 18 - Building AI Apps with Streamlit
Section 18.5: Performance Patterns

Demonstrates `@st.cache_resource` (`get_clients`, `get_vector_store`),
`@st.cache_data(ttl=3600)` (`load_benchmark_results`), and progress UI
(`index_with_progress` using `st.progress` and `st.status`).
"""

import json
from pathlib import Path
import sys
import time
from typing import Any

import chromadb
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_sync,
    ensure_parent_dir,
    get_anthropic_config,
    get_gemini_embed_config,
    get_openai_config,
    make_anthropic_client,
    make_gemini_embed_client,
    make_openai_client,
    module_data_dir,
    sanitize_error,
)

_, _, OPENAI_MODEL = get_openai_config()
_, _, ANTHROPIC_MODEL = get_anthropic_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
DEFAULT_CHROMA_DIR = str(module_data_dir("module-18") / "chroma_db")
DEFAULT_BENCHMARK_PATH = str(module_data_dir("module-18") / "benchmark_sample.json")


@st.cache_resource
def get_clients():
    """Return cached `(anthropic_client, gemini_embed_client)`."""
    return make_anthropic_client(), make_gemini_embed_client()


@st.cache_resource
def get_openai_client():
    """Return cached 9Router OpenAI SDK client."""
    return make_openai_client()


@st.cache_resource
def get_vector_store(persist_dir: str = DEFAULT_CHROMA_DIR):
    """Create and cache persistent ChromaDB collection (Guide 18.5)."""
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(
        "docs", metadata={"hnsw:space": "cosine"}
    )


@st.cache_data(ttl=3600)
def load_benchmark_results(filepath: str) -> list[dict]:
    """Load serializable benchmark JSON results with 1-hour TTL cache (Guide 18.5)."""
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def _ensure_sample_benchmark(filepath: str) -> str:
    path = Path(filepath)
    if not path.exists():
        ensure_parent_dir(path)
        sample = [
            {
                "label": "MOCK_SAMPLE_1",
                "model": OPENAI_MODEL,
                "latency_ms": 420.5,
                "tokens": 180,
            },
            {
                "label": "MOCK_SAMPLE_2",
                "model": ANTHROPIC_MODEL,
                "latency_ms": 610.2,
                "tokens": 215,
            },
        ]
        path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    return str(path)


def index_with_progress(
    texts: list[str],
    filenames: list[str],
    collection: Any = None,
    embed_client: Any = None,
    embed_live: bool = False,
) -> int:
    """Index documents while updating `st.progress` and `st.status` (Guide 18.5)."""
    if not texts or not filenames:
        return 0
    total = min(len(texts), len(filenames))
    progress = st.progress(0, text="Indexing documents...")
    indexed = 0

    with st.status("Indexing documents...", expanded=True) as status_box:
        for i, (text, name) in enumerate(zip(texts[:total], filenames[:total])):
            status_box.write(f"Processing {name}...")
            if embed_live and collection is not None and embed_client is not None:
                chunks = [text[j : j + 500] for j in range(0, len(text), 450) if text[j : j + 500].strip()]
                if chunks:
                    embs = embed_texts_sync(chunks, client=embed_client)
                    collection.upsert(
                        ids=[f"{name}_{j}" for j in range(len(chunks))],
                        documents=chunks,
                        embeddings=embs,
                        metadatas=[{"filename": name, "chunk": j} for j in range(len(chunks))],
                    )
            else:
                time.sleep(0.05)
            indexed += 1
            progress.progress(
                (i + 1) / total,
                text=f"Indexed {i + 1}/{total}",
            )
        status_box.update(
            label=f"Indexed {indexed} documents.",
            state="complete",
            expanded=False,
        )

    progress.empty()
    st.success(f"Indexed {indexed} documents.")
    return indexed


def render_app() -> None:
    st.set_page_config(page_title="Performance Patterns", page_icon="🚀", layout="wide")
    st.title("🚀 Performance Patterns (@st.cache_resource & @st.cache_data)")

    ant_client, embed_client = get_clients()
    collection = get_vector_store()

    st.header("1. @st.cache_resource (Clients & Vector Store)")
    st.write(
        f"Anthropic Client ID: `{id(ant_client)}` · Embed Client ID: `{id(embed_client)}` "
        f"· Vector Store Chunks: `{collection.count()}` (persists across reruns)"
    )

    st.header("2. @st.cache_data(ttl=3600) (`load_benchmark_results`)")
    if st.button("Load Sample Benchmark JSON (cached)"):
        try:
            path = _ensure_sample_benchmark(DEFAULT_BENCHMARK_PATH)
            start = time.perf_counter()
            rows = load_benchmark_results(path)
            elapsed_ms = (time.perf_counter() - start) * 1000
            st.caption(f"Loaded {len(rows)} sample records in {elapsed_ms:.2f} ms (labeled MOCK_SAMPLE)")
            st.json(rows)
        except Exception as e:
            st.error(f"Load failed: {sanitize_error(e)}")

    st.header("3. Progress Indicators (`index_with_progress`)")
    use_live_embed = st.checkbox(
        f"Also compute live Gemini `{EMBED_MODEL}` embeddings into ChromaDB",
        value=False,
    )
    if st.button("Run Indexing Progress Demo"):
        sample_texts = [
            "Retrieval-Augmented Generation grounds LLM answers in retrieved evidence.",
            "Streamlit @st.cache_resource prevents recreating API clients on every rerun.",
            "Streamlit @st.cache_data caches serializable outputs across reruns.",
        ]
        sample_names = ["rag_intro.md", "cache_resource.md", "cache_data.md"]
        try:
            index_with_progress(
                sample_texts,
                sample_names,
                collection=collection if use_live_embed else None,
                embed_client=embed_client if use_live_embed else None,
                embed_live=use_live_embed,
            )
        except Exception as e:
            st.error(f"Indexing demo failed: {sanitize_error(e)}")

    st.header("4. Cache Controls")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear All Caches"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Caches cleared!")
    with col2:
        if st.button("Rerun App"):
            st.rerun()


if __name__ == "__main__":
    render_app()
