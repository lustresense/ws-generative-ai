"""
Module 18 - Building AI Apps with Streamlit
Section 18.7 Exercise 4: RAG Chat with Usage Analytics Sidebar

Tracks real session query count, total tokens used, and average retrieval latency,
displaying live sidebar `st.metric` widgets and interactive Plotly breakdowns.
"""

from datetime import datetime, timedelta
from pathlib import Path
import random
import sys
import time
from typing import Any

import chromadb
import pandas as pd
import plotly.express as px
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_sync,
    get_gemini_embed_config,
    get_openai_config,
    make_gemini_embed_client,
    make_openai_client,
    module_data_dir,
    sanitize_error,
)

_, _, MODEL = get_openai_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-18") / "chroma_db")
COLLECTION_NAME = "rag_docs"


def init_analytics_state(state: dict[str, Any]) -> dict[str, Any]:
    """Initialize analytics counters in a session-like dict."""
    if "analytics" not in state:
        state["analytics"] = {
            "total_queries": 0,
            "total_tokens": 0,
            "retrieval_latencies_ms": [],
            "records": [],
        }
    return state["analytics"]


def record_query_analytics(
    analytics: dict[str, Any],
    query: str,
    model: str,
    retrieval_ms: float,
    generation_ms: float,
    tokens_in: int,
    tokens_out: int,
    chunks_retrieved: int,
) -> dict[str, Any]:
    """Record one RAG query into session analytics and return summary metrics."""
    total_tokens = int(tokens_in) + int(tokens_out)
    analytics["total_queries"] += 1
    analytics["total_tokens"] += total_tokens
    analytics["retrieval_latencies_ms"].append(float(retrieval_ms))
    analytics["records"].append(
        {
            "timestamp": datetime.now(),
            "query": query[:120],
            "model": model,
            "retrieval_time_ms": round(retrieval_ms, 2),
            "generation_time_ms": round(generation_ms, 2),
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "total_tokens": total_tokens,
            "chunks_retrieved": int(chunks_retrieved),
        }
    )
    return summarize_analytics(analytics)


def summarize_analytics(analytics: dict[str, Any]) -> dict[str, Any]:
    """Compute live query count, token total, and average retrieval latency."""
    latencies = analytics.get("retrieval_latencies_ms", [])
    avg_ret = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    return {
        "total_queries": int(analytics.get("total_queries", 0)),
        "total_tokens": int(analytics.get("total_tokens", 0)),
        "avg_retrieval_ms": avg_ret,
    }


def generate_mock_sample_df() -> pd.DataFrame:
    """Generate clearly-labeled MOCK sample data for chart preview only."""
    rng = random.Random(42)
    now = datetime.now()
    rows = []
    for i in range(40):
        ts = now - timedelta(hours=rng.randint(0, 72))
        t_in = rng.randint(120, 900)
        t_out = rng.randint(60, 450)
        rows.append(
            {
                "timestamp": ts,
                "query": f"[MOCK] Sample Query {i + 1}",
                "model": MODEL,
                "retrieval_time_ms": round(rng.uniform(25.0, 220.0), 1),
                "generation_time_ms": round(rng.uniform(400.0, 2500.0), 1),
                "tokens_in": t_in,
                "tokens_out": t_out,
                "total_tokens": t_in + t_out,
                "chunks_retrieved": rng.randint(1, 5),
            }
        )
    return pd.DataFrame(rows)


@st.cache_resource
def get_clients():
    return make_openai_client(), make_gemini_embed_client()


@st.cache_resource
def get_collection():
    chroma = chromadb.PersistentClient(path=CHROMA_PATH)
    return chroma.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def render_app() -> None:
    st.set_page_config(page_title="RAG Usage Analytics", page_icon="📈", layout="wide")

    oai_client, embed_client = get_clients()
    collection = get_collection()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "analytics_indexed_files" not in st.session_state:
        st.session_state.analytics_indexed_files = set()
    analytics = init_analytics_state(st.session_state)
    summary = summarize_analytics(analytics)

    with st.sidebar:
        st.header("📊 Live Session Analytics")
        st.metric("Total Queries", summary["total_queries"])
        st.metric("Total Tokens Used", f"{summary['total_tokens']:,}")
        st.metric("Avg Retrieval Latency", f"{summary['avg_retrieval_ms']:.1f} ms")

        st.divider()
        st.header("📚 Upload Docs (Optional)")
        uploaded = st.file_uploader(
            "Upload .txt / .md", type=["txt", "md"], accept_multiple_files=True
        )
        if uploaded:
            new_files = [
                f
                for f in uploaded
                if f.name not in st.session_state.analytics_indexed_files
            ]
            if new_files:
                try:
                    for file in new_files:
                        content = file.getvalue().decode("utf-8", errors="ignore")
                        chunks = [
                            content[i : i + 500]
                            for i in range(0, len(content), 400)
                            if content[i : i + 500].strip()
                        ]
                        if not chunks:
                            continue
                        embs = embed_texts_sync(chunks, client=embed_client)
                        collection.upsert(
                            ids=[f"{file.name}_{i}" for i in range(len(chunks))],
                            documents=chunks,
                            embeddings=embs,
                            metadatas=[
                                {"source": file.name, "chunk": i}
                                for i in range(len(chunks))
                            ],
                        )
                        st.session_state.analytics_indexed_files.add(file.name)
                    st.success(f"Indexed {len(new_files)} file(s)")
                    st.rerun()
                except Exception as e:
                    st.error(f"Indexing error: {sanitize_error(e)}")

        st.caption(f"Indexed chunks: {collection.count()} · Embeddings: `{EMBED_MODEL}`")
        if st.button("Reset Session Analytics"):
            st.session_state.messages = []
            st.session_state.pop("analytics", None)
            st.rerun()

    st.title("📈 RAG Chat & Live Usage Analytics")
    tab_chat, tab_charts = st.tabs(["💬 RAG Chat", "📊 Session Charts"])

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask a question..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            ret_start = time.perf_counter()
            contexts: list[str] = []
            try:
                count = collection.count()
                if count > 0:
                    q_emb = embed_texts_sync([prompt], client=embed_client)[0]
                    res = collection.query(
                        query_embeddings=[q_emb],
                        n_results=min(4, count),
                        include=["documents", "metadatas"],
                    )
                    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
                        contexts.append(
                            f"[Source: {meta.get('source', 'unknown')}] {doc}"
                        )
            except Exception as e:
                st.warning(f"Retrieval skipped: {sanitize_error(e)}")
            retrieval_ms = (time.perf_counter() - ret_start) * 1000

            context_block = "\n\n".join(contexts) if contexts else "No local documents indexed."
            sys_prompt = (
                "Answer concisely using the context when relevant.\n\n"
                f"Context:\n{context_block}"
            )

            with st.chat_message("assistant"):
                gen_start = time.perf_counter()
                try:
                    resp = oai_client.chat.completions.create(
                        model=MODEL,
                        messages=[{"role": "system", "content": sys_prompt}]
                        + [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages
                        ],
                        temperature=0.3,
                        max_tokens=512,
                    )
                    generation_ms = (time.perf_counter() - gen_start) * 1000
                    answer = resp.choices[0].message.content or ""
                    usage = getattr(resp, "usage", None)
                    t_in = int(getattr(usage, "prompt_tokens", 0) or max(1, len(prompt) // 4))
                    t_out = int(
                        getattr(usage, "completion_tokens", 0) or max(1, len(answer) // 4)
                    )
                    st.markdown(answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )
                    record_query_analytics(
                        analytics=analytics,
                        query=prompt,
                        model=MODEL,
                        retrieval_ms=retrieval_ms,
                        generation_ms=generation_ms,
                        tokens_in=t_in,
                        tokens_out=t_out,
                        chunks_retrieved=len(contexts),
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"Generation error: {sanitize_error(e)}")

    with tab_charts:
        use_mock_preview = st.checkbox(
            "Show [MOCK] sample dataset preview when session is empty", value=False
        )
        if analytics["records"]:
            df = pd.DataFrame(analytics["records"])
            st.caption("Showing live session telemetry.")
        elif use_mock_preview:
            df = generate_mock_sample_df()
            st.info("Showing **MOCK** sample data (not real user traffic).")
        else:
            df = pd.DataFrame()
            st.info("Send a message in the RAG Chat tab to populate live session metrics.")

        if not df.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig_lat = px.bar(
                    df,
                    x="timestamp",
                    y="retrieval_time_ms",
                    title="Retrieval Latency (ms)",
                )
                st.plotly_chart(fig_lat, width="stretch")
            with c2:
                fig_tok = px.bar(
                    df,
                    x="timestamp",
                    y=["tokens_in", "tokens_out"],
                    title="Token Usage per Query",
                )
                st.plotly_chart(fig_tok, width="stretch")
            st.dataframe(df, width="stretch")


if __name__ == "__main__":
    render_app()
