"""Streamlit UI for Project 01 — AI Research Assistant."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

from src.citations import extract_cited_sources, format_sources_for_display
from src.generator import get_default_model, stream_answer
from src.indexer import ResearchIndex
from src.retriever import Retriever

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_index() -> ResearchIndex:
    """Create and cache the persistent ResearchIndex."""
    return ResearchIndex(persist_dir=PROJECT_ROOT / "data" / "chroma_db")


@st.cache_resource
def get_retriever(_index: ResearchIndex) -> Retriever:
    """Create and cache the Retriever bound to the ResearchIndex."""
    return Retriever(_index)


index = get_index()
retriever = get_retriever(index)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "source_filter" not in st.session_state:
    st.session_state.source_filter = []

default_model = get_default_model()
model_options = list(
    dict.fromkeys(
        [
            default_model,
            os.environ.get("ANTHROPIC_MODEL", "nvidia/nvidia/nemotron-3-ultra-550b-a55b"),
        ]
    )
)

with st.sidebar:
    st.title("🔬 Research Assistant")
    st.caption("Upload documents, ask questions, get cited answers.")

    st.subheader("Upload Documents")
    uploaded = st.file_uploader(
        "PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Documents are chunked, embedded, and stored persistently.",
    )

    if uploaded:
        for file in uploaded:
            if not index.is_indexed(file.name):
                with st.spinner(f"Indexing {file.name}…"):
                    suffix = Path(file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file.read())
                        tmp_path = tmp.name
                    try:
                        n = index.add_file(tmp_path, source_name=file.name)
                        if n > 0:
                            st.success(f"✓ {file.name}: {n} chunks indexed")
                        else:
                            st.warning(f"No extractable text found in {file.name}.")
                    except Exception as e:
                        st.error(f"Failed to index {file.name}: {e}")
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
            else:
                st.info(f"Already indexed: {file.name}")

    sample_files = sorted(
        p
        for p in (PROJECT_ROOT / "data").glob("*")
        if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf")
    )
    if sample_files and st.button("Load sample research docs"):
        for sample_path in sample_files:
            if not index.is_indexed(sample_path.name):
                try:
                    n = index.add_file(sample_path, source_name=sample_path.name)
                    st.success(f"✓ {sample_path.name}: {n} chunks indexed")
                except Exception as e:
                    st.error(f"Failed to index {sample_path.name}: {e}")
        st.rerun()

    indexed_sources = index.indexed_sources()
    if indexed_sources:
        st.subheader("Indexed Documents")
        for src in indexed_sources:
            col1, col2 = st.columns([4, 1])
            col1.caption(f"📄 {src}")
            if col2.button("✕", key=f"del_{src}", help=f"Remove {src}"):
                n = index.remove_file(src)
                st.success(f"Removed {n} chunks for {src}")
                st.rerun()

        st.subheader("Filter Sources")
        st.session_state.source_filter = st.multiselect(
            "Search only these documents",
            options=indexed_sources,
            default=[s for s in st.session_state.source_filter if s in indexed_sources],
            help="Leave empty to search all documents.",
        )

    st.divider()
    with st.expander("Settings"):
        model = st.selectbox("Model", model_options)
        k = st.slider("Chunks to retrieve", 3, 10, 6)
        min_score = st.slider("Min relevance score", 0.1, 0.9, 0.25, step=0.05)
        show_chunks = st.checkbox("Show retrieved chunks", value=False)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, step=0.05)

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

st.title("AI Research Assistant")

if not indexed_sources:
    st.info("👈 Upload one or more documents in the sidebar to get started.")
else:
    st.caption(
        f"Searching across **{len(indexed_sources)}** document(s) · "
        f"{index.total_chunks:,} total chunks"
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input(
    "Ask a research question…",
    disabled=not indexed_sources,
):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    source_filter = st.session_state.source_filter or None
    chunks = retriever.retrieve(
        question,
        k=k,
        source_filter=source_filter,
        min_score=min_score,
    )

    if show_chunks and chunks:
        with st.expander(f"🔍 Retrieved {len(chunks)} chunk(s)"):
            for i, c in enumerate(chunks, 1):
                st.markdown(f"**[Source {i}]** `{c.source}` p.{c.page} · score {c.score:.3f}")
                st.caption(c.text[:300] + ("…" if len(c.text) > 300 else ""))
                st.divider()

    if not chunks:
        answer = "No relevant content found in the indexed documents for that question."
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    else:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-6:]
            if m["role"] in ("user", "assistant")
        ]

        with st.chat_message("assistant"):
            full_text = st.write_stream(
                stream_answer(
                    question=question,
                    chunks=chunks,
                    history=history[:-1],
                    model=model,
                    temperature=temperature,
                )
            )
            cited = extract_cited_sources(full_text, chunks)
            src_text = format_sources_for_display(cited)
            if src_text:
                st.markdown(src_text)

        final_content = full_text + src_text
        st.session_state.messages.append({"role": "assistant", "content": final_content})
