from pathlib import Path
import sys

import chromadb
import pandas as pd
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import GeminiEmbeddingFunction, module_data_dir, sanitize_error

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")

CHROMA_PATH = str(module_data_dir("module-18") / "chroma_db")
COLLECTION_NAME = "rag_docs"


@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


@st.cache_resource
def get_collection(_client):
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=GeminiEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


chroma_client = get_chroma_client()
collection = get_collection(chroma_client)

st.title("📊 Analytics Dashboard")

try:
    count = collection.count()
    results = collection.get(include=["metadatas", "documents"])
    metadatas = results.get("metadatas") or []
    documents = results.get("documents") or []

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Chunks", count)
    with col2:
        sources = {m.get("source", "unknown") for m in metadatas}
        st.metric("Unique Documents", len(sources))
    with col3:
        avg_chunks = count / len(sources) if sources else 0
        st.metric("Avg Chunks/Doc", f"{avg_chunks:.1f}")

    st.subheader("Document Distribution")
    if metadatas:
        source_counts: dict[str, int] = {}
        for meta in metadatas:
            src = meta.get("source", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1
        df = pd.DataFrame(list(source_counts.items()), columns=["Document", "Chunks"])
        st.bar_chart(df.set_index("Document"))
    else:
        st.info("No indexed documents yet.")

    st.subheader("Chunk Statistics")
    chunk_lengths = [len(doc) for doc in documents]
    if chunk_lengths:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Min Length", min(chunk_lengths))
        with col2:
            st.metric("Max Length", max(chunk_lengths))
        with col3:
            st.metric("Avg Length", f"{sum(chunk_lengths) / len(chunk_lengths):.0f}")
        with col4:
            st.metric("Total Chars", sum(chunk_lengths))

except Exception as e:
    st.error(f"Error loading analytics: {sanitize_error(e)}")

st.subheader("Query Log (Session)")
if "query_log" not in st.session_state:
    st.session_state.query_log = []

if st.session_state.query_log:
    log_df = pd.DataFrame(st.session_state.query_log)
    st.dataframe(log_df, width="stretch")
else:
    st.info("No queries logged in this session.")
