from pathlib import Path
import sys

import chromadb
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_sync,
    get_gemini_embed_config,
    make_gemini_embed_client,
    module_data_dir,
    sanitize_error,
)

st.set_page_config(page_title="Search", page_icon="🔍", layout="wide")

_, _, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-18") / "chroma_db")
COLLECTION_NAME = "rag_docs"


@st.cache_resource
def get_embed_client():
    return make_gemini_embed_client()


@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


@st.cache_resource
def get_collection(_client):
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


embed_client = get_embed_client()
chroma_client = get_chroma_client()
collection = get_collection(chroma_client)

st.title("🔍 Semantic Search")
st.caption(f"Embeddings: `{EMBED_MODEL}` (Gemini)")

query = st.text_input("Search query", placeholder="Enter search terms...")
col1, col2, col3 = st.columns(3)
with col1:
    top_k = st.slider("Results", 1, 20, 5)
with col2:
    min_score = st.slider("Min Score", 0.0, 1.0, 0.3, 0.05)
with col3:
    source_filter = st.text_input("Filter by source (optional)")

if query:
    count = collection.count()
    if count == 0:
        st.info("No documents indexed yet. Upload documents on the Documents page first.")
    else:
        with st.spinner("Searching..."):
            try:
                q_emb = embed_texts_sync([query], client=embed_client)[0]
                where = {"source": source_filter.strip()} if source_filter.strip() else None
                results = collection.query(
                    query_embeddings=[q_emb],
                    n_results=min(top_k, count),
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )

                st.subheader(f"Results for: {query}")
                docs = results["documents"][0] if results["documents"] else []
                metas = results["metadatas"][0] if results["metadatas"] else []
                dists = results["distances"][0] if results["distances"] else []
                shown = 0
                for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
                    score = 1.0 - dist
                    if score >= min_score:
                        shown += 1
                        with st.expander(
                            f"#{i + 1} {meta.get('source', 'unknown')} (score: {score:.3f})"
                        ):
                            st.text(doc)
                            st.json(meta)
                if shown == 0:
                    st.info("No results matched the minimum score threshold.")
            except Exception as e:
                st.error(f"Search error: {sanitize_error(e)}")
