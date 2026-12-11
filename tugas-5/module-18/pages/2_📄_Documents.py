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

st.set_page_config(page_title="Documents", page_icon="📄", layout="wide")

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

if "pages_indexed_files" not in st.session_state:
    st.session_state.pages_indexed_files = set()

st.title("📄 Document Management")
st.caption(f"Vector Store: `{COLLECTION_NAME}` · Embeddings: `{EMBED_MODEL}` (Gemini)")

st.header("Upload Documents")
uploaded = st.file_uploader(
    "Choose files", type=["txt", "md"], accept_multiple_files=True
)
if uploaded:
    new_files = [f for f in uploaded if f.name not in st.session_state.pages_indexed_files]
    if new_files:
        try:
            for file in new_files:
                content = file.getvalue().decode("utf-8", errors="ignore")
                chunks = [content[i : i + 500] for i in range(0, len(content), 400)]
                chunks = [c for c in chunks if c.strip()]
                if not chunks:
                    continue
                embeddings = embed_texts_sync(chunks, client=embed_client)
                ids = [f"{file.name}_{i}" for i in range(len(chunks))]
                metadatas = [
                    {"source": file.name, "chunk": i} for i in range(len(chunks))
                ]
                collection.upsert(
                    documents=chunks,
                    embeddings=embeddings,
                    ids=ids,
                    metadatas=metadatas,
                )
                st.session_state.pages_indexed_files.add(file.name)
            st.success(f"Indexed {len(new_files)} document(s)!")
            st.rerun()
        except Exception as e:
            st.error(f"Error indexing files: {sanitize_error(e)}")

st.header("Indexed Documents")
try:
    count = collection.count()
    st.metric("Total Chunks", count)
    if count > 0:
        results = collection.get(include=["metadatas", "documents"])
        sources: dict[str, dict] = {}
        for meta, doc in zip(results["metadatas"], results["documents"]):
            src = meta.get("source", "unknown")
            if src not in sources:
                sources[src] = {"chunks": 0, "preview": doc[:200]}
            sources[src]["chunks"] += 1

        for src, info in sources.items():
            with st.expander(f"📄 {src} ({info['chunks']} chunks)"):
                st.text(info["preview"] + "...")
                if st.button(f"Delete {src}", key=f"del_{src}"):
                    all_results = collection.get(
                        where={"source": src}, include=["metadatas"]
                    )
                    if all_results["ids"]:
                        collection.delete(ids=all_results["ids"])
                    st.session_state.pages_indexed_files.discard(src)
                    st.rerun()
except Exception as e:
    st.error(f"Error: {sanitize_error(e)}")

if st.button("🗑️ Clear All", type="secondary"):
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    get_collection.clear()
    st.session_state.pages_indexed_files.clear()
    st.rerun()
