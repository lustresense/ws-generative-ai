"""
Module 18 - Building AI Apps with Streamlit
Section 18.3: RAG Chat App with File Upload

Upload .txt/.md documents, chunk and embed via Gemini (`gemini-embedding-2`),
store in ChromaDB, manage/delete files, inspect retrieved citations, and stream answers
via Anthropic SDK (`stream.text_stream`).
"""

from pathlib import Path
import sys
from typing import Any

import anthropic
import chromadb
from openai import OpenAI
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_sync,
    get_anthropic_config,
    get_gemini_embed_config,
    get_openai_config,
    make_anthropic_client,
    make_gemini_embed_client,
    make_openai_client,
    module_data_dir,
    sanitize_error,
)

_, _, ANTHROPIC_MODEL = get_anthropic_config()
_, _, OPENAI_MODEL = get_openai_config()
_, _, EMBED_MODEL = get_gemini_embed_config()
DEFAULT_CHROMA_DIR = str(module_data_dir("module-18") / "chroma_db")

_FALLBACK_DOC_COUNTER = 0


@st.cache_resource
def get_anthropic_client() -> anthropic.Anthropic:
    """Create and cache the 9Router Anthropic SDK client."""
    return make_anthropic_client()


@st.cache_resource
def get_openai_client() -> OpenAI:
    """Create and cache the Gemini OpenAI-compatible client for embeddings."""
    return make_gemini_embed_client()


@st.cache_resource
def get_chat_openai_client() -> OpenAI:
    """Create and cache the 9Router OpenAI SDK chat client."""
    return make_openai_client()


@st.cache_resource
def get_clients():
    """Return `(anthropic_client, gemini_embed_client)` matching Guide 18.3."""
    return get_anthropic_client(), get_openai_client()


@st.cache_resource
def get_vector_store(persist_dir: str = DEFAULT_CHROMA_DIR):
    """Create and cache the ChromaDB collection for uploaded documents."""
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(
        "uploaded_docs", metadata={"hnsw:space": "cosine"}
    )


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks (Guide 18.3)."""
    if not text or not text.strip():
        return []
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks


def embed(texts: list[str], client: Any = None) -> list[list[float]]:
    """Embed texts using Gemini OpenAI-compatible `gemini-embedding-2`."""
    embed_client = client or get_openai_client()
    return embed_texts_sync(texts, client=embed_client)


def _next_doc_counter() -> int:
    global _FALLBACK_DOC_COUNTER
    try:
        counter = int(st.session_state.get("doc_counter", 0))
        st.session_state.doc_counter = counter + 1
        return counter
    except Exception:
        counter = _FALLBACK_DOC_COUNTER
        _FALLBACK_DOC_COUNTER += 1
        return counter


def index_document(
    text: str,
    filename: str,
    collection: Any = None,
    embed_client: Any = None,
) -> int:
    """Chunk, embed, and index a document into ChromaDB."""
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed(chunks, client=embed_client)
    doc_id = f"doc_{_next_doc_counter()}"
    col = collection if collection is not None else get_vector_store()

    col.add(
        ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"filename": filename, "source": filename, "chunk": i}
            for i in range(len(chunks))
        ],
    )
    return len(chunks)


def retrieve(
    query: str,
    k: int = 4,
    collection: Any = None,
    embed_client: Any = None,
) -> list[str]:
    """Retrieve top-k matching document chunk texts from ChromaDB."""
    col = collection if collection is not None else get_vector_store()
    count = col.count()
    if count == 0:
        return []
    q_emb = embed([query], client=embed_client)[0]
    results = col.query(
        query_embeddings=[q_emb],
        n_results=min(k, count),
        include=["documents", "metadatas"],
    )
    return results["documents"][0]


def retrieve_with_citations(
    query: str,
    k: int = 4,
    collection: Any = None,
    embed_client: Any = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks along with filename/chunk citation metadata."""
    col = collection if collection is not None else get_vector_store()
    count = col.count()
    if count == 0:
        return []
    q_emb = embed([query], client=embed_client)[0]
    results = col.query(
        query_embeddings=[q_emb],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0] or [0.0] * len(docs)
    items = []
    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        items.append(
            {
                "text": doc,
                "filename": meta.get("filename") or meta.get("source", "unknown"),
                "chunk": meta.get("chunk", 0),
                "score": round(1.0 - float(dist), 4),
            }
        )
    return items


def delete_document(filename: str, collection: Any = None) -> int:
    """Delete all chunks belonging to `filename` from ChromaDB."""
    col = collection if collection is not None else get_vector_store()
    matched = col.get(where={"filename": filename}, include=[])
    ids = matched.get("ids") or []
    if ids:
        col.delete(ids=ids)
    return len(ids)


def render_app() -> None:
    st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
    st.title("📚 Chat with Your Documents")

    ant_client, embed_client = get_clients()
    collection = get_vector_store()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "doc_counter" not in st.session_state:
        st.session_state.doc_counter = 0

    with st.sidebar:
        st.header("Upload Documents")
        st.caption(f"Chat: `{ANTHROPIC_MODEL}` · Embeddings: `{EMBED_MODEL}`")
        uploaded = st.file_uploader(
            "Upload .txt or .md files",
            type=["txt", "md"],
            accept_multiple_files=True,
        )

        if uploaded:
            for file in uploaded:
                if file.name not in st.session_state.indexed_files:
                    with st.spinner(f"Indexing {file.name}..."):
                        try:
                            text = file.read().decode("utf-8", errors="ignore")
                            n = index_document(
                                text,
                                file.name,
                                collection=collection,
                                embed_client=embed_client,
                            )
                            st.session_state.indexed_files.append(file.name)
                            st.success(f"{file.name}: {n} chunks indexed")
                        except Exception as e:
                            st.error(f"Indexing failed: {sanitize_error(e)}")

        if st.session_state.indexed_files:
            st.subheader("Indexed files")
            for f in list(st.session_state.indexed_files):
                c1, c2 = st.columns([3, 1])
                c1.caption(f"✓ {f}")
                if c2.button("Del", key=f"del_{f}"):
                    try:
                        delete_document(f, collection=collection)
                        st.session_state.indexed_files.remove(f)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Delete failed: {sanitize_error(e)}")

        st.caption(f"Total chunks in store: {collection.count()}")
        st.divider()
        k = st.slider("Chunks to retrieve", 1, 8, 4)
        show_src = st.checkbox("Show retrieved context", value=True)

        if st.button("Clear all"):
            try:
                existing = collection.get(include=[])
                if existing.get("ids"):
                    collection.delete(ids=existing["ids"])
            except Exception:
                pass
            st.session_state.messages = []
            st.session_state.indexed_files = []
            st.rerun()

    col_chat, col_context = st.columns([3, 1]) if show_src else (st, None)

    with col_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_input := st.chat_input("Ask about your documents..."):
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            try:
                cited = retrieve_with_citations(
                    user_input, k=k, collection=collection, embed_client=embed_client
                )
            except Exception as e:
                cited = []
                st.warning(f"Retrieval error: {sanitize_error(e)}")

            chunks = [c["text"] for c in cited]
            context = (
                "\n\n---\n\n".join(
                    f"[Source: {c['filename']} | Chunk {c['chunk']}]\n{c['text']}"
                    for c in cited
                )
                if cited
                else "No documents indexed yet."
            )

            if show_src and col_context is not None:
                with col_context:
                    st.subheader("Retrieved context")
                    if not cited:
                        st.caption("No chunks retrieved.")
                    for i, item in enumerate(cited, 1):
                        with st.expander(
                            f"Chunk {i}: {item['filename']} ({item['score']:.2f})"
                        ):
                            st.caption(item["text"][:300])

            system = (
                "Answer the user's question using ONLY the context below.\n"
                "If the context does not contain the answer, say so clearly.\n"
                "Cite source filenames when answering.\n\n"
                f"Context:\n{context}"
            )

            with st.chat_message("assistant"):
                try:
                    api_messages = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ]
                    with ant_client.messages.stream(
                        model=ANTHROPIC_MODEL,
                        max_tokens=1024,
                        system=system,
                        messages=api_messages,
                    ) as stream:
                        reply = st.write_stream(stream.text_stream)

                    st.session_state.messages.append(
                        {"role": "assistant", "content": str(reply)}
                    )
                    if cited:
                        with st.expander("Citations"):
                            for item in cited:
                                st.markdown(
                                    f"- **{item['filename']}** (chunk {item['chunk']}, score {item['score']:.3f})"
                                )
                except Exception as e:
                    st.error(f"Generation error: {sanitize_error(e)}")


if __name__ == "__main__":
    render_app()
