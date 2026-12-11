from pathlib import Path
import sys
import time

import chromadb
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    embed_texts_sync,
    get_openai_config,
    is_anthropic_model,
    make_anthropic_client,
    make_gemini_embed_client,
    make_openai_client,
    module_data_dir,
    sanitize_error,
)

st.set_page_config(page_title="Chat", page_icon="💬", layout="wide")

_, _, DEFAULT_MODEL = get_openai_config()
CHROMA_PATH = str(module_data_dir("module-18") / "chroma_db")
COLLECTION_NAME = "rag_docs"

gen_cfg = st.session_state.get("generation_config", {})
rag_cfg = st.session_state.get("rag_config", {})
MODEL = gen_cfg.get("model", DEFAULT_MODEL)
TEMPERATURE = float(gen_cfg.get("temperature", 0.7))
MAX_TOKENS = max(int(gen_cfg.get("max_tokens", 1024)), 512 if is_anthropic_model(MODEL) else 64)
BASE_SYSTEM_PROMPT = gen_cfg.get(
    "system_prompt", "You are a helpful assistant that answers accurately."
)

if "client" not in st.session_state:
    st.session_state.client = make_openai_client()
if "ant_client" not in st.session_state:
    st.session_state.ant_client = make_anthropic_client()
if "embed_client" not in st.session_state:
    st.session_state.embed_client = make_gemini_embed_client()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "query_log" not in st.session_state:
    st.session_state.query_log = []

st.title("💬 Chat")

with st.sidebar:
    st.caption(f"Active Model: `{MODEL}`")
    use_rag = st.checkbox("Use Indexed Documents (RAG)", value=True)
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    system_prompt = BASE_SYSTEM_PROMPT
    retrieved_count = 0
    if use_rag:
        try:
            chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
            collection = chroma_client.get_or_create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
            )
            count = collection.count()
            if count > 0:
                q_emb = embed_texts_sync(
                    [prompt], client=st.session_state.embed_client
                )[0]
                top_k = min(int(rag_cfg.get("top_k", 4)), count)
                min_score = float(rag_cfg.get("min_score", 0.3))
                res = collection.query(
                    query_embeddings=[q_emb],
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"],
                )
                contexts = []
                for doc, meta, dist in zip(
                    res["documents"][0], res["metadatas"][0], res["distances"][0]
                ):
                    if 1.0 - dist >= min_score:
                        contexts.append(
                            f"[Source: {meta.get('source', 'unknown')}] {doc}"
                        )
                if contexts:
                    retrieved_count = len(contexts)
                    system_prompt = (
                        f"{BASE_SYSTEM_PROMPT}\n\nContext:\n" + "\n\n".join(contexts)
                    )
        except Exception as e:
            st.warning(f"RAG lookup skipped: {sanitize_error(e)}")

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        try:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]
            placeholder = st.empty()
            full = ""
            if is_anthropic_model(MODEL):
                with st.session_state.ant_client.messages.stream(
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    system=system_prompt,
                    messages=history,
                ) as stream:
                    for text in stream.text_stream:
                        full += text
                        placeholder.markdown(full + "▌")
            else:
                messages = [{"role": "system", "content": system_prompt}] + history
                resp = st.session_state.client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    stream=True,
                )
                for chunk in resp:
                    if chunk.choices and chunk.choices[0].delta.content is not None:
                        full += chunk.choices[0].delta.content
                        placeholder.markdown(full + "▌")
            placeholder.markdown(full)
            st.session_state.messages.append({"role": "assistant", "content": full})
            st.session_state.query_log.append(
                {
                    "query": prompt[:100],
                    "model": MODEL,
                    "rag_chunks": retrieved_count,
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
                }
            )
        except Exception as e:
            st.error(f"Error: {sanitize_error(e)}")
