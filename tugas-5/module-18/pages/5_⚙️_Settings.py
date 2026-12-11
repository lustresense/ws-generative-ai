from pathlib import Path
import sys

import chromadb
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    get_anthropic_config,
    get_gemini_embed_config,
    get_openai_config,
    module_data_dir,
    sanitize_error,
)

st.set_page_config(page_title="Settings", page_icon="⚙️", layout="wide")

oai_key, oai_base, MODEL = get_openai_config()
_, ant_base, ANT_MODEL = get_anthropic_config()
gem_key, gem_base, EMBED_MODEL = get_gemini_embed_config()
CHROMA_PATH = str(module_data_dir("module-18") / "chroma_db")

st.title("⚙️ Settings")

st.header("Model Configuration")
st.write(f"**Default OpenAI Model:** `{MODEL}`")
st.write(f"**Default Anthropic Model:** `{ANT_MODEL}`")
st.write(f"**Embedding Model (Gemini):** `{EMBED_MODEL}`")

models = [MODEL, ANT_MODEL]
current_selected = st.session_state.get("generation_config", {}).get("model", MODEL)
selected_model = st.selectbox(
    "Active Chat Model",
    models,
    index=models.index(current_selected) if current_selected in models else 0,
)

st.header("Generation Parameters")
temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
max_tokens = st.number_input("Max Tokens", 100, 4000, 1024, 100)
top_p = st.slider("Top P", 0.0, 1.0, 1.0, 0.05)

st.header("RAG Settings")
top_k = st.slider("Retrieval Top-K", 1, 20, 4)
min_score = st.slider("Minimum Score", 0.0, 1.0, 0.3, 0.05)

st.header("System Prompt")
system_prompt = st.text_area(
    "System Prompt",
    "You are a helpful assistant that answers based on provided context.",
    height=150,
)

st.header("API Configuration")
st.write(f"**9Router OpenAI Base URL:** `{oai_base}`")
st.write(f"**9Router Anthropic Base URL:** `{ant_base}`")
st.write(f"**9Router API Key:** {'Configured' if oai_key else 'Not set'}")
st.write(f"**Gemini Embeddings Base URL:** `{gem_base}`")
st.write(f"**Gemini API Key:** {'Configured' if gem_key else 'Not set'}")

if st.button("Save Settings"):
    st.session_state.generation_config = {
        "model": selected_model,
        "temperature": temperature,
        "max_tokens": int(max_tokens),
        "top_p": top_p,
        "system_prompt": system_prompt,
    }
    st.session_state.rag_config = {
        "top_k": top_k,
        "min_score": min_score,
    }
    st.success("Settings saved to session!")

st.header("Danger Zone")
confirm_clear = st.checkbox("I understand this deletes all indexed documents")
if st.button("Clear All Data", type="secondary", disabled=not confirm_clear):
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        client.delete_collection("rag_docs")
        st.session_state.pages_indexed_files = set()
        st.success("All data cleared!")
        st.rerun()
    except Exception as e:
        st.error(f"Could not clear data: {sanitize_error(e)}")
