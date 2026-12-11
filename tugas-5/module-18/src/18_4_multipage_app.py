"""
Module 18 - Building AI Apps with Streamlit
Section 18.4: Multi-Page App Structure

Entry point for Streamlit's multipage architecture with sibling `src/pages/` discovery
plus Guide 18.4 reusable helpers (`get_anthropic_client`, `get_openai_client`,
`render_messages`, `init_session`).
"""

from pathlib import Path
import sys

import anthropic
from openai import OpenAI
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import make_anthropic_client, make_openai_client


@st.cache_resource
def get_anthropic_client() -> anthropic.Anthropic:
    """Create and cache the 9Router Anthropic SDK client."""
    return make_anthropic_client()


@st.cache_resource
def get_openai_client() -> OpenAI:
    """Create and cache the 9Router OpenAI SDK client."""
    return make_openai_client()


def render_messages(messages: list[dict]) -> None:
    """Render a message list in the chat UI (Guide 18.4)."""
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def init_session(key: str = "messages") -> None:
    """Initialise session state for a chat page (Guide 18.4)."""
    if key not in st.session_state:
        st.session_state[key] = []


def render_app() -> None:
    st.set_page_config(page_title="Multipage RAG App", page_icon="📱", layout="wide")

    _ = get_openai_client()
    init_session("messages")

    st.title("📱 Multipage RAG Application")
    st.markdown(
        """
This is the **main entry point** (`18_4_multipage_app.py`) for a multipage Streamlit app.

## Structure
```text
tugas-5/module-18/
├── pages/                          # Shared page modules
│   ├── 1_💬_Chat.py
│   ├── 2_📄_Documents.py
│   ├── 3_🔍_Search.py
│   ├── 4_📊_Analytics.py
│   └── 5_⚙️_Settings.py
└── src/
    ├── 18_4_multipage_app.py       # Entrypoint (run with streamlit run)
    └── pages/                      # Sibling discovery directory for Streamlit
        ├── 1_💬_Chat.py
        ├── 2_📄_Documents.py
        ├── 3_🔍_Search.py
        ├── 4_📊_Analytics.py
        └── 5_⚙️_Settings.py
```

## Shared State
Use `st.session_state` to share data and settings across pages:
"""
    )

    if "shared_counter" not in st.session_state:
        st.session_state.shared_counter = 0

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Increment Counter"):
            st.session_state.shared_counter += 1
            st.rerun()
    with col2:
        st.metric("Shared Counter", st.session_state.shared_counter)
    with col3:
        if st.button("Reset"):
            st.session_state.shared_counter = 0
            st.rerun()

    st.markdown(
        """
## Pages
- **Chat**: Streaming chat with optional RAG context (9Router OpenAI/Anthropic)
- **Documents**: Upload, list, delete documents (Gemini embeddings + ChromaDB)
- **Search**: Semantic search with source metadata filters
- **Analytics**: Collection stats & session query logs
- **Settings**: Model selection, generation parameters, and API status
"""
    )

    st.header("Quick Navigation")
    pages = [
        ("pages/1_💬_Chat.py", "Chat with RAG", "💬"),
        ("pages/2_📄_Documents.py", "Manage Documents", "📄"),
        ("pages/3_🔍_Search.py", "Search Documents", "🔍"),
        ("pages/4_📊_Analytics.py", "View Analytics", "📊"),
        ("pages/5_⚙️_Settings.py", "App Settings", "⚙️"),
    ]

    cols = st.columns(len(pages))
    src_dir = Path(__file__).resolve().parent
    for i, (page_rel, label, icon) in enumerate(pages):
        with cols[i]:
            if (src_dir / page_rel).exists():
                st.page_link(page_rel, label=label, icon=icon)
            else:
                st.warning(f"Missing page: {page_rel}")


if __name__ == "__main__":
    render_app()
