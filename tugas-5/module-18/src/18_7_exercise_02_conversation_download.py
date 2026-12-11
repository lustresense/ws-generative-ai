"""
Module 18 - Building AI Apps with Streamlit
Section 18.7 Exercise 2: Conversation Download

Export `st.session_state.messages` to JSON (plus Markdown/CSV) directly with un-nested
`st.download_button`.
"""

import csv
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import sys
from typing import Any

import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import get_openai_config, make_openai_client, sanitize_error

_, _, MODEL = get_openai_config()


def serialize_conversation(
    messages: list[dict[str, Any]],
    model: str = MODEL,
    fmt: str = "json",
) -> str:
    """Serialize conversation messages into json, markdown, or csv."""
    exported_at = datetime.now().isoformat()
    if fmt == "json":
        return json.dumps(
            {"model": model, "exported_at": exported_at, "messages": messages},
            indent=2,
        )
    if fmt == "markdown":
        lines = [
            "# Conversation Export\n",
            f"**Model:** {model}\n",
            f"**Exported:** {exported_at}\n",
            "---",
        ]
        for msg in messages:
            role = str(msg.get("role", "user")).capitalize()
            content = msg.get("content", "")
            ts = msg.get("timestamp", "")
            lines.append(f"## {role} ({ts})\n\n{content}\n")
        return "\n".join(lines)
    if fmt == "csv":
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["role", "content", "timestamp"])
        for msg in messages:
            writer.writerow(
                [msg.get("role", ""), msg.get("content", ""), msg.get("timestamp", "")]
            )
        return output.getvalue()
    raise ValueError(f"Unsupported format: {fmt}")


def render_app() -> None:
    st.set_page_config(page_title="Conversation Export", page_icon="💾", layout="wide")

    if "client" not in st.session_state:
        st.session_state.client = make_openai_client()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.title("💾 Conversation Export")

    with st.sidebar:
        st.header("Export")
        json_payload = serialize_conversation(st.session_state.messages, MODEL, "json")
        st.download_button(
            label="📥 Download JSON",
            data=json_payload,
            file_name=f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )
        if st.button("🗑️ Clear Conversation"):
            st.session_state.messages = []
            st.rerun()

    st.subheader("Chat")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Type a message..."):
        st.session_state.messages.append(
            {"role": "user", "content": prompt, "timestamp": datetime.now().isoformat()}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = st.session_state.client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages
                        ],
                        temperature=0.7,
                        max_tokens=1024,
                    )
                    response = resp.choices[0].message.content or ""
                    st.markdown(response)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response,
                            "timestamp": datetime.now().isoformat(),
                        }
                    )
                except Exception as e:
                    st.error(f"Error: {sanitize_error(e)}")

    st.divider()
    st.header("Export Conversation")
    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.download_button(
            "📥 Save JSON",
            serialize_conversation(st.session_state.messages, MODEL, "json"),
            file_name=f"conversation_{ts_slug}.json",
            mime="application/json",
        )

    with col2:
        st.download_button(
            "📥 Save Markdown",
            serialize_conversation(st.session_state.messages, MODEL, "markdown"),
            file_name=f"conversation_{ts_slug}.md",
            mime="text/markdown",
        )

    with col3:
        st.download_button(
            "📥 Save CSV",
            serialize_conversation(st.session_state.messages, MODEL, "csv"),
            file_name=f"conversation_{ts_slug}.csv",
            mime="text/csv",
        )

    st.divider()
    st.header("Import Conversation")
    uploaded = st.file_uploader("Upload JSON", type="json")
    if uploaded and st.session_state.get("last_import_name") != uploaded.name:
        try:
            data = json.load(uploaded)
            st.session_state.messages = data.get("messages", [])
            st.session_state.last_import_name = uploaded.name
            st.success(f"Imported {len(st.session_state.messages)} messages!")
            st.rerun()
        except Exception as e:
            st.error(f"Import failed: {sanitize_error(e)}")


if __name__ == "__main__":
    render_app()
