"""
Module 18 - Building AI Apps with Streamlit
Section 18.2: Minimal Chat App

Streaming chat UI with Anthropic SDK (`stream.text_stream`) and OpenAI SDK support,
session history, sidebar model/parameter controls, and sanitized error handling.
"""

from pathlib import Path
import sys

import anthropic
from openai import OpenAI
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    get_anthropic_config,
    get_openai_config,
    is_anthropic_model,
    make_anthropic_client,
    make_openai_client,
    sanitize_error,
)

_, _, ANTHROPIC_MODEL = get_anthropic_config()
_, _, OPENAI_MODEL = get_openai_config()


@st.cache_resource
def get_client() -> anthropic.Anthropic:
    """Create and cache the 9Router Anthropic SDK client."""
    return make_anthropic_client()


@st.cache_resource
def get_anthropic_client() -> anthropic.Anthropic:
    """Alias for Guide 18.4 client helper compatibility."""
    return get_client()


@st.cache_resource
def get_openai_client() -> OpenAI:
    """Create and cache the 9Router OpenAI SDK client."""
    return make_openai_client()


def init_session(key: str = "messages") -> None:
    """Initialise session state for a chat page."""
    if key not in st.session_state:
        st.session_state[key] = []


def render_messages(messages: list[dict]) -> None:
    """Render a message list in the chat UI."""
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


def render_app() -> None:
    st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
    st.title("🤖 AI Chat")

    client = get_client()
    oai_client = get_openai_client()
    init_session("messages")

    with st.sidebar:
        st.header("Settings")
        model = st.selectbox(
            "Model",
            [ANTHROPIC_MODEL, OPENAI_MODEL],
        )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
        max_tokens = st.number_input(
            "Max tokens", min_value=512, max_value=4096, value=1024, step=64
        )
        system_prompt = st.text_area(
            "System prompt",
            value="You are a helpful and concise AI assistant.",
            height=100,
        )
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    render_messages(st.session_state.messages)

    if user_input := st.chat_input("Type a message..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            try:
                api_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                if is_anthropic_model(model):
                    with client.messages.stream(
                        model=model,
                        max_tokens=max(512, int(max_tokens)),
                        system=system_prompt,
                        messages=api_messages,
                    ) as stream:
                        response_text = st.write_stream(stream.text_stream)
                else:
                    oai_messages = (
                        [{"role": "system", "content": system_prompt}] + api_messages
                        if system_prompt
                        else api_messages
                    )
                    stream = oai_client.chat.completions.create(
                        model=model,
                        messages=oai_messages,
                        temperature=float(temperature),
                        max_tokens=int(max_tokens),
                        stream=True,
                    )
                    placeholder = st.empty()
                    response_text = ""
                    for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta.content is not None:
                            response_text += chunk.choices[0].delta.content
                            placeholder.markdown(response_text + "▌")
                    placeholder.markdown(response_text)

                st.session_state.messages.append(
                    {"role": "assistant", "content": str(response_text)}
                )
            except Exception as e:
                err_msg = sanitize_error(e)
                st.error(f"Error: {err_msg}")


if __name__ == "__main__":
    render_app()
