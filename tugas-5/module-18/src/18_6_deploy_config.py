"""
Module 18 - Building AI Apps with Streamlit
Section 18.6: Deployment & Configuration Inspection

Local deployment & config inspection page showing the `.streamlit/config.toml` pattern,
pinned `requirements.txt`, `.gitignore` secret protection, and safe masked inspection
of `st.secrets` and `.env` (never exposing raw credentials).
"""

import os
from pathlib import Path
import sys
from typing import Any

import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    get_anthropic_config,
    get_gemini_embed_config,
    get_openai_config,
    load_phase5_env,
)

CONFIG_TOML_TEMPLATE = """# .streamlit/config.toml
[theme]
primaryColor = "#4F46E5"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F8F7FF"
textColor = "#1F2937"
font = "sans serif"

[server]
address = "127.0.0.1"     # local-only binding in development
maxUploadSize = 50        # MB
headless = true           # required for headless / cloud deployment

[runner]
pythonPath = "src"        # when using a src/ layout
"""


def mask_presence(value: str | None) -> str:
    """Return a non-secret status indicator without exposing key characters."""
    return "Configured (masked)" if (value and value.strip()) else "Not set"


def inspect_env_status() -> list[dict[str, Any]]:
    """Inspect Phase 5 `.env` configuration safely without printing secret values."""
    load_phase5_env()
    oai_key, oai_base, oai_model = get_openai_config()
    ant_key, ant_base, ant_model = get_anthropic_config()
    gem_key, gem_base, gem_model = get_gemini_embed_config()

    return [
        {"Setting": "NINEROUTER_API_KEY", "Status": mask_presence(oai_key or ant_key)},
        {"Setting": "NINEROUTER_BASE_URL (OpenAI)", "Status": oai_base},
        {"Setting": "NINEROUTER_BASE_URL (Anthropic)", "Status": ant_base},
        {"Setting": "OPENAI_MODEL", "Status": oai_model},
        {"Setting": "ANTHROPIC_MODEL", "Status": ant_model},
        {"Setting": "GEMINI_API_KEY", "Status": mask_presence(gem_key)},
        {"Setting": "GEMINI_OPENAI_BASE_URL", "Status": gem_base},
        {"Setting": "GEMINI_EMBEDDING_MODEL", "Status": gem_model},
        {"Setting": "API_KEYS", "Status": mask_presence(os.environ.get("API_KEYS"))},
    ]


def inspect_secrets_status() -> dict[str, str]:
    """Safely inspect `st.secrets` without crashing when `secrets.toml` is absent."""
    keys_to_check = [
        "NINEROUTER_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ]
    status: dict[str, str] = {}
    try:
        available = dict(st.secrets)
        for k in keys_to_check:
            status[k] = mask_presence(str(available.get(k, "")))
    except Exception:
        for k in keys_to_check:
            status[k] = "No .streamlit/secrets.toml (using .env)"
    return status


def check_gitignore_protection() -> dict[str, bool]:
    """Check whether `.gitignore` excludes `.env` and `.streamlit/secrets.toml`."""
    gitignore_path = TUGAS5_ROOT / ".gitignore"
    text = gitignore_path.read_text(encoding="utf-8") if gitignore_path.exists() else ""
    return {
        ".env ignored": ".env" in text,
        "secrets.toml recommended in .gitignore": "secrets.toml" in text,
    }


def render_app() -> None:
    st.set_page_config(page_title="Deploy & Config", page_icon="⚙️", layout="wide")
    st.title("⚙️ Deployment & Configuration Inspection")
    st.caption("Guide 18.6 — Local-first (`127.0.0.1`) configuration & masked secret checks.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. `.streamlit/config.toml` Pattern")
        st.code(CONFIG_TOML_TEMPLATE, language="toml")

        st.subheader("2. Local `requirements.txt`")
        req_path = TUGAS5_ROOT / "requirements.txt"
        req_text = req_path.read_text(encoding="utf-8") if req_path.exists() else ""
        st.code(req_text, language="text")

    with col2:
        st.subheader("3. Masked `.env` Configuration Check")
        st.table(inspect_env_status())

        st.subheader("4. Masked `st.secrets` Check")
        st.json(inspect_secrets_status())

        st.subheader("5. `.gitignore` Secret Protection")
        st.json(check_gitignore_protection())

    st.info(
        "Run any Module 18 app locally on loopback only: "
        "`streamlit run module-18/src/18_2_minimal_chat.py --server.address 127.0.0.1 --server.port 8501`"
    )


if __name__ == "__main__":
    render_app()
