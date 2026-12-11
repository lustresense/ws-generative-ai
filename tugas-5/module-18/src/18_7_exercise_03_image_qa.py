"""
Module 18 - Building AI Apps with Streamlit
Section 18.7 Exercise 3: Image Q&A

Upload PNG/JPG images and ask questions via base64 encoding and Anthropic Vision streaming.
"""

import base64
import io
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import streamlit as st

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import (
    get_anthropic_config,
    make_anthropic_client,
    sanitize_error,
)

_, _, ANTHROPIC_MODEL = get_anthropic_config()

_FORMAT_TO_MIME = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}


def encode_image_to_base64(image: Image.Image, fallback_format: str = "PNG") -> tuple[str, str]:
    """Encode a PIL Image as `(base64_str, media_type)` suitable for Anthropic Vision."""
    fmt = (image.format or fallback_format).upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in _FORMAT_TO_MIME:
        fmt = "PNG"
    buffered = io.BytesIO()
    save_img = image.convert("RGB") if fmt == "JPEG" and image.mode not in ("RGB", "L") else image
    save_img.save(buffered, format=fmt)
    b64_data = base64.b64encode(buffered.getvalue()).decode("ascii")
    return b64_data, _FORMAT_TO_MIME[fmt]


def build_vision_messages(
    img_base64: str,
    media_type: str,
    question: str,
) -> list[dict[str, Any]]:
    """Build Anthropic Messages payload with base64 image block and text prompt."""
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": img_base64,
                    },
                },
                {"type": "text", "text": question},
            ],
        }
    ]


@st.cache_resource
def get_anthropic_client():
    return make_anthropic_client()


def render_app() -> None:
    st.set_page_config(page_title="Image QA", page_icon="🖼️", layout="wide")
    client = get_anthropic_client()

    st.title("🖼️ Image QA (Anthropic Vision Streaming)")
    st.caption(f"Vision Model: `{ANTHROPIC_MODEL}` via Anthropic SDK")

    uploaded = st.file_uploader(
        "Upload an image", type=["png", "jpg", "jpeg", "gif", "webp"]
    )

    if uploaded:
        try:
            image = Image.open(uploaded)
            st.image(image, caption=uploaded.name, width="stretch")

            img_base64, media_type = encode_image_to_base64(image)

            st.subheader("Ask about the image")
            question = st.text_input("Question", "What do you see in this image?")

            if st.button("Analyze Image", type="primary") and question.strip():
                vision_messages = build_vision_messages(
                    img_base64, media_type, question.strip()
                )
                with st.chat_message("assistant"):
                    try:
                        with client.messages.stream(
                            model=ANTHROPIC_MODEL,
                            max_tokens=1024,
                            messages=vision_messages,
                        ) as stream:
                            answer = st.write_stream(stream.text_stream)
                        st.session_state.last_image_answer = answer
                    except Exception as e:
                        st.error(
                            f"Vision request failed ({sanitize_error(e)}). "
                            "Check 9Router credentials or try a smaller PNG/JPG image."
                        )

            st.subheader("Image Info")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Width", image.width)
            with col2:
                st.metric("Height", image.height)
            with col3:
                st.metric("Media Type", media_type)
        except Exception as e:
            st.error(f"Could not read uploaded image: {sanitize_error(e)}")
    else:
        st.info("Upload a PNG or JPG image to ask questions about it.")


if __name__ == "__main__":
    render_app()
