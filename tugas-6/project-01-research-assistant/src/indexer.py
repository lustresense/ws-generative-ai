"""ChromaDB vector index management with Gemini OpenAI-compatible embeddings."""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

from src.ingestion import ingest_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT.parent / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_EMBED_MODEL = "gemini-embedding-2"


def get_embed_model() -> str:
    """Resolve the configured Gemini embedding model name."""
    return (
        os.environ.get("GEMINI_EMBEDDING_MODEL")
        or os.environ.get("EMBEDDING_MODEL")
        or DEFAULT_EMBED_MODEL
    )


def get_embed_client() -> OpenAI:
    """Create an OpenAI-compatible client pointed at Gemini embeddings endpoint."""
    return OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=os.environ.get("GEMINI_OPENAI_BASE_URL", DEFAULT_GEMINI_BASE_URL),
    )


def embed_texts(
    texts: list[str],
    client: OpenAI,
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts in batches of 100 using Gemini OpenAI-compatible embeddings."""
    if not texts:
        return []
    embed_model = model or get_embed_model()
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = client.embeddings.create(model=embed_model, input=batch)
        ordered = sorted(
            enumerate(resp.data),
            key=lambda pair: pair[1].index if pair[1].index is not None else pair[0],
        )
        embeddings.extend(item.embedding for _, item in ordered)
    return embeddings


class ResearchIndex:
    """Manages a persistent ChromaDB collection for the research assistant."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        embed_client: OpenAI | None = None,
    ) -> None:
        target_dir = Path(persist_dir) if persist_dir is not None else DEFAULT_CHROMA_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        self._persist_dir = str(target_dir)
        self._chroma = chromadb.PersistentClient(
            path=self._persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._chroma.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_client = embed_client or get_embed_client()

    def indexed_sources(self) -> list[str]:
        """Return sorted unique source filenames currently in the index."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        return sorted(
            {
                m["source"]
                for m in (results.get("metadatas") or [])
                if m and "source" in m
            }
        )

    def is_indexed(self, filename: str) -> bool:
        """Return True if at least one chunk for filename is already indexed."""
        return filename in self.indexed_sources()

    def add_file(
        self,
        path: str | Path,
        chunk_size: int = 800,
        overlap: int = 100,
        source_name: str | None = None,
    ) -> int:
        """Ingest, embed, and index a file. Returns number of newly added chunks."""
        chunks = ingest_file(
            path,
            chunk_size=chunk_size,
            overlap=overlap,
            source_name=source_name,
        )
        if not chunks:
            return 0

        existing_ids = set(self._collection.get(include=[]).get("ids") or [])
        new_chunks = [c for c in chunks if c.doc_id not in existing_ids]
        if not new_chunks:
            return 0

        texts = [c.text for c in new_chunks]
        embeddings = embed_texts(texts, self._embed_client)
        ids = [c.doc_id for c in new_chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page or 0,
                "chunk_index": c.chunk_index,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_chunks)

    def remove_file(self, filename: str) -> int:
        """Remove all chunks associated with filename and return removed count."""
        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[],
        )
        ids = results.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    @property
    def total_chunks(self) -> int:
        """Return total number of chunks in the persistent collection."""
        return self._collection.count()
