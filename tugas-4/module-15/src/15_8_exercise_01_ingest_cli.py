"""
Module 15 - RAG Fundamentals
Exercise 1: Document Ingestion CLI

Supports both directory ingestion (Guide contract):
  python 15_8_exercise_01_ingest_cli.py --input-dir ./docs --chunk-strategy recursive --chunk-size 400 --overlap 50 --collection my_docs
and single-file ingestion or zero-arg defaults (scanning module-15/data for .txt and .md).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import MODULE_15_DIR, load_phase4_module

_fixed_mod = load_phase4_module("module-15/src/15_2a_fixed_chunking.py")
_recursive_mod = load_phase4_module("module-15/src/15_2b_recursive_chunking.py")
_sentence_mod = load_phase4_module("module-15/src/15_2c_sentence_chunking.py")
_indexer_mod = load_phase4_module("module-15/src/15_3_embedding_indexing.py")

Chunk = _fixed_mod.Chunk
fixed_char_chunk = _fixed_mod.fixed_char_chunk
recursive_split = _recursive_mod.recursive_split
sentence_chunk = _sentence_mod.sentence_chunk
RAGIndexer = _indexer_mod.RAGIndexer


def load_file(path: Path) -> List[tuple[str, int]]:
    """Load text/markdown file, return list of (text, page)."""
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, 1)] if text else []


def collect_input_files(target: Path) -> List[Path]:
    """Collect .txt and .md files from a file path or directory (recursively)."""
    if target.is_file():
        if target.suffix.lower() not in (".txt", ".md"):
            raise ValueError(f"Unsupported file type: {target.suffix}. Use .txt or .md")
        return [target]
    if target.is_dir():
        files = [
            p
            for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in (".txt", ".md") and "chroma_db" not in p.parts
        ]
        return sorted(files)
    raise FileNotFoundError(f"Path not found: {target}")


def chunk_by_strategy(
    text: str,
    doc_id: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
) -> List[Chunk]:
    """Apply the selected Guide 15.2 chunking strategy."""
    if strategy == "fixed":
        return fixed_char_chunk(text, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return recursive_split(text, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
    if strategy == "sentence":
        sents_per_chunk = max(1, chunk_size // 100)
        return sentence_chunk(text, doc_id=doc_id, sentences_per_chunk=sents_per_chunk, overlap_sentences=1)
    raise ValueError(f"Unknown strategy: {strategy}")


def create_document_chunks(
    path: Path,
    strategy: str,
    chunk_size: int,
    overlap: int,
) -> List[Chunk]:
    """Load file and create Chunk objects with sequential chunk indices."""
    pages = load_file(path)
    all_chunks: List[Chunk] = []

    for page_text, _page_num in pages:
        chunks = chunk_by_strategy(page_text, path.name, strategy, chunk_size, overlap)
        for c in chunks:
            all_chunks.append(
                Chunk(
                    text=c.text,
                    doc_id=path.name,
                    chunk_index=len(all_chunks),
                    char_start=c.char_start,
                    char_end=c.char_end,
                )
            )
    return all_chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest .txt and .md documents into ChromaDB with configurable chunking"
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=None,
        help="Optional single file or directory to ingest (.txt, .md)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory to scan for .txt and .md files (default: module-15/data)",
    )
    parser.add_argument(
        "--chunk-strategy",
        "--strategy",
        dest="chunk_strategy",
        choices=["fixed", "recursive", "sentence"],
        default="recursive",
        help="Chunking strategy (default: recursive)",
    )
    parser.add_argument(
        "--chunk-size",
        "--size",
        dest="chunk_size",
        type=int,
        default=400,
        help="Chunk size in characters (default: 400)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Overlap in characters (default: 50)",
    )
    parser.add_argument(
        "--persist-dir",
        default=str(MODULE_15_DIR / "data" / "chroma_db"),
        help="ChromaDB persist directory",
    )
    parser.add_argument(
        "--collection",
        default="rag_docs",
        help="Collection name (default: rag_docs)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview chunks without embedding or indexing",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    target = args.input_dir or args.file or (MODULE_15_DIR / "data")
    try:
        files = collect_input_files(target)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        return 1

    if not files:
        print(f"No .txt or .md files found under: {target}")
        return 1

    print("=" * 60)
    print("MODULE 15.8 EX 1 - DOCUMENT INGESTION CLI")
    print("=" * 60)
    print(f"Target:     {target}")
    print(f"Files:      {len(files)} ({', '.join(f.name for f in files)})")
    print(f"Strategy:   {args.chunk_strategy}, Size: {args.chunk_size}, Overlap: {args.overlap}")
    print(f"Collection: {args.collection}")

    all_chunks: List[Chunk] = []
    for fpath in files:
        file_chunks = create_document_chunks(
            fpath,
            strategy=args.chunk_strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        all_chunks.extend(file_chunks)
        print(f"  {fpath.name}: {len(file_chunks)} chunks")

    print(f"Total chunks created: {len(all_chunks)}")

    if args.dry_run:
        print("\n--- CHUNK PREVIEW (dry-run) ---")
        for i, c in enumerate(all_chunks[:5]):
            preview = c.text[:100].replace("\n", " ") + ("..." if len(c.text) > 100 else "")
            print(f"  [{i}] {c.doc_id} chunk={c.chunk_index} chars={c.char_start}-{c.char_end}")
            print(f"      {preview}")
        if len(all_chunks) > 5:
            print(f"  ... and {len(all_chunks) - 5} more chunks")
        return 0

    try:
        indexer = RAGIndexer(
            collection_name=args.collection,
            persist_dir=args.persist_dir,
        )
        added = indexer.index_chunks(all_chunks)
        print(f"Indexed {added} new chunks (deduplicated)")
        print(f"Total chunks in collection '{args.collection}': {indexer.total_chunks}")
        print(f"Sources: {indexer.indexed_sources()}")
        return 0
    except Exception as e:
        print(f"[SKIPPED - requires ChromaDB + Gemini embedding API]: {e}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
