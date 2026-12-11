# Project 01 - AI Research Assistant

Full-stack Streamlit RAG application with multi-document upload (PDF/TXT/MD), ChromaDB persistence, Gemini embeddings (`gemini-embedding-2`), and inline `[Source N]` streaming citations.

## Files

- `app.py`: Main Streamlit web UI (`streamlit run app.py --server.address 127.0.0.1 --server.port 8501`).
- `src/ingestion.py`: PDF (`pdfplumber`), TXT, and MD loader plus paragraph-aware chunker.
- `src/indexer.py`: Persistent ChromaDB `ResearchIndex` with SHA-256 deduplication and source deletion.
- `src/retriever.py`: Cosine similarity retriever with source filtering.
- `src/generator.py`: Anthropic SDK streaming RAG response generator via 9Router.
- `src/citations.py`: Inline `[Source N]` badge extraction and reference formatter.
- `data/`: Sample documents (`rag_architecture_notes.txt`, `llm_agents_overview.md`).
- `output/`: `project_01_terminal.png` and `project_01_ui.png`.
