# Tugas 6 - Portfolio Projects

Folder ini berisi pengumpulan Tugas 6 dari Workshop Python Gen AI, berdasarkan materi Phase 6 - Capstone Portfolio Projects.

## Identitas

| Data | Keterangan |
|---|---|
| Nama | FARCHAN DEANO MUHAMMAD |
| NRP | 5323600012 |
| Program Studi | Teknologi Rekayasa Multimedia |

## Cakupan Tugas

| Project | Materi |
|---|---|
| [Project 01](./project-01-research-assistant) | AI Research Assistant (RAG + Document Upload + Citations) |
| [Project 02](./project-02-autonomous-agent) | Autonomous AI Agent (LangGraph ReAct + FastAPI + SSE + SQLite) |
| [Project 03](./project-03-content-studio) | Multi-Agent Content Studio (CrewAI 4-Agent Pipeline + FastAPI + SSE) |

Tugas ini mencakup **3 aplikasi end-to-end** dengan antarmuka Streamlit, API FastAPI (Project 02 & 03), dan output screenshot terminal serta web UI pada masing-masing folder `output/`.

## Struktur Folder

```text
tugas-6/
|- README.md
|- project-01-research-assistant/
|  |- README.md
|  |- app.py
|  |- src/
|  |- data/
|  `- output/
|- project-02-autonomous-agent/
|  |- README.md
|  |- backend/
|  |- frontend/
|  `- output/
`- project-03-content-studio/
   |- README.md
   |- backend/
   |- frontend/
   `- output/
```

## Provider & Model

- **Embeddings (Project 01)**: Gemini OpenAI-compatible (`gemini-embedding-2`) + ChromaDB
- **Anthropic SDK via 9Router (Project 01 & 02)**: `nvidia/nvidia/nemotron-3-ultra-550b-a55b`
- **OpenAI SDK / CrewAI via 9Router (Project 03)**: `openai/cx/gpt-6-luna`

*Semua output gambar di folder `output/` adalah hasil eksekusi terminal dan antarmuka Streamlit lokal.*
