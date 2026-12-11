# Tugas 5 - Deployment & Production

Folder ini berisi pengumpulan Tugas 5 dari Workshop Python Gen AI, berdasarkan materi Phase 5 - Deployment & Production.

## Identitas

| Data | Keterangan |
|---|---|
| Nama | FARCHAN DEANO MUHAMMAD |
| NRP | 5323600012 |
| Program Studi | Teknologi Rekayasa Multimedia |

## Cakupan Tugas

| Modul | Materi |
|---|---|
| [Module 18](./module-18) | Building AI Apps with Streamlit |
| [Module 19](./module-19) | FastAPI Backends & SSE Streaming |
| [Module 20](./module-20) | Evaluation, Logging, Tracing & Production Monitoring |

Tugas ini mencakup **32 source Python utama**, **5 multipage page modules**, dan **12 exercise**. File exercise ditandai dengan `_exercise_` pada namanya.

## Struktur Folder

```text
tugas-5/
|- README.md
|- module-18/
|  |- README.md
|  |- pages/
|  |- src/
|  `- output/
|- module-19/
|  |- README.md
|  |- src/
|  `- output/
`- module-20/
   |- README.md
   |- src/
   |- data/
   `- output/
```

Setiap folder `src/` berisi source code aplikasi Streamlit, API FastAPI, maupun skrip evaluasi/observability. Folder `output/` berisi screenshot terminal eksekusi dan screenshot tampilan web UI Streamlit. Folder `data/` pada Module 20 berisi hasil baseline, evaluasi berkala, serta laporan kesiapan produksi.

## Provider & Model

- **OpenAI SDK via 9Router**: `cx/gpt-6-luna`
- **Anthropic SDK via 9Router**: `nvidia/nvidia/nemotron-3-ultra-550b-a55b`
- **Embeddings**: Gemini OpenAI-compatible (`gemini-embedding-2`)
- **UI & Backend**: Streamlit (`127.0.0.1`), FastAPI + Uvicorn (`127.0.0.1`), ChromaDB, SQLite, Prometheus Metrics

*Semua output gambar di folder `output/` adalah hasil eksekusi terminal dan antarmuka Streamlit lokal.*
