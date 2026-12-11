# Tugas 4 - RAG & Memory Systems

Folder ini berisi pengumpulan Tugas 4 dari Workshop Python Gen AI, berdasarkan materi Phase 4 - RAG & Memory Systems.

## Identitas

| Data | Keterangan |
|---|---|
| Nama | FARCHAN DEANO MUHAMMAD |
| NRP | 5323600012 |
| Program Studi | Teknologi Rekayasa Multimedia |

## Cakupan Tugas

| Modul | Materi |
|---|---|
| [Module 15](./module-15) | RAG Fundamentals & Chunking Strategies |
| [Module 16](./module-16) | Advanced RAG Patterns & Evaluation |
| [Module 17](./module-17) | Conversation Memory & Persistent State |

Tugas ini mencakup **34 source Python runnable** dan **12 exercise**. File exercise ditandai dengan `_exercise_` pada namanya.

## Struktur Folder

```text
tugas-4/
|- README.md
|- module-15/
|  |- README.md
|  |- src/
|  |- data/
|  `- output/
|- module-16/
|  |- README.md
|  |- src/
|  |- data/
|  `- output/
`- module-17/
   |- README.md
   |- src/
   |- data/
   `- output/
```

Setiap folder `src/` berisi source code materi dan exercise. Folder `output/` berisi screenshot hasil eksekusi terminal dan report evaluasi RAG. Folder `data/` menyimpan dokumen uji, pasangan QA, kasus uji self-query, dan data percakapan.

## Provider & Model

- **OpenAI SDK via 9Router**: `cx/gpt-6-luna`
- **Anthropic SDK via 9Router**: `nvidia/nvidia/nemotron-3-ultra-550b-a55b`
- **Embeddings**: Gemini OpenAI-compatible (`gemini-embedding-2`, 3072 dimensi)
- **Vector DB & Storage**: ChromaDB (local persistent) & SQLite

*Semua output gambar di folder `output/` adalah hasil eksekusi source.*
