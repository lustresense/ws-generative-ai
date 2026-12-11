# Module 15 - RAG Fundamentals & Chunking

Source count: 13

- `15_1_rag_architecture.py` | offline | The 3-stage RAG architecture (indexing, retrieval, generation) and common failure modes.
- `15_2a_fixed_chunking.py` | offline | Fixed-size character chunking (`Chunk`, `fixed_char_chunk`) with overlap safeguards.
- `15_2b_recursive_chunking.py` | offline | Recursive character splitting (`recursive_split`) preserving semantic boundaries.
- `15_2c_sentence_chunking.py` | offline | Sentence-aware chunking (`sentence_chunk`) and document-type strategy guide.
- `15_3_embedding_indexing.py` | api | Persistent ChromaDB indexing (`RAGIndexer`) using Gemini OpenAI-compatible embeddings.
- `15_4_retrieval_pipeline.py` | api | Semantic retrieval (`RAGRetriever`) with cosine score conversion and metadata filtering.
- `15_5_context_prompt_builder.py` | offline | Context budget management and prompt formatting (`RAGPromptBuilder`).
- `15_6_reranking.py` | api | LLM-based passage reranking (`llm_rerank`, `retrieve_and_rerank`) via 9Router.
- `15_7_rag_pipeline.py` | api | End-to-end `RAGPipeline` combining indexing, retrieval, reranking, and generation.
- `15_8_exercise_01_ingest_cli.py` | api/offline | Exercise 1: CLI document ingestion supporting recursive/fixed/sentence strategies and `--dry-run`.
- `15_8_exercise_02_chunk_quality_scorer.py` | offline | Exercise 2: `ChunkQualityScorer` evaluating sentence length, boundary breaks, and coherence.
- `15_8_exercise_03_chunk_size_comparison.py` | api | Exercise 3: Comparing chunk sizes (256, 512, 1024) on Precision@3 and Hit@3.
- `15_8_exercise_04_query_expansion.py` | api | Exercise 4: LLM multi-query expansion merged with Reciprocal Rank Fusion.

Screenshot output in `output/` matches each source stem with `.png` extension.
