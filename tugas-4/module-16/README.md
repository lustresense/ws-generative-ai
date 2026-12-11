# Module 16 - Advanced RAG Patterns & Evaluation

Source count: 10

- `16_1_hyde.py` | api | Hypothetical Document Embeddings (`generate_hypothetical_document`, `hyde_retrieve`).
- `16_2_self_query.py` | api | Natural-language to ChromaDB metadata filter parsing (`self_query_parse`, `apply_filters_to_chroma`).
- `16_3_rrf.py` | offline | Reciprocal Rank Fusion (`reciprocal_rank_fusion`) combining multiple ranked result lists.
- `16_4_hybrid_search.py` | api | Hybrid BM25 + dense semantic search (`HybridSearchEngine`) blended via RRF.
- `16_5_multi_hop.py` | api | Iterative multi-hop retrieval and reasoning (`multi_hop_rag`, `extract_follow_up_queries`).
- `16_6_rag_evaluation.py` | api | LLM-as-judge RAG metrics (`evaluate_faithfulness`, `evaluate_answer_relevance`, `evaluate_context_recall`).
- `16_7_exercise_01_hyde_comparison.py` | api | Exercise 1: Comparing standard retrieval vs HyDE vs HyDE + original query across 10 test cases.
- `16_7_exercise_02_self_query.py` | api | Exercise 2: Self-query filter extraction across 5 metadata fields on 15 test queries.
- `16_7_exercise_03_hybrid_rrf_precision.py` | api | Exercise 3: Comparing Precision@3 across BM25, Dense, HyDE, and combined RRF.
- `16_7_exercise_04_eval_dashboard.py` | api | Exercise 4: `RAGEvalDashboard` running 20 evaluation cases and exporting CSV + Markdown reports to `output/`.

Screenshot output in `output/` matches each source stem with `.png` extension.
