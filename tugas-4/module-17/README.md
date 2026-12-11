# Module 17 - Conversation Memory & Persistent State

Source count: 11

- `17_1_memory_types.py` | offline | Base abstractions overview for window, summary, entity, and semantic memory.
- `17_2_window_memory.py` | offline | Fixed-size sliding window conversation memory (`WindowMemory`).
- `17_3_summary_memory.py` | api | Progressive conversation summarization (`SummaryMemory`) via 9Router LLM.
- `17_4_entity_memory.py` | api | Structured entity/attribute extraction and recall (`EntityMemory`).
- `17_5_persistent_session.py` | offline/api | SQLite cross-session history store (`PersistentSession`, cosine search support).
- `17_6_vector_memory.py` | api | Long-term semantic vector memory using Gemini embeddings and cosine recall.
- `17_7_memory_strategy.py` | offline | Decision helper (`recommend_memory_strategy`) mapping constraints to memory patterns.
- `17_8_exercise_01_hybrid_memory.py` | api | Exercise 1: `HybridMemory` merging recent `WindowMemory` turns with deduplicated `VectorMemory` hits.
- `17_8_exercise_02_auto_entity_extraction.py` | api | Exercise 2: Automatic post-turn entity extraction injected into subsequent system prompts.
- `17_8_exercise_03_search_history.py` | api | Exercise 3: Semantic `search_history` over past SQLite session messages.
- `17_8_exercise_04_memory_manager.py` | offline/api | Exercise 4: Multi-user `MemoryManager` and JSON export across isolated sessions.

Screenshot output in `output/` matches each source stem with `.png` extension.
