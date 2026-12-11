# Module 19 - FastAPI Backends & SSE Streaming

Source count: 13

- `19_1_lifespan.py` | fastapi | FastAPI lifespan startup/shutdown resource handler and `GET /health`.
- `19_2_pydantic_models.py` | offline | Pydantic v2 request/response validation schemas for Chat, Embeddings, RAG, and Health.
- `19_3_cors_middleware.py` | fastapi | FastAPI CORSMiddleware configuration with explicit allowed origins (`GET /api/data`).
- `19_4_chat_non_streaming.py` | fastapi/api | Authenticated `POST /chat` endpoint (`X-API-Key`), validation, and sanitized errors.
- `19_5_sse_streaming.py` | fastapi/api | Server-Sent Events streaming chat completion endpoint (`POST /chat/stream`).
- `19_6_rag_endpoints.py` | fastapi/api | End-to-end RAG REST endpoints (`POST /ingest`, `POST /retrieve`, `POST /rag`).
- `19_7_background_logging.py` | fastapi/api | Non-blocking SQLite and in-memory interaction logging via FastAPI `BackgroundTasks`.
- `19_8_rate_limiting.py` | fastapi | Asyncio-safe token bucket rate limiter middleware (`GET /`).
- `19_9_health_metrics.py` | fastapi | Health check endpoint (`GET /health`) paired with Prometheus instrumentation.
- `19_10_exercise_01_embed_endpoint.py` | fastapi/api | Exercise 1: `POST /v1/embed` batch validation (max 100 items) with Gemini embeddings.
- `19_10_exercise_02_conversation_store.py` | fastapi/api | Exercise 2: SQLite `ConversationStore` with `POST /v1/chat` and `GET /v1/sessions/{session_id}`.
- `19_10_exercise_03_prometheus_metrics.py` | fastapi | Exercise 3: Prometheus HTTP & custom `llm_tokens_total` metrics exposed at `/metrics`.
- `19_10_exercise_04_sse_integration_test.py` | offline | Exercise 4: ASGI SSE streaming integration check asserting token chunks and `done` event.

Screenshot output in `output/` matches each source stem with `.png` extension.
