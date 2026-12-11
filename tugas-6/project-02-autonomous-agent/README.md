# Project 02 - Autonomous AI Agent

LangGraph ReAct autonomous agent with custom tools (`calculator`, `python_repl`, `web_search` mock, `get_datetime`, `save_note`), SQLite persistent sessions/notes, FastAPI SSE streaming backend, and Streamlit UI.

## Files

- `backend/main.py`: FastAPI API (`127.0.0.1:8000`) with `/health`, `/agent/query`, `/agent/stream` (SSE), and session/note endpoints.
- `backend/agent.py`: LangGraph `StateGraph` ReAct loop with `MemorySaver` checkpointing and Anthropic tool calling.
- `backend/tools.py`: Safe AST math evaluator, restricted Python REPL with timeout, datetime, SQLite notes, and labeled `MOCK` web search.
- `backend/memory.py`: Persistent SQLite message & note store (`SessionStore`).
- `backend/models.py`: Pydantic request/response schemas.
- `frontend/app.py`: Streamlit SSE streaming UI (`127.0.0.1:8501`) with tool-step badges and note sidebar.
- `output/`: `project_02_terminal.png` and `project_02_ui.png`.
