# Project 03 - Multi-Agent Content Studio

CrewAI 4-agent sequential content generation pipeline (`Researcher`, `Outliner`, `Writer`, `SEO Editor`) orchestrated behind a FastAPI async job queue (HTTP `202` + SSE progress stream) and a Streamlit frontend.

## Files

- `backend/main.py`: FastAPI job queue server (`127.0.0.1:8000`) with `POST /jobs`, `GET /jobs/{job_id}`, and SSE stream endpoints.
- `backend/crew.py`: Sequential CrewAI `ContentCrew` configured with 9Router OpenAI-compatible LLM (`openai/cx/gpt-6-luna`).
- `backend/jobs.py`: Async in-memory `JobManager` tracking stage lifecycle and final Markdown output.
- `backend/tools.py`: Custom CrewAI `BaseTool` implementations (`WordCountTool`, `SEOAnalyserTool`, and labeled `MOCK` `ResearchSummaryTool`).
- `frontend/app.py`: Streamlit studio UI (`127.0.0.1:8501`) with real-time step progress and `.md` export.
- `output/`: `project_03_terminal.png` and `project_03_ui.png`.
