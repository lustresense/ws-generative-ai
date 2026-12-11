# Module 20 - Evaluation, Logging & Observability

Source count: 10

- `20_2_structured_logging.py` | offline | Single-line JSON structured logging (`JSONFormatter`) and sensitive query redaction middleware.
- `20_3_request_tracing.py` | offline | Parent/child span `Tracer` emitting JSON timing traces for `traced_rag_query`.
- `20_4_llm_as_judge.py` | api | Automated faithfulness, answer relevance, hallucination, and conciseness LLM evaluation.
- `20_5_regression_testing.py` | offline | Baseline regression checker (`RegressionSuite`, `run_regression_check`) with threshold gating.
- `20_6_metrics_dashboard.py` | ui | Streamlit GenAI metrics dashboard visualizing latency, token usage, and eval trends.
- `20_7_production_checklist.py` | offline | 21-item GenAI production readiness verification checklist runner.
- `20_8_exercise_01_traces.py` | fastapi/api | Exercise 1: Instrumented FastAPI `POST /rag` + `GET /traces/{trace_id}` with 4 child spans.
- `20_8_exercise_02_nightly_eval.py` | offline | Exercise 2: Batch 50-pair SQLite nightly evaluation saving JSON reports under `data/eval_runs/`.
- `20_8_exercise_03_hallucination_monitor.py` | fastapi | Exercise 3: Sampled SQLite hallucination monitor exposing `GET /monitoring/hallucination-rate`.
- `20_8_exercise_04_cost_attribution.py` | fastapi | Exercise 4: Token cost attribution tracker exposing `GET /analytics/cost/daily`.

Screenshot output in `output/` matches each source stem with `.png` extension (plus `_terminal.png` for the Streamlit dashboard).
