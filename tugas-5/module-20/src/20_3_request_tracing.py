"""
Module 20 - Evaluation & Observability
Section 20.3: Request Tracing

In-process parent/child span `Tracer` and `traced_rag_query` matching Guide 20.3,
emitting structured JSON logs via `20_2_structured_logging.py`.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional
import uuid

TUGAS5_ROOT = Path(__file__).resolve().parents[2]
if str(TUGAS5_ROOT) not in sys.path:
    sys.path.insert(0, str(TUGAS5_ROOT))

from common_phase5 import load_module_from_path, sanitize_error

_log_mod = load_module_from_path(
    Path(__file__).with_name("20_2_structured_logging.py"),
    "mod20_structured_logging",
)
configure_logging = _log_mod.configure_logging
safe_log_extra = _log_mod.safe_log_extra

log = logging.getLogger("tracer")


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    parent_id: Optional[str] = None
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)

    def set(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def event(self, name: str, **attrs: Any) -> None:
        self.events.append({"name": name, "ts": time.perf_counter(), **attrs})

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
        }


class Tracer:
    def __init__(self):
        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs,
    ):
        tid = trace_id or str(uuid.uuid4())[:8]
        span = Span(
            name=name,
            trace_id=tid,
            parent_id=parent_id,
            attributes=dict(attrs),
        )
        try:
            yield span
        except Exception as e:
            span.status = "error"
            span.set("error.message", sanitize_error(e))
            raise
        finally:
            span.end_time = time.perf_counter()
            self._spans.append(span)
            log.info("Span completed", extra=safe_log_extra(span.to_dict()))

    def get_trace(self, trace_id: str) -> list[Span]:
        return [s for s in self._spans if s.trace_id == trace_id]

    def get_trace_dicts(self, trace_id: str) -> list[dict]:
        return [s.to_dict() for s in self.get_trace(trace_id)]

    def clear(self) -> None:
        self._spans.clear()


tracer = Tracer()


def _extract_top_score(chunks: list[Any]) -> float:
    if not chunks:
        return 0.0
    first = chunks[0]
    if isinstance(first, dict):
        return float(first.get("score", 0.0))
    return float(getattr(first, "score", 0.0))


def traced_rag_query(question: str, retriever: Any, generator: Callable) -> dict:
    """Execute a traced RAG query with root, retrieve, and generate spans (Guide 20.3)."""
    tid = str(uuid.uuid4())[:8]

    with tracer.span("rag_request", trace_id=tid, question=question[:80]) as root:
        with tracer.span("retrieve", trace_id=tid, parent_id=root.span_id) as ret:
            if hasattr(retriever, "retrieve"):
                chunks = retriever.retrieve(question, k=5)
            else:
                chunks = retriever(question)
            ret.set("chunks_returned", len(chunks))
            ret.set("top_score", _extract_top_score(chunks))

        with tracer.span("generate", trace_id=tid, parent_id=root.span_id) as gen:
            answer = generator(question, chunks)
            gen.set("answer_chars", len(answer))

        root.set("total_chunks", len(chunks))
        return {"answer": answer, "trace_id": tid}


if __name__ == "__main__":
    configure_logging("INFO")

    class _DemoRetriever:
        def retrieve(self, q: str, k: int = 5):
            time.sleep(0.01)
            return [
                {"text": f"Context note on {q}", "score": 0.91, "source": "guide.md"},
                {"text": "Secondary reference", "score": 0.82, "source": "notes.md"},
            ][:k]

    def _demo_generator(q: str, chunks: list[dict[str, Any]]) -> str:
        time.sleep(0.01)
        return f"Grounded summary for '{q}' using {len(chunks)} chunks."

    result = traced_rag_query("What is RAG tracing?", _DemoRetriever(), _demo_generator)
    spans = tracer.get_trace_dicts(result["trace_id"])
    print(json.dumps({"result": result, "spans": spans}, indent=2))
