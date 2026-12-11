"""
Module 20 - Evaluation & Observability
Section 20.6: Metrics Dashboard

Streamlit GenAI metrics dashboard matching Guide 20.6 (`MetricsStore`, `get_metrics`),
explicitly labeled as a simulated MOCK metrics store for offline demo visualization.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
import random
import time

import pandas as pd
import streamlit as st


@dataclass
class MetricsStore:
    """Mock metrics store (replace with your real SQLite/Prometheus metrics backend)."""

    latencies: deque = field(default_factory=lambda: deque(maxlen=500))
    token_costs: deque = field(default_factory=lambda: deque(maxlen=500))
    eval_scores: dict = field(default_factory=lambda: defaultdict(list))
    request_count: int = 0
    error_count: int = 0


@st.cache_resource
def get_metrics() -> MetricsStore:
    """Return a cached MOCK metrics store seeded with simulated historical samples."""
    store = MetricsStore()
    rng = random.Random(42)
    for _ in range(200):
        store.latencies.append(max(10.0, rng.gauss(450, 80)))
        store.token_costs.append(max(0.0001, rng.gauss(0.004, 0.001)))
        store.eval_scores["faithfulness"].append(max(0.0, min(1.0, rng.gauss(0.85, 0.08))))
        store.eval_scores["answer_relevance"].append(max(0.0, min(1.0, rng.gauss(0.88, 0.06))))
        store.eval_scores["hallucination"].append(max(0.0, min(1.0, rng.gauss(0.92, 0.05))))
    store.request_count = 1420
    store.error_count = 12
    return store


def render_dashboard() -> None:
    st.set_page_config(page_title="GenAI Metrics", page_icon="📊", layout="wide")
    st.title("📊 GenAI System Metrics (MOCK Metrics Store)")
    st.info(
        "Simulated **MOCK metrics store** for dashboard preview (Guide 20.6). "
        "Replace `get_metrics()` with your real SQLite/Prometheus backend in production."
    )

    metrics = get_metrics()

    k1, k2, k3, k4 = st.columns(4)
    latencies = list(metrics.latencies)
    costs = list(metrics.token_costs)

    k1.metric("Total Requests (MOCK)", f"{metrics.request_count:,}")
    k2.metric(
        "Error Rate",
        f"{metrics.error_count / max(metrics.request_count, 1):.1%}",
    )
    k3.metric("Avg Latency", f"{sum(latencies) / max(len(latencies), 1):.0f}ms")
    k4.metric("Avg Cost/Request (MOCK)", f"${sum(costs) / max(len(costs), 1):.5f}")

    st.divider()

    col_lat, col_eval = st.columns(2)

    with col_lat:
        st.subheader("Latency Distribution (ms)")
        sorted_lat = sorted(latencies)
        n = len(sorted_lat)
        if n > 0:
            p50 = sorted_lat[n // 2]
            p95 = sorted_lat[min(n - 1, int(n * 0.95))]
            p99 = sorted_lat[min(n - 1, int(n * 0.99))]
            st.write(f"P50: **{p50:.0f}ms** | P95: **{p95:.0f}ms** | P99: **{p99:.0f}ms**")
            bucketed = (
                pd.DataFrame({"latency_ms": sorted_lat})
                .assign(bucket=lambda df: (df["latency_ms"] // 50) * 50)
                .groupby("bucket")
                .size()
            )
            st.bar_chart(bucketed)

    with col_eval:
        st.subheader("Evaluation Scores (LLM-as-judge)")
        for metric, values in metrics.eval_scores.items():
            avg = sum(values) / max(len(values), 1)
            colour = "🟢" if avg >= 0.8 else "🟡" if avg >= 0.6 else "🔴"
            st.progress(max(0.0, min(1.0, avg)), text=f"{colour} {metric}: {avg:.3f}")

    st.divider()

    st.subheader("Cost per Request (rolling MOCK)")
    cost_df = pd.DataFrame({"cost_usd": costs}).rolling(20).mean().dropna()
    st.line_chart(cost_df)

    if st.button("Refresh metrics"):
        st.rerun()

    st.caption(f"Last updated: {time.strftime('%H:%M:%S')}")


if __name__ == "__main__":
    render_dashboard()
