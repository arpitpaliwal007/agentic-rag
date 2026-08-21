"""Prometheus metrics, with no-ops if prometheus_client isn't installed."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger(__name__)

try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

    PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    PROMETHEUS_AVAILABLE = False


class _NoopMetric:
    def labels(self, *args, **kwargs) -> _NoopMetric:
        return self

    def inc(self, *args, **kwargs) -> None: ...
    def observe(self, *args, **kwargs) -> None: ...
    def set(self, *args, **kwargs) -> None: ...


class Metrics:
    """App metrics. Import `metrics` and use it."""

    def __init__(self) -> None:
        if not PROMETHEUS_AVAILABLE:
            self.registry = None
            self.queries = self.errors = self.tokens = _NoopMetric()
            self.stage_latency = self.retrieval_score = self.retries = _NoopMetric()
            self.indexed_chunks = self.abstentions = _NoopMetric()
            return

        self.registry = CollectorRegistry()
        self.queries = Counter(
            "agentic_rag_queries_total", "Questions answered", ["route", "status"],
            registry=self.registry,
        )
        self.errors = Counter(
            "agentic_rag_errors_total", "Unhandled errors", ["stage"], registry=self.registry
        )
        self.tokens = Counter(
            "agentic_rag_tokens_total", "LLM tokens", ["kind"], registry=self.registry
        )
        self.stage_latency = Histogram(
            "agentic_rag_stage_seconds",
            "Latency per pipeline stage",
            ["stage"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.retrieval_score = Histogram(
            "agentic_rag_retrieval_score",
            "Top-1 retrieval score",
            buckets=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=self.registry,
        )
        self.retries = Counter(
            "agentic_rag_retries_total", "Retrieval/generation retries", ["reason"],
            registry=self.registry,
        )
        self.abstentions = Counter(
            "agentic_rag_abstentions_total", "Answers that declined for lack of evidence",
            registry=self.registry,
        )
        self.indexed_chunks = Gauge(
            "agentic_rag_indexed_chunks", "Chunks currently indexed", registry=self.registry
        )

    @contextmanager
    def timer(self, stage: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.stage_latency.labels(stage=stage).observe(time.perf_counter() - started)

    def render(self) -> tuple[bytes, str]:
        if not PROMETHEUS_AVAILABLE or self.registry is None:
            return b"# prometheus_client not installed\n", "text/plain"
        return generate_latest(self.registry), "text/plain; version=0.0.4; charset=utf-8"


metrics = Metrics()
