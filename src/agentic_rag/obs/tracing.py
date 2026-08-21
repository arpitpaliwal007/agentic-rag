"""Span tracing.

An answer is the product of a dozen decisions: which sub-queries got planned,
what each retriever returned, how the grader scored it, whether the critic forced
a retry. When the answer is wrong the trace is the only thing that tells you
which step broke. One JSONL file per trace so it can be replayed offline;
optionally forwarded to an OTLP collector.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_current_trace: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentic_rag_trace_id", default=None
)
_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentic_rag_span_id", default=None
)


def current_trace_id() -> str | None:
    return _current_trace.get()


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None = None
    start_ns: int = field(default_factory=time.time_ns)
    end_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        if self.end_ns is None:
            return 0.0
        return (self.end_ns - self.start_ns) / 1e6

    def set(self, **attributes: Any) -> Span:
        self.attributes.update(attributes)
        return self

    def event(self, name: str, **attributes: Any) -> Span:
        self.events.append({"name": name, "ts": time.time_ns(), "attributes": attributes})
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "error": self.error,
            "attributes": _jsonable(self.attributes),
            "events": _jsonable(self.events),
        }


class Tracer:
    def __init__(self, trace_dir: Path, *, enabled: bool = True, otlp_endpoint: str | None = None):
        self.trace_dir = Path(trace_dir)
        self.enabled = enabled
        self.otlp_endpoint = otlp_endpoint
        self._lock = threading.Lock()
        self._buffers: dict[str, list[Span]] = {}
        if enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ api
    def new_trace(self, name: str = "request") -> str:
        trace_id = uuid.uuid4().hex
        _current_trace.set(trace_id)
        _current_span.set(None)
        with self._lock:
            self._buffers[trace_id] = []
        return trace_id

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        trace_id = _current_trace.get() or self.new_trace(name)
        parent_id = _current_span.get()
        span = Span(
            name=name,
            trace_id=trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent_id,
            attributes=dict(attributes),
        )
        token = _current_span.set(span.span_id)
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end_ns = time.time_ns()
            _current_span.reset(token)
            self._record(span)

    def _record(self, span: Span) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._buffers.setdefault(span.trace_id, []).append(span)
        try:
            path = self.trace_dir / f"{span.trace_id}.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(span.to_dict()) + "\n")
        except OSError as exc:
            log.warning("could not persist span: %s", exc)
        if self.otlp_endpoint:
            self._export_otlp(span)

    def spans(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            buffered = self._buffers.get(trace_id)
        if buffered:
            return [s.to_dict() for s in buffered]
        path = self.trace_dir / f"{trace_id}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def list_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.trace_dir.exists():
            return []
        files = sorted(
            self.trace_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:limit]
        out = []
        for file in files:
            spans = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
            if not spans:
                continue
            root = min(spans, key=lambda s: s["start_ns"])
            out.append(
                {
                    "trace_id": file.stem,
                    "root": root["name"],
                    "spans": len(spans),
                    "duration_ms": round(
                        (max(s["end_ns"] or 0 for s in spans) - root["start_ns"]) / 1e6, 2
                    ),
                    "status": "error" if any(s["status"] == "error" for s in spans) else "ok",
                    "question": root["attributes"].get("question", ""),
                    "started_at": root["start_ns"],
                }
            )
        return out

    def _export_otlp(self, span: Span) -> None:
        """Best-effort OTLP/HTTP export. Must never raise into the request path."""
        try:
            import httpx

            payload = {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                {"key": "service.name", "value": {"stringValue": "agentic-rag"}}
                            ]
                        },
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": span.trace_id,
                                        "spanId": span.span_id,
                                        "parentSpanId": span.parent_id or "",
                                        "name": span.name,
                                        "startTimeUnixNano": str(span.start_ns),
                                        "endTimeUnixNano": str(span.end_ns or span.start_ns),
                                        "attributes": [
                                            {"key": k, "value": {"stringValue": str(v)[:512]}}
                                            for k, v in span.attributes.items()
                                        ],
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
            httpx.post(f"{self.otlp_endpoint}/v1/traces", json=payload, timeout=2.0)
        except Exception as exc:
            log.debug("otlp export failed: %s", exc)


_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    global _tracer
    if _tracer is None:
        from agentic_rag.config import get_settings

        settings = get_settings()
        _tracer = Tracer(
            settings.trace_dir,
            enabled=settings.trace_enabled,
            otlp_endpoint=settings.otlp_endpoint,
        )
    return _tracer


@contextmanager
def trace_span(name: str, **attributes: Any) -> Iterator[Span]:
    with get_tracer().span(name, **attributes) as span:
        yield span


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
