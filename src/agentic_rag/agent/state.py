"""State object passed between graph nodes."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.schema import Citation, ScoredChunk


@dataclass
class RAGState:
    question: str
    history: list[dict[str, str]] = field(default_factory=list)
    filters: dict[str, Any] | None = None

    # planning
    route: str = "vectorstore"
    sub_queries: list[str] = field(default_factory=list)
    tried_queries: list[str] = field(default_factory=list)
    plan_reasoning: str = ""

    # retrieval
    contexts: list[ScoredChunk] = field(default_factory=list)
    grade_scores: list[float] = field(default_factory=list)
    grade_verdict: str = ""
    missing: str = ""
    retrieval_rounds: int = 0
    max_rounds: int = 3

    # generation
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    critique: dict[str, Any] = field(default_factory=dict)
    generation_attempts: int = 0

    # bookkeeping
    steps: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    errors: list[str] = field(default_factory=list)
    trace_id: str = ""
    started_at: float = field(default_factory=time.perf_counter)

    # -------------------------------------------------------------- helpers
    def log_step(self, node: str, **details: Any) -> None:
        self.steps.append(
            {
                "node": node,
                "at_ms": round((time.perf_counter() - self.started_at) * 1000, 1),
                **details,
            }
        )

    def add_usage(self, usage) -> None:
        self.usage["prompt_tokens"] += getattr(usage, "prompt_tokens", 0)
        self.usage["completion_tokens"] += getattr(usage, "completion_tokens", 0)

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000

    @property
    def confidence(self) -> float:
        """Rough signal: mean grade x critic agreement x whether anything was cited."""
        if not self.contexts:
            return 0.0
        grade = (
            sum(self.grade_scores) / len(self.grade_scores) if self.grade_scores else 0.5
        )
        critic = 1.0 if self.critique.get("verdict") == "accept" else 0.6
        if self.critique.get("grounded") is False:
            critic *= 0.5
        cited = 1.0 if "[S" in self.answer else 0.7
        if self.abstained:
            return min(0.35, grade)
        return round(min(1.0, grade * critic * cited), 4)

    @property
    def abstained(self) -> bool:
        return "do not contain enough information" in self.answer.lower()
