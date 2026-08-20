"""Cross-encoder reranking.

A bi-encoder scores query and passage separately; a cross-encoder reads them
together and is much better at it, but can't be precomputed so it can't run over
a whole corpus. Retrieve wide and cheap, rerank narrow and expensive.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from agentic_rag.schema import ScoredChunk

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]: ...


class NoopReranker:
    """Keeps fusion order. Used when reranking is off, or in test mode."""

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        return list(candidates)[:top_n]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker %s", self.model_name)
            self._model = CrossEncoder(self.model_name, device=self._device)
        return self._model

    def rerank(self, query: str, candidates: Sequence[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        candidates = list(candidates)
        if not candidates:
            return []
        try:
            scores = self.model.predict(
                [(query, candidate.chunk.text) for candidate in candidates]
            )
        except Exception as exc:
            log.error("reranking failed (%s); falling back to fusion order", exc)
            return candidates[:top_n]

        for candidate, score in zip(candidates, scores):
            value = float(score)
            candidate.scores["rerank"] = value
            candidate.score = _sigmoid(value)
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_n]


def _sigmoid(x: float) -> float:
    import math

    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)
