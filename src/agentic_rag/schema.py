"""Shared data structures."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


def stable_id(*parts: str) -> str:
    digest = hashlib.blake2b("||".join(parts).encode("utf-8"), digest_size=16).hexdigest()
    return str(uuid.UUID(hex=digest))


@dataclass(slots=True)
class Document:
    """A whole source file, before chunking."""

    id: str
    text: str
    source: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    id: str
    text: str
    doc_id: str
    source: str
    title: str = ""
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
        }

    @classmethod
    def from_payload(cls, chunk_id: str, payload: dict[str, Any]) -> Chunk:
        return cls(
            id=chunk_id,
            text=payload.get("text", ""),
            doc_id=payload.get("doc_id", ""),
            source=payload.get("source", ""),
            title=payload.get("title", ""),
            chunk_index=int(payload.get("chunk_index", 0)),
            metadata=payload.get("metadata") or {},
        )


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.chunk.text

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk.id,
            "text": self.chunk.text,
            "source": self.chunk.source,
            "title": self.chunk.title,
            "chunk_index": self.chunk.chunk_index,
            "score": round(self.score, 6),
            "scores": {k: round(v, 6) for k, v in self.scores.items()},
        }


@dataclass(slots=True)
class Citation:
    marker: str  # "S1"
    source: str
    title: str
    chunk_id: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentAnswer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    contexts: list[ScoredChunk] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "contexts": [c.to_dict() for c in self.contexts],
            "steps": self.steps,
            "trace_id": self.trace_id,
            "usage": self.usage,
            "latency_ms": round(self.latency_ms, 2),
            "confidence": round(self.confidence, 4),
        }
