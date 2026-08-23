from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=20)
    filters: dict[str, Any] | None = None


class CitationOut(BaseModel):
    marker: str
    source: str
    title: str
    chunk_id: str
    snippet: str


class ContextOut(BaseModel):
    id: str
    text: str
    source: str
    title: str
    score: float
    scores: dict[str, float] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    contexts: list[ContextOut]
    steps: list[dict[str, Any]]
    trace_id: str
    usage: dict[str, int]
    latency_ms: float
    confidence: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=50)
    filters: dict[str, Any] | None = None
    rerank: bool = True
    # MMR trades relevance for diversity; the agent wants it, a search box does not.
    mmr: bool = False


class SearchResponse(BaseModel):
    query: str
    results: list[ContextOut]
    latency_ms: float


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    text: str | None = None
    source: str = "inline"
    title: str = ""
    force: bool = False


class HealthResponse(BaseModel):
    status: str
    llm: dict[str, Any]
    index: dict[str, Any]
    version: str
