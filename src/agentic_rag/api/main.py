"""FastAPI app: chat, streaming chat, search, ingest, health, metrics, traces."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agentic_rag import __version__
from agentic_rag.agent.pipeline import AgenticRAG
from agentic_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestRequest,
    SearchRequest,
    SearchResponse,
)
from agentic_rag.config import get_settings
from agentic_rag.obs.metrics import metrics
from agentic_rag.obs.tracing import get_tracer

log = logging.getLogger(__name__)

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    log.info("warming up models and index…")
    _state["rag"] = AgenticRAG(settings)
    metrics.indexed_chunks.set(_state["rag"].retriever.vector_store.count())
    log.info("ready: %d chunks indexed", _state["rag"].retriever.vector_store.count())
    yield
    _state.clear()


app = FastAPI(
    title="Agentic RAG",
    version=__version__,
    description="Hybrid retrieval + self-correcting agent, on fully open-source models.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def rag() -> AgenticRAG:
    instance = _state.get("rag")
    if instance is None:  # test clients that bypass lifespan
        instance = _state["rag"] = AgenticRAG()
    return instance


# ---------------------------------------------------------------------- chat
@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(request: ChatRequest) -> Any:
    result = rag().answer(
        request.question,
        history=[m.model_dump() for m in request.history],
        filters=request.filters,
    )
    return result.to_dict()


@app.post("/chat/stream", tags=["chat"])
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """SSE. One `step` event per graph node, then `answer`."""

    def generate():
        for event in rag().stream(
            request.question,
            history=[m.model_dump() for m in request.history],
            filters=request.filters,
        ):
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# -------------------------------------------------------------------- search
@app.post("/search", response_model=SearchResponse, tags=["retrieval"])
def search(request: SearchRequest) -> Any:
    import time

    started = time.perf_counter()
    hits = rag().retriever.retrieve(
        request.query,
        top_k=request.top_k,
        filters=request.filters,
        use_rerank=request.rerank,
        use_mmr=request.mmr,
    )
    return {
        "query": request.query,
        "results": [
            {
                "id": h.chunk.id,
                "text": h.chunk.text,
                "source": h.chunk.source,
                "title": h.chunk.title,
                "score": h.score,
                "scores": h.scores,
            }
            for h in hits
        ],
        "latency_ms": (time.perf_counter() - started) * 1000,
    }


# -------------------------------------------------------------------- ingest
@app.post("/ingest", tags=["index"])
def ingest(request: IngestRequest) -> dict:
    from agentic_rag.ingest.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    if request.text:
        chunks = pipeline.ingest_text(request.text, source=request.source, title=request.title)
        result = {"chunks": chunks, "source": request.source}
    elif request.paths:
        missing = [p for p in request.paths if not Path(p).exists()]
        if missing:
            raise HTTPException(status_code=400, detail=f"paths not found: {missing}")
        result = pipeline.ingest_paths([Path(p) for p in request.paths], force=request.force).to_dict()
    else:
        raise HTTPException(status_code=400, detail="provide either `text` or `paths`")

    _state.pop("rag", None)  # rebuild so the new chunks are actually searchable
    metrics.indexed_chunks.set(pipeline.store.count())
    return result


# ------------------------------------------------------------- introspection
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> Any:
    settings = get_settings()
    instance = rag()
    llm_status: dict[str, Any] = {"provider": settings.llm_provider, "model": settings.llm_model}
    checker = getattr(instance.llm, "health", None)
    if callable(checker):
        llm_status["reachable"] = bool(checker())
    count = instance.retriever.vector_store.count()
    return {
        "status": "ok" if count > 0 else "degraded",
        "llm": llm_status,
        "index": {"chunks": count, "bm25": instance.retriever.bm25.stats()},
        "version": __version__,
    }


@app.get("/stats", tags=["ops"])
def stats() -> dict:
    from agentic_rag.ingest.pipeline import IngestionPipeline

    return IngestionPipeline().stats()


@app.get("/metrics", tags=["ops"])
def prometheus_metrics() -> Response:
    payload, content_type = metrics.render()
    return Response(content=payload, media_type=content_type)


@app.get("/graph", tags=["ops"])
def graph() -> dict:
    return {"mermaid": rag().mermaid()}


@app.get("/traces", tags=["ops"])
def traces(limit: int = Query(default=25, ge=1, le=200)) -> dict:
    return {"traces": get_tracer().list_traces(limit)}


@app.get("/traces/{trace_id}", tags=["ops"])
def trace_detail(trace_id: str) -> dict:
    spans = get_tracer().spans(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail="unknown trace")
    return {"trace_id": trace_id, "spans": spans}
