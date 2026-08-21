"""Assembles the nodes into the agentic RAG graph and runs it.

    plan ──┬─ direct ─────────────────────────────────► finalize
           ├─ agent (ReAct tool loop) ────────────────► generate
           └─ vectorstore/web ─► retrieve ─► grade ─┬─► generate ─► critique ─┬─► finalize
                                     ▲              │                          │
                                     └── rewrite ◄──┴──────────────────────────┘
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from agentic_rag.agent.graph import END, Graph
from agentic_rag.agent.nodes import (
    CritiqueNode,
    DirectAnswerNode,
    FinalizeNode,
    GenerateNode,
    GradeNode,
    PlanNode,
    RetrieveNode,
    RewriteNode,
    ToolAgentNode,
    route_after_critique,
    route_after_grade,
    route_from_plan,
)
from agentic_rag.agent.state import RAGState
from agentic_rag.agent.tools import build_default_registry
from agentic_rag.config import Settings, get_settings
from agentic_rag.llm.factory import get_llm
from agentic_rag.obs.metrics import metrics
from agentic_rag.obs.tracing import get_tracer, trace_span
from agentic_rag.schema import AgentAnswer
from agentic_rag.store import build_retriever

log = logging.getLogger(__name__)

CORPUS_DESCRIPTION = (
    "Technical documentation about retrieval-augmented generation, chunking, hybrid "
    "retrieval, reranking, agentic RAG patterns, open embedding models, model serving "
    "with vLLM, and RAG evaluation, plus whatever else has been ingested."
)


class AgenticRAG:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm=None,
        retriever=None,
        corpus_description: str = CORPUS_DESCRIPTION,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or get_llm(self.settings)
        self.retriever = retriever or build_retriever(self.settings)
        self.registry = build_default_registry(self.retriever, self.settings)
        kwargs = dict(
            llm=self.llm,
            retriever=self.retriever,
            registry=self.registry,
            settings=self.settings,
            corpus_description=corpus_description,
        )
        self.nodes = {
            "plan": PlanNode(**kwargs),
            "retrieve": RetrieveNode(**kwargs),
            "grade": GradeNode(**kwargs),
            "rewrite": RewriteNode(**kwargs),
            "tool_agent": ToolAgentNode(**kwargs),
            "direct": DirectAnswerNode(**kwargs),
            "generate": GenerateNode(**kwargs),
            "critique": CritiqueNode(**kwargs),
            "finalize": FinalizeNode(**kwargs),
        }
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ graph
    def _build_graph(self) -> Graph:
        graph = Graph("plan", max_steps=24)
        for name, node in self.nodes.items():
            graph.add_node(name, node)

        graph.add_conditional_edges(
            "plan",
            route_from_plan,
            {
                "vectorstore": "retrieve",
                "web_search": "tool_agent",
                "agent": "tool_agent",
                "direct": "direct",
            },
        )
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade", route_after_grade, {"generate": "generate", "rewrite": "rewrite"}
        )
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("tool_agent", "generate")
        graph.add_edge("generate", "critique")
        graph.add_conditional_edges(
            "critique",
            route_after_critique,
            {"finalize": "finalize", "generate": "generate", "rewrite": "rewrite"},
        )
        graph.add_edge("direct", "finalize")
        graph.add_edge("finalize", END)
        graph.validate()
        return graph

    def mermaid(self) -> str:
        return self.graph.to_mermaid()

    # ----------------------------------------------------------------- running
    def _new_state(
        self,
        question: str,
        history: list[dict[str, str]] | None,
        filters: dict[str, Any] | None,
    ) -> RAGState:
        state = RAGState(
            question=question.strip(),
            history=list(history or []),
            filters=filters,
            max_rounds=self.settings.max_retrieval_rounds,
        )
        state.trace_id = get_tracer().new_trace("answer")
        return state

    def answer(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> AgentAnswer:
        state = self._new_state(question, history, filters)
        with trace_span("answer", question=question) as span:
            try:
                state = self.graph.run(state)
                status = "ok"
            except Exception as exc:
                log.exception("graph execution failed")
                metrics.errors.labels(stage="graph").inc()
                state.errors.append(f"{type(exc).__name__}: {exc}")
                state.answer = (
                    "Something went wrong while answering. See the trace for details: "
                    f"{state.trace_id}"
                )
                status = "error"
            span.set(route=state.route, status=status, confidence=state.confidence)

        metrics.queries.labels(route=state.route, status=status).inc()
        metrics.tokens.labels(kind="prompt").inc(state.usage["prompt_tokens"])
        metrics.tokens.labels(kind="completion").inc(state.usage["completion_tokens"])
        return _to_answer(state)

    def stream(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield progress events as the graph advances, then the final answer.

        Event shapes:
          {"type": "step",   "node": "...", "detail": {...}}
          {"type": "answer", "payload": {...AgentAnswer...}}
        """
        state = self._new_state(question, history, filters)
        yield {"type": "start", "trace_id": state.trace_id}
        try:
            for node_name, updated in self.graph.stream(state):
                state = updated
                detail = state.steps[-1] if state.steps else {}
                yield {"type": "step", "node": node_name, "detail": detail}
        except Exception as exc:
            log.exception("graph execution failed")
            state.errors.append(str(exc))
            state.answer = "Something went wrong while answering."
            yield {"type": "error", "message": str(exc)}
        yield {"type": "answer", "payload": _to_answer(state).to_dict()}


def _to_answer(state: RAGState) -> AgentAnswer:
    return AgentAnswer(
        question=state.question,
        answer=state.answer,
        citations=state.citations,
        contexts=state.contexts,
        steps=state.steps,
        trace_id=state.trace_id,
        usage=dict(state.usage),
        latency_ms=state.elapsed_ms,
        confidence=state.confidence,
    )
