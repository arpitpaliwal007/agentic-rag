"""Graph nodes. Take state, do one thing, return state."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agentic_rag.agent import prompts
from agentic_rag.agent.state import RAGState
from agentic_rag.agent.tools import ToolRegistry, format_passages
from agentic_rag.config import Settings
from agentic_rag.llm.base import BaseLLM, ChatMessage
from agentic_rag.obs.metrics import metrics
from agentic_rag.obs.tracing import trace_span
from agentic_rag.schema import Citation, ScoredChunk

log = logging.getLogger(__name__)

VALID_ROUTES = {"vectorstore", "web_search", "agent", "direct"}


class NodeBase:
    def __init__(
        self,
        llm: BaseLLM,
        retriever,
        registry: ToolRegistry,
        settings: Settings,
        *,
        corpus_description: str = "A corpus of technical documents.",
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.registry = registry
        self.settings = settings
        self.corpus_description = corpus_description

    def _chat_json(self, system: str, user: str, state: RAGState, default: Any) -> Any:
        messages = [ChatMessage("system", system), ChatMessage("user", user)]
        response = self.llm.chat(messages, json_mode=True, temperature=0.0)
        state.add_usage(response.usage)
        from agentic_rag.llm.base import parse_json_loose

        parsed = parse_json_loose(response.content, default=None)
        if parsed is None:
            log.warning("could not parse JSON from model; using default. raw=%r", response.content[:300])
            state.errors.append("json_parse_failure")
            return default
        return parsed


# ------------------------------------------------------------------ planning
class PlanNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("plan", question=state.question) as span, metrics.timer("plan"):
            history = _render_history(state.history)
            parsed = self._chat_json(
                prompts.PLANNER_SYSTEM,
                prompts.PLANNER_USER.format(
                    history=history or "(none)",
                    question=state.question,
                    corpus_description=self.corpus_description,
                ),
                state,
                default={"route": "vectorstore", "sub_queries": [state.question]},
            )
            route = str(parsed.get("route", "vectorstore")).strip().lower()
            state.route = route if route in VALID_ROUTES else "vectorstore"
            queries = [str(q).strip() for q in (parsed.get("sub_queries") or []) if str(q).strip()]
            state.sub_queries = queries[:4] or [state.question]
            state.plan_reasoning = str(parsed.get("reasoning", ""))[:300]
            if not self.settings.enable_web_search and state.route == "web_search":
                state.route = "vectorstore"  # don't route to a tool we can't run
            span.set(route=state.route, sub_queries=state.sub_queries)
            state.log_step("plan", route=state.route, sub_queries=state.sub_queries)
        return state


def route_from_plan(state: RAGState) -> str:
    return state.route


# ----------------------------------------------------------------- retrieval
class RetrieveNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        queries = state.sub_queries or [state.question]
        with trace_span("retrieve", queries=queries, round=state.retrieval_rounds) as span:
            with metrics.timer("retrieve"):
                hits = self.retriever.multi_query_retrieve(
                    queries, top_k=self.settings.rerank_top_n, filters=state.filters
                )
            state.tried_queries.extend(queries)
            state.contexts = _merge_contexts(state.contexts, hits)
            state.retrieval_rounds += 1
            if hits:
                metrics.retrieval_score.observe(max(h.score for h in hits))
            span.set(retrieved=len(hits), total_contexts=len(state.contexts))
            state.log_step(
                "retrieve",
                queries=queries,
                retrieved=len(hits),
                top_score=round(hits[0].score, 4) if hits else 0.0,
            )
        return state


class GradeNode(NodeBase):
    """Corrective RAG: score the evidence before trusting it."""

    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("grade", contexts=len(state.contexts)) as span, metrics.timer("grade"):
            if not state.contexts:
                state.grade_verdict = "insufficient"
                state.missing = "nothing was retrieved"
                state.log_step("grade", verdict="insufficient", kept=0)
                span.set(verdict="insufficient")
                return state

            passages = format_passages(state.contexts, max_chars=700)
            parsed = self._chat_json(
                prompts.GRADER_SYSTEM,
                prompts.GRADER_USER.format(question=state.question, passages=passages),
                state,
                default={"scores": [1.0] * len(state.contexts), "verdict": "sufficient"},
            )
            raw_scores = parsed.get("scores") or []
            scores = [_as_float(s) for s in raw_scores][: len(state.contexts)]
            scores += [0.5] * (len(state.contexts) - len(scores))

            kept: list[ScoredChunk] = []
            for context, score in zip(state.contexts, scores):
                context.scores["relevance"] = score
                if score >= self.settings.relevance_threshold:
                    kept.append(context)

            verdict = str(parsed.get("verdict", "sufficient")).lower()
            if not kept:
                verdict = "insufficient"
            state.grade_scores = [c.scores.get("relevance", 0.0) for c in kept]
            state.contexts = kept or state.contexts[: self.settings.rerank_top_n]
            state.grade_verdict = "sufficient" if verdict == "sufficient" and kept else "insufficient"
            state.missing = str(parsed.get("missing", ""))[:300]
            span.set(verdict=state.grade_verdict, kept=len(kept), scores=scores)
            state.log_step(
                "grade", verdict=state.grade_verdict, kept=len(kept), dropped=len(scores) - len(kept)
            )
        return state


def route_after_grade(state: RAGState) -> str:
    if state.grade_verdict == "sufficient":
        return "generate"
    if state.retrieval_rounds >= state.max_rounds:  # type: ignore[attr-defined]
        return "generate"
    return "rewrite"


class RewriteNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("rewrite_query", round=state.retrieval_rounds) as span:
            metrics.retries.labels(reason="insufficient_context").inc()
            parsed = self._chat_json(
                prompts.REWRITE_SYSTEM,
                prompts.REWRITE_USER.format(
                    question=state.question,
                    tried="; ".join(state.tried_queries[-6:]) or state.question,
                    missing=state.missing or "unclear",
                ),
                state,
                default={"sub_queries": [state.question]},
            )
            queries = [str(q).strip() for q in (parsed.get("sub_queries") or []) if str(q).strip()]
            state.sub_queries = queries[:3] or [state.question]
            span.set(new_queries=state.sub_queries)
            state.log_step("rewrite_query", new_queries=state.sub_queries)
        return state


# ------------------------------------------------------------------- agentic
class ToolAgentNode(NodeBase):
    """Bounded ReAct loop, for questions that need more than one tool."""

    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("tool_agent") as span:
            messages = [
                ChatMessage("system", prompts.AGENT_SYSTEM),
                ChatMessage("user", state.question),
            ]
            specs = self.registry.specs()
            used: list[str] = []
            for step in range(self.settings.max_agent_steps):
                response = self.llm.chat(messages, tools=specs, temperature=0.0)
                state.add_usage(response.usage)
                if not response.tool_calls:
                    state.answer = response.content.strip()
                    break
                messages.append(response.as_message())
                for call in response.tool_calls:
                    tool = self.registry.get(call.name)
                    if tool is None:
                        content = f"Error: no tool named {call.name}."
                    else:
                        with trace_span(f"tool:{call.name}", arguments=call.arguments):
                            result = tool(**call.arguments)
                        content = result.error and f"Error: {result.error}" or result.content
                        if result.chunks:
                            state.contexts = _merge_contexts(state.contexts, result.chunks)
                    used.append(call.name)
                    messages.append(
                        ChatMessage(
                            role="tool", content=content[:4000], tool_call_id=call.id, name=call.name
                        )
                    )
                state.log_step("tool_agent", step=step, tools=[c.name for c in response.tool_calls])
            else:
                state.errors.append("tool_agent_step_limit")
            span.set(tools_used=used, steps=len(used))
        return state


class DirectAnswerNode(NodeBase):
    """No retrieval. Greetings and meta questions; retrieving for these makes replies worse."""

    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("direct_answer"):
            response = self.llm.chat(
                [
                    ChatMessage(
                        "system",
                        "You are a helpful assistant for a document question-answering system. "
                        "Answer briefly. If asked something factual about the documents, tell the "
                        "user to ask a specific question about them.",
                    ),
                    *[ChatMessage(m["role"], m["content"]) for m in state.history[-4:]],
                    ChatMessage("user", state.question),
                ]
            )
            state.add_usage(response.usage)
            state.answer = response.content.strip()
            state.log_step("direct_answer")
        return state


# ----------------------------------------------------------------- generation
class GenerateNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("generate", contexts=len(state.contexts)) as span, metrics.timer("generate"):
            state.generation_attempts += 1
            contexts = state.contexts[: self.settings.rerank_top_n]
            if not contexts:
                state.answer = (
                    "The provided sources do not contain enough information to answer this. "
                    "Nothing relevant was retrieved for this question."
                )
                state.log_step("generate", abstained=True)
                metrics.abstentions.inc()
                return state

            sources = format_passages(contexts)
            messages = [
                ChatMessage("system", prompts.ANSWER_SYSTEM),
                *[ChatMessage(m["role"], m["content"]) for m in state.history[-4:]],
                ChatMessage(
                    "user", prompts.ANSWER_USER.format(sources=sources, question=state.question)
                ),
            ]
            if state.critique.get("issues"):
                messages.append(
                    ChatMessage(
                        "user",
                        "Your previous draft had these problems. Fix them and rewrite:\n"
                        + "\n".join(f"- {i}" for i in state.critique["issues"][:5]),
                    )
                )
            response = self.llm.chat(messages, temperature=self.settings.llm_temperature)
            state.add_usage(response.usage)
            state.answer = response.content.strip()
            if state.abstained:
                metrics.abstentions.inc()
            span.set(answer_chars=len(state.answer), attempt=state.generation_attempts)
            state.log_step("generate", attempt=state.generation_attempts, chars=len(state.answer))
        return state


class CritiqueNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("critique") as span, metrics.timer("critique"):
            if not state.contexts or state.abstained:
                state.critique = {"verdict": "accept", "grounded": True, "complete": True}
                state.log_step("critique", verdict="accept", skipped=True)
                return state
            parsed = self._chat_json(
                prompts.CRITIC_SYSTEM,
                prompts.CRITIC_USER.format(
                    question=state.question,
                    sources=format_passages(state.contexts[: self.settings.rerank_top_n], max_chars=700),
                    answer=state.answer,
                ),
                state,
                default={"verdict": "accept", "grounded": True, "complete": True, "issues": []},
            )
            verdict = str(parsed.get("verdict", "accept")).lower()
            state.critique = {
                "verdict": verdict if verdict in {"accept", "revise", "retrieve"} else "accept",
                "grounded": bool(parsed.get("grounded", True)),
                "complete": bool(parsed.get("complete", True)),
                "issues": [str(i) for i in (parsed.get("issues") or [])][:5],
            }
            span.set(**{k: v for k, v in state.critique.items() if k != "issues"})
            state.log_step("critique", verdict=state.critique["verdict"], issues=state.critique["issues"])
        return state


def route_after_critique(state: RAGState) -> str:
    verdict = state.critique.get("verdict", "accept")
    if verdict == "accept":
        return "finalize"
    if verdict == "revise" and state.generation_attempts < 2:
        metrics.retries.labels(reason="critic_revise").inc()
        return "generate"
    if verdict == "retrieve" and state.retrieval_rounds < state.max_rounds:  # type: ignore[attr-defined]
        metrics.retries.labels(reason="critic_retrieve").inc()
        return "rewrite"
    return "finalize"


class FinalizeNode(NodeBase):
    def __call__(self, state: RAGState) -> RAGState:
        with trace_span("finalize") as span:
            used = _cited_markers(state.answer)
            citations: list[Citation] = []
            for index, context in enumerate(state.contexts[: self.settings.rerank_top_n], start=1):
                marker = f"S{index}"
                if used and marker not in used:
                    continue
                citations.append(
                    Citation(
                        marker=marker,
                        source=context.chunk.source,
                        title=context.chunk.title or Path(context.chunk.source).name,
                        chunk_id=context.chunk.id,
                        snippet=context.chunk.text[:320].replace("\n", " ").strip(),
                    )
                )
            state.citations = citations
            span.set(citations=len(citations), confidence=state.confidence)
            state.log_step("finalize", citations=len(citations), confidence=state.confidence)
        return state


# ------------------------------------------------------------------- helpers
def _merge_contexts(existing: list[ScoredChunk], new: list[ScoredChunk]) -> list[ScoredChunk]:
    by_id = {c.chunk.id: c for c in existing}
    for item in new:
        current = by_id.get(item.chunk.id)
        if current is None or item.score > current.score:
            by_id[item.chunk.id] = item
    return sorted(by_id.values(), key=lambda c: c.score, reverse=True)


def _render_history(history: list[dict[str, str]], limit: int = 4) -> str:
    return "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-limit:])


def _as_float(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _cited_markers(answer: str) -> set[str]:
    import re

    return set(re.findall(r"\[(S\d+)\]", answer))
