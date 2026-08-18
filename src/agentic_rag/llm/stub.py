"""Offline chat backend for tests and `make demo`.

Dumb but it speaks the same protocol as the real client, so the whole graph runs
without a GPU or a network call.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence

from agentic_rag.llm.base import BaseLLM, ChatMessage, LLMResponse, ToolCall, ToolSpec, Usage


class StubLLM(BaseLLM):
    model = "stub-llm"

    def __init__(self, scripted: list[LLMResponse] | None = None) -> None:
        self.scripted = list(scripted or [])
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.scripted:
            return self.scripted.pop(0)

        system = messages[0].content.lower() if messages else ""
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )

        if "query planner" in system:
            question = last_user
            if "User question:" in question:
                question = question.split("User question:", 1)[1].split("Corpus description:")[0]
            return _json_response(
                {"sub_queries": [question.strip()[:200]], "route": "vectorstore"}
            )
        if "relevance grader" in system:
            return _json_response({"scores": [1.0], "verdict": "sufficient"})
        if "answer critic" in system:
            return _json_response({"grounded": True, "complete": True, "issues": [], "verdict": "accept"})
        if "judge" in system:
            return _json_response({"score": 1.0, "reason": "stub judge"})
        if tools:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="call_stub", name="search_knowledge_base", arguments={"query": last_user})
                ],
                usage=Usage(10, 5),
                model=self.model,
            )
        context = next((m.content for m in reversed(messages) if m.role == "user"), "")
        snippet = context[-400:].replace("\n", " ")
        return LLMResponse(
            content=f"[stub answer] Based on the retrieved context: {snippet} [S1]",
            usage=Usage(20, 12),
            model=self.model,
        )

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        for token in self.chat(messages).content.split(" "):
            yield token + " "


def _json_response(payload: dict) -> LLMResponse:
    return LLMResponse(content=json.dumps(payload), usage=Usage(8, 8), model="stub-llm")
