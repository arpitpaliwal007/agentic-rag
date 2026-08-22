"""Evaluation metrics, in two groups.

Retrieval metrics are deterministic: no model, no cost, no variance, safe to gate
CI on. Generation metrics use the LLM as judge (RAGAS-style faithfulness, answer
relevancy, correctness). Those are useful but noisy, so temperature is pinned at
0 and a few points of movement means nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

from agentic_rag.llm.base import BaseLLM, ChatMessage, parse_json_loose
from agentic_rag.schema import ScoredChunk


# ------------------------------------------------------ deterministic metrics
def _is_relevant(chunk: ScoredChunk, relevant_sources: Sequence[str], must_contain: Sequence[str]) -> bool:
    source = Path(chunk.chunk.source).name.lower()
    if any(marker.lower() in source for marker in relevant_sources):
        return True
    text = chunk.chunk.text.lower()
    return bool(must_contain) and all(phrase.lower() in text for phrase in must_contain)


def relevance_flags(
    contexts: Sequence[ScoredChunk],
    relevant_sources: Sequence[str],
    must_contain: Sequence[str] = (),
) -> list[bool]:
    return [_is_relevant(c, relevant_sources, must_contain) for c in contexts]


def hit_rate(flags: Sequence[bool], k: int | None = None) -> float:
    window = list(flags)[: k or len(flags)]
    return 1.0 if any(window) else 0.0


def precision_at_k(flags: Sequence[bool], k: int | None = None) -> float:
    window = list(flags)[: k or len(flags)]
    return (sum(window) / len(window)) if window else 0.0


def recall_at_k(flags: Sequence[bool], total_relevant: int, k: int | None = None) -> float:
    if total_relevant <= 0:
        return 0.0
    window = list(flags)[: k or len(flags)]
    return min(1.0, sum(window) / total_relevant)


def mrr(flags: Sequence[bool]) -> float:
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(flags: Sequence[bool], k: int | None = None) -> float:
    window = list(flags)[: k or len(flags)]
    dcg = sum((1.0 if flag else 0.0) / math.log2(rank + 1) for rank, flag in enumerate(window, start=1))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, sum(window) + 1))
    return (dcg / ideal) if ideal > 0 else 0.0


ABSTENTION_RE = re.compile(
    r"do(es)? not contain enough information|cannot be answered from|no relevant information",
    re.IGNORECASE,
)


def abstained(answer: str) -> bool:
    return bool(ABSTENTION_RE.search(answer or ""))


def citation_coverage(answer: str, n_sources: int) -> float:
    """Fraction of the answer's sentences that carry an [S#] marker."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer or "") if len(s.strip()) > 20]
    if not sentences or n_sources == 0:
        return 0.0
    cited = sum(1 for s in sentences if re.search(r"\[S\d+\]", s))
    return cited / len(sentences)


# --------------------------------------------------------- LLM-as-judge metrics
def faithfulness(llm: BaseLLM, answer: str, contexts: Sequence[str]) -> dict:
    """Fraction of the answer's atomic claims the context actually entails."""
    from agentic_rag.agent.prompts import JUDGE_FAITHFULNESS_SYSTEM

    if abstained(answer):
        return {"score": 1.0, "claims": [], "note": "abstention is trivially faithful"}
    if not contexts:
        return {"score": 0.0, "claims": [], "note": "no context"}
    context_block = "\n\n---\n\n".join(c[:1500] for c in contexts)
    response = llm.chat(
        [
            ChatMessage("system", JUDGE_FAITHFULNESS_SYSTEM),
            ChatMessage("user", f"Context:\n{context_block}\n\nAnswer:\n{answer}"),
        ],
        json_mode=True,
        temperature=0.0,
    )
    parsed = parse_json_loose(response.content, default={}) or {}
    claims = parsed.get("claims") or []
    if claims:
        supported = sum(1 for c in claims if c.get("supported"))
        return {"score": supported / len(claims), "claims": claims}
    return {"score": _clamp(parsed.get("score", 0.0)), "claims": []}


def answer_relevancy(llm: BaseLLM, question: str, answer: str) -> dict:
    from agentic_rag.agent.prompts import JUDGE_RELEVANCY_SYSTEM

    response = llm.chat(
        [
            ChatMessage("system", JUDGE_RELEVANCY_SYSTEM),
            ChatMessage("user", f"Question: {question}\n\nAnswer: {answer}"),
        ],
        json_mode=True,
        temperature=0.0,
    )
    parsed = parse_json_loose(response.content, default={}) or {}
    return {"score": _clamp(parsed.get("score", 0.0)), "reason": str(parsed.get("reason", ""))[:200]}


def correctness(llm: BaseLLM, question: str, answer: str, reference: str) -> dict:
    from agentic_rag.agent.prompts import JUDGE_CORRECTNESS_SYSTEM

    response = llm.chat(
        [
            ChatMessage("system", JUDGE_CORRECTNESS_SYSTEM),
            ChatMessage(
                "user",
                f"Question: {question}\n\nReference answer: {reference}\n\nGiven answer: {answer}",
            ),
        ],
        json_mode=True,
        temperature=0.0,
    )
    parsed = parse_json_loose(response.content, default={}) or {}
    return {"score": _clamp(parsed.get("score", 0.0)), "reason": str(parsed.get("reason", ""))[:200]}


def context_precision(flags: Sequence[bool]) -> float:
    """Rank-weighted precision. Relevant chunks near the top count for more."""
    flags = list(flags)
    relevant_total = sum(flags)
    if relevant_total == 0:
        return 0.0
    running = 0
    weighted = 0.0
    for rank, flag in enumerate(flags, start=1):
        if flag:
            running += 1
            weighted += running / rank
    return weighted / relevant_total


def context_recall(llm: BaseLLM, reference_answer: str, contexts: Sequence[str]) -> dict:
    """Does the context cover everything in the reference answer?"""
    if not contexts:
        return {"score": 0.0}
    system = (
        "Split the reference answer into statements. For each, decide whether the context "
        "supports it.\n"
        'Respond with JSON only: {"statements": [{"text": "...", "supported": true|false}]}'
    )
    context_block = "\n\n---\n\n".join(c[:1500] for c in contexts)
    response = llm.chat(
        [
            ChatMessage("system", system),
            ChatMessage("user", f"Context:\n{context_block}\n\nReference answer:\n{reference_answer}"),
        ],
        json_mode=True,
        temperature=0.0,
    )
    parsed = parse_json_loose(response.content, default={}) or {}
    statements = parsed.get("statements") or []
    if not statements:
        return {"score": 0.0, "statements": []}
    supported = sum(1 for s in statements if s.get("supported"))
    return {"score": supported / len(statements), "statements": statements}


def _clamp(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
