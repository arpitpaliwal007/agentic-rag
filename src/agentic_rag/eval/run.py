"""Run the golden set through the agent, write JSON + HTML reports."""

from __future__ import annotations

import json
import logging
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_rag.agent.pipeline import AgenticRAG
from agentic_rag.config import Settings, get_settings
from agentic_rag.eval import metrics as M
from agentic_rag.eval.dataset import GoldenExample, load_golden_set

log = logging.getLogger(__name__)


@dataclass
class ExampleResult:
    question: str
    answer: str
    reference: str
    answerable: bool
    tags: list[str]
    retrieval: dict[str, float] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    tokens: int = 0
    route: str = ""
    trace_id: str = ""
    abstained: bool = False

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "reference": self.reference,
            "answerable": self.answerable,
            "tags": self.tags,
            "retrieval": self.retrieval,
            "generation": self.generation,
            "latency_ms": round(self.latency_ms, 1),
            "tokens": self.tokens,
            "route": self.route,
            "trace_id": self.trace_id,
            "abstained": self.abstained,
        }


def evaluate(
    examples: Sequence[GoldenExample] | None = None,
    *,
    settings: Settings | None = None,
    rag: AgenticRAG | None = None,
    judge=None,
    k: int = 6,
    skip_judge: bool = False,
) -> dict[str, Any]:
    settings = settings or get_settings()
    rag = rag or AgenticRAG(settings)
    judge = judge or rag.llm
    examples = list(examples or load_golden_set())

    results: list[ExampleResult] = []
    started = time.perf_counter()

    for index, example in enumerate(examples, start=1):
        log.info("[%d/%d] %s", index, len(examples), example.question[:70])
        answer = rag.answer(example.question)
        contexts = answer.contexts[:k]
        context_texts = [c.chunk.text for c in contexts]

        flags = M.relevance_flags(contexts, example.relevant_sources, example.must_contain)
        retrieval = {
            "hit_rate": M.hit_rate(flags),
            "precision": M.precision_at_k(flags),
            "recall": M.recall_at_k(flags, max(1, len(example.relevant_sources))),
            "mrr": M.mrr(flags),
            "ndcg": M.ndcg_at_k(flags),
            "context_precision": M.context_precision(flags),
            "n_contexts": float(len(contexts)),
        }
        if not example.answerable:
            # no relevant source, so retrieval metrics mean nothing here; score abstention
            retrieval = {"n_contexts": float(len(contexts))}

        generation: dict[str, Any] = {
            "citation_coverage": M.citation_coverage(answer.answer, len(answer.citations)),
            "confidence": answer.confidence,
        }
        did_abstain = M.abstained(answer.answer)
        if not example.answerable:
            generation["abstained_correctly"] = 1.0 if did_abstain else 0.0
        if not skip_judge:
            generation["faithfulness"] = M.faithfulness(judge, answer.answer, context_texts)["score"]
            generation["answer_relevancy"] = M.answer_relevancy(judge, example.question, answer.answer)["score"]
            generation["correctness"] = M.correctness(
                judge, example.question, answer.answer, example.reference_answer
            )["score"]
            if example.answerable:
                generation["context_recall"] = M.context_recall(
                    judge, example.reference_answer, context_texts
                )["score"]

        results.append(
            ExampleResult(
                question=example.question,
                answer=answer.answer,
                reference=example.reference_answer,
                answerable=example.answerable,
                tags=example.tags,
                retrieval=retrieval,
                generation=generation,
                latency_ms=answer.latency_ms,
                tokens=sum(answer.usage.values()),
                route=next((s.get("route", "") for s in answer.steps if s["node"] == "plan"), ""),
                trace_id=answer.trace_id,
                abstained=did_abstain,
            )
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "llm_model": settings.llm_model if settings.llm_provider != "stub" else "stub",
            "embedding_model": settings.embedding_model
            if settings.embedding_provider != "hash"
            else "hash",
            "rerank": settings.rerank_enabled,
            "k": k,
        },
        "summary": _summarise(results),
        "wall_seconds": round(time.perf_counter() - started, 1),
        "results": [r.to_dict() for r in results],
    }
    return report


def _summarise(results: list[ExampleResult]) -> dict[str, Any]:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def mean(values: list[float]) -> float:
        return round(statistics.fmean(values), 4) if values else 0.0

    def collect(group: list[ExampleResult], bucket: str, key: str) -> list[float]:
        return [
            float(getattr(r, bucket)[key])
            for r in group
            if key in getattr(r, bucket) and isinstance(getattr(r, bucket)[key], (int, float))
        ]

    summary = {
        "n_examples": len(results),
        "n_answerable": len(answerable),
        "retrieval": {
            name: mean(collect(answerable, "retrieval", name))
            for name in ("hit_rate", "precision", "recall", "mrr", "ndcg", "context_precision")
        },
        "generation": {
            name: mean(collect(results, "generation", name))
            for name in (
                "faithfulness",
                "answer_relevancy",
                "correctness",
                "context_recall",
                "citation_coverage",
                "confidence",
            )
        },
        "abstention": {
            "correct_on_unanswerable": mean(
                [1.0 if r.abstained else 0.0 for r in unanswerable]
            ),
            "false_abstention_on_answerable": mean(
                [1.0 if r.abstained else 0.0 for r in answerable]
            ),
        },
        "latency_ms": {
            "p50": round(statistics.median([r.latency_ms for r in results]), 1) if results else 0,
            "p95": round(
                sorted(r.latency_ms for r in results)[max(0, int(len(results) * 0.95) - 1)], 1
            )
            if results
            else 0,
        },
        "avg_tokens": round(statistics.fmean([r.tokens for r in results]), 1) if results else 0,
    }
    return summary


def save_report(report: dict, out_dir: Path | str | None = None) -> tuple[Path, Path]:
    settings = get_settings()
    out_dir = Path(out_dir or settings.storage_dir / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"eval-{stamp}.json"
    html_path = out_dir / f"eval-{stamp}.html"
    json_path.write_text(json.dumps(report, indent=2))
    html_path.write_text(render_html(report), encoding="utf-8")
    (out_dir / "latest.json").write_text(json.dumps(report, indent=2))
    return json_path, html_path


def render_html(report: dict) -> str:
    summary = report["summary"]

    def cards(section: dict[str, float]) -> str:
        return "".join(
            f'<div class="card"><div class="v">{value:.2f}</div><div class="k">{key.replace("_", " ")}</div></div>'
            for key, value in section.items()
        )

    rows = []
    for result in report["results"]:
        generation = result["generation"]
        badge = "ok" if generation.get("faithfulness", 1) >= 0.7 else "bad"
        rows.append(
            f"<tr class='{badge}'><td>{_esc(result['question'])}</td>"
            f"<td>{result['retrieval'].get('mrr', float('nan')):.2f}</td>"
            f"<td>{generation.get('faithfulness', float('nan')):.2f}</td>"
            f"<td>{generation.get('correctness', float('nan')):.2f}</td>"
            f"<td>{result['latency_ms']:.0f} ms</td>"
            f"<td class='ans'>{_esc(result['answer'][:400])}</td></tr>"
        )

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Agentic RAG evaluation</title><style>
body{{font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;margin:2rem auto;max-width:1100px;color:#111;background:#fafafa}}
h1{{margin-bottom:0}} .meta{{color:#666;font-size:.85rem;margin-bottom:1.5rem}}
h2{{font-size:1rem;text-transform:uppercase;letter-spacing:.06em;color:#555;margin-top:2rem}}
.grid{{display:flex;flex-wrap:wrap;gap:.75rem}}
.card{{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:.9rem 1.1rem;min-width:120px}}
.card .v{{font-size:1.6rem;font-weight:600}} .card .k{{font-size:.75rem;color:#666;text-transform:capitalize}}
table{{width:100%;border-collapse:collapse;background:#fff;margin-top:.6rem;font-size:.85rem}}
th,td{{padding:.5rem .6rem;border-bottom:1px solid #eee;text-align:left;vertical-align:top}}
th{{background:#f3f3f3;font-size:.75rem;text-transform:uppercase;letter-spacing:.04em}}
tr.bad{{background:#fff6f6}} .ans{{color:#444;max-width:420px}}
code{{background:#eee;padding:.1rem .3rem;border-radius:4px}}
</style></head><body>
<h1>Agentic RAG evaluation</h1>
<div class="meta">{report['generated_at']} · model <code>{report['config']['llm_model']}</code>
 · embeddings <code>{report['config']['embedding_model']}</code>
 · rerank <code>{report['config']['rerank']}</code> · {report['wall_seconds']}s wall</div>
<h2>Retrieval</h2><div class="grid">{cards(summary['retrieval'])}</div>
<h2>Generation</h2><div class="grid">{cards(summary['generation'])}</div>
<h2>Abstention</h2><div class="grid">{cards(summary['abstention'])}</div>
<h2>Per-question</h2>
<table><tr><th>Question</th><th>MRR</th><th>Faithful</th><th>Correct</th><th>Latency</th><th>Answer</th></tr>
{''.join(rows)}</table>
</body></html>"""


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
