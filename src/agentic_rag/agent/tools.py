"""Agent tools and the registry that hands their schemas to the model."""

from __future__ import annotations

import ast
import logging
import math
import operator
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_rag.llm.base import ToolSpec
from agentic_rag.schema import ScoredChunk

log = logging.getLogger(__name__)


@dataclass
class ToolResult:
    content: str
    chunks: list[ScoredChunk] | None = None
    error: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., ToolResult]

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    def __call__(self, **kwargs: Any) -> ToolResult:
        try:
            return self.func(**kwargs)
        except TypeError as exc:
            return ToolResult(content="", error=f"bad arguments for {self.name}: {exc}")
        except Exception as exc:
            log.exception("tool %s failed", self.name)
            return ToolResult(content="", error=f"{type(exc).__name__}: {exc}")


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {t.name: t for t in (tools or [])}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


# ------------------------------------------------------------------ retrieval
def make_search_tool(retriever, *, default_top_k: int = 6) -> Tool:
    def search(query: str, top_k: int | None = None) -> ToolResult:
        hits = retriever.retrieve(query, top_k=int(top_k or default_top_k))
        if not hits:
            return ToolResult(content="No passages matched that query.", chunks=[])
        return ToolResult(content=format_passages(hits), chunks=hits)

    return Tool(
        name="search_knowledge_base",
        description=(
            "Search the indexed document corpus with hybrid dense+lexical retrieval. "
            "Use this first for any question that might be covered by the documents."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A keyword-rich search query."},
                "top_k": {"type": "integer", "description": "How many passages to return (1-10)."},
            },
            "required": ["query"],
        },
        func=search,
    )


def format_passages(hits: list[ScoredChunk], *, start: int = 1, max_chars: int = 1200) -> str:
    blocks = []
    for offset, hit in enumerate(hits):
        label = f"S{start + offset}"
        source = Path(hit.chunk.source).name or hit.chunk.source
        text = hit.chunk.text.strip()
        if len(text) > max_chars:
            text = text[:max_chars] + " …"
        blocks.append(
            f"[{label}] source={source} title={hit.chunk.title!r} score={hit.score:.3f}\n{text}"
        )
    return "\n\n".join(blocks)


# ----------------------------------------------------------------- calculator
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCTIONS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "floor": math.floor, "ceil": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_SAFE_NAMES = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    """Arithmetic without `eval`. Literals, operators and a whitelist of math functions."""

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("only numeric literals are allowed")
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 128 or abs(left) > 1e6):
                raise ValueError("exponent too large")
            return _SAFE_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
            return _SAFE_OPERATORS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Name) and node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
                raise ValueError("function not allowed")
            return _SAFE_FUNCTIONS[node.func.id](*[_eval(a) for a in node.args])
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(e) for e in node.elts]
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    if len(expression) > 500:
        raise ValueError("expression too long")
    return _eval(ast.parse(expression, mode="eval"))


def make_calculator_tool() -> Tool:
    def calculate(expression: str) -> ToolResult:
        value = safe_eval(expression)
        return ToolResult(content=f"{expression} = {value}", metadata={"value": value})

    return Tool(
        name="calculator",
        description=(
            "Evaluate an arithmetic expression exactly. Always use this instead of doing "
            "arithmetic yourself. Supports + - * / ** %, sqrt, log, exp, round, min, max."
        ),
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. (14 * 0.9) / 3"}},
            "required": ["expression"],
        },
        func=calculate,
    )


# ---------------------------------------------------------------- web search
def make_web_search_tool(settings) -> Tool:
    def web_search(query: str, max_results: int = 5) -> ToolResult:
        import httpx

        if not settings.enable_web_search:
            return ToolResult(
                content="",
                error="Web search is disabled. Set ENABLE_WEB_SEARCH=true and configure "
                "SEARXNG_URL or TAVILY_API_KEY.",
            )
        max_results = max(1, min(int(max_results), 10))
        if settings.searxng_url:
            response = httpx.get(
                f"{settings.searxng_url.rstrip('/')}/search",
                params={"q": query, "format": "json"},
                timeout=20.0,
            )
            response.raise_for_status()
            results = response.json().get("results", [])[:max_results]
            lines = [
                f"[W{i}] {r.get('title')} | {r.get('url')}\n{(r.get('content') or '')[:400]}"
                for i, r in enumerate(results, start=1)
            ]
        elif settings.tavily_api_key:
            response = httpx.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": settings.tavily_api_key,
                    "query": query,
                    "max_results": max_results,
                    "search_depth": "basic",
                },
                timeout=30.0,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            lines = [
                f"[W{i}] {r.get('title')} | {r.get('url')}\n{(r.get('content') or '')[:400]}"
                for i, r in enumerate(results, start=1)
            ]
        else:
            return ToolResult(content="", error="No web search provider configured.")
        return ToolResult(content="\n\n".join(lines) or "No web results.")

    return Tool(
        name="web_search",
        description="Search the public web. Use only for information outside the document corpus.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
        func=web_search,
    )


# ------------------------------------------------------------------- sqlite
_WRITE_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", re.IGNORECASE
)


def make_sql_tool(db_path: str | Path) -> Tool:
    def run_sql(query: str) -> ToolResult:
        path = Path(db_path)
        if not path.exists():
            return ToolResult(content="", error=f"No database at {path}.")
        if _WRITE_SQL.search(query) or ";" in query.rstrip().rstrip(";"):
            return ToolResult(content="", error="Only a single read-only SELECT is permitted.")
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query).fetchmany(50)
            if not rows:
                return ToolResult(content="Query returned no rows.")
            header = " | ".join(rows[0].keys())
            body = "\n".join(" | ".join(str(v) for v in tuple(r)) for r in rows)
            return ToolResult(content=f"{header}\n{'-' * len(header)}\n{body}")
        finally:
            connection.close()

    return Tool(
        name="sql_query",
        description=(
            "Run a single read-only SELECT against the structured SQLite database. "
            "Use for counts, sums, and other aggregations that documents cannot answer."
        ),
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A single SELECT statement."}},
            "required": ["query"],
        },
        func=run_sql,
    )


def build_default_registry(retriever, settings) -> ToolRegistry:
    registry = ToolRegistry(
        [
            make_search_tool(retriever, default_top_k=settings.rerank_top_n),
            make_calculator_tool(),
        ]
    )
    if settings.enable_web_search:
        registry.register(make_web_search_tool(settings))
    db_path = os.getenv("SQL_DB_PATH", str(settings.data_dir / "structured.db"))
    if Path(db_path).exists():
        registry.register(make_sql_tool(db_path))
    return registry
