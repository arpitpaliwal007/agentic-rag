"""Small deterministic state-graph engine.

Same idea as LangGraph's StateGraph, in ~80 lines with no dependency. The control
flow is the part of an agent you most need to read and test, and I'd rather it
didn't change under me on a minor version bump.

    graph = Graph("plan")
    graph.add_node("plan", plan_fn)
    graph.add_edge("plan", "retrieve")
    graph.add_conditional_edges("grade", router_fn, {"ok": "generate", "retry": "rewrite"})
    final_state = graph.run(state)
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

log = logging.getLogger(__name__)

END = "__end__"

NodeFn = Callable[[Any], Any]
RouterFn = Callable[[Any], str]


class GraphError(RuntimeError):
    pass


class Graph:
    def __init__(self, entry: str, *, max_steps: int = 25) -> None:
        self.entry = entry
        self.max_steps = max_steps
        self.nodes: dict[str, NodeFn] = {}
        self.edges: dict[str, str] = {}
        self.conditional: dict[str, tuple[RouterFn, dict[str, str]]] = {}

    # ------------------------------------------------------------- building
    def add_node(self, name: str, fn: NodeFn) -> Graph:
        if name == END:
            raise GraphError("'__end__' is reserved")
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> Graph:
        self.edges[src] = dst
        return self

    def add_conditional_edges(
        self, src: str, router: RouterFn, mapping: dict[str, str]
    ) -> Graph:
        self.conditional[src] = (router, mapping)
        return self

    def validate(self) -> None:
        known = set(self.nodes) | {END}
        if self.entry not in self.nodes:
            raise GraphError(f"entry node {self.entry!r} is not defined")
        for src, dst in self.edges.items():
            if src not in self.nodes:
                raise GraphError(f"edge from unknown node {src!r}")
            if dst not in known:
                raise GraphError(f"edge {src!r} -> unknown node {dst!r}")
        for src, (_, mapping) in self.conditional.items():
            if src not in self.nodes:
                raise GraphError(f"conditional edge from unknown node {src!r}")
            for key, dst in mapping.items():
                if dst not in known:
                    raise GraphError(f"conditional edge {src!r}[{key!r}] -> unknown node {dst!r}")

    # -------------------------------------------------------------- running
    def _next(self, node: str, state: Any) -> str:
        if node in self.conditional:
            router, mapping = self.conditional[node]
            key = router(state)
            if key not in mapping:
                raise GraphError(f"router for {node!r} returned unmapped key {key!r}")
            return mapping[key]
        return self.edges.get(node, END)

    def stream(self, state: Any) -> Iterator[tuple[str, Any]]:
        """Yield (node_name, state) after each node runs. Used for live UIs."""
        self.validate()
        current = self.entry
        for step in range(self.max_steps):
            if current == END:
                return
            fn = self.nodes.get(current)
            if fn is None:
                raise GraphError(f"no such node: {current!r}")
            log.debug("graph step %d: %s", step, current)
            state = fn(state) or state
            yield current, state
            current = self._next(current, state)
        log.warning("graph hit max_steps=%d; stopping at %r", self.max_steps, current)

    def run(self, state: Any) -> Any:
        final = state
        for _, updated in self.stream(state):
            final = updated
        return final

    def to_mermaid(self) -> str:
        lines = ["flowchart TD", "    __start__([start]) --> " + self.entry]
        for src, dst in self.edges.items():
            lines.append(f"    {src} --> {'__end__([end])' if dst == END else dst}")
        for src, (_, mapping) in self.conditional.items():
            for label, dst in mapping.items():
                target = "__end__([end])" if dst == END else dst
                lines.append(f"    {src} -->|{label}| {target}")
        return "\n".join(lines)
