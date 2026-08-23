import pytest

from agentic_rag.agent.graph import END, Graph, GraphError


class Counter:
    def __init__(self):
        self.visits = []
        self.loops = 0


def test_linear_graph_runs_in_order():
    state = Counter()
    graph = Graph("a")
    graph.add_node("a", lambda s: (s.visits.append("a"), s)[1])
    graph.add_node("b", lambda s: (s.visits.append("b"), s)[1])
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    assert graph.run(state).visits == ["a", "b"]


def test_conditional_edges_route_on_state():
    graph = Graph("start")
    graph.add_node("start", lambda s: s)
    graph.add_node("left", lambda s: (s.visits.append("left"), s)[1])
    graph.add_node("right", lambda s: (s.visits.append("right"), s)[1])
    graph.add_conditional_edges(
        "start", lambda s: "l" if s.loops == 0 else "r", {"l": "left", "r": "right"}
    )
    graph.add_edge("left", END)
    graph.add_edge("right", END)
    assert graph.run(Counter()).visits == ["left"]


def test_cycles_are_bounded_by_max_steps():
    graph = Graph("loop", max_steps=5)

    def loop(state):
        state.loops += 1
        return state

    graph.add_node("loop", loop)
    graph.add_edge("loop", "loop")
    assert graph.run(Counter()).loops == 5  # terminates instead of hanging


def test_validation_rejects_dangling_edges():
    graph = Graph("a")
    graph.add_node("a", lambda s: s)
    graph.add_edge("a", "nowhere")
    with pytest.raises(GraphError):
        graph.validate()


def test_router_returning_unmapped_key_raises():
    graph = Graph("a")
    graph.add_node("a", lambda s: s)
    graph.add_conditional_edges("a", lambda s: "surprise", {"known": END})
    with pytest.raises(GraphError):
        graph.run(Counter())


def test_stream_yields_each_node():
    graph = Graph("a")
    graph.add_node("a", lambda s: s)
    graph.add_node("b", lambda s: s)
    graph.add_edge("a", "b")
    graph.add_edge("b", END)
    assert [name for name, _ in graph.stream(Counter())] == ["a", "b"]


def test_mermaid_includes_conditional_labels():
    graph = Graph("a")
    graph.add_node("a", lambda s: s)
    graph.add_node("b", lambda s: s)
    graph.add_conditional_edges("a", lambda s: "yes", {"yes": "b"})
    graph.add_edge("b", END)
    diagram = graph.to_mermaid()
    assert "flowchart TD" in diagram and "-->|yes|" in diagram
