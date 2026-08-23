from agentic_rag.agent.state import RAGState
from agentic_rag.llm.base import LLMResponse, Usage
from agentic_rag.llm.stub import StubLLM


def test_end_to_end_answer_has_citations_and_trace(rag):
    result = rag.answer("What is reciprocal rank fusion?")
    assert result.answer
    assert result.trace_id
    assert result.contexts
    assert [step["node"] for step in result.steps][:3] == ["plan", "retrieve", "grade"]
    assert result.steps[-1]["node"] == "finalize"


def test_graph_topology_is_valid(rag):
    rag.graph.validate()
    assert "plan" in rag.mermaid()


def test_insufficient_evidence_triggers_rewrite_then_stops(rag, settings):
    """Should retry, but not more than max_retrieval_rounds times."""
    scripted = []
    for _ in range(10):
        scripted += [
            LLMResponse(content='{"route":"vectorstore","sub_queries":["x"]}', usage=Usage(1, 1)),
            LLMResponse(content='{"scores":[0.0],"verdict":"insufficient","missing":"everything"}'),
            LLMResponse(content='{"sub_queries":["another try"]}'),
        ]
    original = rag.llm
    stub = StubLLM(scripted=scripted)
    for node in rag.nodes.values():
        node.llm = stub
    try:
        result = rag.answer("something the corpus does not cover at all")
    finally:
        for node in rag.nodes.values():
            node.llm = original
    rewrites = [s for s in result.steps if s["node"] == "rewrite_query"]
    assert 1 <= len(rewrites) <= settings.max_retrieval_rounds


def test_direct_route_skips_retrieval(rag):
    stub = StubLLM(
        scripted=[
            LLMResponse(content='{"route":"direct","sub_queries":[]}'),
            LLMResponse(content="Hello, ask me about the indexed documents."),
        ]
    )
    original = rag.llm
    for node in rag.nodes.values():
        node.llm = stub
    try:
        result = rag.answer("hi there")
    finally:
        for node in rag.nodes.values():
            node.llm = original
    nodes = [step["node"] for step in result.steps]
    assert "retrieve" not in nodes
    assert "direct_answer" in nodes


def test_no_contexts_produces_an_abstention():
    state = RAGState(question="q")
    state.answer = "The provided sources do not contain enough information to answer this."
    assert state.abstained
    assert state.confidence == 0.0


def test_confidence_penalises_ungrounded_answers():
    state = RAGState(question="q")
    from agentic_rag.schema import Chunk, ScoredChunk

    state.contexts = [ScoredChunk(chunk=Chunk(id="1", text="t", doc_id="d", source="s"), score=1.0)]
    state.grade_scores = [1.0]
    state.answer = "An answer [S1]"
    state.critique = {"verdict": "accept", "grounded": True}
    grounded = state.confidence
    state.critique = {"verdict": "revise", "grounded": False}
    assert state.confidence < grounded


def test_streaming_emits_step_events_then_answer(rag):
    events = list(rag.stream("What is BM25?"))
    kinds = [event["type"] for event in events]
    assert kinds[0] == "start"
    assert "step" in kinds
    assert kinds[-1] == "answer"
    assert events[-1]["payload"]["answer"]
