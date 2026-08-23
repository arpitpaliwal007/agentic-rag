from agentic_rag.llm.base import ChatMessage, ToolCall, ToolSpec, parse_json_loose
from agentic_rag.llm.openai_compat import _parse_prompted_tool_call


def test_parse_json_handles_fences_and_chatter():
    assert parse_json_loose('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_loose('Sure! Here you go: {"a": [1, 2]} Hope that helps.') == {"a": [1, 2]}
    assert parse_json_loose("no json at all", default={}) == {}


def test_parse_json_survives_nested_objects_and_braces_in_strings():
    raw = 'Output: {"outer": {"inner": "a } brace"}, "n": 2} trailing'
    assert parse_json_loose(raw) == {"outer": {"inner": "a } brace"}, "n": 2}


def test_tool_call_messages_serialise_for_openai():
    message = ChatMessage(
        role="assistant",
        tool_calls=[ToolCall(id="c1", name="search", arguments={"query": "x"})],
    )
    payload = message.to_openai()
    assert payload["content"] is None
    assert payload["tool_calls"][0]["function"]["arguments"] == '{"query": "x"}'


def test_prompted_tool_protocol_fallback():
    calls, content = _parse_prompted_tool_call('{"tool": "calculator", "arguments": {"expression": "1+1"}}')
    assert calls[0].name == "calculator" and not content

    calls, content = _parse_prompted_tool_call('{"tool": "final_answer", "arguments": {"answer": "42"}}')
    assert not calls and content == "42"


def test_tool_spec_schema():
    spec = ToolSpec(name="t", description="d", parameters={"type": "object", "properties": {}})
    assert spec.to_openai()["function"]["description"] == "d"


def test_hash_embedder_is_deterministic_and_normalised():
    import numpy as np

    from agentic_rag.llm.embeddings import HashEmbedder

    embedder = HashEmbedder(dim=64)
    a = embedder.embed_documents(["hybrid retrieval and reranking"])
    b = embedder.embed_documents(["hybrid retrieval and reranking"])
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    similar = float(a[0] @ embedder.embed_query("hybrid retrieval reranking"))
    different = float(a[0] @ embedder.embed_query("banana bread recipe"))
    assert similar > different
