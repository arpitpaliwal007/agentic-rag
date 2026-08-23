import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(rag):
    from agentic_rag.api import main

    main._state["rag"] = rag
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_reports_index_size(client):
    body = client.get("/health").json()
    assert body["status"] in {"ok", "degraded"}
    assert body["index"]["chunks"] > 0


def test_chat_returns_answer_with_citations(client):
    body = client.post("/chat", json={"question": "What is reciprocal rank fusion?"}).json()
    assert body["answer"]
    assert body["trace_id"]
    assert isinstance(body["contexts"], list)


def test_chat_validates_input(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def test_search_endpoint(client):
    body = client.post("/search", json={"query": "cross encoder", "top_k": 3}).json()
    assert 0 < len(body["results"]) <= 3
    assert body["results"][0]["score"] >= body["results"][-1]["score"]


def test_stream_emits_sse_events(client):
    with client.stream("POST", "/chat/stream", json={"question": "What is BM25?"}) as response:
        payload = "".join(chunk for chunk in response.iter_text())
    assert "event: start" in payload
    assert "event: answer" in payload
    assert payload.rstrip().endswith("data: {}")


def test_metrics_endpoint_is_prometheus_text(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]


def test_traces_are_listed_after_a_query(client):
    client.post("/chat", json={"question": "What is MMR?"})
    traces = client.get("/traces").json()["traces"]
    assert traces
    detail = client.get(f"/traces/{traces[0]['trace_id']}").json()
    assert detail["spans"]
    assert client.get("/traces/does-not-exist").status_code == 404


def test_graph_endpoint_returns_mermaid(client):
    assert "flowchart" in client.get("/graph").json()["mermaid"]


def test_ingest_requires_a_payload(client):
    assert client.post("/ingest", json={}).status_code == 400
    assert client.post("/ingest", json={"paths": ["/nope/missing.md"]}).status_code == 400
