from agentic_rag.eval import metrics as M
from agentic_rag.schema import Chunk, ScoredChunk


def _ctx(source: str, text: str = "text") -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=source, text=text, doc_id="d", source=source), score=1.0)


def test_relevance_flags_match_on_source_name():
    contexts = [_ctx("/data/seed/03-hybrid-retrieval.md"), _ctx("/data/seed/99-other.md")]
    assert M.relevance_flags(contexts, ["03-hybrid-retrieval.md"], []) == [True, False]


def test_ranking_metrics():
    assert M.mrr([False, True, True]) == 0.5
    assert M.mrr([False, False]) == 0.0
    assert M.hit_rate([False, True]) == 1.0
    assert M.precision_at_k([True, False, True, True], k=2) == 0.5
    assert M.recall_at_k([True, False], total_relevant=2) == 0.5
    assert M.ndcg_at_k([True, False]) == 1.0
    assert M.ndcg_at_k([False, True]) < 1.0


def test_context_precision_rewards_relevant_chunks_at_the_top():
    assert M.context_precision([True, False, False]) > M.context_precision([False, False, True])
    assert M.context_precision([False, False]) == 0.0


def test_abstention_detection():
    assert M.abstained("The provided sources do not contain enough information to answer this.")
    assert not M.abstained("RRF fuses ranked lists. [S1]")


def test_citation_coverage():
    answer = "RRF fuses ranked result lists using ranks only [S1]. It needs no calibration."
    coverage = M.citation_coverage(answer, n_sources=1)
    assert 0.0 < coverage < 1.0


def test_faithfulness_treats_abstention_as_faithful():
    from agentic_rag.llm.stub import StubLLM

    result = M.faithfulness(
        StubLLM(), "The provided sources do not contain enough information to answer this.", ["ctx"]
    )
    assert result["score"] == 1.0


def test_evaluate_runs_end_to_end_offline(rag, settings):
    from agentic_rag.eval.dataset import DEFAULT_GOLDEN_SET
    from agentic_rag.eval.run import evaluate, render_html

    report = evaluate(DEFAULT_GOLDEN_SET[:3], settings=settings, rag=rag, skip_judge=True)
    assert report["summary"]["n_examples"] == 3
    assert "retrieval" in report["summary"]
    assert "<table>" in render_html(report)
