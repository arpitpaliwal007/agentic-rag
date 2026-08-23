import numpy as np

from agentic_rag.retrieval.hybrid import mmr, reciprocal_rank_fusion
from agentic_rag.schema import Chunk, ScoredChunk


def _scored(chunk_id: str, score: float) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=chunk_id, text=chunk_id, doc_id="d", source="s"), score=score)


def test_rrf_rewards_agreement_between_retrievers():
    dense = [_scored("a", 0.9), _scored("b", 0.8), _scored("c", 0.7)]
    sparse = [_scored("c", 9.0), _scored("a", 4.0)]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    ids = [f.chunk.id for f in fused]
    # "a" is rank 1 and 2, "c" is rank 3 and 1, both beat "b" which only one list ranks
    assert ids[:2] == ["a", "c"]
    assert ids[-1] == "b"


def test_rrf_is_scale_invariant():
    dense = [_scored("a", 0.9), _scored("b", 0.1)]
    sparse_small = [_scored("b", 0.001), _scored("a", 0.0005)]
    sparse_huge = [_scored("b", 10_000.0), _scored("a", 5_000.0)]
    assert [c.chunk.id for c in reciprocal_rank_fusion([dense, sparse_small])] == [
        c.chunk.id for c in reciprocal_rank_fusion([dense, sparse_huge])
    ]


def _unit(x, y):
    v = np.array([x, y], dtype=np.float32)
    return v / np.linalg.norm(v)


def test_mmr_trades_relevance_for_diversity():
    query = _unit(1.0, 0.0)
    candidates = [_scored("dup1", 1.0), _scored("dup2", 1.0), _scored("diverse", 0.6)]
    # dup1 and dup2 are near-identical; "diverse" is less relevant but distinct.
    vectors = np.vstack([_unit(0.99, 0.14), _unit(0.995, 0.0998), _unit(0.6, 0.8)])

    diversity_first = [c.chunk.id for c in mmr(query, candidates, vectors, lambda_mult=0.3, top_k=2)]
    assert "diverse" in diversity_first
    assert diversity_first[0] in {"dup1", "dup2"}

    # lambda=1.0 is pure relevance: the duplicates win and diversity is ignored.
    relevance_only = [c.chunk.id for c in mmr(query, candidates, vectors, lambda_mult=1.0, top_k=2)]
    assert set(relevance_only) == {"dup1", "dup2"}


def test_hybrid_retriever_finds_seeded_content(retriever):
    hits = retriever.retrieve("reciprocal rank fusion", top_k=5)
    assert hits
    assert any("rank" in hit.chunk.text.lower() for hit in hits)


def test_multi_query_retrieve_fuses_subqueries(retriever):
    hits = retriever.multi_query_retrieve(
        ["cross encoder reranking", "PagedAttention KV cache"], top_k=6
    )
    sources = {hit.chunk.source for hit in hits}
    assert len(sources) >= 2


def test_filters_are_applied(retriever):
    hits = retriever.retrieve("chunking", top_k=5, filters={"title": "__nope__"})
    assert hits == []
