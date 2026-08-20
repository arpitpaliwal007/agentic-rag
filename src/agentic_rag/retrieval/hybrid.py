"""Dense + sparse retrieval, fused with RRF, diversified with MMR, then reranked."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.rerank import NoopReranker, Reranker
from agentic_rag.retrieval.vectorstore import VectorStore
from agentic_rag.schema import ScoredChunk

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[ScoredChunk]:
    """score = sum_i w_i / (k + rank_i)

    Ranks, not scores, so it doesn't matter that cosine and BM25 are on totally
    different scales.
    """
    weights = list(weights or [1.0] * len(rankings))
    fused: dict[str, ScoredChunk] = {}
    totals: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            cid = item.chunk.id
            if cid not in fused:
                fused[cid] = ScoredChunk(chunk=item.chunk, score=0.0, scores={})
            fused[cid].scores.update(item.scores)
            totals[cid] = totals.get(cid, 0.0) + weight / (k + rank)
    for cid, total in totals.items():
        fused[cid].score = total
        fused[cid].scores["rrf"] = total
    return sorted(fused.values(), key=lambda c: c.score, reverse=True)


def mmr(
    query_vector: np.ndarray,
    candidates: list[ScoredChunk],
    candidate_vectors: np.ndarray,
    *,
    lambda_mult: float = 0.7,
    top_k: int = 10,
) -> list[ScoredChunk]:
    """Maximal marginal relevance: trade a bit of relevance for less redundancy.

    Without it a corpus with near-duplicate passages will happily fill the context
    window with the same sentence five different ways.
    """
    if not candidates:
        return []
    relevance = candidate_vectors @ np.asarray(query_vector, dtype=np.float32)
    selected: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < top_k:
        if not selected:
            best = int(np.argmax(relevance[remaining]))
            selected.append(remaining.pop(best))
            continue
        similarity = candidate_vectors[remaining] @ candidate_vectors[selected].T
        redundancy = similarity.max(axis=1)
        scores = lambda_mult * relevance[remaining] - (1 - lambda_mult) * redundancy
        best = int(np.argmax(scores))
        selected.append(remaining.pop(best))
    picked = []
    for index in selected:
        candidates[index].scores["mmr_relevance"] = float(relevance[index])
        picked.append(candidates[index])
    return picked


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25: BM25Index,
        embedder,
        *,
        reranker: Reranker | None = None,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        rrf_k: int = 60,
        mmr_lambda: float = 0.7,
        rerank_top_n: int = 6,
    ) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker or NoopReranker()
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rrf_k = rrf_k
        self.mmr_lambda = mmr_lambda
        self.rerank_top_n = rerank_top_n

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        use_rerank: bool = True,
        use_mmr: bool = True,
    ) -> list[ScoredChunk]:
        top_k = top_k or self.rerank_top_n
        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)

        dense = self.vector_store.search(query_vector, self.dense_top_k, filters=filters)
        sparse = self.bm25.search(query, self.sparse_top_k)
        if filters:
            sparse = [s for s in sparse if _matches(s, filters)]

        if not dense and not sparse:
            return []

        fused = reciprocal_rank_fusion([dense, sparse], k=self.rrf_k, weights=[1.0, 0.8])
        pool = fused[: max(self.dense_top_k, self.sparse_top_k)]

        if use_mmr and len(pool) > top_k:
            vectors = np.asarray(
                self.embedder.embed_documents([c.chunk.text for c in pool]), dtype=np.float32
            )
            pool = mmr(
                query_vector,
                pool,
                vectors,
                lambda_mult=self.mmr_lambda,
                top_k=max(top_k * 2, self.rerank_top_n * 2),
            )

        if use_rerank:
            return self.reranker.rerank(query, pool, top_k)
        return pool[:top_k]

    def multi_query_retrieve(
        self, queries: Sequence[str], *, top_k: int = 6, filters: dict[str, Any] | None = None
    ) -> list[ScoredChunk]:
        """Retrieve per sub-query and fuse the lists."""
        rankings = [
            self.retrieve(q, top_k=top_k * 2, filters=filters, use_rerank=False, use_mmr=False)
            for q in queries
            if q.strip()
        ]
        if not rankings:
            return []
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
        return self.reranker.rerank(" ".join(queries), fused[: top_k * 3], top_k)


def _matches(item: ScoredChunk, filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = getattr(item.chunk, key, None)
        if actual is None:
            actual = item.chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
