"""Builds a retriever from settings. One place, so everything agrees."""

from __future__ import annotations

from functools import lru_cache

from agentic_rag.config import Settings, get_settings
from agentic_rag.llm.factory import get_embedder, get_reranker
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.hybrid import HybridRetriever
from agentic_rag.retrieval.vectorstore import get_vector_store


def build_retriever(settings: Settings | None = None) -> HybridRetriever:
    settings = settings or get_settings()
    settings.ensure_dirs()
    embedder = get_embedder(settings)
    store = get_vector_store(settings, dim=getattr(embedder, "dim", None))
    bm25 = BM25Index.load(settings.index_dir / "bm25.pkl")
    if len(bm25) == 0 and store.count() > 0:
        # vectors exist but the bm25 index is gone; rebuild it from the payloads
        bm25.rebuild(store.all_chunks())
        bm25.save(settings.index_dir / "bm25.pkl")
    return HybridRetriever(
        vector_store=store,
        bm25=bm25,
        embedder=embedder,
        reranker=get_reranker(settings),
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rrf_k=settings.rrf_k,
        mmr_lambda=settings.mmr_lambda,
        rerank_top_n=settings.rerank_top_n,
    )


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return build_retriever()


def reset_retriever_cache() -> None:
    get_retriever.cache_clear()
