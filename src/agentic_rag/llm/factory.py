"""Settings -> concrete backends.

Memoised on the settings that actually affect the instance, so a model loads once
per process but a test that changes the env still gets a fresh one.
"""

from __future__ import annotations

import logging
from typing import Any

from agentic_rag.config import Settings, get_settings
from agentic_rag.llm.base import BaseLLM
from agentic_rag.llm.embeddings import BaseEmbedder, HashEmbedder, LocalEmbedder, RemoteEmbedder

log = logging.getLogger(__name__)

_CACHE: dict[tuple[str, tuple], Any] = {}


def _cached(kind: str, key: tuple, build):
    cache_key = (kind, key)
    if cache_key not in _CACHE:
        _CACHE[cache_key] = build()
    return _CACHE[cache_key]


def get_llm(settings: Settings | None = None) -> BaseLLM:
    settings = settings or get_settings()
    key = (
        settings.llm_provider,
        settings.llm_base_url,
        settings.llm_model,
        settings.llm_temperature,
        settings.llm_max_tokens,
        settings.llm_native_tool_calling,
    )

    def build() -> BaseLLM:
        if settings.llm_provider == "stub":
            from agentic_rag.llm.stub import StubLLM

            log.warning("using StubLLM, no real model is being called")
            return StubLLM()

        from agentic_rag.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_s=settings.llm_timeout_s,
            native_tool_calling=settings.llm_native_tool_calling,
        )

    return _cached("llm", key, build)


def get_embedder(settings: Settings | None = None) -> BaseEmbedder:
    settings = settings or get_settings()
    key = (
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_dim,
        settings.embedding_base_url or "",
    )

    def build() -> BaseEmbedder:
        if settings.embedding_provider == "hash":
            return HashEmbedder(dim=settings.embedding_dim)
        if settings.embedding_provider == "remote":
            return RemoteEmbedder(
                base_url=settings.embedding_base_url or settings.llm_base_url,
                model_name=settings.embedding_model,
                api_key=settings.llm_api_key,
                dim=settings.embedding_dim,
                batch_size=settings.embedding_batch_size,
                query_prefix=settings.embedding_query_prefix,
            )
        return LocalEmbedder(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            query_prefix=settings.embedding_query_prefix,
        )

    return _cached("embedder", key, build)


def get_reranker(settings: Settings | None = None):
    from agentic_rag.retrieval.rerank import CrossEncoderReranker, NoopReranker

    settings = settings or get_settings()
    key = (settings.rerank_enabled, settings.rerank_model, settings.embedding_provider)

    def build():
        if not settings.rerank_enabled or settings.embedding_provider == "hash":
            return NoopReranker()
        return CrossEncoderReranker(settings.rerank_model)

    return _cached("reranker", key, build)


def reset_factories() -> None:
    _CACHE.clear()
