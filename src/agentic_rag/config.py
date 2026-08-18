"""Settings. All env-driven so the same image works against vLLM, Ollama or anything
else that speaks the OpenAI API, without touching code.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # ------------------------------------------------------------------ paths
    data_dir: Path = Field(default=REPO_ROOT / "data")
    storage_dir: Path = Field(default=REPO_ROOT / "storage")

    # -------------------------------------------------------------------- llm
    # Any OpenAI-compatible server: vLLM, Ollama (/v1), llama.cpp, TGI, SGLang.
    llm_base_url: str = Field(default="http://localhost:8000/v1")
    llm_api_key: str = Field(default="EMPTY")  # vLLM ignores it, the SDK requires it
    llm_model: str = Field(default="Qwen/Qwen2.5-7B-Instruct")
    llm_temperature: float = Field(default=0.1)
    llm_max_tokens: int = Field(default=1024)
    llm_timeout_s: float = Field(default=120.0)
    llm_native_tool_calling: bool = Field(default=True)
    # Set to "stub" to run the whole pipeline deterministically with no model.
    llm_provider: Literal["openai_compat", "stub"] = Field(default="openai_compat")

    # ------------------------------------------------------------- embeddings
    # "local"  -> sentence-transformers in-process
    # "remote" -> OpenAI-compatible /v1/embeddings (vLLM serves these too)
    # "hash"   -> deterministic hashing embedder, dependency-free, for tests/CI
    embedding_provider: Literal["local", "remote", "hash"] = Field(default="local")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dim: int = Field(default=384)
    embedding_batch_size: int = Field(default=64)
    embedding_base_url: str | None = Field(default=None)
    # bge models want this prefix on the *query* side only.
    embedding_query_prefix: str = Field(
        default="Represent this sentence for searching relevant passages: "
    )

    # --------------------------------------------------------------- reranker
    rerank_enabled: bool = Field(default=True)
    rerank_model: str = Field(default="BAAI/bge-reranker-base")
    rerank_top_n: int = Field(default=6)

    # -------------------------------------------------------------- retrieval
    collection: str = Field(default="agentic_rag")
    qdrant_url: str | None = Field(default=None)  # None -> embedded local Qdrant
    chunk_size: int = Field(default=900)
    chunk_overlap: int = Field(default=150)
    dense_top_k: int = Field(default=20)
    sparse_top_k: int = Field(default=20)
    rrf_k: int = Field(default=60)
    mmr_lambda: float = Field(default=0.7)

    # ------------------------------------------------------------------ agent
    max_agent_steps: int = Field(default=6)
    max_retrieval_rounds: int = Field(default=3)
    relevance_threshold: float = Field(default=0.35)
    enable_web_search: bool = Field(default=False)
    searxng_url: str | None = Field(default=None)
    tavily_api_key: str | None = Field(default=None)

    # ---------------------------------------------------------- observability
    trace_enabled: bool = Field(default=True)
    trace_dir: Path = Field(default=REPO_ROOT / "storage" / "traces")
    metrics_enabled: bool = Field(default=True)
    otlp_endpoint: str | None = Field(default=None)
    log_level: str = Field(default="INFO")

    # -------------------------------------------------------------------- api
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080)
    api_url: str = Field(default="http://localhost:8080")

    @property
    def index_dir(self) -> Path:
        return self.storage_dir / "index"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.storage_dir, self.index_dir, self.trace_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that mutate the environment."""
    get_settings.cache_clear()
    os.environ.pop("__AGENTIC_RAG_CACHE__", None)
