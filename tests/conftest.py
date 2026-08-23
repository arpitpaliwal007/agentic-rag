"""Fixtures.

Everything runs offline: LLM_PROVIDER=stub and EMBEDDING_PROVIDER=hash mean no
downloads, no GPU, no network.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def offline_env(tmp_path_factory):
    storage = tmp_path_factory.mktemp("storage")
    os.environ.update(
        {
            "LLM_PROVIDER": "stub",
            "EMBEDDING_PROVIDER": "hash",
            "EMBEDDING_DIM": "384",
            "RERANK_ENABLED": "false",
            "TRACE_ENABLED": "true",
            "STORAGE_DIR": str(storage),
            "TRACE_DIR": str(storage / "traces"),
            "DATA_DIR": str(REPO_ROOT / "data"),
            "COLLECTION": "test_collection",
            "LOG_LEVEL": "WARNING",
        }
    )
    from agentic_rag.config import get_settings

    get_settings.cache_clear()
    yield get_settings()


@pytest.fixture(scope="session")
def settings(offline_env):
    return offline_env


@pytest.fixture(scope="session")
def seeded_index(settings):
    from agentic_rag.ingest.seed import seed_offline

    stats = seed_offline(settings, force=True)
    assert stats.chunks > 0
    return stats


@pytest.fixture(scope="session")
def retriever(seeded_index, settings):
    from agentic_rag.store import build_retriever

    return build_retriever(settings)


@pytest.fixture(scope="session")
def rag(retriever, settings):
    from agentic_rag.agent.pipeline import AgenticRAG

    return AgenticRAG(settings, retriever=retriever)


@pytest.fixture
def sample_document():
    from agentic_rag.schema import Document

    text = (
        "# Widget Manual\n\n"
        "## Installation\n\n"
        "Mount the widget on a flat surface. Torque the bolts to 12 Nm.\n\n"
        "The mounting plate is part number WX-4471 and ships separately.\n\n"
        "## Troubleshooting\n\n"
        "Error E-204 means the sensor is disconnected. Reseat the ribbon cable.\n\n"
        "Error E-311 means the firmware is out of date. Flash version 3.2 or later.\n"
    )
    return Document(id="doc-1", text=text, source="/tmp/widget.md", title="Widget Manual")
