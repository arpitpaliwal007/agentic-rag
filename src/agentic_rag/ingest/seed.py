"""Seed the index so a clean checkout has something to search.

Default is offline: index the markdown in `data/seed/`. With `--fetch` it also
pulls a few Wikipedia extracts, which is messier and more realistic text. The
fetch is skipped quietly if there's no network.
"""

from __future__ import annotations

import logging
from pathlib import Path

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingest.pipeline import IngestionPipeline, IngestionStats

log = logging.getLogger(__name__)

WIKIPEDIA_TOPICS = [
    "Retrieval-augmented_generation",
    "Vector_database",
    "Transformer_(deep_learning_architecture)",
    "Okapi_BM25",
    "Word_embedding",
    "Large_language_model",
]

WIKI_API = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKI_EXTRACT = (
    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
    "&explaintext=1&format=json&redirects=1&titles={title}"
)


def seed_offline(settings: Settings | None = None, *, force: bool = False) -> IngestionStats:
    settings = settings or get_settings()
    seed_dir = settings.data_dir / "seed"
    if not seed_dir.exists():
        raise FileNotFoundError(f"seed corpus missing at {seed_dir}")
    pipeline = IngestionPipeline(settings)
    return pipeline.ingest_paths([seed_dir], force=force)


def fetch_wikipedia(topics: list[str] | None = None, settings: Settings | None = None) -> int:
    """Download plain-text Wikipedia extracts into data/wikipedia/. Returns files written."""
    import httpx

    settings = settings or get_settings()
    target = settings.data_dir / "wikipedia"
    target.mkdir(parents=True, exist_ok=True)
    written = 0
    with httpx.Client(timeout=30.0, headers={"User-Agent": "agentic-rag-demo/0.1"}) as client:
        for title in topics or WIKIPEDIA_TOPICS:
            destination = target / f"{title.lower()}.md"
            if destination.exists():
                continue
            try:
                response = client.get(WIKI_EXTRACT.format(title=title))
                response.raise_for_status()
                pages = response.json()["query"]["pages"]
                extract = next(iter(pages.values())).get("extract", "")
            except Exception as exc:
                log.warning("could not fetch %s: %s", title, exc)
                continue
            if len(extract) < 500:
                continue
            heading = title.replace("_", " ")
            destination.write_text(f"# {heading}\n\n{extract}", encoding="utf-8")
            written += 1
            log.info("fetched %s (%d chars)", title, len(extract))
    return written


def seed(
    settings: Settings | None = None, *, fetch: bool = False, force: bool = False
) -> IngestionStats:
    settings = settings or get_settings()
    stats = seed_offline(settings, force=force)
    if fetch:
        if fetch_wikipedia(settings=settings):
            extra = IngestionPipeline(settings).ingest_paths(
                [settings.data_dir / "wikipedia"], force=force
            )
            stats.files_seen += extra.files_seen
            stats.files_ingested += extra.files_ingested
            stats.documents += extra.documents
            stats.chunks += extra.chunks
            stats.errors.extend(extra.errors)
    return stats


def seed_paths(settings: Settings | None = None) -> list[Path]:
    settings = settings or get_settings()
    return sorted((settings.data_dir / "seed").glob("*.md"))
