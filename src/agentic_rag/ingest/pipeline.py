"""Load, chunk, embed, index. Keeps a manifest so re-runs skip unchanged files."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentic_rag.config import Settings, get_settings
from agentic_rag.ingest.chunking import chunk_documents
from agentic_rag.ingest.loaders import load_directory, load_file
from agentic_rag.llm.factory import get_embedder
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.vectorstore import get_vector_store
from agentic_rag.schema import Chunk, Document

log = logging.getLogger(__name__)


@dataclass
class IngestionStats:
    files_seen: int = 0
    files_ingested: int = 0
    files_skipped: int = 0
    documents: int = 0
    chunks: int = 0
    seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "files_seen": self.files_seen,
            "files_ingested": self.files_ingested,
            "files_skipped_unchanged": self.files_skipped,
            "documents": self.documents,
            "chunks": self.chunks,
            "seconds": round(self.seconds, 2),
            "errors": self.errors,
        }


def _file_fingerprint(path: Path) -> str:
    stat = path.stat()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(path.resolve()).encode())
    digest.update(str(stat.st_size).encode())
    digest.update(str(int(stat.st_mtime)).encode())
    return digest.hexdigest()


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.embedder = get_embedder(self.settings)
        self.store = get_vector_store(self.settings, dim=getattr(self.embedder, "dim", None))
        self.bm25_path = self.settings.index_dir / "bm25.pkl"
        self.bm25 = BM25Index.load(self.bm25_path)
        self.manifest_path = self.settings.index_dir / "manifest.json"
        self.manifest: dict[str, str] = (
            json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        )

    # ------------------------------------------------------------------ api
    def ingest_paths(
        self, paths: Sequence[Path | str], *, force: bool = False
    ) -> IngestionStats:
        started = time.perf_counter()
        stats = IngestionStats()
        documents: list[Document] = []

        for raw in paths:
            path = Path(raw)
            if not path.exists():
                stats.errors.append(f"not found: {path}")
                continue
            files = [path] if path.is_file() else list(_supported_files(path))
            for file in files:
                stats.files_seen += 1
                fingerprint = _file_fingerprint(file)
                if not force and self.manifest.get(str(file.resolve())) == fingerprint:
                    stats.files_skipped += 1
                    continue
                document = load_file(file)
                if document is None:
                    stats.errors.append(f"unreadable: {file}")
                    continue
                documents.append(document)
                self.manifest[str(file.resolve())] = fingerprint
                stats.files_ingested += 1

        if documents:
            stats.chunks = self.index_documents(documents)
        stats.documents = len(documents)
        self._save_manifest()
        stats.seconds = time.perf_counter() - started
        log.info("ingestion finished: %s", stats.to_dict())
        return stats

    def index_documents(self, documents: Sequence[Document]) -> int:
        chunks = chunk_documents(
            list(documents),
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return self.index_chunks(chunks)

    def index_chunks(self, chunks: Sequence[Chunk]) -> int:
        chunks = _dedupe(chunks)
        if not chunks:
            return 0
        batch_size = self.settings.embedding_batch_size
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            vectors = np.asarray(
                self.embedder.embed_documents([c.text for c in batch]), dtype=np.float32
            )
            total += self.store.upsert(batch, vectors)
            log.info("indexed %d/%d chunks", min(start + batch_size, len(chunks)), len(chunks))
        self.bm25.add(chunks)
        self.bm25.save(self.bm25_path)
        return total

    def ingest_text(self, text: str, *, source: str, title: str = "") -> int:
        from agentic_rag.schema import stable_id

        document = Document(
            id=stable_id(source), text=text, source=source, title=title or source
        )
        return self.index_documents([document])

    def reset(self) -> None:
        self.store.reset()
        self.bm25 = BM25Index()
        self.bm25.save(self.bm25_path)
        self.manifest = {}
        self._save_manifest()
        log.warning("index reset")

    def stats(self) -> dict:
        return {
            "vectors": self.store.count(),
            "bm25": self.bm25.stats(),
            "files_tracked": len(self.manifest),
            "embedding_model": getattr(self.embedder, "model_name", "unknown"),
        }

    # -------------------------------------------------------------- internal
    def _save_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))


def _supported_files(root: Path) -> Iterable[Path]:
    from agentic_rag.ingest.loaders import discover

    return discover(root)


def _dedupe(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Drop chunks with identical text. Boilerplate headers repeat forever otherwise."""
    seen: set[str] = set()
    out: list[Chunk] = []
    for chunk in chunks:
        digest = hashlib.blake2b(chunk.text.strip().encode(), digest_size=16).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        out.append(chunk)
    return out


def load_and_chunk(root: Path, settings: Settings | None = None) -> list[Chunk]:
    settings = settings or get_settings()
    return chunk_documents(
        load_directory(root),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
