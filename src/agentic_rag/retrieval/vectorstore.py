"""Vector storage. Two backends behind one protocol.

QdrantStore is embedded by default (local path, no server) or talks to a real
server if you set a URL. NumpyStore is a flat exact-search index with no
dependencies, which keeps CI hermetic and covers us if qdrant-client isn't
installed. Callers can't tell which one they got.
"""

from __future__ import annotations

import atexit
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agentic_rag.schema import Chunk, ScoredChunk

log = logging.getLogger(__name__)


class VectorStore(Protocol):
    dim: int

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int: ...
    def search(
        self, vector: np.ndarray, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[ScoredChunk]: ...
    def all_chunks(self) -> list[Chunk]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


# --------------------------------------------------------------------- numpy
class NumpyStore:
    """Flat exact cosine search over an L2-normalised matrix."""

    def __init__(self, path: Path, dim: int) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._vectors: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []
        self._index: dict[str, int] = {}
        self._load()

    # ---------------------------------------------------------- persistence
    @property
    def _vec_file(self) -> Path:
        return self.path / "vectors.npy"

    @property
    def _meta_file(self) -> Path:
        return self.path / "chunks.jsonl"

    def _load(self) -> None:
        if self._vec_file.exists() and self._meta_file.exists():
            self._vectors = np.load(self._vec_file)
            self.dim = int(self._vectors.shape[1]) if self._vectors.size else self.dim
            self._chunks = [
                Chunk.from_payload(record["id"], record["payload"])
                for record in map(json.loads, self._meta_file.read_text().splitlines())
            ]
            self._index = {c.id: i for i, c in enumerate(self._chunks)}
            log.info("loaded %d vectors from %s", len(self._chunks), self.path)

    def _persist(self) -> None:
        np.save(self._vec_file, self._vectors)
        with self._meta_file.open("w", encoding="utf-8") as handle:
            for chunk in self._chunks:
                handle.write(json.dumps({"id": chunk.id, "payload": chunk.to_payload()}) + "\n")

    # -------------------------------------------------------------- writing
    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) == 0:
            return 0
        vectors = np.asarray(vectors, dtype=np.float32)
        if self._vectors.size == 0:
            self.dim = int(vectors.shape[1])
            self._vectors = np.zeros((0, self.dim), dtype=np.float32)
        fresh_chunks, fresh_vectors = [], []
        for chunk, vector in zip(chunks, vectors):
            existing = self._index.get(chunk.id)
            if existing is not None:
                self._vectors[existing] = vector
                self._chunks[existing] = chunk
            else:
                self._index[chunk.id] = len(self._chunks) + len(fresh_chunks)
                fresh_chunks.append(chunk)
                fresh_vectors.append(vector)
        if fresh_chunks:
            self._vectors = np.vstack([self._vectors, np.asarray(fresh_vectors, dtype=np.float32)])
            self._chunks.extend(fresh_chunks)
        self._persist()
        return len(chunks)

    # -------------------------------------------------------------- reading
    def search(
        self, vector: np.ndarray, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        scores = self._vectors @ np.asarray(vector, dtype=np.float32)
        candidate_ids = range(len(self._chunks))
        if filters:
            candidate_ids = [
                i for i in candidate_ids if _matches(self._chunks[i], filters)
            ]
            if not candidate_ids:
                return []
        candidate_ids = list(candidate_ids)
        subset = scores[candidate_ids]
        order = np.argsort(-subset)[:top_k]
        return [
            ScoredChunk(
                chunk=self._chunks[candidate_ids[i]],
                score=float(subset[i]),
                scores={"dense": float(subset[i])},
            )
            for i in order
        ]

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def reset(self) -> None:
        self._vectors = np.zeros((0, self.dim), dtype=np.float32)
        self._chunks, self._index = [], {}
        for file in (self._vec_file, self._meta_file):
            file.unlink(missing_ok=True)


def _matches(chunk: Chunk, filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = getattr(chunk, key, None)
        if actual is None:
            actual = chunk.metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


# -------------------------------------------------------------------- qdrant
class QdrantStore:
    """Embedded Qdrant by default. Pass `url` for a real server."""

    def __init__(self, path: Path, collection: str, dim: int, url: str | None = None) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.collection = collection
        self.dim = dim
        self.client = (
            QdrantClient(url=url) if url else QdrantClient(path=str(path))
        )
        # Embedded Qdrant's __del__ runs during interpreter shutdown and raises a
        # confusing ImportError; closing explicitly at exit avoids the noise.
        atexit.register(self._close)
        existing = {c.name for c in self.client.get_collections().collections}
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def _close(self) -> None:
        try:
            self.client.close()
        except Exception:  # pragma: no cover - shutdown best effort
            pass

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        from qdrant_client.models import PointStruct

        if not chunks:
            return 0
        points = [
            PointStruct(id=chunk.id, vector=vector.tolist(), payload=chunk.to_payload())
            for chunk, vector in zip(chunks, np.asarray(vectors, dtype=np.float32))
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def search(
        self, vector: np.ndarray, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[ScoredChunk]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        query_filter = None
        if filters:
            conditions = []
            for key, expected in filters.items():
                match = (
                    MatchAny(any=list(expected))
                    if isinstance(expected, (list, tuple, set))
                    else MatchValue(value=expected)
                )
                conditions.append(FieldCondition(key=key, match=match))
            query_filter = Filter(must=conditions)

        hits = self.client.query_points(
            collection_name=self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points
        return [
            ScoredChunk(
                chunk=Chunk.from_payload(str(hit.id), hit.payload or {}),
                score=float(hit.score),
                scores={"dense": float(hit.score)},
            )
            for hit in hits
        ]

    def all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection, limit=512, offset=offset, with_payload=True
            )
            chunks.extend(Chunk.from_payload(str(p.id), p.payload or {}) for p in batch)
            if offset is None:
                break
        return chunks

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection).count)

    def reset(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )


_STORES: dict[tuple, VectorStore] = {}


def get_vector_store(settings=None, dim: int | None = None) -> VectorStore:
    """One store per config, per process.

    Embedded Qdrant locks its storage dir, so a second client in the same process
    fails and silently falls back to an empty numpy index. Memoising keeps
    ingestion and serving on the same handle.
    """
    from agentic_rag.config import get_settings

    settings = settings or get_settings()
    settings.ensure_dirs()
    dim = dim or settings.embedding_dim
    key = (str(settings.index_dir), settings.collection, dim, settings.qdrant_url or "embedded")
    cached = _STORES.get(key)
    if cached is not None:
        return cached

    store_path = settings.index_dir / "qdrant"
    try:
        store: VectorStore = QdrantStore(store_path, settings.collection, dim, url=settings.qdrant_url)
    except Exception as exc:  # missing package, locked path, unreachable server
        log.warning("qdrant unavailable (%s); falling back to the numpy store", exc)
        store = NumpyStore(settings.index_dir / "numpy", dim)
    _STORES[key] = store
    return store


def reset_store_cache() -> None:
    _STORES.clear()
