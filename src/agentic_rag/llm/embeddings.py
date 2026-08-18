"""Embedding backends: in-process sentence-transformers, remote OpenAI-compatible, or hashing."""

from __future__ import annotations

import abc
import hashlib
import logging
import math
import re
from collections.abc import Sequence

import numpy as np

log = logging.getLogger(__name__)


class BaseEmbedder(abc.ABC):
    dim: int
    model_name: str

    @abc.abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


class LocalEmbedder(BaseEmbedder):
    """sentence-transformers. Loaded lazily so imports stay cheap."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 64,
        query_prefix: str = "",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    @property
    def dim(self) -> int:  # type: ignore[override]
        return int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


class RemoteEmbedder(BaseEmbedder):
    """Any OpenAI-compatible /v1/embeddings endpoint. vLLM serves these too."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        api_key: str = "EMPTY",
        dim: int = 384,
        batch_size: int = 64,
        query_prefix: str = "",
        timeout_s: float = 60.0,
    ) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.dim = dim
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._client = httpx.Client(
            timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"}
        )

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            response = self._client.post(
                f"{self.base_url}/embeddings", json={"model": self.model_name, "input": batch}
            )
            response.raise_for_status()
            payload = response.json()["data"]
            payload.sort(key=lambda d: d.get("index", 0))
            out.extend(d["embedding"] for d in payload)
        matrix = np.asarray(out, dtype=np.float32)
        self.dim = matrix.shape[1]
        return l2_normalize(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashEmbedder(BaseEmbedder):
    """Hashing embedder. No downloads, no GPU, no network.

    Signed hashing over unigrams + bigrams with sublinear weighting. Similarity is
    lexical, not semantic, which is enough for CI and the offline demo.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower())
            grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            counts: dict[int, float] = {}
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                counts[bucket] = counts.get(bucket, 0.0) + sign
            for bucket, value in counts.items():
                matrix[row, bucket] = math.copysign(1.0 + math.log1p(abs(value)), value)
        return l2_normalize(matrix)
