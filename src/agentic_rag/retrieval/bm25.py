"""BM25, written out rather than pulled in.

Dense retrieval whiffs on exact identifiers: error codes, function names, SKUs,
rare acronyms. BM25 nails those, so the hybrid retriever runs both. Small enough
to read, which matters when you're trying to work out why something ranked where
it did.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from agentic_rag.schema import Chunk, ScoredChunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "then", "there", "these", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "will", "with",
}


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self.chunks: dict[str, Chunk] = {}
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()
        self.avg_len: float = 0.0

    # -------------------------------------------------------------- building
    def add(self, chunks: Sequence[Chunk]) -> None:
        seen = set(self.chunk_ids)
        for chunk in chunks:
            if chunk.id in seen:
                continue
            tokens = tokenize(chunk.text)
            frequencies = Counter(tokens)
            self.chunk_ids.append(chunk.id)
            self.chunks[chunk.id] = chunk
            self.doc_freqs.append(frequencies)
            self.doc_lens.append(len(tokens))
            self.df.update(frequencies.keys())
            seen.add(chunk.id)
        self.avg_len = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0

    def rebuild(self, chunks: Sequence[Chunk]) -> None:
        self.__init__(self.k1, self.b)  # type: ignore[misc]
        self.add(chunks)

    # --------------------------------------------------------------- scoring
    def _idf(self, term: str) -> float:
        n = len(self.chunk_ids)
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        # Robertson/Sparck-Jones idf, floored so common terms can't go negative
        return max(math.log(1 + (n - df + 0.5) / (df + 0.5)), 0.0)

    def search(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        if not self.chunk_ids:
            return []
        terms = tokenize(query)
        if not terms:
            return []
        idfs = {term: self._idf(term) for term in set(terms)}
        scores: list[tuple[int, float]] = []
        for index, frequencies in enumerate(self.doc_freqs):
            length = self.doc_lens[index] or 1
            total = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                denominator = tf + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                total += idfs[term] * (tf * (self.k1 + 1)) / denominator
            if total > 0:
                scores.append((index, total))
        scores.sort(key=lambda item: item[1], reverse=True)
        top = scores[:top_k]
        best = top[0][1] if top else 1.0
        return [
            ScoredChunk(
                chunk=self.chunks[self.chunk_ids[index]],
                score=score / best,  # normalised so fusion weights stay comparable
                scores={"bm25": score, "bm25_norm": score / best},
            )
            for index, score in top
        ]

    # ----------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "chunk_ids": self.chunk_ids,
            "chunks": {cid: c.to_payload() for cid, c in self.chunks.items()},
            "doc_freqs": [dict(f) for f in self.doc_freqs],
            "doc_lens": self.doc_lens,
            "df": dict(self.df),
            "avg_len": self.avg_len,
        }
        path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        path = Path(path)
        index = cls()
        if not path.exists():
            return index
        payload = pickle.loads(path.read_bytes())
        index.k1 = payload["k1"]
        index.b = payload["b"]
        index.chunk_ids = payload["chunk_ids"]
        index.chunks = {
            cid: Chunk.from_payload(cid, data) for cid, data in payload["chunks"].items()
        }
        index.doc_freqs = [Counter(f) for f in payload["doc_freqs"]]
        index.doc_lens = payload["doc_lens"]
        index.df = Counter(payload["df"])
        index.avg_len = payload["avg_len"]
        return index

    def stats(self) -> dict:
        return {
            "documents": len(self.chunk_ids),
            "vocabulary": len(self.df),
            "avg_doc_len": round(self.avg_len, 2),
        }

    def __len__(self) -> int:
        return len(self.chunk_ids)
