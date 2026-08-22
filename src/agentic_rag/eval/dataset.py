"""Golden set: questions, reference answers, and which files should answer them."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agentic_rag.config import get_settings


@dataclass
class GoldenExample:
    question: str
    reference_answer: str
    # Substrings that must appear in a retrieved chunk's source path for it to count.
    relevant_sources: list[str] = field(default_factory=list)
    # phrases the context must contain; relevance check that does not depend on filenames
    must_contain: list[str] = field(default_factory=list)
    answerable: bool = True
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_golden_set(path: Path | str | None = None) -> list[GoldenExample]:
    settings = get_settings()
    path = Path(path or settings.data_dir / "eval" / "golden_set.json")
    if not path.exists():
        raise FileNotFoundError(
            f"no golden set at {path}. run `arag eval --write-default` to create one"
        )
    records = json.loads(path.read_text())
    return [GoldenExample(**record) for record in records]


def write_golden_set(examples: list[GoldenExample], path: Path | str | None = None) -> Path:
    settings = get_settings()
    path = Path(path or settings.data_dir / "eval" / "golden_set.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([e.to_dict() for e in examples], indent=2))
    return path


def generate_synthetic(n_per_doc: int = 2, llm=None, chunks=None) -> list[GoldenExample]:
    """Draft candidate questions from indexed chunks. Review them by hand before use.

    Good for coverage, useless as ground truth. A model that writes the question
    from a chunk and then answers from the same chunk is marking its own homework.
    """
    from agentic_rag.llm.base import ChatMessage, parse_json_loose
    from agentic_rag.llm.factory import get_llm
    from agentic_rag.store import build_retriever

    llm = llm or get_llm()
    if chunks is None:
        chunks = build_retriever().vector_store.all_chunks()

    system = (
        "You write evaluation questions. Given a passage, write questions that the passage "
        "fully answers, plus their answers. Questions must be standalone and specific.\n"
        'Respond with JSON only: {"items": [{"question": "...", "answer": "..."}]}'
    )
    seen_docs: set[str] = set()
    examples: list[GoldenExample] = []
    for chunk in chunks:
        if chunk.doc_id in seen_docs:
            continue
        seen_docs.add(chunk.doc_id)
        response = llm.chat(
            [
                ChatMessage("system", system),
                ChatMessage("user", f"Write {n_per_doc} questions.\n\nPassage:\n{chunk.text}"),
            ],
            json_mode=True,
            temperature=0.3,
        )
        parsed = parse_json_loose(response.content, default={"items": []}) or {}
        for item in (parsed.get("items") or [])[:n_per_doc]:
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if question and answer:
                examples.append(
                    GoldenExample(
                        question=question,
                        reference_answer=answer,
                        relevant_sources=[Path(chunk.source).name],
                        tags=["synthetic"],
                    )
                )
    return examples


DEFAULT_GOLDEN_SET = [
    GoldenExample(
        question="What is Reciprocal Rank Fusion and why is it preferred over averaging raw scores?",
        reference_answer=(
            "RRF combines multiple ranked result lists using only each document's rank: "
            "RRF(d) = sum over lists of w/(k + rank), with k conventionally 60. It is preferred "
            "because cosine similarity and BM25 scores live on incomparable scales, so averaging "
            "raw scores is meaningless; RRF needs no score calibration or tuning."
        ),
        relevant_sources=["03-hybrid-retrieval.md"],
        must_contain=["rank"],
        tags=["retrieval"],
    ),
    GoldenExample(
        question="Why can't a cross-encoder be used to search the whole corpus?",
        reference_answer=(
            "A cross-encoder must run one transformer forward pass per query-passage pair because "
            "the query and passage are encoded together, so it cannot be precomputed or indexed. "
            "That is why it is used only to rerank a small candidate set retrieved by a bi-encoder."
        ),
        relevant_sources=["04-reranking.md"],
        must_contain=["cross-encoder"],
        tags=["reranking"],
    ),
    GoldenExample(
        question="What problem does PagedAttention solve in vLLM?",
        reference_answer=(
            "It eliminates KV-cache memory fragmentation. Instead of preallocating a contiguous "
            "buffer per sequence sized for the maximum length, the KV cache is stored in fixed-size "
            "non-contiguous blocks mapped by a block table, cutting waste to under 4% and allowing "
            "copy-on-write sharing of blocks between sequences with a common prefix."
        ),
        relevant_sources=["06-vllm-serving.md"],
        must_contain=["KV"],
        tags=["serving"],
    ),
    GoldenExample(
        question="What are the two failure modes of a RAG system, and why does the distinction matter?",
        reference_answer=(
            "Retrieval failure, where the needed evidence was never fetched, and generation failure, "
            "where the evidence was fetched but the model ignored or misread it. The distinction "
            "matters because prompt engineering cannot fix a retrieval failure, and it is why "
            "evaluation must measure retrieval and generation separately."
        ),
        relevant_sources=["01-rag-fundamentals.md"],
        must_contain=["retrieval"],
        tags=["fundamentals"],
    ),
    GoldenExample(
        question="What is a contextual chunk header and why does it improve retrieval?",
        reference_answer=(
            "It is the document title and heading breadcrumb prepended to a chunk's text before "
            "embedding. A chunk removed from its document loses the context that made it "
            "interpretable; the header puts the disambiguating terms into the vector itself."
        ),
        relevant_sources=["02-chunking-strategies.md"],
        must_contain=["header"],
        tags=["chunking"],
    ),
    GoldenExample(
        question="Which prefixes do E5 embedding models require, and what happens if you omit them?",
        reference_answer=(
            "E5 models require explicit 'query: ' and 'passage: ' prefixes on the respective sides. "
            "Omitting them is a common silent quality bug that costs several points of recall."
        ),
        relevant_sources=["07-embedding-models.md"],
        must_contain=["query"],
        tags=["embeddings"],
    ),
    GoldenExample(
        question="How does the RAGAS faithfulness metric actually compute its score?",
        reference_answer=(
            "It decomposes the answer into atomic claims and asks, for each one, whether the "
            "retrieved context entails it. The score is the fraction of claims that are entailed, "
            "which makes it a direct hallucination measure."
        ),
        relevant_sources=["08-rag-evaluation.md"],
        must_contain=["claim"],
        tags=["evaluation"],
    ),
    GoldenExample(
        question="Why must an agentic RAG loop have a hard iteration cap?",
        reference_answer=(
            "Without a cap, a model that cannot answer a question will keep rewriting the query and "
            "retrying until it exhausts its budget. Unbounded retries on an unanswerable question "
            "are the most common production failure of agentic RAG."
        ),
        relevant_sources=["05-agentic-rag.md"],
        must_contain=["retr"],
        tags=["agent"],
    ),
    GoldenExample(
        question="What is the recommended chunk size for legal contracts in Swahili?",
        reference_answer=(
            "The provided sources do not contain enough information to answer this."
        ),
        relevant_sources=[],
        answerable=False,
        tags=["unanswerable", "abstention"],
    ),
    GoldenExample(
        question="What was the quarterly revenue of the company that maintains vLLM?",
        reference_answer=(
            "The provided sources do not contain enough information to answer this."
        ),
        relevant_sources=[],
        answerable=False,
        tags=["unanswerable", "abstention"],
    ),
]
