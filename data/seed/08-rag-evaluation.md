# Evaluating RAG Systems

You cannot improve a RAG system you cannot measure, and a single end-to-end "does the answer
look good" score hides which component is broken. Evaluate retrieval and generation separately.

## Retrieval metrics (deterministic, no LLM required)

Given a golden set of questions with known relevant chunk ids:

- **Hit rate @ k**: fraction of questions where at least one relevant chunk appears in the top
  k. The blunt "did retrieval work at all" signal.
- **Recall @ k**: fraction of all relevant chunks retrieved.
- **Precision @ k**: fraction of retrieved chunks that are relevant. Directly predicts how much
  noise the generator must ignore.
- **MRR** (mean reciprocal rank): the average of 1/rank of the first relevant chunk. Sensitive
  to ordering, which matters because of the lost-in-the-middle effect.
- **NDCG @ k**: rank-discounted gain, the right metric when relevance is graded rather than
  binary.

These are cheap, deterministic, and should run on every commit.

## Generation metrics (LLM-as-judge)

The RAGAS framework popularised four reference-free metrics:

- **Faithfulness**: decompose the answer into atomic claims and ask, for each, whether the
  retrieved context entails it. The fraction that are entailed is the score. This is the direct
  hallucination measure.
- **Answer relevancy**: does the answer actually address the question asked, or does it drift?
- **Context precision**: are the relevant chunks ranked above the irrelevant ones?
- **Context recall**: does the retrieved context cover everything in the ground-truth answer?

Judge scores are noisy. Use a stronger model as judge than as generator where possible, fix the
judge's temperature at 0, and treat a change of less than a few points as noise rather than
signal.

## Building a golden set

Fifty to a hundred hand-checked question/answer/source triples beat a thousand synthetic ones.
Generate candidates by prompting a model over sampled chunks, then have a human verify. The set
must include **unanswerable** questions: a system that never abstains scores well on ordinary
benchmarks and fails badly in production.

## Online signals

Offline evaluation gates deploys; online telemetry finds the failures you did not imagine.
Track per-stage latency, retrieval score distributions, abstention rate, retry rate, and thumbs
up/down joined to the trace id, so a complaint can be replayed against the exact context that
produced it.
