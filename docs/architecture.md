# Notes on why things are the way they are

Mostly so I don't re-litigate these decisions in six months.

## Hand-rolled graph engine instead of LangGraph

`agent/graph.py` is nodes, edges, conditional edges, a step cap and a mermaid dump. About 80
lines. The control flow is the interesting part of this project and I wanted it in one readable
file that can't change behaviour on a minor version bump. It maps onto LangGraph's `StateGraph`
one-for-one, so swapping in LangGraph for checkpointing and persistence is a mechanical change if
that becomes worth it.

## RRF, not weighted score blending

Cosine sits in [-1,1] and bunches near the top of its range. BM25 is unbounded and depends on the
corpus. Any fixed blend weight is a hyperparameter that silently rots when the corpus changes.
RRF only looks at ranks so there's nothing to calibrate.

## Context headers on chunks

An embedding of "Reseat the ribbon cable." is close to useless, there's no subject in it.
Prepending `Widget Manual > Troubleshooting` puts the identifying terms in the vector. Costs
nothing at index time and it's one of the bigger wins available.

## Grading before generating

Show a generator irrelevant context and it will either hallucinate or waffle. Grading turns a
silent retrieval failure into an explicit one the graph can act on: rewrite, retry, and only then
generate. One cheap LLM call.

## Bounded loops everywhere

Three separate caps: `MAX_RETRIEVAL_ROUNDS`, `MAX_AGENT_STEPS`, and `Graph(max_steps=...)`. The
usual way this class of system dies in production is a question it can't answer sending it round
the loop until the budget's gone.

## Two vector store backends

Embedded Qdrant means the default path needs zero infrastructure. It takes an exclusive lock on
its storage dir though, so `get_vector_store` memoises per config, otherwise a second client in
the same process fails and silently falls back to an empty index (this bit me during testing).
The NumPy flat index is there so CI has no moving parts, and as a fallback if qdrant-client isn't
installed. Both satisfy the same protocol.

## Stub LLM + hash embedder

I wanted every architectural component exercised in CI, not mocked out. Stubbing at the provider
interface means the graph, routing, JSON parsing, tracing and API all run for real and only the
weights are fake. The hash embedder is signed hashing over word unigrams and bigrams: lexical,
deterministic, good enough for smoke tests.

## Prompts in one file

`agent/prompts.py`. Prompt changes are behaviour changes and they should show up in a diff
somewhere obvious rather than being scattered through node code.
