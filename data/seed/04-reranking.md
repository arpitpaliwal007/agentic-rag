# Cross-Encoder Reranking

## Bi-encoders versus cross-encoders

A **bi-encoder** encodes the query and the passage independently into vectors, so passage
vectors can be precomputed and searched with an ANN index over millions of documents in
milliseconds. The cost of that speed is that the query never attends to the passage.

A **cross-encoder** feeds the concatenated query and passage through a transformer together and
outputs a single relevance score. Full cross-attention makes it substantially more accurate,
typically a 10-20 point NDCG@10 improvement over the bi-encoder alone, but it must run one
forward pass per (query, passage) pair, so it cannot scale to a whole corpus.

## The retrieve-then-rerank pattern

The standard resolution is a two-stage cascade:

1. Retrieve a wide candidate set (k = 50-100) cheaply with hybrid search. Optimise for recall.
2. Rerank those candidates with a cross-encoder and keep the top 3-8. Optimise for precision.

Because "lost in the middle" penalises long contexts, feeding the generator six precisely
ranked passages beats feeding it fifty loosely ranked ones, both in answer quality and cost.

## Model choices

Open-weight rerankers in common use include the BGE reranker family (bge-reranker-base and
bge-reranker-large) and the multilingual mxbai and Jina rerankers. A base-size reranker scoring
50 candidates adds roughly 50-150 ms on a modern GPU, which is usually negligible next to
generation latency.

## Latency budgeting

If reranking is too slow, reduce the candidate count before reducing the reranker size:
accuracy falls off more gently with fewer candidates than with a weaker model. Batch all
(query, passage) pairs into a single forward pass rather than looping.
