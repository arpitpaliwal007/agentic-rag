# Open Embedding Models

The embedding model sets the ceiling on retrieval quality. Everything downstream (fusion,
reranking, prompting) can only reorder what the embedder made findable.

## What to look at on MTEB

The Massive Text Embedding Benchmark (MTEB) is the standard leaderboard. For RAG, the retrieval
subset is the only section that matters; a model with a strong average driven by classification
tasks may be mediocre at retrieval. Beware of overfitting to the leaderboard, and always
re-measure on your own golden set.

## Common open-weight families

- **BGE** (BAAI): bge-small-en-v1.5 (384 dimensions, 33M parameters), bge-base-en-v1.5 (768),
  bge-large-en-v1.5 (1024). The small model is the usual cost/quality default. It runs
  comfortably on CPU. BGE models expect an instruction prefix on the query side only:
  "Represent this sentence for searching relevant passages: ".
- **E5** (Microsoft): requires explicit "query: " and "passage: " prefixes. Omitting them is one
  of the most common silent quality bugs in production RAG.
- **GTE** (Alibaba) and **Nomic Embed**: nomic-embed-text-v1.5 supports an 8192-token context
  and Matryoshka truncation, so a 768-dimension vector can be truncated to 256 with graceful
  degradation.
- **Jina v3** and **mxbai-embed-large** are strong multilingual and English options respectively.

## Asymmetric embedding

Retrieval is asymmetric: a short question must match a long passage. Models trained for it use
different prefixes for the two sides. Using the passage prefix for queries, or no prefix at all
where one is expected, costs several points of recall.

## Dimension and cost

Higher dimensionality is not automatically better. 384 dimensions from a well-trained small
model routinely beats 1536 from a weaker one, at a quarter of the index size and memory
bandwidth. Matryoshka-trained models let you pick the trade-off after training.

## The rule that matters most

The same model, with the same prefixes and the same normalisation, must be used at index time
and at query time. Re-embedding the entire corpus is the only correct way to change embedding
models. A mixed index silently returns nonsense.
