# Hybrid Retrieval and Reciprocal Rank Fusion

## Why dense retrieval alone is not enough

Dense (bi-encoder) retrieval maps queries and passages into a shared vector space and matches
by cosine similarity. It generalises across paraphrase: "how do I get my money back" will find
a passage about refunds. But it degrades badly on rare, exact tokens: error codes, part
numbers, function names, and acronyms that were sparse in the embedding model's training data.

Sparse retrieval (BM25) matches on exact terms and is unbeatable on precisely those cases,
while being blind to synonyms.

Hybrid retrieval runs both and combines the results. It is close to a free lunch: the two
methods fail on disjoint query types.

## BM25 in one paragraph

BM25 scores a document by summing, over the query terms it contains, an inverse-document-
frequency weight multiplied by a saturating term-frequency factor. The saturation parameter k1
(typically 1.2-1.5) stops a term repeated fifty times from dominating, and b (typically 0.75)
controls how strongly the score is normalised by document length.

## Reciprocal Rank Fusion

Cosine similarity and BM25 scores are on incomparable scales, so averaging them raw is
meaningless. Reciprocal Rank Fusion (RRF) sidesteps this by using only the *rank* of each
document in each result list:

    RRF(d) = sum over lists i of  w_i / (k + rank_i(d))

with k conventionally set to 60. A document ranked highly by either retriever gets a strong
score; a document ranked highly by both gets a stronger one. RRF requires no score calibration,
no training, and no tuning beyond k, which is why it is the default fusion method in practice.

## Maximal Marginal Relevance

Top-k by relevance alone tends to return five near-duplicate passages. MMR re-selects
iteratively, at each step maximising

    lambda * relevance(d, q)  -  (1 - lambda) * max similarity(d, already_selected)

Lambda around 0.7 keeps relevance dominant while removing redundancy, which materially
increases the amount of distinct evidence that fits in the context window.

## Query expansion

Rewriting a single user question into several sub-queries, then fusing the result lists with
RRF, is the multi-query retrieval pattern. It helps most on vague or compound questions, where
one embedding cannot represent every facet of the information need.
