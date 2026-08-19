# Chunking Strategies

Chunking is the decision about what unit of text becomes a retrievable object. It is the most
underrated knob in a RAG system: retrieval quality is bounded by whether a single chunk
actually contains a complete answer.

## Fixed-size chunking

Split every N characters or tokens with some overlap. Simple and fast, but it cuts sentences,
tables, and code blocks in half. Overlap (typically 10-20% of chunk size) exists purely to
reduce the damage of an unlucky boundary.

## Recursive / structure-aware chunking

Split on the most semantically meaningful separator available, and only fall back to smaller
separators when a piece is still too large. A typical hierarchy is:
headings → paragraphs → sentences → hard character wrap.
This preserves natural boundaries and is the default recommendation for prose and Markdown.

## Semantic chunking

Embed each sentence, then start a new chunk wherever the cosine distance between consecutive
sentence embeddings exceeds a threshold, i.e. a topic shift. More expensive to compute at index
time, and the gain over structure-aware splitting is modest on well-formatted documents.

## Contextual chunk headers

A chunk pulled out of its document loses the context that made it interpretable. Prepending the
document title and the heading breadcrumb ("Payments Guide | Refunds > Partial refunds") to the
chunk text before embedding is a cheap and reliably effective trick, because it puts the
disambiguating terms into the vector itself.

## Parent-document / small-to-big retrieval

Index small chunks for precise matching, but return their larger parent section to the
generator. You get the retrieval precision of a small unit and the reasoning context of a large
one. This is often the single biggest quality jump available after hybrid search.

## Choosing a size

There is no universal answer, but useful defaults: 500-1000 characters for conversational
prose, larger for technical documentation where a full procedure must stay intact, and split
strictly on row boundaries for tabular data. Always validate empirically against a golden set
rather than trusting a default.
