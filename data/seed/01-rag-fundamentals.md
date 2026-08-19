# Retrieval-Augmented Generation Fundamentals

Retrieval-Augmented Generation (RAG) is an architecture that conditions a language model's
output on documents fetched at query time instead of relying solely on the parameters learned
during training. It was introduced by Lewis et al. in 2020 in the paper "Retrieval-Augmented
Generation for Knowledge-Intensive NLP Tasks".

## Why RAG exists

A pretrained model's knowledge is frozen at its training cutoff and is stored diffusely across
billions of weights. That creates three practical problems:

1. **Staleness.** Facts that changed after the cutoff cannot be recalled correctly.
2. **Hallucination.** When the model has weak parametric support for a claim it will still
   produce fluent text, because the decoding objective rewards plausibility, not truth.
3. **No provenance.** A parametric answer cannot be traced to a source, which makes it
   unusable in regulated or high-stakes settings.

RAG addresses all three by moving knowledge out of the weights and into an external index that
can be updated, audited, and cited.

## The canonical pipeline

An offline **indexing** phase and an online **query** phase.

Indexing: documents are loaded, split into chunks, converted into dense vectors by an embedding
model, and written to a vector database alongside their metadata.

Query: the user question is embedded with the same model, the nearest chunks are retrieved by
approximate nearest-neighbour search, the retrieved text is inserted into a prompt template,
and the language model generates an answer grounded in that context.

## The two failure modes

Every RAG bug is ultimately one of two things:

- **Retrieval failure**: the evidence needed to answer was never fetched. No amount of prompt
  engineering can fix this; the generator cannot invent what it was not shown.
- **Generation failure**: the evidence was fetched but the model ignored it, misread it, or
  padded the answer with parametric knowledge.

Diagnosing which one you have is the single most useful debugging step, and it is why
evaluation must measure retrieval and generation separately.

## Context is not free

Stuffing more chunks into the prompt does not monotonically improve answers. Models exhibit a
"lost in the middle" effect: evidence placed in the centre of a long context is recalled far
less reliably than evidence at the beginning or the end. Precision at small k matters more than
recall at large k, which is the entire justification for reranking.
