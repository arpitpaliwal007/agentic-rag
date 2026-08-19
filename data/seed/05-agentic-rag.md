# Agentic RAG Patterns

Classic RAG is a straight line: retrieve once, generate once. Agentic RAG makes the control
flow a decision the system takes at run time: how many times to retrieve, with what query,
from which source, and whether the answer it just produced is good enough to return.

## Query planning and routing

The first step decomposes the question. A compound question ("compare X and Y on cost and
latency") is split into sub-queries that can each be retrieved for independently. A router then
picks a destination for each: the vector store for conceptual questions, a SQL tool for
aggregations over structured data, a web search tool for anything after the corpus cutoff, or
direct generation for chit-chat that needs no retrieval at all. Routing away from retrieval
matters: retrieving for "hello" injects irrelevant context and measurably degrades the reply.

## Corrective RAG (CRAG)

Grade each retrieved document for relevance before generating. If the graded evidence is
insufficient, do not generate anyway. Rewrite the query and retrieve again, or fall back to a
different source such as web search. The grading step is a cheap LLM call that turns a silent
retrieval failure into a recoverable one.

## Self-RAG

Self-RAG trains or prompts the model to emit reflection tokens deciding (a) whether retrieval
is needed at all, (b) whether each retrieved passage is relevant, and (c) whether the generated
sentence is supported by the passage. The critique step runs after generation and can trigger a
regeneration with different evidence.

## The self-correction loop

In practice these combine into one loop with a hard iteration cap:

    plan -> route -> retrieve -> grade -> (retry with rewritten query if insufficient)
         -> generate -> critique -> (regenerate or return)

The iteration cap is not optional. Without it a model that cannot answer a question will loop
until it exhausts its budget, and the most common production failure of agentic RAG is exactly
this: unbounded retries on an unanswerable question.

## Knowing when to say no

A well-behaved agentic RAG system answers "the provided context does not contain this
information" rather than falling back on parametric knowledge. Abstention is a feature. It is
also the easiest behaviour to lose, because instruction-tuned models are strongly biased toward
producing *an* answer.

## Cost and latency

Every extra graded document and every retry is another forward pass. A planning step, a grading
step, a generation step, and a critique step is four LLM calls minimum for one user question.
Use a small model for planning, grading, and critique, and reserve the large model for
generation.
