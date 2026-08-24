# agentic-rag

RAG that does something sensible when retrieval fails: it grades what came back, rewrites the
query, and tries again before answering. Runs on open weights only. The LLM is whatever you serve
with vLLM or Ollama, embeddings and reranking are BGE models.

Most RAG demos are `retrieve -> stuff into prompt -> hope`. That falls apart the first time the
search misses, and you get a confident wrong answer with no way to tell why. This one grades the
retrieved passages, retries with a better query when they're bad, and checks the draft answer
against its sources before returning it.

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

That's enough to run the offline demo. For real models you also need:

```bash
pip install -r requirements-models.txt   # torch + sentence-transformers
```

## Run it

Offline demo, no GPU or model server needed:

```bash
make demo
```

This uses a stub LLM and a hashing embedder. Everything else (graph, routing, retrieval, tracing,
API) runs for real. It's also what CI runs.

With a real model:

```bash
# pick one
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
ollama serve && ollama pull qwen2.5:7b

cp .env.example .env      # set LLM_BASE_URL / LLM_MODEL
arag seed                 # index the bundled corpus
arag ask "why is RRF preferred over averaging retrieval scores?"
arag serve                # localhost:8080/docs
arag ui                   # localhost:8501
```

Docker:

```bash
docker compose up -d --build            # api + ui + qdrant
docker compose --profile vllm up -d     # add a GPU model server
docker compose --profile ollama up -d   # or a CPU one
```

## Indexing your own docs

```bash
arag ingest ~/handbook.pdf ~/notes/
arag ingest ~/data --force     # re-index everything
arag stats
```

Handles pdf, md, txt, html, docx, json, jsonl. Re-running is incremental (it keeps a manifest of
path/size/mtime and skips unchanged files).

## How it works

```
plan -> retrieve -> grade -> generate -> critique -> finalize
          ^           |                      |
          +-- rewrite +----------------------+
```

**plan** splits the question into 1-4 sub-queries and picks a route: `vectorstore`, `agent`
(multi-tool), `web_search`, or `direct` for things like "hi" that need no retrieval at all.

**retrieve** runs dense and BM25 search per sub-query, fuses the lists with reciprocal rank
fusion, applies MMR for diversity, then reranks with a cross-encoder.

**grade** scores each passage for relevance and drops the junk. If what's left isn't enough, the
graph goes to **rewrite** and retries instead of generating from bad context.

**generate** answers from the sources with `[S1]`-style citations, or says the sources don't
cover it.

**critique** checks the draft for groundedness, completeness and citations, and can bounce it
back to regenerate or re-retrieve.

**finalize** attaches citations and a confidence score.

Every loop is capped: `MAX_RETRIEVAL_ROUNDS`, `MAX_AGENT_STEPS`, and a step limit inside the
graph engine itself. A model that can't answer will otherwise retry forever.

The graph engine is in `agent/graph.py`. It's about 80 lines and has no dependencies. Same
concepts as LangGraph's `StateGraph`, so porting is mechanical if you want checkpointing later.

### Retrieval

| Stage | Notes |
|---|---|
| chunking | splits on headings, then paragraphs, then sentences; prepends title + heading breadcrumb to each chunk |
| dense | BGE bi-encoder into Qdrant (embedded by default, no server needed) |
| sparse | BM25, written out in `retrieval/bm25.py` |
| fusion | RRF, `w/(k+rank)`, k=60 |
| diversity | MMR, lambda 0.7 |
| rerank | BGE cross-encoder over the fused candidates, keep top 6 |

Dense search misses exact tokens (error codes, part numbers, rare acronyms) and BM25 misses
synonyms, so both run and get fused. RRF works on ranks rather than scores, which matters because
cosine similarity and BM25 aren't on the same scale and any fixed blend weight you pick will be
wrong on the next corpus.

Chunks get a `Document title | Section > Subsection` header before embedding. Cheap, and it makes
a big difference: "Reseat the ribbon cable." on its own doesn't embed to anything useful.

### Tools

The agent route gets `search_knowledge_base`, `calculator` (AST walker, not `eval`), `sql_query`
(read-only, single SELECT) and optionally `web_search`. Native tool calling is used when the
server supports it, with a prompted JSON protocol as fallback (a lot of open-model servers don't
run with `--enable-auto-tool-choice`).

### Observability

Every node and tool call writes a span. Spans go to JSONL per trace, optionally to OTLP.

```bash
arag trace              # recent traces
arag trace <trace_id>   # spans for one answer
```

`/metrics` exposes Prometheus counters and histograms: stage latency, tokens, retrieval score
distribution, retries by reason, abstention count. `docker compose --profile obs up` adds a
Prometheus that scrapes it.

Each answer also carries a confidence scalar (grader scores x critic verdict x citation
coverage) so callers can gate on it.

### Eval

```bash
arag eval                 # everything
arag eval --skip-judge    # retrieval metrics only, this is the CI gate
arag eval --write-default # dump the golden set so you can edit it
```

Retrieval metrics (hit rate, precision, recall, MRR, NDCG, context precision) are computed
without a model, so they're stable enough to gate CI on. Generation metrics (faithfulness,
answer relevancy, correctness, context recall) use the LLM as judge and are noisy; use them to
compare runs, not as absolute numbers.

The bundled golden set has 10 examples, two of which are unanswerable on purpose. If you never
test abstention you won't notice the model happily making things up.

Reports land in `storage/eval/` as JSON and HTML.

## API

| | |
|---|---|
| `POST /chat` | answer + citations + contexts + steps + usage + confidence + trace_id |
| `POST /chat/stream` | same over SSE, one event per graph node |
| `POST /search` | retrieval only, useful for checking what the generator actually saw |
| `POST /ingest` | index by path or raw text |
| `GET /health` | model reachability, index size |
| `GET /metrics` | prometheus |
| `GET /traces`, `GET /traces/{id}` | trace list and span detail |
| `GET /graph` | the graph as mermaid |

```bash
curl -s localhost:8080/chat -H 'content-type: application/json' \
  -d '{"question":"what problem does PagedAttention solve?"}' | jq -r .answer
```

## Config

All env vars, see `.env.example`. The ones you'll actually touch:

```
LLM_BASE_URL           http://localhost:8000/v1    vllm, ollama (:11434/v1), llama.cpp, tgi
LLM_MODEL              Qwen/Qwen2.5-7B-Instruct
LLM_PROVIDER           openai_compat               "stub" runs the graph with no model
LLM_NATIVE_TOOL_CALLING true                       off = prompted JSON protocol instead
EMBEDDING_PROVIDER     local                       remote = your server's /v1/embeddings, hash = offline
RERANK_ENABLED         true                        off is ~2x faster and noticeably worse
QDRANT_URL             (unset)                     unset = embedded qdrant
MAX_RETRIEVAL_ROUNDS   3
RELEVANCE_THRESHOLD    0.35
```

7B in bf16 wants ~14GB VRAM before KV cache; 4-bit AWQ/GPTQ gets that to ~5GB. bge-small-en-v1.5
is 384-dim and fine on CPU.

## Layout

```
src/agentic_rag/
  config.py       settings
  schema.py       Document, Chunk, ScoredChunk, Citation, AgentAnswer
  llm/            openai-compatible client, stub backend, embedders
  ingest/         loaders, chunking, pipeline, seed corpus
  retrieval/      vector stores, bm25, hybrid fusion, reranker
  agent/          graph engine, state, nodes, tools, prompts
  eval/           golden set, metrics, runner
  obs/            tracing, metrics
  api/            fastapi
  ui/             streamlit
  cli.py
```

## Dev

```bash
make dev
make test        # 68 tests, no network or GPU needed
make lint
```

Tests run with `LLM_PROVIDER=stub` and `EMBEDDING_PROVIDER=hash`. Stubbing at the provider
interface rather than mocking call sites means the graph, routing, JSON parsing, tracing and API
all execute for real; only the weights are fake.

CI runs the suite on 3.10-3.12, lints, does an end-to-end offline smoke run, and builds the
image.

## Debugging a bad answer

1. Re-run the question through `POST /search`. If the evidence isn't in the results it's a
   retrieval problem and no amount of prompt tweaking will fix it.
2. Pull the trace. The grade span shows what got dropped, the rewrite span shows what it tried
   next.
3. `arag eval --skip-judge`. MRR down = chunking/embedding/fusion. MRR fine but faithfulness
   down = prompt or model.

Tuning order, roughly by payoff: chunking, then hybrid+RRF, then reranking, then prompts, then a
bigger model.

## Rough edges

- Single tenant. No auth on the API and no per-user index isolation, put it behind something
  before exposing it.
- The NumPy fallback store does exact search. Fine up to a few hundred thousand chunks, use the
  Qdrant server past that.
- PDF handling is text extraction only. Scanned documents need OCR first, tables come out as
  loose text.
- Judge metrics move a few points run to run. Don't read anything into small changes.

## Todo

- [ ] parent-document retrieval (index small chunks, return the parent section)
- [ ] semantic cache on embedded queries
- [ ] per-tenant collections + API auth
- [ ] streaming tokens from the generate node rather than streaming node events

## License

MIT
