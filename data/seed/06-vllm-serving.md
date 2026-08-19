# Serving Open Models with vLLM

vLLM is an open-source inference and serving engine for large language models, originally from
UC Berkeley's Sky Computing Lab. It is the most common way to self-host open-weight models
behind an OpenAI-compatible API.

## PagedAttention

The core contribution is PagedAttention. A naive server preallocates a contiguous KV-cache
buffer per sequence sized for the maximum possible length, which wastes an enormous fraction of
GPU memory to internal fragmentation. PagedAttention borrows virtual memory paging from
operating systems: the KV cache is stored in fixed-size blocks that need not be contiguous, and
a block table maps logical positions to physical blocks. Waste drops to under 4%, and blocks
can be shared copy-on-write between sequences that share a prefix, which makes parallel
sampling and beam search dramatically cheaper.

## Continuous batching

Rather than waiting for every sequence in a batch to finish, vLLM schedules at the iteration
level: as soon as one sequence emits its end-of-sequence token, a queued request takes its slot.
On workloads with heterogeneous output lengths this raises throughput by an order of magnitude
compared with static batching.

## The OpenAI-compatible server

    vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

exposes `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, and `/v1/models`. Any
OpenAI client library works against it by pointing `base_url` at the server; the API key is
ignored but usually must be a non-empty string.

Useful flags: `--tensor-parallel-size N` to shard across N GPUs,
`--gpu-memory-utilization 0.90` to control how much VRAM the KV cache may claim,
`--max-model-len` to cap context (lowering it frees KV cache for more concurrency),
`--quantization awq` or `gptq` for quantized weights, and `--enable-auto-tool-choice` with a
matching `--tool-call-parser` to turn on native function calling.

## Sizing a deployment

Weights in bf16 need roughly 2 bytes per parameter, so a 7B model needs about 14 GB before any
KV cache. 4-bit quantization (AWQ, GPTQ) cuts that to roughly 4-5 GB at a small quality cost,
which is what makes 7B-class models practical on a single 24 GB consumer card with room left
for a long context.

## Alternatives

Ollama wraps llama.cpp and is the easiest path on a laptop, including Apple Silicon; it also
exposes an OpenAI-compatible `/v1` endpoint. TGI (Hugging Face) and SGLang occupy similar
ground to vLLM, with SGLang's RadixAttention being particularly strong on workloads with heavy
prefix sharing, which is exactly what RAG prompts look like.
