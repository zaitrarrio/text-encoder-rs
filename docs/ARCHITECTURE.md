# Architecture

## Why a separate encoder service

Text encoding is ~0.5 s of compute against minutes of DiT denoising —
under 1% of a standard generation — but the encoder is 6–11 GB of VRAM
(UMT5-XXL fp8/bf16) resident on every DiT GPU, or worse, swapped between
RAM and VRAM per job. For few-step distilled models (FastWan-class, 3–8
steps) the share inverts: encoding is 5–20% of the run, and on CPU
(~2 s warm, ~57 s cold paging 11.4 GB off disk in fastwan-rs measurements)
it is the bottleneck.

Centralizing encoding fixes all three regimes:

- DiT GPUs reclaim the VRAM for batch/resolution/VAE and never swap.
- One resident encoder serves a fleet; utilization is high instead of
  ~1% per DiT GPU.
- Prompt embeddings are deterministic and cacheable forever, so repeats
  (gallery prompts, retries, seed sweeps, negative prompts, the same
  prompt across Wan variants) cost a Redis GET.

## Components

```
                 ┌──────────────────── encoder box ────────────────────┐
 DiT workers ───►│  text-encoder-server                                │
 (local LRU)     │    ├─ cache check ──► Redis (shared, disposable)    │
      │          │    ├─ single-flight coalescing                      │
      └─────────►│    ├─ micro-batcher (10 ms window, ≤32)             │
        Redis    │    └─ backend: cudarc CUDA │ PJRT TPU │ mock        │
        direct   └─────────────────────────────────────────────────────┘
```

- **encoder-core** (std-only): wire format, cache keys, caches, service.
  No async runtime — thread-per-connection HTTP and a single batcher
  thread match the workload, which is bounded by one accelerator forward
  at a time.
- **Backends** implement one trait (`tokenize`, `encode_batch`). The
  batcher thread is the only caller of `encode_batch`, so backends may
  assume serialized forwards.
- **Client** checks local LRU, then Redis directly (key is computable
  from prompt + encoder id + tenant, no tokenizer needed), then HTTP.

## Request flow

1. Cache GET → hit returns the blob (~0.1 ms local, ~1–2 ms Redis LAN for
   a typical trimmed blob).
2. Miss → single-flight: first requester leads, duplicates wait on the
   same flight.
3. Leader enqueues to the micro-batcher; jobs collect for the batch
   window, group by encoder id, one batched forward per encoder.
4. Embedding returns inline to all waiters; write-through to Redis is
   async, and the flight is retained until the write lands so arrivals
   during the write coalesce instead of re-encoding.

Prefetch runs the same flow without blocking, intended at prompt
submission time so encoding overlaps DiT queueing.

## Embedding format

14-byte header (`EMB1`, version, dtype, tokens, dim) + raw little-endian
payload, trimmed to real token length. bf16 default. A 64-token UMT5
embedding is 512 KiB; the padded 512-token form would be 4 MiB. Clients
zero-pad to the DiT's text length — for Wan this is exact, since the
pipeline masks and zeroes padding and T5 relative-position bias depends
only on distances.

Cache key: `emb:{tenant}:{encoder_id}:sha256(prompt)`. Exact-prompt
keying (not token-id keying) is deliberate: any worker can compute it
without a tokenizer. Whitespace variants that tokenize identically get
separate entries; that is the accepted cost.

## Backends

### cudarc (NVIDIA CUDA) + CPU reference

Own backend, no candle: cudarc 0.17 (same version/approach as the
fastvideo models — dynamic-loading, cuBLAS bf16 GEMMs, NVRTC kernels,
CUDA 13.4) plus a pure-Rust f32 CPU reference that is the parity oracle.
Four families behind one `Backend` trait: UMT5/T5, Qwen3-VL-32B
text-only, Gemma 4 stacked states. Batched with padding + masks;
padding invariance is unit-tested on tiny configs. Weights: safetensors
(file or shard directory), shape-checked at load. **No Metal backend**
— it went away with candle; CPU and CUDA only.

### PJRT (GCP TPU)

XLA shapes are static, so the artifact fixes batch and sequence length:
`tools/export_tpu.py` (JAX) exports a StableHLO program plus a weight
manifest; the Rust backend dlopens `libtpu.so`, compiles the program via
the PJRT C API (small C shim over the vendored header), uploads weights
once as device buffers, and pads/trims batches to the artifact shape.
Program signature: `[token_ids, attention_mask, ...weights] -> hidden`.

### mock

Deterministic hash-seeded embeddings at realistic shapes with simulated
latency (batch cost `latency × (0.4 + 0.6√N)`), for development, CI,
deployment smoke tests, and bench dynamics.

## Failure modes

- **Redis loss** → cold cache, prompts re-encode. No data loss.
- **Encoder box loss** → cache hits keep working from Redis; misses fail
  until a replica is up. Run two encoder replicas for availability; they
  are stateless apart from the shared cache. Single-flight is per-process,
  so replicas may duplicate an encode under race — harmless.
- **Backend error** → all waiters on the flight get the error; nothing is
  cached.
- **Cache write failure** → counted in metrics, request still succeeds.

## Security

- `AUTH_TOKEN` bearer auth on encode/prefetch (health/metrics open;
  restrict by network if that matters).
- Tenant-namespaced cache keys; no cross-tenant sharing. Embeddings are
  partially invertible toward the prompt — treat cache contents as
  sensitive, keep Redis on a private network.
- Never expose the service publicly without auth; deploy scripts refuse
  to run without `AUTH_TOKEN`.

## Future work

- Parity gate: cudarc CUDA UMT5-XXL vs fastwan-text CPU embeddings
  (cosine), then TPU artifact vs the CPU reference.
- fp8 embedding storage (half the bytes) with quality check.
- Token-id cache keys behind an opt-in client tokenizer.
- Concurrent CUDA streams / multiple batch streams per replica.
- Prometheus metrics export; per-tenant rate limits.
- Additional encoder families (CLIP, LLM/VLM encoders) behind the same
  trait — each with its own encoder id namespace.
