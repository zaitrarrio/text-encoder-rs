# text-encoder-rs

A dedicated text-encoder service for AI video generation, in Rust.

Video models condition on a large text encoder — UMT5-XXL is 11 GB in bf16 —
that runs for ~0.5 s at the start of a job and then sits idle (or gets
swapped out and back in) while the DiT denoises. This service evicts it
from the primary GPU entirely: one encoder box (NVIDIA GPU or GCP TPU) runs
the encoders resident, a shared Redis caches prompt embeddings, and DiT
workers fetch embeddings over HTTP/Redis. Every DiT GPU gets 6–11 GB of
VRAM back, and encoding latency is either ~0 (cache hit / prefetched) or
no worse than local (miss).

```
DiT worker ──local LRU──► hit
    │──GET key──────────► Redis ──hit──► embedding blob (~0.2–0.5 MiB trimmed)
    └──POST /v1/encode──► Encoder service ──miss──► batched forward
                                │                      │
                                └──── write-through ───┘ (async, to Redis)
                         returns embedding inline to the requester
```

## Design

- **Redis is the cache, not the transport.** Misses return inline and write
  through asynchronously. The cache is disposable — losing it only means
  prompts re-encode. No persistence, LRU eviction, TTL expiry.
- **Single-flight + micro-batching.** Concurrent requests for the same
  uncached prompt coalesce onto one encode; distinct misses collect for a
  short window (default 10 ms, max batch 32) and run as one batched
  forward, amortizing the encoder's fixed weight-read cost.
- **Trimmed bf16 binary format.** 14-byte header + raw payload, trimmed to
  real token length: a 10-token prompt is an 82 KiB blob, not 4 MiB padded.
  The client zero-pads to 512 for the DiT. Format is identical to the
  Python prototype this was ported from.
- **Embeddings are shareable only within an encoder family.** All Wan
  2.1/2.2 variants share `umt5-xxl/wan@v1` cache entries; LTX T5, Hunyuan, and
  H3 embeddings are different spaces and are namespaced by encoder id. The
  raw 4096-dim output is stored (not DiT-projected), so one entry serves
  Wan 1.3B and 14B. Keys are tenant-namespaced — embeddings are partially
  invertible toward the prompt, so treat them as sensitive.
- **Prefetch** warms the cache at prompt submission, while the job is still
  queued for a DiT slot, hiding encode latency entirely. Negative prompts
  are a permanent cache hit.
- **Sizing:** at ~0.4 s per encode, one encoder GPU saturates around 20
  FastWan-class DiT workers (8 s generations, all-unique prompts) and
  hundreds of standard 30–50-step workers. Micro-batching pushes it higher.

## Crates

| Crate | What |
|---|---|
| `encoder-core` | Std-only core: format, SHA-256 keys, memory/Redis caches, single-flight micro-batching service, mock encoder |
| `encoder-server` | `text-encoder-server` binary + `bench`; backend selected by env + cargo features |
| `encoder-client` | Rust DiT-worker client: local LRU → Redis → encoder HTTP |
| `clients/python` | Python client (sync + async), zero required deps, numpy optional |
| `encoder-cuda` | Every served encoder (UMT5/T5/ByT5, Qwen 2.5/3/3-VL, Gemma 2/3/4, Mistral 3, CLIP-L; `presets`): own cudarc 0.17 CUDA backend + pure-Rust CPU reference (no candle, no Metal) |
| `encoder-tpu` | UMT5 encoder on GCP TPU via PJRT/StableHLO (experimental) |

## Quick start (mock, no GPU)

```bash
cargo run --release -p encoder-server --no-default-features
curl -s -D - -o emb.bin -X POST localhost:8790/v1/encode \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red fox in a green meadow at dawn"}'
# X-Cache: miss, X-Tokens: 10, X-Dim: 4096 — repeat it and it's a hit in <1ms
curl -s localhost:8790/metrics
```

## Real encoder on NVIDIA (RunPod / Vast / own box)

```bash
cargo build --release -p encoder-server --features cuda
BACKEND=cuda DEVICE=cuda MODEL_DIR=/models/umt5-xxl \
TOKENIZER_PATH=/models/umt5-xxl/tokenizer.json \
CACHE=redis REDIS_HOST=<redis> AUTH_TOKEN=<secret> \
./target/release/text-encoder-server
```

`MODEL_DIR` is a safetensors file or a directory of shards in HF
`UMT5EncoderModel` layout (e.g. a Wan checkpoint's `text_encoder/`).
Docker images and platform deploy scripts: [docs/DEPLOY.md](docs/DEPLOY.md),
[deploy/runpod](deploy/runpod/README.md), [deploy/vast](deploy/vast/README.md).

## GCP TPU (experimental)

The TPU backend compiles a StableHLO artifact through PJRT (`libtpu.so` on
the TPU VM). Export an artifact with `tools/export_tpu.py`, then:

```bash
cargo build --release -p encoder-server --features tpu
BACKEND=tpu TPU_ARTIFACT_DIR=/models/umt5-tpu TOKENIZER_PATH=... \
PJRT_PLUGIN_PATH=/lib/libtpu.so ./target/release/text-encoder-server
```

Provisioning: [deploy/gcp-tpu](deploy/gcp-tpu/README.md). Status and
caveats: [crates/encoder-tpu/README.md](crates/encoder-tpu/README.md).

## API

| Route | Body | Returns |
|---|---|---|
| `POST /v1/encode` | `{prompt, encoder_id?, tenant?}` | binary blob; `X-Cache: hit\|miss\|coalesced`, `X-Tokens`, `X-Dim`, `X-Encode-Ms`, `X-Total-Ms` |
| `POST /v1/prefetch` | same | `202 {key, status}` |
| `GET /health` | — | `{status, backend, encoders}` |
| `GET /metrics` | — | hit rate, avg hit/miss ms, avg batch size, counters |

Optional bearer auth via `AUTH_TOKEN`. Full env table in
[docs/DEPLOY.md](docs/DEPLOY.md); architecture notes in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Shared endpoint
(text-encoding.media.gia.sh, path per model, opt-in check-in):
[docs/ENDPOINT.md](docs/ENDPOINT.md).

## Clients (DiT workers)

Both clients connect to any backend — CUDA, TPU, CPU, or mock — and need
no accelerator locally. Lookup order is local LRU → Redis → encoder HTTP.

Rust ([crates/encoder-client](crates/encoder-client/README.md)):

```rust
use encoder_client::{redis_cache, EmbeddingClient};

let client = EmbeddingClient::new("http://encoder-box:8790")?
    .with_redis(redis_cache("redis-host", 6379))
    .with_auth_token(token);
client.prefetch(prompt, "umt5-xxl/wan@v1", "default")?;        // at submission
let (emb, source) = client.get(prompt, "umt5-xxl/wan@v1", "default", Some(512))?;
// emb: [512, 4096] f32, rows past the prompt zeroed
```

Python ([clients/python](clients/python/README.md), sync + async, zero
required dependencies, numpy used when installed):

```python
from text_encoder_client import EmbeddingClient

client = EmbeddingClient("http://encoder-box:8790",
                         redis_host="redis-host", auth_token=token)
client.prefetch(prompt)                    # at submission
emb = client.get(prompt, pad_to=512)       # [512, 4096] float32
emb.data, emb.source                       # array, local|redis|hit|miss|coalesced
```

The Python client can also encode locally under JAX — on a TPU host it
uses the TPU, falling back to the service or preferring local per
`local_fallback` — see
[clients/python](clients/python/README.md#local-jaxtpu-fallback).

## Status

Verified on a CPU-only VM: core/service/client tests (cache hit,
single-flight, micro-batching, namespacing, prefetch, binary-safe Redis,
format round-trips), HTTP smoke (miss → hit in 0.08 ms), bench harness,
cudarc backend compile + tiny-model padding-invariance tests, TPU crate
compile + manifest/padding tests.

The newer encoders (`docs/ENDPOINT.md`: Gemma 3 / 2, Qwen 2.5 / 3 /
3-VL variants, Mistral 3, ByT5, T5-11B, CLIP-L) are held to an
independent f64 reference on tiny random models on the CPU; the CUDA
kernels they add compile, nothing of them has run on a GPU or real
weights.

**Not yet verified on hardware:** real UMT5-XXL on CUDA (needs parity check
against the fastwan-text CPU encoder), the PJRT runtime path and JAX
exporter on a TPU VM, and the RunPod/Vast/GCP deploy scripts against live
accounts. Those are the next gates, in that order.

## License

MIT OR Apache-2.0. The vendored PJRT C API header in
`crates/encoder-tpu/vendor/` is Apache-2.0 (OpenXLA).
