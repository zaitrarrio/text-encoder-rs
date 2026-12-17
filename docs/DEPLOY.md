# Deploying text-encoder-rs

One dedicated encoder box keeps the text model (UMT5-XXL by default)
resident on its own GPU/TPU, a shared Redis holds prompt embeddings, and
DiT workers fetch embeddings instead of loading a text encoder. That
frees 6–11 GB of VRAM on every primary GPU and removes encoder
offload/swap latency from the generation path. Encoding is ~0.5 s of a
multi-second generation, so the encoder box is deliberately modest
hardware — spend on DiT GPUs first.

## Targets compared

Prices move constantly on all three; treat the cost column as shape
only and **check current pricing** before committing.

| | RunPod | Vast.ai | GCP TPU |
|---|---|---|---|
| Hardware | 24 GB NVIDIA (RTX 4090 / 3090 / L4) | 24 GB NVIDIA marketplace (3090/4090 class) | TPU v6e-1 (or v5litepod-1) |
| Image | `ghcr.io/zaitrarrio/text-encoder-rs:cuda` | `ghcr.io/zaitrarrio/text-encoder-rs:cuda` | `ghcr.io/zaitrarrio/text-encoder-rs:tpu` |
| Backend | `BACKEND=cuda DEVICE=cuda` | `BACKEND=cuda DEVICE=cuda` | `BACKEND=tpu` (PJRT, host `libtpu.so`) |
| Endpoint | `https://<pod-id>-8790.proxy.runpod.net` | `http://<public-ip>:<mapped-port>` | `http://<tpu-vm-ip>:8790` inside your VPC |
| When to choose | Default choice: simple pods, network volumes for weights, predictable-ish supply | Cheapest 24 GB cards; you accept marketplace reliability | You already have GCP TPU quota/commitments, or DiT workers live in the same VPC |
| Cost shape | Hourly pod rate; check current | Hourly marketplace rate, usually lowest; check current | Hourly TPU VM rate, Spot/flex-start cheaper; check current. Bills until deleted |
| Main risk | API surface mid-migration (REST v2); proxy URL is public | Host can disappear; env visible in instance config | Quota not granted by default; runtime/flex-start vary by zone |
| Guide | [deploy/runpod/](../deploy/runpod/README.md) | [deploy/vast/](../deploy/vast/README.md) | [deploy/gcp-tpu/](../deploy/gcp-tpu/README.md) |

Local dev / CPU-only: `docker compose up --build` (Redis + `:cpu` image,
mock backend by default). The `:cpu` image also runs the CPU reference with
`BACKEND=cpu` if you have weights and patience.

The CUDA image is built by `.github/workflows/publish-images.yml`: every
push to `main` that touches its inputs (the crates, `Cargo.*`,
`Dockerfile.cuda`, `scripts/build-cubins.sh`, `deploy/entrypoint.sh`)
builds, smoke-tests and pushes `:cuda-<sha>` and `:cuda`; a pull request
touching them builds and smoke-tests without pushing; a manual dispatch
pushes `:cuda-<sha>` (and `:cuda` from `main`). The RunPod endpoints stay
on the `:cuda-<sha>` they were created with until moved. The cpu and tpu
images are not published. By hand:

```bash
docker build -f Dockerfile.cpu  -t ghcr.io/zaitrarrio/text-encoder-rs:cpu  .
docker build -f Dockerfile.cuda -t ghcr.io/zaitrarrio/text-encoder-rs:cuda .
docker build -f Dockerfile.tpu  -t ghcr.io/zaitrarrio/text-encoder-rs:tpu  .
docker push ghcr.io/zaitrarrio/text-encoder-rs:cpu   # etc.
```

CI builds the cpu image, runs fmt/clippy/test on default features, and
clippy-checks the `cuda` feature (dynamic-loading + pinned
`CUDARC_CUDA_VERSION=13000`, no toolkit needed). The `tpu` feature needs
the PJRT toolchain and compiles in its Dockerfile.

### CUDA image layers

`Dockerfile.cuda` is multi-layer, slowest-changing first, like fastvideo:

- **`runtime`** — `FROM` fastvideo's published shared base-cuda layer
  (`ghcr.io/zaitrarrio/fastvideo-rs-runtime:base-cuda-<hash>`, public;
  Ubuntu 22.04 + ffmpeg/codec libs + CUDA 13.4 cuBLAS 13.8/NVRTC/cudart).
  Identical layer digests to every fastvideo serve/runtime image: a node
  that pulled one already has the ~1 GB CUDA libraries. Bump
  `BASE_CUDA_IMAGE` in `Dockerfile.cuda` when fastvideo publishes a new
  base hash. We add only static curl and weights-rs (from `tools`), the
  encoder user, binary, cubins, entrypoint: no package manager runs in
  this stage. No base layer is built or pushed by this repo.
- **`tools`** — static curl (stunnel/static-curl, musl) and weights-rs,
  fetched with `ADD --checksum` and checked again after extraction.
- **`builder`** — `FROM` fastvideo's build-base
  (`ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-<hash>`, public; bump
  `BUILD_BASE_IMAGE` with fastvideo's pin): Ubuntu 22.04 (glibc matches
  the runtime base), CUDA 13.4 nvcc/NVRTC, Rust, **sccache + mold** at
  fastvideo's pins, installed there, so this repo's build runs no apt and
  pulls nothing from Docker Hub. Dependencies build in their own layer (manifests +
  stub sources) so app edits don't rebuild crates.io deps; then the real
  build, then AOT kernel cubins compiled **in parallel** across SMs.

One `:cuda` image runs on every GPU: kernels
(`crates/encoder-cuda/kernels/kernels.cu`) are AOT-compiled at image
build time to cubins for sm_80/86/89/90/120
(`scripts/build-cubins.sh`, same flags as the runtime NVRTC path) and
shipped in the image; at startup the backend loads the cubin matching
the device, falling back to NVRTC for unknown SMs. No per-cap tags.

## Weights and artifacts

Weights are **not baked into any image** (~11 GB for UMT5-XXL bf16).
Provide them one of three ways:

1. Mount a volume at `MODEL_DIR` (default `/models`; `TPU_ARTIFACT_DIR`,
   default `/artifacts`, on TPU) containing safetensors + tokenizer
   (or compiled PJRT artifacts).
2. Set `MODEL_URL` to a `.tar`/`.tar.gz` URL; the entrypoint
   (`deploy/entrypoint.sh`) downloads and extracts it on first start if
   the directory is empty. `MODEL_URL_SHA256` optionally verifies it.
3. Set `WEIGHTS_PLAN_URL` and `WEIGHTS_TOKEN`. The entrypoint reads a
   weights-rs plan from the gateway (`/_weights/plan/<worker | id>`) and
   fetches it into `MODEL_DIR` from R2 (ranged, parallel, resumable,
   SHA-256-checked). This is how the RunPod workers get their weights
   (`docs/ENDPOINT.md`, "How it is deployed"). With `ENCODER_IDS`, one
   server loads several encoders, each from
   `MODEL_DIR/<naming::dir_name(id)>/`.

Size disks for image + weights + headroom: 40 GB is the default in the
deploy scripts.

## Shared environment

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8790` | Listen port |
| `BACKEND` | `mock` | `mock` \| `cuda` \| `cpu` \| `tpu` |
| `DEVICE` | — | `cpu` \| `cuda` \| `cuda:N` (no Metal) |
| `MODEL_DIR` | `/models` in images | safetensors dir/file |
| `TOKENIZER_PATH` | — | tokenizer file if not inside `MODEL_DIR` |
| `CONFIG_PATH` | — | optional HF `config.json` |
| `DTYPE` | `bf16` in cuda image | `bf16` \| `f32` |
| `KERNEL_CUBIN_DIR` | `/usr/local/share/text-encoder/kernels` in cuda image | AOT cubin dir; missing cubin ⇒ NVRTC fallback |
| `TPU_ARTIFACT_DIR` | `/artifacts` in tpu image | compiled PJRT artifacts |
| `PJRT_PLUGIN_PATH` | `/lib/libtpu.so` | host libtpu, bind-mounted on TPU VMs |
| `ENCODER_ID` | `umt5-xxl/wan@v1` | versioned encoder id; namespaces the cache |
| `CACHE` | `memory` | `memory` \| `redis` |
| `REDIS_HOST` / `REDIS_PORT` | — / `6379` | shared embedding cache |
| `AUTH_TOKEN` | — | bearer token; **required** anywhere reachable |
| `BATCH_WINDOW_MS` | `10` | micro-batch collection window |
| `MAX_BATCH` | `32` | max prompts per batched forward |
| `TTL_S` | `3600` | cache entry TTL |
| `MOCK_LATENCY_MS` | — | simulated encode latency (mock backend) |
| `MODEL_URL` / `MODEL_URL_SHA256` | — | entrypoint weight download (see above) |

Routes: `POST /v1/encode`, `POST /v1/prefetch`, `GET /health`,
`GET /metrics`.

## Redis placement

Put Redis **near the DiT workers** — same LAN/AZ ideally. Workers read
it on every cache hit, which is the hot path; the encoder only writes
through on misses and serves prefetch/encode calls, so the encoder box
can be farther away (a marketplace host, another region) without hurting
hit latency. Redis is a disposable cache: no persistence,
`allkeys-lru`, sized to your prompt working set (compose defaults to
8 GB; a trimmed embedding is ~0.2–0.5 MiB, so 8 GB holds tens of
thousands of prompts). If Redis is unreachable from the encoder, run
`CACHE=memory` and accept per-box caching — fine for one encoder, wrong
for a fleet.

## Sizing

At ~0.4 s per unbatched encode (less per prompt under micro-batching),
one encoder GPU serves roughly **20 FastWan-class few-step DiT workers**
doing ~8 s generations with all-unique prompts, or **hundreds of
standard 30–50-step workers**. Cache hits and prefetch-at-submission
raise the effective ratio further; the negative prompt is a permanent
hit. Run two encoder replicas for availability once the fleet depends
on it — they are stateless apart from the shared cache, so this is cheap
insurance against the one new single point of failure. Watch
`/metrics` (hit rate, avg miss latency, avg batch size) to decide when
to add a replica: rising miss latency with a healthy hit rate means
queueing on the batch stream.

## Security

- **`AUTH_TOKEN` everywhere the port is reachable.** RunPod proxy URLs
  and Vast mapped ports are public; GCP 8790 must be firewalled to the
  DiT worker network only. All deploy scripts refuse to run without a
  token. Use a long random, service-scoped token and rotate it when an
  instance is destroyed (env vars are visible in Vast instance config
  and GCP instance metadata).
- **Embeddings are sensitive.** They are partially invertible toward the
  prompt. Keep tenant namespacing on if prompts are private, don't share
  a Redis across trust boundaries, and put AUTH + TLS on Redis if it is
  reachable over a public network.
- Embeddings are only shareable within an encoder family (all Wan
  variants share UMT5; LTX T5 / Hunyuan / H3 are different spaces).
  `ENCODER_ID` versioning namespaces the cache accordingly — bump it
  when weights or tokenizer change.

## Health and metrics checks

```bash
curl -s http://<encoder>:8790/health
curl -s -H "Authorization: Bearer $AUTH_TOKEN" http://<encoder>:8790/metrics
```

First boot is slow everywhere (image pull + ~11 GB weights + model
load; PJRT load/compile on TPU) — image healthchecks carry 120–180 s
start periods for this. If `/health` never comes up, check container
logs first: bad `MODEL_URL`, missing tokenizer files, unreachable
`REDIS_HOST` with `CACHE=redis`, and (TPU) missing `/lib/libtpu.so` or
accel devices are the usual causes.

## Honest status

These deployment files were written and statically validated (shell
syntax, JSON, compose structure) but **not tested against live RunPod,
Vast, or GCP accounts** in the session that produced them, and the
`ghcr.io/zaitrarrio/text-encoder-rs:{cpu,cuda,tpu}` images are
placeholders until built and published. Platform surfaces move —
RunPod's REST v2 migration, Vast search-query fields, GCP runtime
versions and flex-start availability — so verify against current docs
on first use and expect small fixes.
