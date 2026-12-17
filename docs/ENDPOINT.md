# Shared endpoint: text-encoding.media.gia.sh

One hostname for every model's text encoding. **The encoder id is the
path**: `{model}/{recipe}@vN` (`encoder_core::naming`).

- `model` is the checkpoint the weights come from, as its Hugging Face
  name, lower-cased (`umt5-xxl`, `qwen2.5-vl-7b`, `clip-vit-l-14`).
- `recipe` is the output contract (template, tapped layers, crop,
  padding), named after the pipeline it reproduces, or `default` for the
  plain last hidden state. Two recipes of one model are not
  interchangeable.
- `vN` is that contract's version: it goes up whenever the output for the
  same prompt changes.

The same string is the cache namespace, the gateway's origin variable
(`ORIGIN_` + the id upper-cased, `/ . - @` as `_`) and the log label.
Each id is its own deployment (own GPU, own scaling), so a busy Wan
fleet never queues behind LTX or H3. The ids before this convention
(`umt5-xxl@v1`, routed at `/umt5-xxl/v1/...`) are still accepted, in
paths, bodies and `ENCODER_ID`, and name the same cache entries.

| Path (`/v1/{id}`) | Encoder | Dim | Consumers | GPU parity (2026-12-16) |
|---|---|---|---|---|
| `/v1/umt5-xxl/wan@v1` | (UMT5-XXL) | 4096 | fastwan, longlive, strobe, fastvideo-rs (Wan, LongCat) | bf16 band; CPU backend 3e-5 |
| `/v1/t5-v1.1-xxl/default@v1` | (T5 v1.1 XXL) | 4096 | ltx-rs (LTX-1), fastvideo-rs (LTX-1, Flux, SD3.5) | bf16 band; CPU backend 5e-5 |
| `/v1/t5-11b/cosmos@v1` | (T5-11B, ReLU FFN) | 1024 | fastvideo-rs (Cosmos) | not run (fp32 .bin only) |
| `/v1/gemma-4-12b/ltx2.5@v1` | (Gemma 4, 49 stacked states) | 188160 | ltx-rs (LTX-2.5), fastvideo-rs (LTX) | strict |
| `/v1/gemma-3-12b/ltx2@v1` | (Gemma-3-12B, 49 stacked states) | 188160 | fastvideo-rs (LTX-2 / 2.3) | strict |
| `/v1/qwen3-vl-32b/h3@v1` | (Qwen3-VL-32B, layer 50) | 5120 | h3-rs, fastvideo-rs (H3) | rel strict, one row at 0.987 |
| `/v1/qwen3-vl-8b/h3-recovered@v1` | (recovered Qwen3-VL-8B + ARA LoRA + adapter) | 5120 | fastvideo-rs (H3 recovered 8B) | bf16 band |
| `/v1/qwen3-vl-4b/lingbot@v1` | (final norm, template rows cropped) | 2560 | fastvideo-rs (Lingbot) | bf16 band |
| `/v1/qwen2.5-vl-7b/hunyuan1.5@v1` | (hidden_states[-3], crop 108) | 3584 | fastvideo-rs (HunyuanVideo 1.5) | bf16 band (wide: rel 0.29) |
| `/v1/qwen2.5-vl-7b/kandinsky5@v1` | (hidden_states[-3], crop 129) | 3584 | fastvideo-rs (Kandinsky 5) | bf16 band (wide: rel 0.29) |
| `/v1/qwen3-4b/z-image@v1` | (hidden_states[-3]) | 2560 | fastvideo-rs (Z-Image) | bf16 band |
| `/v1/qwen3-4b/flux2-klein@v1` | (taps 9/18/27, padded 512) | 7680 | fastvideo-rs (Flux2 klein 4B) | bf16 band |
| `/v1/qwen3-8b/flux2-klein@v1` | (taps 9/18/27, padded 512) | 12288 | fastvideo-rs (Flux2 klein 9B) | bf16 band (one padded row 0.950) |
| `/v1/mistral-small-3.1-24b/flux2-dev@v1` | (taps 10/20/30, padded 512) | 15360 | fastvideo-rs (Flux2 dev) | bf16 band (f32 reference) |
| `/v1/gemma-2-2b/sana@v1` | (final norm, SANA select_index) | 2304 | fastvideo-rs (SANA-Video) | bf16 band |
| `/v1/byt5-small/default@v1` | (whole prompt, 256 rows) | 1472 | fastvideo-rs (GLM-Image) | strict |
| `/v1/byt5-small/glyph@v1` | (quoted text, rows id != 0; may be 0 rows) | 1472 | fastvideo-rs (HunyuanVideo 1.5) | strict |
| `/v1/clip-vit-l-14/default@v1` | (CLIP-L/14 text, final-LN hidden) | 768 | fastvideo-rs | strict |
| `/v1/clip-vit-l-14/pooled@v1` | (CLIP-L/14, pooled at EOS: 1 row) | 768 | fastvideo-rs (Flux, Kandinsky 5) | strict |
| `/v1/clip-vit-l-14/sd3@v1` | (CLIP-L/14, hidden_states[-2] x 77 + projected pooled row) | 768 | fastvideo-rs (SD3.5) | strict |
| `/v1/clip-vit-bigg-14/sd3@v1` | (OpenCLIP bigG/14, hidden_states[-2] x 77 + projected pooled row) | 1280 | fastvideo-rs (SD3.5) | bf16 rows; CPU backend 1e-5 |
| `/v1/clip-vit-h-14-dfn5b/mmaudio@v1` | (open_clip ViT-H-14 text (DFN5B), 77 unit-norm rows) | 1024 | fastvideo-rs (MMAudio) | strict |
| `/v1/t5-base/stable-audio@v1` | (T5-base, ReLU FFN) | 768 | fastvideo-rs (Stable Audio Open) | strict |

Every path is one `ENCODER_KIND` of the same server binary
(`encoder_cuda::PRESETS`; `ENCODER_ID` alone picks it): the id fixes the
architecture, prompt template, tapped layers and which rows come back.
Templates, taps, crops and padding follow fastvideo-rs's local encoders,
which these paths replace, including where fastvideo-rs departs from its
upstream (Hunyuan 1.5 / Kandinsky 5 / Z-Image encode `system + "\n" +
prompt` without a chat template; ByT5 runs unmasked). Fixing one there
means a new `@v2` here. One deliberate difference: Qwen 2.5's q / k / v
biases are loaded (fastvideo-rs drops them).

SD3.5's two CLIP paths return 78 rows: rows 0–76 are the penultimate
layer's states of the 77 padded positions (each tokenizer's own pad
token, encoded: no attention mask), row 77 the projected pooled vector;
the consumer joins CLIP-L ‖ CLIP-G along channels and the two pooled
rows into its 2048-wide vector, as diffusers does. `/t5-base` serves
Stable Audio Open's conditioner as released (fastvideo-rs currently
loads it with a T5-11B config, which cannot read T5-base weights).

Not served: GLM-Image's autoregressive GLM (in fastvideo-rs its output
is discarded and it is fed ByT5 ids), Cosmos 3's text tower (part of its
DiT), h3-rs's vision tower and ltx-rs's connectors (model-side, after
the encoder). DreamX, MatrixGame and LingBot-World (UMT5) and GameCraft
and HY-World (Qwen2.5-VL-7B + ByT5) currently feed zeros in fastvideo-rs;
their encoders are already served here.

Embeddings are **not interchangeable across paths** — each DiT family
expects its own encoder's space. The path is the contract.

## Opt-in, then default

Adoption is per client app, opt-in, and becomes the default only after
a successful check-in:

1. At startup the app calls `POST /{model}/v1/checkin`
   `{client: "fastwan", encoder_id: "umt5-xxl@v1"}` with the bearer token.
2. `200 {use_by_default: true, dim, max_tokens, ...}` → the app uses the
   endpoint as its default encoding source for the session, and must
   **not download, copy, or load a local text encoder** — healthy
   endpoint means local weights stay off the box entirely (no weight
   download at startup, no copy into the image/volume, no load into
   RAM/VRAM). The Python client enforces this: pass `local_encoder` as
   a factory and it is never invoked after a successful check-in;
   endpoint errors propagate instead of silently loading local.
3. Any failure (unreachable, 401, 404 unknown encoder, 501 not deployed)
   → the app keeps its local/precomputed path. Check-in failure must
   never block generation.

Both clients implement this: `check_in(client)` in Python and Rust.
The server counts check-ins in `/metrics` (`checkins`), so adoption is
visible per deployment.

## API shape

```
POST /v1/umt5-xxl/wan@v1/encode    {prompt, tenant?}   -> binary EMB1 blob
POST /v1/umt5-xxl/wan@v1/prefetch  {prompt, tenant?}   -> 202
POST /v1/umt5-xxl/wan@v1/checkin   {client}
GET  /v1/umt5-xxl/wan@v1/health
GET  /v1/encoders                  -> registry (every id, dim, max_tokens, path)
GET  /health                       -> gateway/registry status
```

`@` may be sent as `%40`. Bare `/v1/encode` with `encoder_id` in the body
still works on a single-model deployment; path and body must agree when
both are given. Cache keys are `emb:{tenant}:{encoder_id}:{sha256(prompt)}`
with the current id (a legacy id reads the same entry), so Redis sharing
works across every consumer of the same encoder. Both clients build these
paths from the id (`route(encoder_id, action)`).

## Routing layers

- **Public**: Cloudflare Worker gateway (`deploy/cloudflare/`) on
  `text-encoding.media.gia.sh/*`. It serves the registry at
  `/v1/encoders`, answers each id's `health` and `checkin` itself (so a
  check-in never wakes a GPU), 501s undeployed ids, and proxies `encode`
  / `prefetch` to the id's origin with the canonical path unchanged.
  The gateway is the auth boundary: callers send `Authorization: Bearer
  <AUTH_TOKEN>` (a Worker secret); a RunPod load-balancing origin
  (`*.api.runpod.ai`) gets `RUNPOD_API_KEY` (a Worker secret) instead,
  other origins the caller's header. While a scaled-to-zero origin
  starts, the gateway retries for `COLD_START_S` (90 s), then answers
  503 with `Retry-After`.
- **Internal**: workers on the same network can call an origin directly
  at the same paths (`http://encoder:8790/v1/umt5-xxl/wan@v1/encode`).
  The Rust client is plain-HTTP (std-only); the Python client speaks
  HTTPS to the public hostname.

## How it is deployed (2026-12-16)

- **Gateway.** The Worker `text-encoding-gateway` (`deploy/cloudflare/`, a custom domain on the `gia.sh` zone) routes `/v1/{id}/…` to the endpoint the applied placement names for the id (KV `PLACEMENT`; before the first apply, the `ORIGIN_*` vars).
  - Secrets: `AUTH_TOKEN` (callers), `AUTH_TOKENS_EXTRA` (optional: more caller tokens, space- or comma-separated, each revocable alone, e.g. a benchmark pod's), `RUNPOD_API_KEY` (swapped in for `*.api.runpod.ai` origins), `WEIGHTS_TOKEN` (workers) and `ADMIN_TOKEN` (`/admin`).
  - Check-ins and per-id health are answered by the gateway itself and never wake a GPU.
- **Placement** (`docs/PLACEMENT.md`): three endpoint types, `te-small` (cards up to an RTX 4090), `te-standard` (an RTX 4090 up to 80 GB) and `te-large` (an RTX PRO 6000 or greater), each a scale-to-zero RunPod load-balancing endpoint at 0 to 1 worker, idle 120 s. An endpoint serves several encoders and loads each on its first request, evicting the least recently used within its card. https://text-encoding.media.gia.sh/admin monitors and controls it.

  | endpoint | encoders | GPU need | cards |
  |---|---|---|---|
  | te-small | 18: UMT5, T5 XXL, t5-base, Gemma 2 2B, the Qwen 4B / 7B / 8B ids, byt5 ×2, CLIP ×5 | 117 GB, on demand | RTX 3090 / A5000 / 4090 |
  | te-standard | Gemma 4, Gemma 3 12B, Mistral Small 3.1 24B | 91 GB, on demand | 48–80 GB |
  | te-large | Qwen3-VL 32B | 56 GB, resident | RTX PRO 6000, H200 |

- **Weights.** A worker reads nothing from a volume. Before an id's first load the server fetches `/_weights/plan/<id>` from the gateway and hands it to weights-rs (v0.5.0). With `WEIGHTS_CACHE_SIGN_KEY` set on the gateway (the value of weights-cache's `SIGN_KEY`), each plan line is a signed GET on weights-rs's cache Worker (`WEIGHTS_CACHE_URL`, `weights-cache`: 16 MiB pieces in 64 sharded Durable Objects, R2 read once on a miss; the URL names the object's size and etag, 12 h, `WEIGHTS_CACHE_HOURS`) with a `fallback=` that weights-rs switches to if the cache fails (an error, a refused signature, a SHA-256 mismatch): a presigned R2 GET when the gateway has `R2_ACCESS_KEY_ID` / `R2_SECRET_ACCESS_KEY` (read-only on `fv-weights`; `deploy/cloudflare/presign.js`), else `/_weights/obj/<R2 key>`. Without the key the plan is `/_weights/obj/<R2 key>` alone (R2 through the Worker's binding, Range GETs, `x-weights-token`). Catalog keys only; a plan is `no-store`, never logged, and `x-weights-source` says `cache+r2 | cache+gateway | gateway`. weights-rs writes into `/models/<naming::dir_name(id)>/`, SHA-256-checked where the catalog has a hash. The Hugging Face sources are staged add-only in `fv-weights/weights/text-encoders/20261216/<slug>/` with a `sha256.txt`; the rest come from the engines' existing trees.
- **Cold start.** A cold worker fetches and loads its preload list before it answers `/ping`; any other id costs its fetch and load on its first request (`docs/runs/2026-12-16-runpod-placement`: Qwen3-VL 32B 154 s from cold, Gemma 4 190 s, UMT5 336 s). The gateway retries for `COLD_START_S` (90 s), then answers 503 with `Retry-After: 15`; a connection held past ~300 s is dropped, and the retry finds the encoder loaded.
- **Limits.**
  - RunPod's load balancer caps a request or response at 30 MB. The Gemma ids return 49 stacked states (~376 KB a token), so prompts over ~75 tokens cannot come back through it.
  - T5-11B (`t5-11b/cosmos@v1`) has no staged weights and is not deployed: it answers 501.
  - Weights through the gateway arrived at ~70 MB/s per worker on RunPod (UMT5's 22.7 GB in 313 s): the fetch, not the load, is most of an on-demand cold load. weights-rs measured its cache at 6 GB in 4.7-5.7 s against R2's 11.2-13.6 s once the shards are filled (RTX 4090 EU-RO-1, its `docs/runs/2026-12-16-runpod-weights-cache-rust-do`); not yet measured from an encoder worker. The fallback was checked from the agent sandbox: cache URLs refused with 403, all files fetched again from `/_weights/obj`, SHA-256 OK. Through the cache from the agent sandbox (2026-12-17, weights-rs v0.5.0 `-j 32`, t5-base 0.89 GB): 9.6 s filling the shards, 4.0 s from them, SHA-256 OK. weights-cache's `SIGN_KEY` was rotated that day to a value shared with the gateway's `WEIGHTS_CACHE_SIGN_KEY` (plans signed before then no longer verify).

## Going live checklist (historical)

0. Publish images: dispatch `.github/workflows/publish-images.yml`
   so `ghcr.io/zaitrarrio/text-encoder-rs:cuda` exists. One image for
   every GPU — AOT cubins for sm_80/86/89/90/120 inside, NVRTC fallback
   for unknown SMs. No CUDA image is published until then. CUDA
   Runtime sits on fastvideo's published shared base-cuda layer
   (Ubuntu 22.04, CUDA 13.4 cuBLAS 13.8), so encoder and DiT pods share
   the exact CUDA library layers, driver and cuBLAS expectations.
1. Deploy `/umt5-xxl` origin (Cloud Run L4 or GKE; see
   `deploy/cloud-run/`, `deploy/gke/`) with real weights; pass the
   parity gate.
2. Same for `/t5-xxl` (T5 v1.1 XXL weights; `model_type: "t5"` config
   selects the plain-T5 math in the cudarc backend) if LTX-1 is still
   served.
3. Set `ORIGIN_*` vars and deploy the gateway Worker — this creates
   the `text-encoding.media.gia.sh` route.
4. Each consumer opts in: fastwan, strobe, fastvideo-rs, ltx-rs call
   check-in at startup and default to the endpoint on success.
5. Deploy `/gemma-4` (Gemma 4 weights, `ENCODER_KIND=gemma4`; output
   is the 49 stacked states, [tokens, 188160] bf16 — large blobs,
   ~376 KiB/token; running the LTX connectors server-side to shrink
   this is a possible later step) and `/qwen3-vl-32b` (Qwen3-VL-32B
   `text_encoder/` weights, `ENCODER_KIND=qwen3vl`, text-only prompts;
   vision references are not served by this endpoint). Each needs its
   parity gate against ltx-text / h3-text before production trust.
   GPU sizing: Gemma 4 bf16 ~24 GB (RTX PRO 6000 / A100-40 class, L4
   too small); Qwen3-VL first-50-layers bf16 ~48 GB (A100-80 /
   RTX PRO 6000 class).
