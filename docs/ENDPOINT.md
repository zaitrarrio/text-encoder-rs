# Shared endpoint: text-encoding.media.gia.sh

One hostname for every model's text encoding. The **path selects the
encoder model**; each path maps to its own deployment (own GPU, own
autoscaling), so a busy Wan fleet never queues behind LTX or H3.

| Path | Encoder | Dim | Consumers | Status |
|---|---|---|---|---|
| `/umt5-xxl` | `umt5-xxl@v1` (UMT5-XXL) | 4096 | fastwan, longlive, strobe, fastvideo-rs (Wan, LongCat) | backend ready (cudarc/TPU), parity gate open |
| `/t5-xxl` | `t5-xxl@v1` (T5 v1.1 XXL) | 4096 | ltx-rs (LTX-1), fastvideo-rs (LTX-1, Flux, SD3.5) | backend ready (cudarc T5 kind), parity gate open |
| `/t5-11b` | `t5-11b@v1` (T5-11B, ReLU FFN) | 1024 | fastvideo-rs (Cosmos) | CPU reference tested (tiny), parity gate open |
| `/gemma-4` | `gemma-4@v1` (Gemma 4, 49 stacked states) | 188160 | ltx-rs (LTX-2.5), fastvideo-rs (LTX) | backend ready (cudarc), parity gate open |
| `/gemma-3-12b` | `gemma-3-12b@v1` (Gemma-3-12B, 49 stacked states) | 188160 | fastvideo-rs (LTX-2 / 2.3) | CPU reference tested (tiny), parity gate open |
| `/qwen3-vl-32b` | `qwen3-vl-32b@v1` (Qwen3-VL-32B, layer 50) | 5120 | h3-rs, fastvideo-rs (H3) | backend ready (cudarc, text-only), parity gate open |
| `/qwen3-vl-8b-h3` | `qwen3-vl-8b-h3@v1` (recovered Qwen3-VL-8B + ARA LoRA + adapter) | 5120 | fastvideo-rs (H3 recovered 8B) | CPU reference tested (tiny), parity gate open |
| `/qwen3-vl-4b-lingbot` | `qwen3-vl-4b-lingbot@v1` (final norm, template rows cropped) | 2560 | fastvideo-rs (Lingbot) | CPU reference tested (tiny), parity gate open |
| `/qwen2.5-vl-7b-hunyuan15` | `qwen2.5-vl-7b-hunyuan15@v1` (hidden_states[-3], crop 108) | 3584 | fastvideo-rs (HunyuanVideo 1.5) | CPU reference tested (tiny), parity gate open |
| `/qwen2.5-vl-7b-kandinsky5` | `qwen2.5-vl-7b-kandinsky5@v1` (hidden_states[-3], crop 129) | 3584 | fastvideo-rs (Kandinsky 5) | CPU reference tested (tiny), parity gate open |
| `/qwen3-4b-zimage` | `qwen3-4b-zimage@v1` (hidden_states[-3]) | 2560 | fastvideo-rs (Z-Image) | CPU reference tested (tiny), parity gate open |
| `/qwen3-4b-flux2` | `qwen3-4b-flux2@v1` (taps 9/18/27, padded 512) | 7680 | fastvideo-rs (Flux2 klein 4B) | CPU reference tested (tiny), parity gate open |
| `/qwen3-8b-flux2` | `qwen3-8b-flux2@v1` (taps 9/18/27, padded 512) | 12288 | fastvideo-rs (Flux2 klein 9B) | CPU reference tested (tiny), parity gate open |
| `/mistral3-24b-flux2` | `mistral3-24b-flux2@v1` (taps 10/20/30, padded 512) | 15360 | fastvideo-rs (Flux2 dev) | CPU reference tested (tiny), parity gate open |
| `/gemma-2-2b-sana` | `gemma-2-2b-sana@v1` (final norm, SANA select_index) | 2304 | fastvideo-rs (SANA-Video) | CPU reference tested (tiny), parity gate open |
| `/byt5-small` | `byt5-small@v1` (whole prompt, 256 rows) | 1472 | fastvideo-rs (GLM-Image) | CPU reference tested (tiny), parity gate open |
| `/byt5-small-glyph` | `byt5-small-glyph@v1` (quoted text, rows id != 0; may be 0 rows) | 1472 | fastvideo-rs (HunyuanVideo 1.5) | CPU reference tested (tiny), parity gate open |
| `/clip-l` | `clip-l@v1` (CLIP-L/14 text, final-LN hidden) | 768 | fastvideo-rs | CPU reference tested (tiny), parity gate open |
| `/clip-l-pooled` | `clip-l-pooled@v1` (CLIP-L/14, pooled at EOS: 1 row) | 768 | fastvideo-rs (Flux, Kandinsky 5) | CPU reference tested (tiny), parity gate open |
| `/clip-l-sd3` | `clip-l-sd3@v1` (CLIP-L/14, hidden_states[-2] x 77 + projected pooled row) | 768 | fastvideo-rs (SD3.5) | CPU reference tested (tiny), parity gate open |
| `/clip-g-sd3` | `clip-g-sd3@v1` (OpenCLIP bigG/14, hidden_states[-2] x 77 + projected pooled row) | 1280 | fastvideo-rs (SD3.5) | CPU reference tested (tiny), parity gate open |
| `/openclip-h14` | `openclip-h14@v1` (open_clip ViT-H-14 text (DFN5B), 77 unit-norm rows) | 1024 | fastvideo-rs (MMAudio) | CPU reference tested (tiny), parity gate open |
| `/t5-base` | `t5-base@v1` (T5-base, ReLU FFN) | 768 | fastvideo-rs (Stable Audio Open) | CPU reference tested (tiny), parity gate open |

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
POST /umt5-xxl/v1/encode    {prompt, tenant?}   -> binary EMB1 blob
POST /umt5-xxl/v1/prefetch  {prompt, tenant?}   -> 202
POST /umt5-xxl/v1/checkin   {client, encoder_id?}
GET  /umt5-xxl/health
GET  /v1/encoders           -> registry (all models, dims, paths)
GET  /health                -> gateway/registry status
```

Bare `/v1/encode` with `encoder_id` in the body still works on a
single-model deployment; path and body must agree when both are given.
Cache keys are unchanged (`emb:{tenant}:{encoder_id}:{sha256(prompt)}`),
so Redis sharing works across every consumer of the same encoder.

## Routing layers

- **Public**: Cloudflare Worker gateway (`deploy/cloudflare/`) on
  `text-encoding.media.gia.sh/*`, strips the model prefix, proxies to
  the per-model origin (Cloud Run / GKE / RunPod URL), serves the
  registry at `/v1/encoders`, 501s undeployed models. Auth passes
  through; origins enforce `AUTH_TOKEN`.
- **Internal**: Rust workers skip the gateway and call the origin
  directly with the path prefix (`http://encoder:8790/umt5-xxl`) — the
  server accepts prefixed routes natively. The Rust client is
  plain-HTTP (std-only); the Python client speaks HTTPS to the public
  hostname.

## Going live checklist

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
