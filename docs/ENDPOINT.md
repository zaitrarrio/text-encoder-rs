# Shared endpoint: text-encoding.media.gia.sh

One hostname for every model's text encoding. The **path selects the
encoder model**; each path maps to its own deployment (own GPU, own
autoscaling), so a busy Wan fleet never queues behind LTX or H3.

| Path | Encoder | Dim | Consumers | Status |
|---|---|---|---|---|
| `/umt5-xxl` | `umt5-xxl@v1` (UMT5-XXL) | 4096 | fastwan, strobe, fastvideo-rs (Wan) | backend ready (candle/TPU), parity gate open |
| `/t5-xxl` | `t5-xxl@v1` (T5 v1.1 XXL) | 4096 | ltx-rs, fastvideo-rs (LTX) | backend ready (candle T5 kind), parity gate open |
| `/qwen3-vl-32b` | `qwen3-vl-32b@v1` (Qwen3-VL-32B, layer 50) | 5120 | h3-rs, fastvideo-rs (H3) | **reserved path; backend not yet implemented** — gateway answers 501 |
| `/clip-l` | `clip-l@v1` | 768 | misc | mock only |

Embeddings are **not interchangeable across paths** — each DiT family
expects its own encoder's space. The path is the contract.

## Opt-in, then default

Adoption is per client app, opt-in, and becomes the default only after
a successful check-in:

1. At startup the app calls `POST /{model}/v1/checkin`
   `{client: "fastwan", encoder_id: "umt5-xxl@v1"}` with the bearer token.
2. `200 {use_by_default: true, dim, max_tokens, ...}` → the app uses the
   endpoint as its default encoding source for the session.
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

1. Deploy `/umt5-xxl` origin (Cloud Run L4 or GKE; see
   `deploy/cloud-run/`, `deploy/gke/`) with real weights; pass the
   candle parity gate.
2. Same for `/t5-xxl` (T5 v1.1 XXL weights; `model_type: "t5"` config
   selects the plain-T5 math in the candle backend).
3. Set `ORIGIN_*` vars and deploy the gateway Worker — this creates
   the `text-encoding.media.gia.sh` route.
4. Each consumer opts in: fastwan, strobe, fastvideo-rs, ltx-rs call
   check-in at startup and default to the endpoint on success.
5. h3-rs waits on the Qwen3-VL encoder backend; its path already
   answers 501 with `use_by_default: false`, so h3 can wire check-in
   now and flip automatically when the backend lands.
