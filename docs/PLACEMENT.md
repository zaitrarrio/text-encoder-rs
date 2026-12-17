# Placement: which endpoint serves which encoder

Decided 2026-12-16. The policy is `deploy/placement/policy.js`, held by
`deploy/placement/policy.test.mjs`. The gateway applies it from
https://text-encoding.media.gia.sh/admin (`deploy/cloudflare/admin.js`,
`admin.test.mjs`).

## Endpoint types

| type | cards (RunPod pools) | what goes there |
|---|---|---|
| small | RTX A4000 / A4500, RTX 3090 / A5000, RTX 4090 (`AMPERE_16`, `AMPERE_24`, `ADA_24`) | encoders an RTX 4090 holds |
| standard | RTX 4090, RTX 5090, A6000 / A40, L40(S) / 6000 Ada, A100 80 GB, H100 (`ADA_24` … `ADA_80_PRO`) | encoders up to 80 GB cards |
| large | RTX PRO 6000, H200 (`BLACKWELL_96`, `HOPPER_141`) | the rest |

The pools of each type are editable on the admin page.

## The rules

1. **Need.** An encoder's need is its device memory: the bytes a worker measured for it, else the estimate from its weights' safetensors headers (`gpu_bytes` in `deploy/runpod/catalog.json`, written by `tools/deploy/estimate_vram.py`), × 1.1 for activations, + 0.3 GB.
   - The estimate counts every uploaded tensor at bf16 (the device always stores bf16).
   - It skips vision / audio towers, LM heads, T5 decoders and the decoder layers past the last tap.
2. **Tier.** An encoder goes to the smallest type whose largest card holds it alone. "Holds" means within that card's budget: 92 % of its memory less 1.5 GB, encoder-server's default `GPU_BUDGET_GB`.
3. **One endpoint per type** (`te-small`, `te-standard`, `te-large`), shared by every encoder of the type.
   - A worker loads an encoder on its first request and evicts the least recently used within its budget (encoder-server `residency`).
   - A type can therefore serve more encoders than fit on one card.
4. **Spill up** (default on). While a type's encoders cannot all be resident on its largest card, its largest encoder moves up a type. It moves only if every card of the type above still holds everything it then serves at once.
5. **Cards.** An endpoint asks only for its type's cards that hold its largest encoder. When some of those cards hold all its encoders at once, it asks only for those ("all resident").
6. **Preload.** A worker loads its preload list at boot, before it answers `/ping`: hot encoders first, then the smallest, while they fit the endpoint's smallest card.
7. **Pins** (admin page, per encoder):
   - a type;
   - an endpoint name (an extra endpoint);
   - hot (preloaded first);
   - off (not served: 501).
8. **More endpoints.** `endpoints per type` > 1 splits a type first-fit decreasing by its largest card (`te-small-2`, …).
   - The RunPod account's worker quota (10 across every endpoint, 4 held by other projects) bounds how many there can be.

With the catalog's estimates this places 18 encoders on te-small (on demand), Gemma 4 / Gemma 3 / Mistral on te-standard (on demand) and Qwen3-VL 32B alone on te-large (resident).

## Admin page

`/admin` (the token is the gateway's `ADMIN_TOKEN` secret, kept in the browser's localStorage) shows:

- **Header:** the RunPod balance and spend.
- **Each endpoint of the placement (preview):**
  - its cards;
  - the need against a card's budget;
  - its encoders, preload marks and per-encoder residency from the last probe;
  - its RunPod id and workers.
- **Stale endpoints:** te-* endpoints on RunPod that the placement no longer names.
- **Per type:** pool checkboxes and the endpoint count; spill up, max workers and idle seconds.
- **Per encoder:** files, estimated and measured GB, its endpoint, and the pins.

Every edit recomputes the preview. Actions:

- **Save draft** stores the settings.
- **Apply** makes RunPod match:
  - creates missing endpoints (template + load-balancing endpoint);
  - PATCHes changed ones (env, image, pools, disk, workers; a PATCH bumps the endpoint's version, and new workers take it);
  - writes the routes to KV.
  - te-* endpoints no longer placed are deleted only when "delete te-* endpoints no longer placed" is ticked. Nothing else on the account is touched.
- **Probe** reads a running worker's `/v1/residency`. It never wakes a scaled-to-zero worker. Plausible measurements (≥ 60 % of the header estimate) are kept in KV and replace the estimate.
- **Start a worker** sends `/ping`.
- **Stop workers** sets the endpoint's max workers to 0, ending its workers. Its encoders answer 503 until **Resume** sets it back.
  - Use it when RunPod keeps a worker past its idle timeout: on 2026-12-16 te-large's worker stayed `running` with no job about 15 minutes after its last request.

## Worker settings (encoder-server, set by apply)

| var | meaning |
|---|---|
| `ENCODER_IDS` | the endpoint's encoders |
| `ENCODER_PRELOAD` | `all` / `none` / a list, loaded at boot while they fit |
| `ENCODER_GPU_GB` | `id=GB,…`, the placement's need per id (until measured) |
| `GPU_BUDGET_GB` | default 92 % of the device − 1.5 GB |
| `ENCODER_PIN` | never evicted |
| `WEIGHTS_PLAN_BASE`, `WEIGHTS_TOKEN` | per-id weights plan from the gateway: presigned R2 links when the gateway has R2 credentials (the token then goes to the gateway only), else `/_weights/obj/` through it |

`GET /v1/residency` on a worker reports:

- the device's total and free memory, the budget and the resident bytes;
- per encoder: its state (resident, loading or cold), estimated and measured bytes, loads, evictions, last load and fetch seconds, and idle time.
