# Gia media services

Choose **Continue with Gia** on any console below. Gia Identity handles sign-in, account creation and recovery at `auth.gia.sh`. An existing Gia session can take you straight back to the selected console. **Switch account** opens the account chooser. **Manage account** opens `account.gia.sh`. Signing out of a console clears its host session and pending job link. Other Gia sessions stay active.

If you have entered a prompt or have a pending job, Gia opens in a separate tab. Return to the original tab to keep working. Use **Check sign-in** if the account has not refreshed. The console keeps prompts in memory and resumes only polling for the same account. Sign-in never starts or resubmits a generation.

Each origin keeps its own encrypted, host-only session. `GET /auth/login` and `GET /auth/switch` accept a single `returnTo` console path. Only the switch route requests the Gia account chooser. Both use the existing OAuth code flow with PKCE S256, state, nonce and a host-bound encrypted return path. Existing direct clients can still use `/auth/google` or `/auth/password`. Browser requests must use the session on their own origin. The console includes an optional `X-Gia-Expected-Subject` precondition on render, preparation and polling requests. A changed account returns HTTP 409 before provider access. The header cannot authenticate a request.

| Console and POST path | Input besides prompt | Output |
| --- | --- | --- |
| [FastWan embeddings](https://video.gialabs.sh/fastwan/embeddings) | Optional format of safetensors or emb1 | UMT5-XXL Wan v1, unpadded BF16 rows of width 4096 |
| [LongLive](https://encoders.gialabs.sh/longlive) | 1–120 frames, optional seed | H.264, 1280 × 704, 24 fps, no audio |
| [LTX](https://video.gialabs.sh/ltx) | 9–121 frames in steps of eight, optional seed | H.264 and AAC, 832 × 480, 24 fps, local Gemma encoder |
| [FastWan](https://video.gialabs.sh/fastwan) | Optional model, frames and seed | H.264, 480 × 272, 16 fps, no audio |
| [H3](https://video.gialabs.sh/h3) | Optional model, 124 frames, optional seed | H.264 and AAC, 832 × 480, 24 fps, local Qwen3-VL encoder |

All input uses application/json. The UTF-8 prompt limit is 4096 bytes. The seed range is 0–4294967295. Duration, aspect ratio, reference images, custom weights, arbitrary commands and other fields outside each route's schema are rejected. To use the FastWan embedding for in-browser Wan rendering, select safetensors and load the downloaded prompt_embeds file in the renderer. It embeds the original prompt in metadata. EMB1 is the binary service format. No cross-origin access to a Gia session is granted to fastwan.dev.

The gateway sends the prompt to FastWan's private /embeddings route. FastWan memory-maps UMT5-XXL in its own Rust process, encodes on CPU, and sends the real rows as BF16. The same endpoint handles /generate with wgpu. The gateway forwards only the validated embedding and bounded rendering settings to either renderer. LongLive also uses the FastWan encoder. There is no dedicated text worker in this path and no fallback to an external encoding service. The previous /text route is retired. H3 and LTX receive the prompt directly. FastWan defaults to self-forcing-int4 and also accepts self-forcing and self-forcing-int8 for 1–960 frames. The dense fastwan, fastwan-int4 and fastwan-int8 options accept 1–81 frames. H3 accepts fasth3-v2, fasth3-qad-v2, fasth3-trim-fp8 and h3-plug4. Model selection is allowlisted. Switching H3 weights may add a cold start. Limits are input bounds. Actual delivery depends on the model files, hardware and connection lifetime.

## Request flow

A single FastWan request body looks like this.

```json
{"prompt":"A fishing boat crosses a quiet harbor at dawn.","model":"self-forcing-int4","frames":160,"seed":19}
```

1. Sign in at the required origin. GET /auth/me checks the current identity. GET /health reports bound configuration only.
2. POST the same job body to the selected route with /prepare appended. While the response is 202, wait at least 3.5 seconds before checking again. A 200 response indicates readiness. Preparing a worker may incur GPU charges.
3. POST once to the selected route. Keep the connection open for synchronous MP4 and embedding responses. Avoid blind retries after a disconnect, as a GPU may already be running the job.
4. LongLive can return 202 with a signed, relative poll path. GET that path every four seconds until 200 video/mp4 or a terminal error. The console can resume a pending poll after reauthentication in the same tab. A different account has no access to the job. Explicit logout clears the saved path. Storage-restricted browsers can recover only while the page remains open.
5. The session lifetime is at most 15 minutes. HTTP 401 calls for sign-in and 429 calls for backoff. A worker may still be loading on 503. The UI creates local object URLs and provides a download. Save output before leaving the page.

## Long FastWan connections

The console includes Accept application/x-ndjson on the final FastWan POST. It receives rendering progress, standard base64 byte chunks and a final complete or failed status. Decode each chunk separately and append the bytes in order. Require complete status, the ftyp MP4 header and a maximum of 30,000,000 bytes before saving. Clients requesting the standard MP4 response keep the existing synchronous behavior and may hit idle timeouts. A progress event is a connection keepalive. It does not report measured model progress.

## Operations

The production entry point is router.mjs. All traffic to the original encoder hostname continues through gateway.js. This branch includes wrangler.toml for all three domains. Keep the existing R2, KV, origin, admin, API and weight bindings intact on every deploy. Deploying an older gateway configuration from another branch may remove these new routes. Keep GIA_SESSION_SECRET and GIA_MODEL_SECRET outside source control. Rotating the first invalidates sessions and poll URLs. Rotating the second requires updating the corresponding worker credentials. Each public OAuth client callback must match the host's /auth/callback exactly.

[Image pins and builds](gia-images.json) record the release used by each service. [Endpoint definitions](endpoint-spec.mjs) contain the environment variable mapping and server-side credential derivations. Avoid logging returned configuration objects. All four RunPod endpoints use FlashBoot, one GPU per worker, zero minimum workers, one maximum worker and five seconds idle timeout. The four active RunPod endpoints use the existing EU-RO-1 1800 GB volume. FastWan reads /runpod-volume/weights/gia-text/umt5-xxl_wan_v1 and uses /runpod-volume/weights/fastwan-rs for its decoder and selected transformer. Older test endpoints retain the 100 GB FastWan volume. Storage capacity is shared. Do not delete common weights when changing models. The two wgpu renderers use full graphics-capable GPUs.

The dedicated gia-umt5-wan worker is retired and its weights are retained. The legacy fw-fastwan-16gb-test endpoint was paused at zero workers to stay within the account limit. To restore it, first free a worker slot or raise the quota, then restore its maximum to one and leave its minimum at zero. The production endpoints do not implement an account spending cap. Limit account access and monitor RunPod billing separately.

## Local checks

From deploy/cloudflare with Node 22+ and Python Playwright installed, run the following. These checks use simulated upstream services.

```sh
node --test auth.test.mjs media.test.mjs media-flow.test.mjs
BROWSER_BIN=/absolute/path/to/chromium python3 test-ui.py
```
