# Gia text inference

This alternative Dockerfile uses the Rust server at commit `3dc055806258dcd03bb4f3c3d22b21c253c49a45`. It applies a build-only patch so the other images in this repository keep their existing behavior. Its single application process is `/app/text-encoder-server`, running as 10001. The shell, compiler, package manager, FFmpeg, model files and JIT compiler stay out of the final image. The CUDA driver comes from the host. The image retains the libraries required by cuBLAS, including cuBLASLt. Missing precompiled GPU kernels stop the load. Supported architectures are sm80, 86, 89, 90, 100 and 120.

## Build and verify

From the repository root with Docker BuildKit on x86-64 Linux, run

```sh
docker build --platform linux/amd64 -f deploy/gia/Dockerfile -t gia-text:local .
python3 deploy/gia/smoke.py --image gia-text:local
```

This builds the default R2-backed image. Use `--target mounted` for the smallest variant, which also omits the downloader, curl and CA bundle. In that case provide pre-staged, readable weights under `/models/umt5-xxl_wan_v1/` with tokenizer.json, config.json and model shards. Leave both plan variables unset. If retaining the second encoder, also populate `/models/t5-v1.1-xxl_default_v1/`. The smoke test uses a mock backend with locally generated credentials and reports the uncompressed image size. Measure the real startup on the target pool, since a fresh node must pull the new cuBLAS layer.

## RunPod load balancer

Use the existing te-t5 origin configuration with the R2 image, or set up a separate canary. Leave the entrypoint and start command unchanged. The platform routes HTTP on port 8790 and probes GET /ping. Keep the origin behind the RunPod authenticated load balancer. The existing Cloudflare gateway supplies the RunPod bearer token on that hop. Do not expose a public pod port. Direct non-RunPod deployments require a private network and AUTH_TOKEN. Keep browser login and verification on the trusted Gia gateway. The gateway constructs the tenant from the authenticated identity.

| Setting | Dedicated Wan | Shared te-t5 |
| --- | --- | --- |
| ENCODER_IDS | `umt5-xxl/wan@v1` | `umt5-xxl/wan@v1,t5-v1.1-xxl/default@v1` |
| ENCODER_PRELOAD | `umt5-xxl/wan@v1` | Preserve placement or use `all` |
| Disk | 40 GB | 65 GB |
| GPU pool | AMPERE_24 or ADA_24 | AMPERE_48 or ADA_48_PRO |

Both variants support the existing placement's ENCODER_GPU_GB setting. Default estimates come from the bf16 device byte counts in deploy/runpod/catalog.json. A shared origin should preserve its other IDs and settings. The older te-t5 URL ending in `/_weights/plan/te-t5` resolves to the corresponding per-ID plans so the process does not require a shell entrypoint. With the R2 image, set WEIGHTS_PLAN_BASE to `https://text-encoding.media.gia.sh/_weights/plan/` and supply the existing WEIGHTS_TOKEN via the platform secret binding. Do not bake it into the image. A failed requested Wan preload stops startup before /ping becomes available. With lazy loading configured, /ping proves HTTP readiness only.

## Contract

The protected gateway should forward the validated prompt and derived tenant via POST /v1/umt5-xxl/wan@v1/encode. It may also use POST /v1/encode with the encoder_id set explicitly. The body limit is 65536 bytes. Preserve the binary EMB1 header, 1 to 512 real rows, 4096 columns and little-endian BF16 payload. For the browser, the prior cinema lab adapter rewraps those rows as a safetensors prompt_embeds tensor. The LongLive adapter should consume the same values. Never log prompts, embeddings, signed weight plans or auth headers.

The local mock test covers the binary format, both route shapes, auth refusal, conflicting IDs, distinct tenants, cache reuse and the body limit. Production validation should encode a unique known prompt twice on the canary, verify a cache hit and numerical agreement with the approved UMT5 implementation, and render both FastWan and LongLive with those same rows. Check the second T5 ID separately before switching a shared origin. Keep the previous image digest for rollback.

## Shared-volume release

The Gia runtime workflow publishes the mounted target after staging the seven Wan files in EU-RO-1. In this deployment use MODEL_DIR=/runpod-volume/weights/gia-text and ENCODER_PRELOAD=umt5-xxl/wan@v1. The mounted image has no credentials for object storage, CA bundle, curl or weight downloader. For a new or empty volume, stage it first with the R2-capable target, check a real embedding, then switch to the mounted image. Retain a digest pin to the staging image until the new worker loads from the volume.
