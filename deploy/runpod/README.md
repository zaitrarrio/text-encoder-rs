# RunPod deployment (NVIDIA)

Runs the `:cuda` image on a single RunPod GPU pod. The encoder keeps
UMT5-XXL resident in VRAM; DiT workers elsewhere call it over HTTPS and
read the shared Redis cache directly on hits.

## GPU choice

Any **24 GB card** is enough: UMT5-XXL bf16 weights are ~11 GB, leaving
ample room for activations and micro-batching. RTX 4090, RTX 3090, or L4
are the sweet spot. Encoding is ~0.5 s of a multi-second generation, so a
bigger encoder GPU is almost never the bottleneck — spend on DiT GPUs
first. One encoder pod serves roughly 20 FastWan-class (few-step) DiT
workers or hundreds of standard 30–50-step workers; see
[docs/DEPLOY.md](../../docs/DEPLOY.md) for sizing.

Pick a region near your DiT workers and Redis. Cache hits bypass the
encoder entirely, so encoder placement matters less than Redis placement,
but miss latency and prefetch still cross this link.

## Deploy

Option A — template: import [`template.json`](template.json) under
RunPod → Templates, replace every `CHANGE_ME`, then deploy a pod from it
on a 24 GB GPU. Field names follow the legacy template shape; RunPod is
migrating to a REST v2 API, so if the importer rejects fields, create the
template in the console and copy the values over.

Option B — script: [`deploy.sh`](deploy.sh) verifies your account with
`runpodctl` if present and prints the exact console steps. It refuses to
run without `AUTH_TOKEN`. Actual CLI creation is opt-in
(`CONFIRM_CREATE=1`) because `runpodctl` flags have changed across
versions during the REST v2 migration — check
`runpodctl create pod --help` on your version first.

```bash
export AUTH_TOKEN="$(openssl rand -hex 32)"
export MODEL_URL="https://your-bucket.example/umt5-xxl.tar.gz"
export REDIS_HOST="redis.your-infra.example"
./deploy.sh
```

## Weights

Weights are not in the image. Either:

- set `MODEL_URL` to a `.tar`/`.tar.gz` of the safetensors + tokenizer;
  the entrypoint downloads it into `/models` on first start (40 GB
  container disk covers image + weights + headroom), or
- attach a RunPod network volume mounted at `/models` with the weights
  already on it — faster restarts, and the container disk can shrink.

Optionally set `MODEL_URL_SHA256` to verify the download.

## Redis

Run Redis where your DiT workers can reach it with low latency (same
LAN/AZ as the workers ideally) — **not** necessarily on the pod. The pod
only needs `REDIS_HOST` reachable for write-through on misses. With
`REDIS_HOST` unset the service falls back to `CACHE=memory`, which is
fine for a single pod but loses the shared-cache benefit across workers
and restarts.

## Access and security

Exposing port 8790 as HTTP gives you the RunPod proxy URL:

```
https://<pod-id>-8790.proxy.runpod.net/health
https://<pod-id>-8790.proxy.runpod.net/metrics
```

That URL is public. **`AUTH_TOKEN` is mandatory** — `deploy.sh` enforces
it, and the template ships with a placeholder you must replace. Treat
cached embeddings as sensitive (partially invertible toward the prompt)
and keep tenant namespacing on if prompts are private.

## Verify

```bash
curl -s https://<pod-id>-8790.proxy.runpod.net/health
curl -s -H "Authorization: Bearer $AUTH_TOKEN" \
  https://<pod-id>-8790.proxy.runpod.net/metrics
```

First boot takes a while (image pull + weight download + model load);
the image healthcheck has a 120 s start period for this. Watch pod logs
if `/health` does not come up — the usual causes are a bad `MODEL_URL`,
missing tokenizer files in the tarball, or an unreachable `REDIS_HOST`
with `CACHE=redis`.

## Status

Untested against a live RunPod account in the session that wrote these
files. The image reference is a placeholder until `:cuda` is published.
