# Weights through weights-rs's cache Worker on the serverless endpoints (2026-12-17)

What: placement v3 applied from `/admin` with image
`ghcr.io/zaitrarrio/text-encoder-rs:cuda-3dc055806258dcd03bb4f3c3d22b21c253c49a45`
(zaitrarrio/text-encoder-rs#6: weights-rs v0.5.0; plan lines are signed
`weights-cache` GETs with the gateway's `/_weights/obj` as `fallback=`).
te-small `1hfkv09e7dm7ki`, te-standard `izlv3gskvxdrbx`, te-large
`qomnqdvibtod9s` updated in place, nothing retired.

Before it, weights-cache's `SIGN_KEY` was rotated to a value shared with
the gateway's `WEIGHTS_CACHE_SIGN_KEY` (generated in the agent sandbox,
never printed).

## Agent sandbox (weights-rs v0.5.0, `-j 32`, t5-base, 0.89 GB)

| path | time |
|---|---|
| gateway `/_weights/obj` (main before #6) | 5.3 s |
| cache, first read (shards filling) | 9.6 s |
| cache, second read | 4.0 s |
| cache URLs with a bad signature → 403 → fallback | 4.1 s, all 3 files from the fallback |

SHA-256 matched in every run.

## A te-small worker (RunPod, `AMPERE_24 ADA_24` pool; card not read)

One cold start (an encode request woke it), its `/v1/residency` after the
hot encoders' preload. `last_fetch_s` is weights-rs's whole fetch; every
file was read through the cache for the first time (no earlier reads).

| encoder | bytes on disk | fetch | load |
|---|---|---|---|
| umt5-xxl/wan@v1 | 22.7 GB | 71.7 s | 52.5 s |
| clip-vit-bigg-14/sd3@v1 | | 46.8 s | 6.9 s |
| gemma-2-2b/sana@v1 | | 21.7 s | 8.0 s |
| clip-vit-h-14-dfn5b/mmaudio@v1 | | 13.5 s | 2.7 s |
| clip-vit-l-14/default@v1 | | 12.4 s | 1.2 s |
| byt5-small/default@v1 | | 7.7 s | 0.7 s |
| t5-base/stable-audio@v1 | 0.89 GB | 3.5 s | 0.8 s |

UMT5 through the gateway on 2026-12-16 (`../2026-12-16-runpod-placement`):
313 s for the same 22.7 GB (~72 MB/s); through the cache on its first
read 71.7 s (~317 MB/s). A t5-base encode then answered 200 in 0.5 s
(x-encode-ms 173).

Not measured: a second cold start (shards filled), the other two endpoints.
