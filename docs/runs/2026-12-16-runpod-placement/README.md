# 2026-12-16: the default placement on RunPod serverless

Image `ghcr.io/zaitrarrio/text-encoder-rs:cuda-68a3b6565416bf34711d224d09cb1f21e578707d`. The placement was applied from `/admin/api/apply` with `retire: true`:

- te-small `1hfkv09e7dm7ki` adopted and patched;
- te-standard `izlv3gskvxdrbx` and te-large `qomnqdvibtod9s` created;
- the six-worker layout's te-t5 / te-qwen4b / te-qwen7b / te-gemma / te-xl deleted.

Requests went through https://text-encoding.media.gia.sh with one prompt ("a red fox trotting through fresh snow at dawn"). Times are from the first request to a 200, cold. A connection held past ~300 s was dropped and retried.

| endpoint (card) | encoder | first 200 | rows × dim | encode |
|---|---|---|---|---|
| te-large (RTX PRO 6000, 102 GB) | qwen3-vl-32b/h3@v1 | 154 s | 10 × 5120 | 124 ms |
| te-standard (PRO 6000 MIG 48 GB) | gemma-4-12b/ltx2.5@v1, on demand | 190 s | 10 × 188160 | 136 ms |
| te-small (PRO 6000 MIG 24 GB) | t5-base/stable-audio@v1, preloaded | 383 s | 13 × 768 | 101 ms |
| te-small | umt5-xxl/wan@v1, on demand | 336 s | 12 × 4096 | 28 ms |
| te-small | clip-vit-l-14/pooled@v1, resident | 1 s | 1 × 768 | 3 ms |

## Residency (`/v1/residency`, from the admin probe)

- **te-large:** Qwen3-VL 32B is resident at **50.4 GB measured** against 50.3 GB estimated from the headers. Fetch 67.9 s, load 66.6 s. It never came up on the old te-xl (shared with Mistral, H200 only).
- **te-standard:** budget 45.3 GB.
  - Gemma 3 was preloaded (23.6 GB measured; fetch 50.3 s, load 55.4 s).
  - It was evicted for Gemma 4 (fetch 27.8 s, load 36.7 s).
- **te-small:** budget 21.8 GB.
  - Ten encoders were preloaded; UMT5 then loaded on demand, evicting Gemma 2 2B and FLUX.2 klein 4B.
  - Measured, against the estimates:

    | encoder | measured | estimate |
    |---|---|---|
    | t5-base | 0.31 GB | 0.2 |
    | byt5 | 0.50–0.54 GB | 0.4 |
    | CLIP-L | 0.30–0.34 GB | 0.2 |
    | bigG | 1.44 GB | 1.4 |
    | DFN5B | 0.77 GB | 0.7 |
    | Gemma 2 2B | 5.30 GB | 5.2 |
    | FLUX.2 klein 4B | 6.27 GB | 6.2 |

  - UMT5's fetch of 22.7 GB took 314 s (~72 MB/s through the gateway).

## Found and fixed

- **Loads that followed an eviction measured too little** (Gemma 4 0.34 GB, UMT5 5.2 GB). The evicted encoder's stream-ordered frees landed during the load.
  - `encoder_cuda::device_memory` now synchronizes the device before `cuMemGetInfo`.
  - The server ignores a measurement under a quarter of its estimate.
  - The admin probe keeps one only at ≥ 60 % of the header estimate.
  - The two bad values were removed from KV.
- **Patching an endpoint's env bumps its version.** RunPod then starts a worker for it, even at max 0, until it settles.
- **Idle workers outlived `idleTimeout`.** The old layout's endpoints held idle workers past their 120 s idle timeout (spend $3/h with no traffic). The admin page shows every endpoint's workers.

## Not done

- **A faster weights path.** The gateway's R2 binding gave ~72 MB/s per worker. Presigned R2 URLs straight to the worker would skip the Worker.
- **Mistral and the Qwen 7B / 8B ids** were not requested in this run.
