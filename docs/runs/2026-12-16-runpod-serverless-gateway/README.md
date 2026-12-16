# 2026-12-16: first encodes through the gateway (RunPod serverless)

Image `ghcr.io/zaitrarrio/text-encoder-rs:cuda-d780c198ac37c47d93d5df8b344d3138223e8bc5`, six load-balancing
endpoints (`deploy/runpod/serverless.py`), gateway `text-encoding.media.gia.sh`, weights from R2 through the
gateway's `/_weights/` routes. One prompt per id, `POST /v1/<id>/encode` with the caller token, from an agent
sandbox. Each cold time is from the first request to the 200 and includes the GPU's assignment, the whole
worker group's weights fetch and the load of every id in the group.

| worker | GPU RunPod assigned | id | result | tokens | dim | encode |
|---|---|---|---|---|---|---|
| te-small | RTX 4090 | t5-base/stable-audio@v1 | 200, cold 71.6 s | 9 | 768 | 136 ms |
| te-small | RTX 4090 | clip-vit-l-14/default@v1 | 200, warm 0.77 s | 8 | 768 | 3.7 ms |
| te-t5 | RTX PRO 6000 MIG 48 GB | umt5-xxl/wan@v1 | 200, cold 130 s | 12 | 4096 | 84 ms |
| te-qwen4b | RTX PRO 6000 MIG 48 GB | qwen3-4b/z-image@v1 | 200 | 104 | 2560 | 107 ms |
| te-qwen7b | H100 SXM | qwen3-8b/flux2-klein@v1 | 200 | 512 | 12288 | 288 ms |
| te-gemma | H100 SXM | gemma-4-12b/ltx2.5@v1 | 200 (3.4 MB body) | 9 | 188160 | 145 ms |
| te-xl | H200 SXM | qwen3-vl-32b/h3@v1 | **never ready** | | | |

- The first requests to te-qwen4b, te-qwen7b, te-gemma and te-xl got no HTTP response at all (curl 000 after
  168–301 s) while their workers were starting; the same requests a few minutes later answered in 17–21 s
  (warm). A caller should treat a dropped connection like the gateway's 503 and retry.
- te-xl (Qwen3-VL 32B + Mistral Small 3.1 24B, 115 GB of bf16 weights on one 141 GB H200) stayed
  `initializing` for ~45 min and its worker exited without answering `/ping`; logs were not reachable from the
  sandbox. Suspected: GPU memory (115 GB of weights leave ~26 GB) or the init timeout. Not yet fixed.
- Not run: the other 15 ids, parity against the references through the gateway, T5-11B (not deployed).
