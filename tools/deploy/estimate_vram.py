#!/usr/bin/env python3
"""Add `gpu_bytes` to every encoder in deploy/runpod/catalog.json: the bytes
of the weights the CUDA backend uploads, from the safetensors headers.

The device keeps every weight as bf16 (`Cuda::upload`), so a tensor costs
2 bytes per element whatever its stored dtype. Vision / audio towers, LM
heads, T5 decoders and the layers past a decoder's last tap
(`decoder.rs`, `run_layers`) are never uploaded and are not counted. The
headers are read with two Range GETs per shard through the gateway
(GATEWAY/_weights/obj/<key>, WEIGHTS_TOKEN), so no weights are downloaded.

    WEIGHTS_TOKEN=… python3 tools/deploy/estimate_vram.py

Activations and the CUDA context are not in `gpu_bytes`; the placement
policy (deploy/placement/policy.js) adds them.
"""
import json, os, re, struct, sys, urllib.request

GATEWAY = os.environ.get("GATEWAY", "https://text-encoding.media.gia.sh")
TOKEN = os.environ["WEIGHTS_TOKEN"]
PATH = os.path.join(os.path.dirname(__file__), "..", "..", "deploy", "runpod", "catalog.json")

# Decoder layers run (the last tap, decoder.rs); None = every layer.
RUN = {
    "qwen3-vl-32b/h3@v1": 50,
    "qwen2.5-vl-7b/hunyuan1.5@v1": 26,
    "qwen2.5-vl-7b/kandinsky5@v1": 26,
    "qwen3-4b/z-image@v1": 34,
    "qwen3-4b/flux2-klein@v1": 27,
    "qwen3-8b/flux2-klein@v1": 27,
    "mistral-small-3.1-24b/flux2-dev@v1": 30,
}
SKIP = re.compile(
    r"(^|\.)(visual|vision_tower|vision_model|vision_embed|embed_vision|audio_tower|embed_audio|"
    r"multi_modal_projector|lm_head|decoder\.|text_projection|logit_scale)"
)
SIZES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "U8": 1, "I8": 1, "BOOL": 1}


def ranged(key, start, end):
    req = urllib.request.Request(f"{GATEWAY}/_weights/obj/{key}",
                                 headers={"x-weights-token": TOKEN, "range": f"bytes={start}-{end}",
                                          "user-agent": "text-encoder-rs-tools"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def header(key):
    n = struct.unpack("<Q", ranged(key, 0, 7))[0]
    h = json.loads(ranged(key, 8, 8 + n - 1))
    h.pop("__metadata__", None)
    return h


def main():
    cat = json.load(open(PATH))
    for eid, enc in cat["encoders"].items():
        tensors = {}
        for f in enc["files"]:
            if f["dest"].endswith(".safetensors"):
                tensors.update(header(f["key"]))
        run = RUN.get(eid)
        used = skipped = 0
        for name, t in tensors.items():
            numel = 1
            for d in t["shape"]:
                numel *= d
            m = re.search(r"\.layers\.(\d+)\.", name)
            drop = SKIP.search(name) or (run is not None and m and int(m.group(1)) >= run)
            if drop:
                skipped += numel * SIZES.get(t["dtype"], 2)
            else:
                used += numel * 2
        enc["gpu_bytes"] = used
        print(f"{eid:40} file {enc['bytes']/1e9:6.1f} GB  gpu {used/1e9:6.1f} GB  "
              f"(skipped {skipped/1e9:.1f} GB on disk)", flush=True)
    json.dump(cat, open(PATH, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
