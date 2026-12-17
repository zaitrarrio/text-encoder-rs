#!/usr/bin/env python3
"""Write deploy/runpod/catalog.json: per encoder id, the R2 objects that make
its /models directory, the GPU pools that hold it and the container disk.

Reads object sizes from R2 (fv-weights) through boto3 (`s3`, `ls` from the
caller's environment) and SHA-256s from the staged trees' sha256.txt. Every
weight shard and config.json of the model directory lands flat in /models;
the tokenizer lands as /models/tokenizer.json. Run from the repo root:

    python3 tools/deploy/make_catalog.py R2_HELPER.py
"""
import json, os, sys

exec(open(sys.argv[1]).read().split("for p in sys.argv")[0])  # defines s3

STAGED = "weights/text-encoders/20261216"
TREES = {
    "wan": "weights/wan21-t2v-1.3b/0fad780a534b6463e45facd96134c9f345acfa5b",
    "h3": "weights/h3-base/42ed227ee7df40d41602854ae760620d6eb651fe",
    "ltx25": "weights/ltx25/426936f8b22dc28e4def61e515478b0b7e4a53cc",
    "ltx2": "weights/ltx2/dfcc2108383fe1aaa0584bdf55d368a4bdadd90c",
    "hy15": "weights/hy15-480-t2v/286be7ce72277246578a3e3cc2487e95ddae5bcf",
    "sana": "weights/sana-video-2b-480p/db5f398b13ca086d09a50ce156c20527773841b1",
    "lingbot": "weights/lingbot-video-moe-30b-a3b/f2e538f64afe00cc4ae674db2aeb52e2945edfd5",
    "mmaudio": "weights/mmaudio-44k-v2/eu-20261011",
}
def st(slug): return f"{STAGED}/{slug}"

SMALL = ["ADA_24", "AMPERE_24", "AMPERE_16"]
MID = ["ADA_24", "AMPERE_24", "ADA_32_PRO", "AMPERE_48"]
LARGE = ["AMPERE_48", "ADA_48_PRO", "ADA_80_PRO", "AMPERE_80"]
HUGE = ["ADA_80_PRO", "AMPERE_80", "HOPPER_141"]

# Only these files of a model directory (a directory shared with other models).
ONLY = {"clip-vit-h-14-dfn5b/mmaudio@v1": {"clip_dfn5b_h14_384.safetensors"}}

# id -> (model dir prefix, tokenizer key or None, pools)
SPECS = {
    "umt5-xxl/wan@v1": (f"{TREES['wan']}/text_encoder", f"{TREES['wan']}/tokenizer/tokenizer.json", MID),
    "t5-v1.1-xxl/default@v1": (f"{st('ltx-video')}/text_encoder", f"{st('t5-base')}/tokenizer.json", LARGE),
    "t5-base/stable-audio@v1": (st("t5-base"), f"{st('t5-base')}/tokenizer.json", SMALL),
    "gemma-4-12b/ltx2.5@v1": (f"{TREES['ltx25']}/text_encoder", f"{TREES['ltx25']}/tokenizer/tokenizer.json", LARGE),
    "gemma-3-12b/ltx2@v1": (f"{TREES['ltx2']}/text_encoder", f"{TREES['ltx2']}/tokenizer/tokenizer.json", LARGE),
    "gemma-2-2b/sana@v1": (f"{TREES['sana']}/text_encoder", f"{TREES['sana']}/tokenizer/tokenizer.json", SMALL),
    "qwen3-vl-32b/h3@v1": (f"{TREES['h3']}/text_encoder", f"{TREES['h3']}/tokenizer/tokenizer.json", HUGE),
    "qwen3-vl-8b/h3-recovered@v1": (f"{st('minimax-h3-recovered-8b')}/text_encoders/recovered_8b",
                                    f"{st('qwen3-vl-8b-instruct')}/tokenizer.json", MID),
    "qwen3-vl-4b/lingbot@v1": (f"{TREES['lingbot']}/text_encoder", f"{TREES['lingbot']}/text_encoder/tokenizer.json", SMALL),
    "qwen2.5-vl-7b/hunyuan1.5@v1": (f"{TREES['hy15']}/text_encoder", f"{TREES['hy15']}/tokenizer/tokenizer.json", MID),
    "qwen2.5-vl-7b/kandinsky5@v1": (f"{st('kandinsky5')}/text_encoder", f"{st('kandinsky5')}/tokenizer/tokenizer.json", LARGE),
    "qwen3-4b/z-image@v1": (f"{st('z-image-turbo')}/text_encoder", f"{st('z-image-turbo')}/tokenizer/tokenizer.json", SMALL),
    "qwen3-4b/flux2-klein@v1": (f"{st('flux2-klein-4b')}/text_encoder", f"{st('flux2-klein-4b')}/tokenizer/tokenizer.json", SMALL),
    "qwen3-8b/flux2-klein@v1": (st("qwen3-8b"), f"{st('qwen3-8b')}/tokenizer.json", LARGE),
    "mistral-small-3.1-24b/flux2-dev@v1": (st("mistral-small-3.1-24b"), f"{st('mistral-small-3.1-24b')}/tokenizer.json", HUGE),
    "byt5-small/default@v1": (f"{st('glm-image')}/text_encoder", None, SMALL),
    "byt5-small/glyph@v1": (f"{TREES['hy15']}/text_encoder_2", None, SMALL),
    "clip-vit-l-14/default@v1": (st("clip-vit-large-patch14"), f"{st('clip-vit-large-patch14')}/tokenizer.json", SMALL),
    "clip-vit-l-14/pooled@v1": (st("clip-vit-large-patch14"), f"{st('clip-vit-large-patch14')}/tokenizer.json", SMALL),
    "clip-vit-l-14/sd3@v1": (st("clip-vit-large-patch14"), f"{st('clip-vit-large-patch14')}/tokenizer.json", SMALL),
    "clip-vit-bigg-14/sd3@v1": (st("clip-vit-bigg-14"), f"{st('clip-vit-bigg-14')}/tokenizer.json", SMALL),
    "clip-vit-h-14-dfn5b/mmaudio@v1": (f"{TREES['mmaudio']}/safetensors",
                                       f"{TREES['mmaudio']}/DFN5B-CLIP-ViT-H-14-384/tokenizer.json", SMALL),
}

def listing(prefix):
    out, tok = {}, None
    while True:
        kw = dict(Bucket="fv-weights", Prefix=prefix + "/")
        if tok: kw["ContinuationToken"] = tok
        r = s3.list_objects_v2(**kw)
        out.update({o["Key"]: o["Size"] for o in r.get("Contents", [])})
        if not r.get("IsTruncated"): return out
        tok = r["NextContinuationToken"]

hashes = {}
for slug in {k.split("/")[3] for k in [p for p, _, _ in SPECS.values()] if k.startswith(STAGED)} | {"t5-base", "qwen3-vl-8b-instruct"}:
    body = s3.get_object(Bucket="fv-weights", Key=f"{STAGED}/{slug}/sha256.txt")["Body"].read().decode()
    for line in body.splitlines():
        h, path = line.split(None, 1)
        hashes[f"{STAGED}/{slug}/{path}"] = h

# Workers: RunPod endpoints serving several ids each (ENCODER_IDS), sized by
# GPU memory. The account's worker quota (10 across every endpoint) is why
# ids share workers instead of one endpoint each.
WORKERS = {
    "te-small": (["t5-base/stable-audio@v1", "byt5-small/default@v1", "byt5-small/glyph@v1",
                  "clip-vit-l-14/default@v1", "clip-vit-l-14/pooled@v1", "clip-vit-l-14/sd3@v1",
                  "clip-vit-bigg-14/sd3@v1", "clip-vit-h-14-dfn5b/mmaudio@v1", "gemma-2-2b/sana@v1"],
                 ["ADA_24", "AMPERE_24", "ADA_32_PRO"]),
    "te-t5": (["umt5-xxl/wan@v1", "t5-v1.1-xxl/default@v1"], ["AMPERE_48", "ADA_48_PRO"]),
    "te-qwen4b": (["qwen3-4b/z-image@v1", "qwen3-4b/flux2-klein@v1", "qwen3-vl-4b/lingbot@v1",
                   "qwen3-vl-8b/h3-recovered@v1"], ["AMPERE_48", "ADA_48_PRO", "ADA_80_PRO", "AMPERE_80"]),
    "te-qwen7b": (["qwen2.5-vl-7b/hunyuan1.5@v1", "qwen2.5-vl-7b/kandinsky5@v1", "qwen3-8b/flux2-klein@v1"],
                  ["ADA_80_PRO", "AMPERE_80"]),
    "te-gemma": (["gemma-4-12b/ltx2.5@v1", "gemma-3-12b/ltx2@v1"], ["ADA_80_PRO", "AMPERE_80"]),
    "te-xl": (["qwen3-vl-32b/h3@v1", "mistral-small-3.1-24b/flux2-dev@v1"], ["HOPPER_141"]),
}

catalog = {"bucket": "fv-weights", "workers": {}, "encoders": {}}
for eid, (mdir, tok, pools) in SPECS.items():
    objs = listing(mdir)
    files = []
    for key, size in sorted(objs.items()):
        rel = key[len(mdir) + 1:]
        if "/" in rel or not (rel.endswith(".safetensors") or rel == "config.json"):
            continue
        if eid in ONLY and rel not in ONLY[eid]:
            continue
        files.append({"key": key, "size": size, "dest": rel})
    if tok:
        files.append({"key": tok, "size": listing(os.path.dirname(tok))[tok], "dest": "tokenizer.json"})
    for f in files:
        if f["key"] in hashes: f["sha256"] = hashes[f["key"]]
    assert any(f["dest"].endswith(".safetensors") for f in files), eid
    total = sum(f["size"] for f in files)
    catalog["encoders"][eid] = {
        "bytes": total,
        "disk_gb": int(total * 1.1 / 1e9) + 15,
        "gpu_pools": pools,
        "files": files,
    }
    print(f"{eid:40} {total/1e9:6.1f} GB {len(files):3} files")
for name, (ids, pools) in WORKERS.items():
    total = sum(catalog["encoders"][i]["bytes"] for i in ids)
    catalog["workers"][name] = {"ids": ids, "gpu_pools": pools, "bytes": total,
                                "disk_gb": int(total * 1.1 / 1e9) + 20}
    print(f"{name:12} {total/1e9:6.1f} GB {len(ids)} ids")
assert sorted(i for w in WORKERS.values() for i in w[0]) == sorted(SPECS), "every id in one worker"
json.dump(catalog, open("deploy/runpod/catalog.json", "w"), indent=1)
