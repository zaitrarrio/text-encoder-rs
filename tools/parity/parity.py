#!/usr/bin/env python3
"""GPU parity: each served encoder against a PyTorch reference of its contract.

For every id: start `text-encoder-server` with that encoder (BACKEND=cuda,
fp32 output), POST the prompts one at a time and then concurrently (a padded
batch), stop the server, run the reference (transformers, or plain torch for
open_clip) on the same GPU, and compare token counts, per-row cosine and
relative error. One JSON line per (id, prompt, mode) goes to --out; a summary
table to stdout.

The references follow the contracts in `crates/encoder-cuda/src/presets.rs`
and `decoder.rs` (taps in HF `hidden_states` numbering, stacked tap-major;
row selection; padding), written independently of the Rust code:

  python3 tools/parity/parity.py --server target/release/text-encoder-server \
      --roots /w,/hf --out parity.jsonl [ids…]

Weights are looked up under the `--roots` by the relative paths in SPECS.
"""
import argparse, concurrent.futures as cf, json, math, os, struct, subprocess, sys, time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

PROMPTS = [
    "A red fox trots across a snowy meadow at dawn, its breath steaming in the cold air.",
    'a neon sign that reads "OPEN 24 HOURS" flickers above a rainy street, with “Café” painted on the window',
    ("Close-up: a chef's hands knead dough; flour drifts in the warm kitchen light. "
     "Camera slowly pulls back to reveal a busy bakery with customers waiting in line, "
     "steam rising from fresh bread, and a cat asleep on the windowsill. ") * 3,
]

HUNYUAN_SYSTEM = ("You are a helpful assistant. Describe the video by detailing the following aspects: "
    "1. The main content and theme of the video. 2. The color, shape, size, texture, quantity, text, and "
    "spatial relationships of the objects. 3. Actions, events, behaviors temporal relationships, physical "
    "movement changes of the objects. 4. background environment, light, style and atmosphere. 5. camera "
    "angles, movements, and transitions used in the video.")
LINGBOT_TEMPLATE = ("<|im_start|>system\nGiven a user input that may include a text prompt alone, a text prompt "
    "with an image reference, or a text prompt with a video reference or a video reference alone, generate an "
    "\"Enhanced prompt\" that provides detailed visual descriptions suitable for video generation. Evaluate the "
    "level of detail in the user's input: if it is simple, enrich it by adding specifics about colors, shapes, "
    "sizes, textures, lighting, motion dynamics, camera movement, temporal progression, and spatial relationships "
    "to create vivid, concrete, and temporally coherent scenes to create vivid and concrete scenes. Please "
    "generate only the enhanced description for the prompt below and avoid including any additional commentary "
    "or evaluations:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
FLUX2_SYSTEM = ("You are an AI that reasons about image descriptions. You give structured responses focusing on "
    "object relationships, object\nattribution and actions without speculation.")
SANA_CHI = "\n".join([
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for video generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, motion, and temporal relationships to create vivid and dynamic scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat slowly settling into a curled position, peacefully falling asleep on a warm sunny windowsill, with gentle sunlight filtering through surrounding pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps gradually lighting up, a diverse crowd of people in colorful clothing walking past, and a double-decker bus smoothly passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
])

# id -> kind, model dir, tokenizer (relative to a root), reference.
SPECS = {
    "gemma-3-12b/ltx2@v1": ("gemma-3-12b", "ltx2/text_encoder", "ltx2/tokenizer/tokenizer.json", "gemma3"),
    "qwen3-vl-8b/h3-recovered@v1": ("qwen3-vl-8b-h3", "h3-recovered-8b", "qwen3-vl-8b/tokenizer.json", "h3_8b"),
    "qwen3-vl-4b/lingbot@v1": ("qwen3-vl-4b-lingbot", "lingbot-video-moe-30b-a3b/text_encoder",
                               "lingbot-video-moe-30b-a3b/text_encoder/tokenizer.json", "lingbot"),
    "qwen2.5-vl-7b/hunyuan1.5@v1": ("qwen2.5-vl-7b-hunyuan15", "hy15-480-t2v/text_encoder",
                                   "hy15-480-t2v/tokenizer/tokenizer.json", "qwen25"),
    "qwen2.5-vl-7b/kandinsky5@v1": ("qwen2.5-vl-7b-kandinsky5", "kandinsky5/text_encoder",
                                    "kandinsky5/tokenizer/tokenizer.json", "qwen25"),
    "qwen3-4b/z-image@v1": ("qwen3-4b-zimage", "z-image-turbo/text_encoder", "z-image-turbo/tokenizer/tokenizer.json", "zimage"),
    "qwen3-4b/flux2-klein@v1": ("qwen3-4b-flux2", "flux2-klein-4b/text_encoder", "flux2-klein-4b/tokenizer/tokenizer.json", "flux2_qwen"),
    "qwen3-8b/flux2-klein@v1": ("qwen3-8b-flux2", "qwen3-8b", "qwen3-8b/tokenizer.json", "flux2_qwen"),
    "mistral-small-3.1-24b/flux2-dev@v1": ("mistral3-24b-flux2", "mistral-small-3.1", "mistral-small-3.1/tokenizer.json", "flux2_mistral"),
    "gemma-2-2b/sana@v1": ("gemma-2-2b-sana", "sana-video-2b-480p/text_encoder",
                           "sana-video-2b-480p/tokenizer/tokenizer.json", "sana"),
    "byt5-small/default@v1": ("byt5-small", "glm-image/text_encoder", None, "byt5"),
    "byt5-small/glyph@v1": ("byt5-small-glyph", "hy15-480-t2v/text_encoder_2", None, "byt5_glyph"),
    "clip-vit-l-14/default@v1": ("clip-l", "clip-l", "clip-l/tokenizer.json", "clip_hidden"),
    "clip-vit-l-14/pooled@v1": ("clip-l-pooled", "kandinsky5/text_encoder_2", "kandinsky5/tokenizer_2/tokenizer.json", "clip_pooled"),
    "clip-vit-l-14/sd3@v1": ("clip-l-sd3", "clip-l", "clip-l/tokenizer.json", "clip_sd3"),
    "clip-vit-bigg-14/sd3@v1": ("clip-g-sd3", "clip-bigg", "clip-bigg/tokenizer.json", "clip_sd3"),
    "clip-vit-h-14-dfn5b/mmaudio@v1": ("openclip-h14", "mmaudio-44k-v2/safetensors/clip_dfn5b_h14_384.safetensors",
                        "mmaudio-44k-v2/DFN5B-CLIP-ViT-H-14-384/tokenizer.json", "open_clip"),
    "t5-base/stable-audio@v1": ("t5-base", "t5-base", "t5-base/tokenizer.json", "t5"),
    # The first four presets (one attention kernel with the rest).
    "umt5-xxl/wan@v1": ("umt5", "wan21-t2v-1.3b/text_encoder", "wan21-t2v-1.3b/tokenizer/tokenizer.json", "umt5"),
    # T5 v1.1 shares T5's SentencePiece vocabulary (t5-base's tokenizer.json).
    "t5-v1.1-xxl/default@v1": ("t5", "ltx-video/text_encoder", "t5-base/tokenizer.json", "umt5"),
    "qwen3-vl-32b/h3@v1": ("qwen3vl", "h3-base/text_encoder", "h3-base/tokenizer/tokenizer.json", "qwen3vl_h3"),
    "gemma-4-12b/ltx2.5@v1": ("gemma4", "ltx25/text_encoder", "ltx25/tokenizer/tokenizer.json", "gemma4"),
}

# PARITY_REF_DEVICE=cpu runs the references on the host (an f32 Mistral-24B
# does not fit beside nothing on a 96 GB card); PARITY_REF_F32=1 forces f32.
DEV = os.environ.get("PARITY_REF_DEVICE", "cuda")


def find(roots, rel):
    if rel is None:
        return None
    for r in roots:
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(rel)


# ---------------------------------------------------------------- server side

def parse_emb1(blob):
    assert blob[:4] == b"EMB1", blob[:64]
    _ver, dtype = blob[4], blob[5]
    tokens, dim = struct.unpack(">II", blob[6:14])
    payload = blob[14:]
    if dtype == 3:
        a = np.frombuffer(payload, dtype="<f4")
    elif dtype == 1:
        a = (np.frombuffer(payload, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(payload, dtype="<f2").astype(np.float32)
    return a.reshape(tokens, dim)


def post(port, prompt, tenant="parity"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/encode",
                                 data=json.dumps({"prompt": prompt, "tenant": tenant}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return parse_emb1(r.read())


def run_server(args, eid, kind, model, tok, log):
    port = 18790
    env = dict(os.environ, BACKEND=os.environ.get("PARITY_BACKEND", "cuda"), ENCODER_KIND=kind, ENCODER_ID=eid, MODEL_DIR=model,
               EMBEDDING_DTYPE="fp32", PORT=str(port), CACHE="memory", BATCH_WINDOW_MS="200",
               MAX_BATCH="8", TTL_S="1")
    if tok:
        env["TOKENIZER_PATH"] = tok
    t0 = time.time()
    proc = subprocess.Popen([args.server], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:
                time.sleep(2)
        load_s = time.time() - t0
        single, times = [], []
        for p in PROMPTS:
            t = time.time()
            single.append(post(port, p))
            times.append(time.time() - t)
        # Concurrently under another tenant (another cache key): a padded batch.
        with cf.ThreadPoolExecutor(len(PROMPTS)) as ex:
            batched = list(ex.map(lambda p: post(port, p, "parity-batch"), PROMPTS))
        return single, batched, load_s, times
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


# -------------------------------------------------------------- references

def hf_dtype(model_dir):
    # f32 references where the weights fit twice over in 96 GB, else bf16.
    total = 0
    for root, _, files in os.walk(model_dir):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files if f.endswith(".safetensors"))
    if os.environ.get("PARITY_REF_F32") == "1":
        return torch.float32
    return torch.float32 if 2 * total < 60e9 else torch.bfloat16


def enc(tok, text, special):
    return tok.encode(text, add_special_tokens=special).ids


def load_hf(cls_name, model_dir, dtype, **cfg_over):
    import transformers
    cls = getattr(transformers, cls_name)
    cfg = transformers.AutoConfig.from_pretrained(model_dir)
    for k, v in cfg_over.items():
        tgt = getattr(cfg, "text_config", None) or cfg
        if k == "rope_theta":
            set_theta(tgt, v)
        else:
            setattr(tgt, k, v)
    m = cls.from_pretrained(model_dir, config=cfg, torch_dtype=dtype, attn_implementation="eager")
    return m.to(DEV).eval()


def set_theta(cfg, theta):
    # transformers 5 keeps it in rope_parameters, 4.x in rope_theta.
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        rp["rope_theta"] = theta
    cfg.rope_theta = theta


def text_tower(m):
    for path in ["model.language_model", "language_model.model", "language_model", "model"]:
        obj = m
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if hasattr(obj, "layers") and hasattr(obj, "embed_tokens"):
            return obj
    return m


@torch.no_grad()
def hidden_states(tower, ids, mask=None):
    x = torch.tensor([ids], device=DEV)
    am = None if mask is None else torch.tensor([mask], device=DEV)
    out = tower(input_ids=x, attention_mask=am, output_hidden_states=True, use_cache=False)
    return [h[0].float() for h in out.hidden_states]


def ref_decoder(kind, model_dir, tok, prompts, dtype=None):
    """Every decoder contract; returns a list of [rows, dim] arrays."""
    dt = dtype or hf_dtype(model_dir)
    if kind == "gemma3":
        m = load_hf("Gemma3ForConditionalGeneration", model_dir, dt)
        t = text_tower(m)
        outs = []
        for p in prompts:
            ids = enc(tok, p.strip(), True)
            if ids[0] != 2:
                ids = [2] + ids
            hs = hidden_states(t, ids[:1024])
            outs.append(torch.cat(hs, -1))
        return outs
    if kind == "qwen3vl_h3":
        # H3: the raw prompt, hidden_states[50] of 64 (no final norm).
        m = load_hf("Qwen3VLForConditionalGeneration", model_dir, dt)
        t = text_tower(m)
        return [hidden_states(t, enc(tok, p, False)[:1024])[50] for p in prompts]
    if kind == "gemma4":
        # LTX-2.5: the stripped prompt, no BOS, all 49 states stacked.
        m = load_hf("AutoModel", model_dir, dt)
        t = text_tower(m)
        return [torch.cat(hidden_states(t, enc(tok, p.strip(), False)[:1024]), -1) for p in prompts]
    if kind == "lingbot":
        m = load_hf("Qwen3VLForConditionalGeneration", model_dir, dt)
        t = text_tower(m)
        pre, suf = LINGBOT_TEMPLATE.split("{}")
        crop = len(enc(tok, pre, False))
        return [hidden_states(t, enc(tok, pre + p + suf, False))[-1][crop:] for p in prompts]
    if kind == "qwen25":
        import transformers
        full = hasattr(transformers.AutoConfig.from_pretrained(model_dir), "vision_config")
        # HunyuanVideo 1.5 ships the text tower alone (Qwen2_5_VLTextConfig).
        m = load_hf("Qwen2_5_VLForConditionalGeneration" if full else "AutoModel", model_dir, dt)
        t = text_tower(m)
        crop, cap = (108, 1108) if "hy15" in model_dir else (129, 641)
        return [hidden_states(t, enc(tok, HUNYUAN_SYSTEM + "\n" + p, True)[:cap])[-3][crop:] for p in prompts]
    if kind == "zimage":
        # fastvideo-rs's contract: the Qwen3-VL-4B text config (rope 5e6).
        m = load_hf("AutoModel", model_dir, dt, rope_theta=5e6)
        t = text_tower(m)
        return [hidden_states(t, enc(tok, HUNYUAN_SYSTEM + "\n" + p, True)[:512])[34] for p in prompts]
    if kind in ("flux2_qwen", "flux2_mistral"):
        if kind == "flux2_qwen":
            m = load_hf("AutoModelForCausalLM", model_dir, dt)
            text = lambda p: "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n"
            pad, taps = 151643, (9, 18, 27)
        else:
            m = load_hf("Mistral3ForConditionalGeneration", model_dir, dt)
            text = lambda p: "[SYSTEM_PROMPT]" + FLUX2_SYSTEM + "[/SYSTEM_PROMPT][INST]" + p.replace("[IMG]", "") + "[/INST]"
            pad, taps = 0, (10, 20, 30)
        t = text_tower(m)
        outs = []
        for p in prompts:
            ids = enc(tok, text(p), False)[:512]
            n = len(ids)
            ids = ids + [pad] * (512 - n)
            mask = [1] * n + [0] * (512 - n)
            hs = hidden_states(t, ids, mask)
            outs.append(torch.cat([hs[i] for i in taps], -1))
        return outs
    if kind == "sana":
        m = load_hf("AutoModel", model_dir, dt)
        t = text_tower(m)
        padded = len(enc(tok, SANA_CHI, True)) + 300 - 2
        sel = [0] + list(range(padded - 299, padded))
        outs = []
        for p in prompts:
            ids = enc(tok, SANA_CHI + p, True)[:padded]
            hs = hidden_states(t, ids)[-1]
            outs.append(hs[[i for i in sel if i < len(ids)]])
        return outs
    raise ValueError(kind)


@torch.no_grad()
def ref_h3_8b(model_dir, tok, prompts, dtype=None):
    import transformers
    base = os.path.join(model_dir, "qwen3vl_8b_minimax_h3_recovered_bf16.safetensors")
    sd = load_file(base)
    ara = load_file(os.path.join(model_dir, "ara.safetensors"))
    ad = load_file(os.path.join(model_dir, "conditioning_adapter.safetensors"))
    print("  base keys e.g.", sorted(sd)[:3], "ara", sorted(ara)[:4], "adapter", {k: tuple(v.shape) for k, v in ad.items()})
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=4096, intermediate_size=12288,
                                   num_hidden_layers=24, num_attention_heads=32, num_key_value_heads=8,
                                   head_dim=128, rope_theta=5e6, rms_norm_eps=1e-6, max_position_embeddings=262144)
    set_theta(cfg, 5e6)
    m = transformers.Qwen3Model(cfg)
    pre = next(p for p in ["model.language_model.", "model.", ""] if p + "embed_tokens.weight" in sd)
    own = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    # The ARA LoRA, folded in f32: W += (alpha / r) up @ down.
    for k in [k for k in ara if k.endswith("lora_down.weight")]:
        base_k = k[: -len(".lora_down.weight")]
        down, up = ara[k].float(), ara[base_k + ".lora_up.weight"].float()
        alpha = ara.get(base_k + ".alpha")
        scale = float(alpha) / down.shape[0] if alpha is not None else 1.0
        wk = base_k + ".weight"
        own[wk] = (own[wk].float() + scale * (up @ down)).to(own[wk].dtype)
    missing, unexpected = m.load_state_dict({k: v for k, v in own.items() if not k.startswith("norm.")}, strict=False)
    print("  missing", missing, "unexpected", unexpected[:5])
    m.norm = torch.nn.Identity()
    m = m.to(DEV, dtype or torch.float32).eval()
    adf = {k: v.to(DEV, dtype or torch.float32) for k, v in ad.items()}

    def adapter(x):
        x = x.to(adf["norm.weight"].dtype)
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * adf["norm.weight"]
        lin = lambda n, v: F.linear(v, adf[n + ".weight"], adf.get(n + ".bias"))
        return (lin("proj", xn) + lin("up", F.silu(lin("down", xn)))).float()

    return [adapter(hidden_states(m, enc(tok, p, False)[:1024])[-1]) for p in prompts]


def byt5_ids(text, n=256):
    ids = [b + 3 for b in text.encode()] + [1]
    if len(ids) > n:
        ids = ids[:n]
        ids[-1] = 1
    return ids + [0] * (n - len(ids))


def glyph_text(prompt):
    """HunyuanVideo 1.5's extract_glyph_texts."""
    import re
    found = [a or b for a, b in re.findall('"(.*?)"|\u201c(.*?)\u201d', prompt)]
    if not found:
        return None
    if len(found) > 1:
        found = list(dict.fromkeys(found))
    return ". ".join(f'Text "{t}"' for t in found) + ". "


@torch.no_grad()
def ref_t5(model_dir, tok, prompts, kind):
    import transformers
    m = transformers.T5EncoderModel.from_pretrained(model_dir, torch_dtype=torch.float32).to(DEV).eval()
    outs = []
    for p in prompts:
        if kind == "t5":
            ids = enc(tok, p, True)[:128]
            outs.append(m(input_ids=torch.tensor([ids], device=DEV)).last_hidden_state[0].float())
            continue
        text = p if kind == "byt5" else glyph_text(p)
        if text is None:
            outs.append(torch.zeros(0, m.config.d_model))
            continue
        ids = byt5_ids(text)
        h = m(input_ids=torch.tensor([ids], device=DEV), attention_mask=torch.ones(1, 256, device=DEV, dtype=torch.long)).last_hidden_state[0]
        keep = 256 if kind == "byt5" else 256 - next(i for i, t in enumerate(reversed(ids)) if t != 0)
        outs.append(h[:keep].float())
    return outs


def clean_prompt(p):
    import html
    for a, b in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'")]:
        p = p.replace(a, b)
    return " ".join(p.split())


@torch.no_grad()
def ref_umt5(model_dir, tok, prompts, dtype=None):
    """Wan / LTX-1 / Flux: cleaned prompt with </s>, 512 cap, final-normed rows."""
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(model_dir)
    cls = transformers.UMT5EncoderModel if cfg.model_type == "umt5" else transformers.T5EncoderModel
    m = cls.from_pretrained(model_dir, torch_dtype=dtype or torch.float32).to(DEV).eval()
    outs = []
    for p in prompts:
        ids = enc(tok, clean_prompt(p), True)[:512]
        outs.append(m(input_ids=torch.tensor([ids], device=DEV)).last_hidden_state[0].float())
    return outs


def declared_pad(tokenizer_json, tok):
    d = os.path.dirname(tokenizer_json)
    for f in ["tokenizer_config.json", "special_tokens_map.json"]:
        try:
            v = json.load(open(os.path.join(d, f))).get("pad_token")
        except FileNotFoundError:
            continue
        if isinstance(v, dict):
            v = v.get("content")
        if v is not None and tok.token_to_id(v) is not None:
            return tok.token_to_id(v)
    return None


@torch.no_grad()
def ref_clip(model_dir, tokenizer_json, tok, prompts, kind, dtype=None):
    import transformers
    cls = transformers.CLIPTextModelWithProjection if kind == "clip_sd3" else transformers.CLIPTextModel
    shards = sorted(f for f in os.listdir(model_dir) if f.startswith("pytorch_model-") and f.endswith(".safetensors"))
    if shards and not os.path.exists(os.path.join(model_dir, "model.safetensors")):
        # LAION's bigG: safetensors shards under a .bin index.
        cfg = transformers.CLIPTextConfig.from_pretrained(model_dir)
        m = cls(cfg)
        sd = {}
        for f in shards:
            sd.update(load_file(os.path.join(model_dir, f)))
        missing, _ = m.load_state_dict(sd, strict=False)
        assert not missing, missing
        m = m.to(DEV, dtype or torch.float32).eval()
    else:
        m = cls.from_pretrained(model_dir, torch_dtype=dtype or torch.float32).to(DEV).eval()
    eos = m.config.vocab_size - 1 if m.config.eos_token_id == 2 else m.config.eos_token_id
    outs = []
    for p in prompts:
        ids = enc(tok, p, True)
        if len(ids) > 77:
            ids = ids[:77]
            ids[-1] = eos
        if kind == "clip_sd3":
            pad = declared_pad(tokenizer_json, tok)
            pad = eos if pad is None else pad
            ids = ids + [pad] * (77 - len(ids))
            o = m(input_ids=torch.tensor([ids], device=DEV), output_hidden_states=True)
            outs.append(torch.cat([o.hidden_states[-2][0], o.text_embeds], 0).float())
        else:
            o = m(input_ids=torch.tensor([ids], device=DEV))
            outs.append((o.last_hidden_state[0] if kind == "clip_hidden" else o.pooler_output).float())
    return outs


@torch.no_grad()
def ref_open_clip(path, tok, prompts):
    sd = {k: v.to(DEV, torch.float32) for k, v in load_file(path).items() if not k.startswith("visual")}
    layers = len({k.split(".")[2] for k in sd if k.startswith("transformer.resblocks.")})
    width, heads = sd["positional_embedding"].shape[1], 16
    causal = torch.full((77, 77), float("-inf"), device=DEV).triu(1)
    outs = []
    for p in prompts:
        bpe = enc(tok, " ".join(p.split()).lower(), False)[:75]
        ids = [49406] + bpe + [49407]
        ids = ids + [0] * (77 - len(ids))
        x = sd["token_embedding.weight"][torch.tensor(ids, device=DEV)] + sd["positional_embedding"]
        for i in range(layers):
            g = lambda n: sd[f"transformer.resblocks.{i}.{n}"]
            y = F.layer_norm(x, (width,), g("ln_1.weight"), g("ln_1.bias"))
            q, k, v = F.linear(y, g("attn.in_proj_weight"), g("attn.in_proj_bias")).chunk(3, -1)
            sh = lambda t: t.view(77, heads, -1).transpose(0, 1)
            a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), attn_mask=causal)
            x = x + F.linear(a.transpose(0, 1).reshape(77, width), g("attn.out_proj.weight"), g("attn.out_proj.bias"))
            y = F.layer_norm(x, (width,), g("ln_2.weight"), g("ln_2.bias"))
            y = F.linear(y, g("mlp.c_fc.weight"), g("mlp.c_fc.bias"))
            y = y * torch.sigmoid(1.702 * y)
            x = x + F.linear(y, g("mlp.c_proj.weight"), g("mlp.c_proj.bias"))
        x = F.layer_norm(x, (width,), sd["ln_final.weight"], sd["ln_final.bias"])
        outs.append(F.normalize(x, dim=-1))
    return outs


BAND = ("umt5", "gemma3", "qwen3vl_h3", "gemma4", "lingbot", "qwen25", "zimage", "flux2_qwen", "flux2_mistral",
        "sana", "h3_8b", "clip_hidden", "clip_pooled", "clip_sd3")


def reference(ref, model, tok_path, prompts, dtype=None):
    tok = Tokenizer.from_file(tok_path) if tok_path else None
    if ref in ("gemma3", "qwen3vl_h3", "gemma4", "lingbot", "qwen25", "zimage", "flux2_qwen", "flux2_mistral", "sana"):
        return ref_decoder(ref, model, tok, prompts, dtype)
    if ref == "h3_8b":
        return ref_h3_8b(model, tok, prompts, dtype)
    if ref == "umt5":
        return ref_umt5(model, tok, prompts, dtype)
    if ref in ("t5", "byt5", "byt5_glyph"):
        return ref_t5(model, tok, prompts, ref)
    if ref.startswith("clip"):
        return ref_clip(model, tok_path, tok, prompts, ref, dtype)
    if ref == "open_clip":
        return ref_open_clip(model, tok, prompts)
    raise ValueError(ref)


# ----------------------------------------------------------------- compare

def compare(got, ref):
    ref = ref.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(ref) else ref
    got = got.astype(np.float64)
    r = {"rows": got.shape[0], "ref_rows": ref.shape[0], "dim": got.shape[1] if got.ndim == 2 else 0,
         "ref_dim": ref.shape[1] if ref.ndim == 2 else 0}
    if got.shape != ref.shape:
        r["ok"] = False
        return r
    if got.size == 0:
        r.update(ok=True, cos_min=1.0, rel=0.0)
        return r
    num = (got * ref).sum(1)
    den = np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30
    cos = num / den
    rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-30))
    worst = np.argsort(cos)[:3]
    r.update(cos_min=float(cos.min()), cos_mean=float(cos.mean()), rel=rel,
             max_abs=float(np.abs(got - ref).max()), ref_absmax=float(np.abs(ref).max()),
             worst_rows=[[int(i), round(float(cos[i]), 4)] for i in worst])
    r["ok"] = bool(r["cos_min"] > 0.995 and rel < 0.05)
    return r


def judge(c, band):
    """Within the bf16 band: no worse than 2x a bf16 run of the reference."""
    if band is None or "rel" not in band or "rel" not in c:
        return c["ok"]
    c["band_rel"], c["band_cos_min"] = band["rel"], band["cos_min"]
    within = c["rel"] <= max(2 * band["rel"], 0.02) and (1 - c["cos_min"]) <= max(2 * (1 - band["cos_min"]), 5e-3)
    c["ok_band"] = bool(within)
    return c["ok"] or within


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--roots", default="/w,/hf")
    ap.add_argument("--out", default="parity.jsonl")
    ap.add_argument("--logs", default="parity-logs")
    ap.add_argument("ids", nargs="*")
    args = ap.parse_args()
    roots = args.roots.split(",")
    os.makedirs(args.logs, exist_ok=True)
    ids = args.ids or list(SPECS)
    out = open(args.out, "a")
    summary = []
    for eid in ids:
        kind, mrel, trel, ref = SPECS[eid]
        print(f"== {eid}", flush=True)
        row = {"id": eid}
        try:
            model, tok = find(roots, mrel), find(roots, trel)
            with open(os.path.join(args.logs, eid.replace("@", "_") + ".log"), "w") as log:
                single, batched, load_s, times = run_server(args, eid, kind, model, tok, log)
            row.update(load_s=round(load_s, 1), encode_s=[round(t, 3) for t in times])
            torch.cuda.empty_cache()
            t = time.time()
            refs = reference(ref, model, tok, PROMPTS)
            row["ref_s"] = round(time.time() - t, 1)
            refs = [r.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(r) else r for r in refs]
            bands = [None] * len(refs)
            if ref in BAND and os.environ.get("PARITY_BAND", "1") == "1":
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                b16 = reference(ref, model, tok, PROMPTS, torch.bfloat16)
                bands = [compare(b.detach().cpu().numpy().astype(np.float32), r) for b, r in zip(b16, refs)]
                del b16
            res = []
            for i, (g1, g2, r) in enumerate(zip(single, batched, refs)):
                if bands[i] is not None:
                    print(f"   p{i} bf16-ref rel={bands[i].get('rel', -1):.4g} cos_min={bands[i].get('cos_min', -1):.4g} worst={bands[i].get('worst_rows')}", flush=True)
                for mode, g in (("single", g1), ("batched", g2)):
                    c = compare(g, r)
                    c["ok"] = judge(c, bands[i])
                    c.update(id=eid, prompt=i, mode=mode)
                    ntap = {"gemma3": 49, "gemma4": 49, "flux2_qwen": 3, "flux2_mistral": 3}.get(ref)
                    if ntap and g.shape == r.shape and g.size:
                        hdim = g.shape[1] // ntap
                        c["tap_rel"] = [round(float(np.linalg.norm(g[:, t*hdim:(t+1)*hdim] - r[:, t*hdim:(t+1)*hdim]) /
                                                 (np.linalg.norm(r[:, t*hdim:(t+1)*hdim]) + 1e-30)), 4) for t in range(ntap)]
                    out.write(json.dumps(c) + "\n")
                    res.append(c)
                    print(f"   p{i} {mode:7s} " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in c.items() if k not in ("id", "prompt", "mode", "tap_rel")), flush=True)
                    if "tap_rel" in c and mode == "single":
                        print(f"      tap rel {c['tap_rel']}", flush=True)
            row["ok"] = all(c["ok"] for c in res)
            row["worst_cos"] = min(c.get("cos_min", -1) for c in res)
            row["worst_rel"] = max(c.get("rel", 9) for c in res)
        except Exception as e:  # keep going: one failure must not hide the rest
            import traceback
            traceback.print_exc()
            row.update(ok=False, error=f"{type(e).__name__}: {e}"[:500])
        out.write(json.dumps({"summary": row}) + "\n")
        out.flush()
        summary.append(row)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    print("\nid | ok | worst cos | worst rel | load s | note")
    for r in summary:
        print(f"{r['id']} | {r['ok']} | {r.get('worst_cos', '-')} | {r.get('worst_rel', '-')} | {r.get('load_s', '-')} | {r.get('error', '')}")


if __name__ == "__main__":
    main()
