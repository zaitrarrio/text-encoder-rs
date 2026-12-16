#!/usr/bin/env python3
"""Export a UMT5 encoder to a StableHLO artifact for encoder-tpu (PJRT).

Builds the UMT5 encoder forward in JAX (math matching fastwan-text's
umt5.rs: RMS norm, relative-position-bias attention with NO 1/sqrt(d)
scaling and a per-layer bias table, gated GELU-tanh FFN), AOT-lowers it
with fixed batch/seq, extracts StableHLO MLIR text, and writes an artifact
dir the Rust crate can open:

    <out>/model.mlir     program: (token_ids i32[B,S], mask i32[B,S],
                                  ...weights in manifest order)
                                  -> hidden f32[B,S,dim]
    <out>/manifest.json  {encoder_id, dim, batch, seq, max_tokens, weights}
    <out>/weights.bin    concatenated bf16 weight bytes (8-byte aligned)

Weight order is deterministic: embedding, then per layer
[q, k, v, o, rel_bias, ln0, wi_0, wi_1, wo, ln1], then final layer norm.
Weights are program *arguments*, not closed-over constants, so they stay
inputs in that order and the Rust side uploads them once as device buffers.
Verify the emitted MLIR main signature argument order on first use: if a
future JAX version reorders/deduplicates arguments, the manifest order and
the program will disagree and outputs will be garbage (the parity check
against CPU-reference/fastwan embeddings is the gate that catches this).

STATUS: UNTESTED. Written without JAX/TPU available; syntax-checked only
(python3 -m py_compile). First run should be on a TPU VM (or CPU JAX for
the lowering step) followed by an embedding parity check vs the cudarc
backend before any production use.

Required packages (export machine only, not the serving path):
    pip install "jax[tpu]" safetensors numpy ml-dtypes
    # or CPU-only lowering: pip install jax safetensors numpy ml-dtypes

Usage:
    python3 export_tpu.py --weights-dir /path/to/umt5-xxl \
        --out /path/to/artifact --batch 4 --seq 512 \
        --encoder-id umt5-xxl/wan@v1

--weights-dir is an HF checkpoint dir containing *.safetensors (e.g.
google/umt5-xxl or a Wan text_encoder/ dir) and optionally config.json.
"""

import argparse
import json
import math
import os
import sys

# google/umt5-xxl defaults; overridden by config.json when present.
DEFAULT_CFG = {
    "vocab_size": 256384,
    "d_model": 4096,
    "d_kv": 64,
    "num_heads": 64,
    "d_ff": 10240,
    "num_layers": 24,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "layer_norm_epsilon": 1e-6,
}


def load_config(weights_dir):
    cfg = dict(DEFAULT_CFG)
    path = os.path.join(weights_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        for key in cfg:
            if key in raw:
                cfg[key] = raw[key]
    return cfg


def load_safetensors(weights_dir):
    """All tensors from *.safetensors in the dir, as numpy arrays.

    bf16 tensors come back as ml_dtypes.bfloat16 (safetensors numpy
    framework) or uint16 views depending on versions; both are handled in
    to_bf16_bytes / as_float32.
    """
    from safetensors.numpy import load_file

    tensors = {}
    if os.path.isfile(weights_dir):
        files = [weights_dir]
    else:
        files = sorted(
            os.path.join(weights_dir, f)
            for f in os.listdir(weights_dir)
            if f.endswith(".safetensors")
        )
    if not files:
        raise SystemExit(f"no .safetensors found in {weights_dir}")
    for path in files:
        tensors.update(load_file(path))
    return tensors


def weight_order(tensors, cfg):
    """Deterministic [(manifest_name, hf_name)] in program-argument order."""
    embed = "shared.weight" if "shared.weight" in tensors else "encoder.embed_tokens.weight"
    order = [(embed, embed)]
    for layer in range(cfg["num_layers"]):
        p = f"encoder.block.{layer}"
        order += [
            (f"{p}.layer.0.SelfAttention.q.weight",) * 2,
            (f"{p}.layer.0.SelfAttention.k.weight",) * 2,
            (f"{p}.layer.0.SelfAttention.v.weight",) * 2,
            (f"{p}.layer.0.SelfAttention.o.weight",) * 2,
            (f"{p}.layer.0.SelfAttention.relative_attention_bias.weight",) * 2,
            (f"{p}.layer.0.layer_norm.weight",) * 2,
            (f"{p}.layer.1.DenseReluDense.wi_0.weight",) * 2,
            (f"{p}.layer.1.DenseReluDense.wi_1.weight",) * 2,
            (f"{p}.layer.1.DenseReluDense.wo.weight",) * 2,
            (f"{p}.layer.1.layer_norm.weight",) * 2,
        ]
    order.append(("encoder.final_layer_norm.weight",) * 2)
    missing = [hf for _, hf in order if hf not in tensors]
    if missing:
        raise SystemExit(f"checkpoint is missing {len(missing)} tensors, first: {missing[0]}")
    return order


def bucket(rel, num_buckets, max_distance):
    """HF T5 _relative_position_bucket, bidirectional (encoder). Matches
    fastwan-text umt5.rs `bucket` exactly."""
    nb = num_buckets // 2
    b = nb if rel > 0 else 0
    rp = abs(rel)
    max_exact = nb // 2
    if rp < max_exact:
        b += rp
    else:
        large = max_exact + (
            math.log(rp / max_exact)
            / math.log(max_distance / max_exact)
            * (nb - max_exact)
        )
        b += min(int(large), nb - 1)
    return b


def bucket_matrix(seq, cfg):
    import numpy as np

    m = np.zeros((seq, seq), dtype=np.int32)
    for i in range(seq):
        for j in range(seq):
            m[i, j] = bucket(
                j - i,
                cfg["relative_attention_num_buckets"],
                cfg["relative_attention_max_distance"],
            )
    return m


def make_forward(cfg, buckets_np):
    """Returns forward(token_ids, attention_mask, *weights) -> f32 hidden.

    Weights arrive in weight_order(): embedding, per-layer
    [q,k,v,o,rel_bias,ln0,wi_0,wi_1,wo,ln1], final ln. Activations f32,
    weights bf16 cast to f32 per matmul (fastwan-text parity: f32
    activations over bf16-stored weights).
    """
    import jax
    import jax.numpy as jnp

    d = cfg["d_model"]
    heads = cfg["num_heads"]
    d_kv = cfg["d_kv"]
    inner = heads * d_kv
    eps = cfg["layer_norm_epsilon"]
    buckets = jnp.asarray(buckets_np)  # [seq, seq] constant, baked in

    def rms_norm(h, w):
        var = jnp.mean(h * h, axis=-1, keepdims=True)
        return h * jax.lax.rsqrt(var + eps) * w.astype(jnp.float32)

    def linear(x, w):
        # w: [rows, cols] as stored; y = x @ w.T
        return x @ w.astype(jnp.float32).T

    def forward(token_ids, attention_mask, *weights):
        it = iter(weights)
        embedding = next(it)
        h = embedding[token_ids].astype(jnp.float32)  # [B,S,d]
        # Additive key-padding mask: [B,1,1,S]. -1e9 (not -inf) keeps
        # all-masked dummy rows finite under softmax; they are trimmed.
        mask_bias = (1.0 - attention_mask.astype(jnp.float32))[:, None, None, :] * -1e9
        for _ in range(cfg["num_layers"]):
            q_w, k_w, v_w, o_w, rel_bias, ln0 = (next(it) for _ in range(6))
            wi_0, wi_1, wo, ln1 = (next(it) for _ in range(4))

            x = rms_norm(h, ln0)
            batch, seq = token_ids.shape
            q = linear(x, q_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
            k = linear(x, k_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
            v = linear(x, v_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
            # No 1/sqrt(d_kv) scaling in T5/UMT5.
            scores = jnp.einsum("bhqd,bhkd->bhqk", q, k)
            # rel_bias: [buckets, heads] -> [heads, seq, seq]
            bias = rel_bias.astype(jnp.float32)[buckets].transpose(2, 0, 1)
            scores = scores + bias[None, :, :, :] + mask_bias
            attn = jax.nn.softmax(scores, axis=-1)
            ctx = jnp.einsum("bhqk,bhkd->bqhd", attn, v).reshape(batch, seq, inner)
            h = h + linear(ctx, o_w)

            x = rms_norm(h, ln1)
            gated = jax.nn.gelu(linear(x, wi_0), approximate=True) * linear(x, wi_1)
            h = h + linear(gated, wo)
        final_ln = next(it)
        return rms_norm(h, final_ln)

    return forward


def to_bf16_bytes(arr):
    """Raw little-endian bf16 bytes for a numpy array of any float dtype."""
    import numpy as np

    if arr.dtype == np.uint16:
        # Already bf16 bits (safetensors fallback view).
        return arr.astype("<u2").tobytes()
    if str(arr.dtype) == "bfloat16":  # ml_dtypes
        return arr.view(np.uint16).astype("<u2").tobytes()
    f32 = arr.astype(np.float32)
    bits = f32.view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)  # round-to-nearest-even
    return (rounded >> 16).astype("<u2").tobytes()


def export(args):
    import jax
    import jax.numpy as jnp
    import numpy as np

    cfg = load_config(args.weights_dir)
    tensors = load_safetensors(args.weights_dir)
    order = weight_order(tensors, cfg)
    print(f"config: d_model={cfg['d_model']} layers={cfg['num_layers']} "
          f"heads={cfg['num_heads']} d_ff={cfg['d_ff']}")
    print(f"weights: {len(order)} tensors in deterministic order")

    # JAX weight args as bf16 arrays with the stored shapes.
    weight_arrays = []
    for _, hf_name in order:
        arr = tensors[hf_name]
        if str(arr.dtype) == "bfloat16":
            weight_arrays.append(jnp.asarray(arr))
        elif arr.dtype == np.uint16:
            import ml_dtypes

            weight_arrays.append(jnp.asarray(arr.view(ml_dtypes.bfloat16)))
        else:
            weight_arrays.append(jnp.asarray(arr.astype(np.float32)).astype(jnp.bfloat16))

    buckets = bucket_matrix(args.seq, cfg)
    forward = make_forward(cfg, buckets)
    ids_spec = jax.ShapeDtypeStruct((args.batch, args.seq), jnp.int32)
    mask_spec = jax.ShapeDtypeStruct((args.batch, args.seq), jnp.int32)
    weight_specs = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in weight_arrays]

    print(f"lowering batch={args.batch} seq={args.seq} ...")
    lowered = jax.jit(forward).lower(ids_spec, mask_spec, *weight_specs)
    try:
        mlir_text = str(lowered.compiler_ir(dialect="stablehlo"))
    except Exception:
        # Older/newer JAX: as_text() may already be StableHLO.
        mlir_text = lowered.as_text()
    if "stablehlo" not in mlir_text and "mhlo" not in mlir_text:
        print("WARNING: lowered IR does not look like StableHLO; "
              "check jax version / compiler_ir dialect", file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)
    manifest_weights = []
    offset = 0
    with open(os.path.join(args.out, "weights.bin"), "wb") as wf:
        for manifest_name, hf_name in order:
            arr = tensors[hf_name]
            data = to_bf16_bytes(arr)
            pad = (-offset) % 8
            if pad:
                wf.write(b"\x00" * pad)
                offset += pad
            wf.write(data)
            manifest_weights.append({
                "name": manifest_name,
                "dtype": "bf16",
                "shape": list(arr.shape),
                "file": "weights.bin",
                "offset": offset,
                "len": len(data),
            })
            offset += len(data)

    manifest = {
        "encoder_id": args.encoder_id,
        "dim": cfg["d_model"],
        "batch": args.batch,
        "seq": args.seq,
        "max_tokens": args.seq,
        "weights": manifest_weights,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.out, "model.mlir"), "w") as f:
        f.write(mlir_text)
    print(f"wrote artifact to {args.out}: model.mlir ({len(mlir_text)} bytes), "
          f"weights.bin ({offset} bytes), manifest.json "
          f"({len(manifest_weights)} weights)")
    print("NEXT GATE: parity-check embeddings vs the CPU reference/fastwan on TPU "
          "hardware before trusting this artifact.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights-dir", required=True,
                    help="HF checkpoint dir with *.safetensors (+ config.json)")
    ap.add_argument("--out", required=True, help="artifact output dir")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--encoder-id", default="umt5-xxl/wan@v1")
    args = ap.parse_args()
    export(args)


if __name__ == "__main__":
    main()
