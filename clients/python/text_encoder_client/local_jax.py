"""Local UMT5 encoder in JAX — runs on a TPU when present, else GPU/CPU.

For DiT workers already sitting on a TPU host (or any host with JAX):
encode locally instead of depending on the encoder service, or use it as
a fallback when the service is unreachable. Same math as the cudarc
backend, tools/export_tpu.py, and fastwan-text (RMS norm, per-layer
relative-position bias, NO 1/sqrt(d) attention scaling, gated GELU-tanh
FFN, bf16 weights with f32 activations), so embeddings land in the same
space and share cache keys with the service.

Optional dependencies (not needed for the plain client):
    pip install "text-encoder-client[tpu]"     # TPU VM: jax[tpu]
    pip install jax safetensors tokenizers numpy   # CPU/GPU JAX

Usage:
    from text_encoder_client import EmbeddingClient
    from text_encoder_client.local_jax import LocalJaxEncoder

    local = LocalJaxEncoder("/models/umt5-xxl")   # HF dir: *.safetensors
                                                  # + tokenizer.json
    client = EmbeddingClient("http://encoder-box:8790",
                             local_encoder=local)          # fallback on error
    client = EmbeddingClient(..., local_encoder=local,
                             local_fallback="prefer_local")  # local first
    emb = local.encode("a red fox", pad_to=512)    # standalone, no service

STATUS: forward verified on CPU JAX with a tiny random-weight config
(padding invariance, determinism, shapes) and the fallback wiring tested
end to end. Real UMT5-XXL weights on TPU hardware are NOT yet verified;
the parity gate is cosine/max-diff vs the cudarc backend on the same
prompt before production trust.
"""

from __future__ import annotations

import json
import math
import os
import threading
from typing import Callable, Optional, Sequence

from .client import Embedding, EncoderError, pack_embedding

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

_SEQ_BUCKETS = (16, 32, 64, 128, 256, 512)
_BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)


def clean_prompt(p: str) -> str:
    """fastwan-text prompt cleaning, identical across backends."""
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                 ("&quot;", '"'), ("&#39;", "'")):
        p = p.replace(a, b)
    return " ".join(p.split())


def _bucket(rel: int, num_buckets: int, max_distance: int) -> int:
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


def _weight_names(cfg: dict) -> list:
    names = ["shared.weight"]  # resolved against encoder.embed_tokens.weight
    for layer in range(cfg["num_layers"]):
        p = f"encoder.block.{layer}"
        names += [
            f"{p}.layer.0.SelfAttention.q.weight",
            f"{p}.layer.0.SelfAttention.k.weight",
            f"{p}.layer.0.SelfAttention.v.weight",
            f"{p}.layer.0.SelfAttention.o.weight",
            f"{p}.layer.0.SelfAttention.relative_attention_bias.weight",
            f"{p}.layer.0.layer_norm.weight",
            f"{p}.layer.1.DenseReluDense.wi_0.weight",
            f"{p}.layer.1.DenseReluDense.wi_1.weight",
            f"{p}.layer.1.DenseReluDense.wo.weight",
            f"{p}.layer.1.layer_norm.weight",
        ]
    names.append("encoder.final_layer_norm.weight")
    return names


def _load_config(weights_dir: str) -> dict:
    cfg = dict(DEFAULT_CFG)
    path = os.path.join(weights_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        for key in cfg:
            if key in raw:
                cfg[key] = raw[key]
    return cfg


def _load_safetensors(weights_dir: str) -> dict:
    from safetensors.numpy import load_file

    if os.path.isfile(weights_dir):
        files = [weights_dir]
    else:
        files = sorted(
            os.path.join(weights_dir, f)
            for f in os.listdir(weights_dir)
            if f.endswith(".safetensors")
        )
    if not files:
        raise EncoderError(f"no .safetensors found in {weights_dir}")
    tensors = {}
    for path in files:
        tensors.update(load_file(path))
    return tensors


class LocalJaxEncoder:
    """UMT5 encoder running in-process under JAX (TPU/GPU/CPU)."""

    def __init__(
        self,
        weights_dir: str,
        tokenizer_path: Optional[str] = None,
        *,
        encoder_id: str = "umt5-xxl/wan@v1",
        device: Optional[str] = None,  # "tpu" | "gpu" | "cpu" | None=auto
        max_tokens: int = 512,
    ):
        cfg = _load_config(weights_dir)
        tensors = _load_safetensors(weights_dir)
        tok_path = tokenizer_path or os.path.join(weights_dir, "tokenizer.json")
        tokenize = self._make_tokenizer(tok_path)
        self._init(cfg, tensors, tokenize, encoder_id, device, max_tokens)

    @classmethod
    def from_parts(cls, cfg: dict, tensors: dict, tokenize: Callable[[str], list],
                   *, encoder_id: str = "umt5-xxl/wan@v1",
                   device: Optional[str] = None, max_tokens: int = 512):
        """Build from in-memory weights + a tokenize callable (tests/tools)."""
        obj = cls.__new__(cls)
        merged = dict(DEFAULT_CFG)
        merged.update(cfg)
        obj._init(merged, tensors, tokenize, encoder_id, device, max_tokens)
        return obj

    @staticmethod
    def _make_tokenizer(path: str) -> Callable[[str], list]:
        if not os.path.exists(path):
            raise EncoderError(f"tokenizer.json not found at {path}")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(path)
        return lambda prompt: tok.encode(clean_prompt(prompt), add_special_tokens=True).ids

    def _init(self, cfg, tensors, tokenize, encoder_id, device, max_tokens):
        try:
            import jax
            import jax.numpy as jnp
            import numpy as np
        except ImportError as e:
            raise EncoderError(
                "local JAX encoder needs jax + numpy: "
                'pip install "text-encoder-client[tpu]" (TPU) or pip install jax'
            ) from e
        self._jax, self._jnp, self._np = jax, jnp, np
        self.cfg = cfg
        self.encoder_id = encoder_id
        self.dim = cfg["d_model"]
        self.max_tokens = max_tokens
        self._tokenize = tokenize
        self._lock = threading.Lock()
        self._compiled: dict = {}
        self._buckets: dict = {}

        self.device = self._pick_device(device)
        names = _weight_names(cfg)
        if names[0] not in tensors and "encoder.embed_tokens.weight" in tensors:
            names[0] = "encoder.embed_tokens.weight"
        missing = [n for n in names if n not in tensors]
        if missing:
            raise EncoderError(
                f"checkpoint missing {len(missing)} tensors, first: {missing[0]}")
        # bf16 on device; activations f32 (parity with CPU-reference/fastwan).
        self._weights = tuple(
            jax.device_put(jnp.asarray(tensors[n]).astype(jnp.bfloat16), self.device)
            for n in names
        )

    def _pick_device(self, device: Optional[str]):
        jax = self._jax
        if device:
            devs = jax.devices(device)
            if not devs:
                raise EncoderError(f"no JAX {device} device available")
            return devs[0]
        for kind in ("tpu", "gpu", "cpu"):
            try:
                devs = jax.devices(kind)
            except RuntimeError:
                devs = []
            if devs:
                return devs[0]
        raise EncoderError("no JAX devices available")

    @property
    def device_kind(self) -> str:
        return self.device.platform  # "tpu" | "gpu" | "cpu"

    # -- forward ---------------------------------------------------------
    def _bucket_matrix(self, seq: int):
        if seq not in self._buckets:
            np, jnp = self._np, self._jnp
            nb = self.cfg["relative_attention_num_buckets"]
            md = self.cfg["relative_attention_max_distance"]
            m = np.zeros((seq, seq), dtype=np.int32)
            for i in range(seq):
                for j in range(seq):
                    m[i, j] = _bucket(j - i, nb, md)
            self._buckets[seq] = jnp.asarray(m)
        return self._buckets[seq]

    def _forward_fn(self, seq: int):
        """JIT-compiled forward for one padded seq length (batch bucketed
        by the caller, so compilations stay bounded)."""
        if seq in self._compiled:
            return self._compiled[seq]
        jax, jnp, cfg = self._jax, self._jnp, self.cfg
        d, heads, d_kv = cfg["d_model"], cfg["num_heads"], cfg["d_kv"]
        inner, eps = heads * d_kv, cfg["layer_norm_epsilon"]
        buckets = self._bucket_matrix(seq)
        weights = self._weights

        def rms_norm(h, w):
            var = jnp.mean(h * h, axis=-1, keepdims=True)
            return h * jax.lax.rsqrt(var + eps) * w.astype(jnp.float32)

        def linear(x, w):
            return x @ w.astype(jnp.float32).T

        def forward(token_ids, attention_mask):
            it = iter(weights)
            embedding = next(it)
            h = embedding[token_ids].astype(jnp.float32)
            mask_bias = (1.0 - attention_mask.astype(jnp.float32))[:, None, None, :] * -1e9
            for _ in range(cfg["num_layers"]):
                q_w, k_w, v_w, o_w, rel_bias, ln0 = (next(it) for _ in range(6))
                wi_0, wi_1, wo, ln1 = (next(it) for _ in range(4))
                x = rms_norm(h, ln0)
                batch = token_ids.shape[0]
                q = linear(x, q_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
                k = linear(x, k_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
                v = linear(x, v_w).reshape(batch, seq, heads, d_kv).transpose(0, 2, 1, 3)
                scores = jnp.einsum("bhqd,bhkd->bhqk", q, k)  # no 1/sqrt(d_kv)
                bias = rel_bias.astype(jnp.float32)[buckets].transpose(2, 0, 1)
                scores = scores + bias[None] + mask_bias
                attn = jax.nn.softmax(scores, axis=-1)
                ctx = jnp.einsum("bhqk,bhkd->bqhd", attn, v).reshape(batch, seq, inner)
                h = h + linear(ctx, o_w)
                x = rms_norm(h, ln1)
                gated = jax.nn.gelu(linear(x, wi_0), approximate=True) * linear(x, wi_1)
                h = h + linear(gated, wo)
            return rms_norm(h, next(it))

        compiled = jax.jit(forward)
        self._compiled[seq] = compiled
        return compiled

    def encode_batch(self, prompts: Sequence[str],
                     pad_to: Optional[int] = None) -> list:
        np = self._np
        tokenized = []
        for prompt in prompts:
            ids = list(self._tokenize(prompt))[: self.max_tokens]
            if not ids:
                raise EncoderError("prompt tokenized to zero tokens")
            tokenized.append(ids)
        seq_real = max(len(t) for t in tokenized)
        seq = next((b for b in _SEQ_BUCKETS if b >= seq_real), self.max_tokens)
        batch_real = len(tokenized)
        batch = next((b for b in _BATCH_BUCKETS if b >= batch_real), batch_real)

        token_ids = np.zeros((batch, seq), dtype=np.int32)
        mask = np.zeros((batch, seq), dtype=np.int32)
        for i, ids in enumerate(tokenized):
            token_ids[i, : len(ids)] = ids
            mask[i, : len(ids)] = 1
        with self._lock:
            out = self._forward_fn(seq)(
                self._jax.device_put(token_ids, self.device),
                self._jax.device_put(mask, self.device),
            )
            hidden = np.asarray(out)  # [batch, seq, dim] f32, blocks until ready

        results = []
        for i, ids in enumerate(tokenized):
            rows = hidden[i, : len(ids)].copy()
            tokens = len(ids)
            if pad_to is not None and tokens < pad_to:
                padded = np.zeros((pad_to, self.dim), dtype=np.float32)
                padded[:tokens] = rows
                rows, tokens = padded, pad_to
            results.append(Embedding(tokens=tokens, dim=self.dim, data=rows,
                                     source="local-jax"))
        return results

    def encode(self, prompt: str, pad_to: Optional[int] = None) -> Embedding:
        return self.encode_batch([prompt], pad_to=pad_to)[0]

    def encode_to_blob(self, prompt: str) -> bytes:
        """Trimmed bf16 wire blob, for cache write-through."""
        emb = self.encode(prompt)
        return pack_embedding(emb.tokens, emb.dim, emb.data, dtype="bf16")
