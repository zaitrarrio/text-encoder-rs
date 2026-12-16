# encoder-cuda

Text-encoder backends with **no candle**: a pure-Rust CPU reference and an
own cudarc 0.17 CUDA backend — same cudarc version and approach as the
fastvideo models (dynamic-loading, cuBLAS bf16 GEMMs with f32 compute,
NVRTC kernels, weights resident on device, CUDA 13.4).

Families (one generic forward each over a `Backend` trait):

- **UMT5-XXL / T5 v1.1 XXL** (Wan, LTX-1): per-layer relative bias for
  UMT5, layer-0-only for T5, no attention scaling, gated GELU-tanh.
- **Qwen3-VL-32B text-only** (H3): causal GQA, q/k RMS norm, RoPE
  theta 5e6, SwiGLU, first 50 layers, no final norm.
- **Gemma 4** (LTX-2.5): sliding/full layers, k_eq_v, proportional
  RoPE, post-norms, layer_scalar, weightless v-norm, attention scale 1,
  49 stacked states token-major, last state final-normed.

**Exclusion: no Metal backend.** The previous candle crate provided one;
dropping candle drops Metal. CPU and CUDA only — `DEVICE=metal` errors
naming the exclusion.

## Usage

```rust
let enc = encoder_cuda::open_umt5(
    "umt5-xxl/wan@v1", tokenizer_path, model_dir,
    encoder_cuda::Umt5Config::xxl(),
    encoder_cuda::DeviceKind::parse("cuda")?,
    true, // dtype_bf16 (CUDA always bf16, CPU always f32)
)?;
```

`open_qwen` / `open_gemma` likewise. Weights are safetensors (single
file or shard directory), shape-checked at load; only the layers a
family uses are materialized (Qwen loads 50 of 64 layers).

## Features

- default: CPU reference only, no cudarc.
- `cuda`: cudarc 0.17.8 dynamic-loading path. Compile-check without a
  GPU/toolkit: `CUDARC_CUDA_VERSION=13000 cargo check --features cuda`.

## Status

CPU tiny-config tests (shapes, determinism, batching invariance, all
four families) verified. **CUDA runtime and real-weight parity are not
yet verified** — no GPU on the dev VM. First GPU run gates on parity
against this crate's CPU reference, then against fastwan-text /
h3-text / ltx-text.
