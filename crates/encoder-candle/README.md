# encoder-candle

UMT5/T5 text encoder backend on [candle](https://github.com/huggingface/candle):
NVIDIA CUDA in production (RunPod/Vast), CPU/Metal for development. Implements
`encoder_core::Encoder`, so the service's single-flight micro-batcher and Redis
cache sit in front of it unchanged.

The forward pass is hand-rolled following the fastwan-text CPU encoder's math
(verified there against HF `UMT5EncoderModel`):

- per-layer relative-position bias (every UMT5 layer has its own, unlike T5)
- **no** `1/√d_kv` attention scaling (T5 convention)
- gated FFN: `wo(gelu_tanh(wi_0·x) ⊙ wi_1·x)`
- RMS norm with f32 internal accumulation
- batched forward pads to the batch max length and masks padded keys with
  additive `-inf`, so padding does not change real-token outputs (tested);
  outputs are trimmed per sequence

## Usage

```rust
use encoder_candle::{CandleEncoder, DeviceKind, Umt5Config};
use std::path::Path;

let cfg = Umt5Config::from_hf_json(&std::fs::read_to_string("text_encoder/config.json")?)?;
let enc = CandleEncoder::open(
    "umt5-xxl@v1",
    Path::new("tokenizer.json"),
    Path::new("text_encoder/"),          // file or dir of *.safetensors shards
    cfg,
    DeviceKind::parse("cuda:0")?,
    true,                                 // bf16
)?;
```

Features: `cuda` and `metal` are opt-in cargo features
(`--features encoder-candle/cuda`). Requesting `cuda`/`metal` from a build
without the feature is a clear error, not a panic.

## Expected weight layout

HF `UMT5EncoderModel` safetensors, e.g. a Wan checkpoint's `text_encoder/`
directory or `google/umt5-xxl` shards (`model-00001-of-00003.safetensors`, …).
Tensor names:

```
shared.weight                        (or encoder.embed_tokens.weight)
encoder.block.{l}.layer.0.layer_norm.weight
encoder.block.{l}.layer.0.SelfAttention.{q,k,v,o}.weight
encoder.block.{l}.layer.0.SelfAttention.relative_attention_bias.weight
encoder.block.{l}.layer.1.layer_norm.weight
encoder.block.{l}.layer.1.DenseReluDense.{wi_0,wi_1,wo}.weight
encoder.final_layer_norm.weight
```

Shapes are checked at load against the config, so a wrong checkpoint fails at
startup, not mid-request.

## Dtype guidance

- **bf16 on CUDA** (`dtype_bf16 = true`): production. Weights ~11 GB for
  UMT5-XXL, resident on the encoder GPU; that residency is the point of the
  dedicated encoder box.
- **f32 on CPU** (`dtype_bf16 = false`): parity reference against the
  fastwan-text encoder, which computes in f32.

## Honest status

- ✅ Compiles on CPU; tiny-config tests pass (bucket values vs transformers,
  padding invariance, determinism, config parsing, device parsing).
- ❌ **CUDA not verified** — no GPU/nvcc on the dev VM; the `cuda` feature has
  never been compiled here.
- ❌ **Real UMT5-XXL weights not verified** — no checkpoint run through this
  crate yet.
- Required before production trust: on a GPU box, encode a set of prompts
  with this crate (bf16 CUDA and f32 CPU) and with fastwan-text, and check
  cosine similarity / max-abs-diff per token. That parity gate is the same
  one fastwan-text itself passed against HF.
