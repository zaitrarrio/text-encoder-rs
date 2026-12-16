# 2026-12-16: parity of every encoder on an RTX PRO 6000 Server Edition

RunPod secure cloud, pod `ii5rvv8assxw3h`. NVIDIA RTX PRO 6000 Blackwell Server Edition
(sm_120, 600 W), driver 595.112.07. Kernels NVRTC-compiled for sm_120 at start (no cubin).
The server is the `--features cuda` release build (`CUDARC_CUDA_VERSION=12080`) with bf16
weights and activations, fp32 output. The reference is torch 2.11.0+cu128,
transformers 5.27.1 and tokenizers 0.23.3, run in f32 on the GPU unless noted.
Harness: `tools/parity/parity.py`. Raw rows: `parity.jsonl`.

## Method

There are three prompts: a short one, a medium one, and a long one (150+ tokens). Each is
run two ways: `single` posts it alone, and `batched` posts all three concurrently under
another tenant, so the server batches them. The server's rows are compared with the
reference's rows of the same contract (template, crop, taps, padding):

- `rel`: ‖a − b‖ / ‖b‖ over the whole matrix.
- `cos_min`: the worst row cosine.

An encoder passes in one of two ways:

- **Strict**: `cos_min > 0.995` and `rel < 0.05`.
- **Within the bf16 band**: the reference itself is re-run in bf16. The server may then
  sit up to 2× the bf16 reference's own distance from the f32 reference (`rel`), and up to
  2× its own `1 − cos_min`. The floors are 0.02 and 5e-3.

Deep decoders have a few rows with massive activations, so a bf16 run of the
*reference* moves those rows as far as the server does. For Mistral-24B the f32 reference
ran on the host (`PARITY_REF_DEVICE=cpu PARITY_REF_F32=1`).

## The bug it found

On the first run every CUDA encoder came out wrong (row cosines ~0.1), the older umt5 /
t5 / qwen3-vl / gemma4 presets included. `examples/op_check.rs` runs every `Backend` op on
the CPU and CUDA backends at 3e-2. It passed every op except all 12 attention cases.

The cause was `transpose_ctx`. It read the P·V output as `[hd, seq]`, but the GEMM writes
it `[seq, hd]` per (batch, head). After the fix op_check passes every case (attention
worst rel 5.0e-3).

Three model fixes came out of the same run:

- The recovered H3 8B tower has no `model.norm`, so its last tap is the raw residual.
- T5 configs without `feed_forward_proj` are ReLU.
- The HunyuanVideo 1.5 text tower has no key prefix.
- Separately, CLIP's legacy `eos_token_id: 2` means the last id.

## Results (CUDA, bf16)

`band` is the bf16 reference's own worst `rel` / `cos_min` against f32.

| encoder | worst rel | worst cos_min | band | verdict |
|---|---|---|---|---|
| `clip-l@v1` | 0.0162 | 0.9994 | - | strict |
| `clip-l-pooled@v1` | 0.0169 | 0.9999 | - | strict |
| `clip-l-sd3@v1` | 0.0035 | 0.9994 | - | strict |
| `clip-g-sd3@v1` | 0.0939 | 0.8054 | 0.046 / 0.967 | 3/6 outside the band; CPU backend 1.3e-5 |
| `openclip-h14@v1` | 0.0157 | 0.9992 | - | strict |
| `t5-base@v1` | 0.0097 | 0.9999 | - | strict |
| `byt5-small@v1` | 0.0098 | 0.9999 | - | strict |
| `byt5-small-glyph@v1` | 0.0070 | 1.0000 | - | strict |
| `gemma-3-12b@v1` | 0.0103 | 0.9976 | - | strict |
| `gemma-4@v1` | 0.0059 | 0.9998 | - | strict |
| `gemma-2-2b-sana@v1` | 0.0182 | 0.9920 | 0.025 / 0.976 | band |
| `qwen3-vl-4b-lingbot@v1` | 0.0711 | 0.7184 | 0.078 / 0.716 | band |
| `qwen3-vl-8b-h3@v1` | 0.0261 | 0.9701 | 0.024 / 0.976 | band |
| `qwen3-vl-32b@v1` | 0.0091 | 0.9869 | not run | rel strict, one row at 0.987 |
| `qwen3-4b-zimage@v1` | 0.0445 | 0.9679 | 0.041 / 0.974 | band |
| `qwen3-4b-flux2@v1` | 0.0158 | 0.6804 | 0.017 / 0.687 | band |
| `qwen3-8b-flux2@v1` | 0.0091 | 0.9501 | 0.010 / 0.868 | band except one padded row (0.950) in one mode |
| `mistral3-24b-flux2@v1` | 0.1059 | 0.8309 | 0.077 / 0.842 | band (f32 host reference) |
| `qwen2.5-vl-7b-kandinsky5@v1` | 0.2415 | 0.5996 | 0.289 / 0.708 | band |
| `qwen2.5-vl-7b-hunyuan15@v1` | 0.3804 | 0.5452 | 0.288 / 0.664 | band |
| `umt5-xxl@v1` | 0.0412 | 0.9571 | 0.050 / 0.975 | band except one row in one mode; CPU backend 3.0e-5 |
| `t5-xxl@v1` | 0.0599 | 0.8121 | 0.040 / 0.859 | band except one row in one mode; CPU backend 4.9e-5 |

### Control: the f32 CPU backend

The same server binary was run with `BACKEND=cpu` against the same references. It
separates a model bug from bf16 rounding:

| encoder | worst rel | worst cos_min |
|---|---|---|
| `clip-g-sd3@v1` | 1.3e-5 | 1.0000 |
| `t5-xxl@v1` | 4.9e-5 | 0.9999994 |
| `umt5-xxl@v1` | 3.0e-5 | 1.0000 |
| `clip-l@v1` (first run) | 2.7e-6 | 1.0000 |

So the model code of the encoders outside the band is right. What remains on CUDA is
bf16 activations through deep stacks, where a few rows carry large values: bigG's padded
rows reach 119, and T5's rows are the classic bf16-sensitive ones. Batched and single runs
differ in GEMM shapes and so in rounding.

## Not settled

- The Qwen2.5-VL towers (Kandinsky 5, HunyuanVideo 1.5) sit inside a wide band: their
  bf16 reference is itself rel 0.29 from f32. That is consistent with precision, but it
  is a weak check. A CPU-backend control was not run for them, nor for Mistral, Lingbot
  or Qwen3-VL-32B.
- If those rows matter downstream, the next step is f32 accumulation / residual on the
  CUDA path (for example a residual stream kept in f32), not a model change.
- Not run:
  - SD3's own CLIP / T5. They are gated, so openai CLIP-L, LAION bigG and LTX-Video's
    T5-XXL stood in.
  - T5-11B (`t5-11b@v1`). It ships only fp32 `.bin` files (45 GB).

Cost: about 1 h 10 min of the pod, ~$2.9.
