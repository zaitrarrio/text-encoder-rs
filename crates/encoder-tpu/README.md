# encoder-tpu

GCP Cloud TPU backend for the text-encoder service: runs UMT5-XXL (the Wan
family's text encoder) on a TPU via the **PJRT C API**, so DiT workers on
GPUs never load a text model.

## Architecture

```
tools/export_tpu.py (JAX, export machine)
  HF safetensors ──► artifact/ {model.mlir, manifest.json, weights.bin}
                                  │  fixed batch/seq (XLA is static-shaped)
encoder-tpu (Rust, TPU VM)        ▼
  dlopen libtpu.so ─► GetPjrtApi ─► PJRT_Client_Create
  PJRT_Client_Compile(model.mlir, format="mlir")   once at startup
  weights ─► PJRT_Client_BufferFromHostBuffer      once, device-resident
  encode: pad batch to artifact shape ─► PJRT_LoadedExecutable_Execute
          ─► PJRT_Buffer_ToHostBuffer ─► trim to real token counts
```

- `shim/pjrt_shim.{h,c}` — small C API over PJRT (opaque handle, compile,
  buffer upload/download, execute, destroys, malloc'ed error strings).
  Inputs are marked **non-donatable** on execute so resident weight buffers
  are never aliased away. `build.rs` compiles it with `$CC`/`cc` directly
  (no cc crate); with no C compiler it warns and builds a stub that errors
  at runtime, so `cargo test` passes anywhere.
- `vendor/pjrt_c_api.h` — vendored OpenXLA PJRT C API header,
  Copyright 2022 The OpenXLA Authors, Apache License 2.0 (license text in
  the file header). The shim is written against this header: function
  table via `GetPjrtApi`, `struct_size` on every args struct,
  `PJRT_Program` format `"mlir"`, event await/destroy on transfers and
  execution, `PJRT_Error_Message`/`PJRT_Error_Destroy` on every error.
- `src/artifact.rs` — manifest parsing, batch chunking/padding/trimming as
  pure functions, unit-tested without hardware.
- `src/lib.rs` — `TpuEncoder: encoder_core::Encoder`. Tokenization matches
  the cudarc backend (Wan `prompt_clean`, truncate 512) so embeddings and
  cache keys are identical across backends.

## Artifact format

Produced by `tools/export_tpu.py`:

- `manifest.json` — `{encoder_id, dim, batch, seq, max_tokens, weights:
  [{name, dtype: "bf16"|"f32", shape, file, offset, len}]}`
- `model.mlir` — StableHLO program with signature
  `(token_ids i32[batch,seq], attention_mask i32[batch,seq],
  ...weights in manifest order) -> hidden f32[batch,seq,dim]`
- `weights.bin` — concatenated raw bf16 weight bytes, 8-byte aligned;
  manifest offsets index into it. Weight order: embedding, per-layer
  `[q, k, v, o, rel_bias, ln0, wi_0, wi_1, wo, ln1]`, final layer norm.

Because shapes are static, choose `--batch`/`--seq` at export for the
serving shape (e.g. batch 4, seq 512). Smaller batches than the artifact
are dummy-padded; larger ones chunk. Prompts longer than `seq` truncate.

## Export

On a machine with JAX (TPU or CPU lowering):

```bash
pip install "jax[tpu]" safetensors numpy ml-dtypes
python3 tools/export_tpu.py \
  --weights-dir /path/to/umt5-xxl \
  --out /path/to/artifact --batch 4 --seq 512 --encoder-id umt5-xxl/wan@v1
```

## Run on a TPU VM

TPU VMs ship `libtpu.so` (typically `/lib/libtpu.so`) and expose the device
under `/dev/accel*`; the process needs access to those device nodes (run as
the VM's default user / in a container with `--device` passthrough for
`/dev/accel0` etc.). Plugin path resolution: explicit arg >
`$PJRT_PLUGIN_PATH` > `/lib/libtpu.so`.

```rust
let encoder = encoder_tpu::TpuEncoder::open(
    Path::new("/path/to/artifact"),
    Path::new("/path/to/tokenizer.json"),
    None, // or Some(Path::new("/lib/libtpu.so"))
)?;
```

Startup compiles the StableHLO program (can take minutes for UMT5-XXL;
XLA compilation cache env vars such as `XLA_FLAGS=--xla_cache_dir=...` are
the plugin's business, not this crate's) and uploads ~11 GB of bf16
weights to HBM once. Per-encode cost is then one execution plus small
host transfers (ids/mask in, `[batch,seq,4096]` f32 out).

## Status — honest

- **Compiles + unit tests pass on a plain Linux VM** (manifest parse,
  batch plan/padding/trim, prompt cleaning, bogus-plugin error path, C
  shim compiles warning-free against the vendored header).
- **PJRT runtime path is UNTESTED** — no TPU/libtpu on the dev VM.
  Correctness is by careful adherence to `pjrt_c_api.h`. Known risks to
  check first on hardware:
  1. `PJRT_Client_Compile` with empty `compile_options` — some plugins
     require a serialized `CompileOptionsProto`
     (num_replicas/num_partitions). If compile rejects empty options,
     that is the first fix.
  2. JAX argument order in the exported MLIR vs manifest weight order.
  3. `libtpu.so` path and `/dev/accel*` permissions on the chosen TPU VM
     image.
- **Exporter is UNTESTED** — syntax-checked only (`py_compile`), no JAX
  available here.
- **First hardware gate:** embedding parity vs the cudarc backend (or
  fastwan-text) on a fixed prompt set — cosine similarity per token —
  before serving anything from this backend.
