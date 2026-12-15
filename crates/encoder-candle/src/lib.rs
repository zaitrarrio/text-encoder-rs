//! UMT5/T5 text encoder backend on [candle](https://github.com/huggingface/candle):
//! NVIDIA CUDA in production, CPU/Metal for development.
//!
//! Hand-rolled following the math of the fastwan-text CPU encoder (itself
//! verified against HF `UMT5EncoderModel`):
//!
//! ```text
//! per layer (every UMT5 layer has its own relative-position bias):
//!   x  = rms(h)·w0;  h += o( softmax(q·kᵀ + bias[bucket(j − i)] + mask) · v )
//!                    -- note: NO 1/√d_kv attention scaling, as in T5
//!   x  = rms(h)·w1;  h += wo( gelu_tanh(wi_0·x) ⊙ wi_1·x )
//! final RMS norm
//! ```
//!
//! Batched forward pads to the batch's max length and masks padded keys
//! with an additive `-inf`, so padding does not change real-token outputs
//! (tested). Outputs are trimmed per sequence to their real token counts.
//!
//! Status: CPU build + tiny-config tests verified. CUDA and real
//! UMT5-XXL weights are NOT yet verified (no GPU on the dev VM); a parity
//! gate against the fastwan-text CPU encoder is required before trusting
//! this on a GPU box. See the crate README.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

mod decoder;
pub mod gemma;
pub mod qwen;

pub use gemma::{GemmaConfig, GemmaEncoder};
pub use qwen::{QwenConfig, QwenEncoder};

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use encoder_core::{Embedding, Encoder, Error, Result};

/// Prompt token cap, matching the Wan pipeline's text length.
pub const MAX_TOKENS: usize = 512;

fn msg<E: std::fmt::Display>(ctx: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Msg(format!("{ctx}: {e}"))
}

/// Where the encoder runs. `cuda` / `metal` require the matching cargo
/// feature; requesting one without it is a clear error, not a panic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Cuda(usize),
    Metal(usize),
}

impl DeviceKind {
    /// Accepts "cpu", "cuda", "cuda:N", "metal", "metal:N".
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        let (kind, ordinal) = match s.split_once(':') {
            Some((k, n)) => (
                k,
                n.parse::<usize>()
                    .map_err(|_| Error::Msg(format!("bad device ordinal in {s:?}")))?,
            ),
            None => (s.as_str(), 0),
        };
        match kind {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(ordinal)),
            "metal" => Ok(Self::Metal(ordinal)),
            _ => Err(Error::Msg(format!(
                "unknown device {s:?} (want cpu, cuda[:N], metal[:N])"
            ))),
        }
    }

    pub fn to_device(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(n) => {
                #[cfg(feature = "cuda")]
                {
                    Device::new_cuda(n).map_err(msg("cuda device"))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = n;
                    Err(Error::Msg(
                        "cuda requested but encoder-candle was built without the `cuda` feature"
                            .into(),
                    ))
                }
            }
            Self::Metal(n) => {
                #[cfg(feature = "metal")]
                {
                    Device::new_metal(n).map_err(msg("metal device"))
                }
                #[cfg(not(feature = "metal"))]
                {
                    let _ = n;
                    Err(Error::Msg(
                        "metal requested but encoder-candle was built without the `metal` feature"
                            .into(),
                    ))
                }
            }
        }
    }
}

/// Encoder family. UMT5 (Wan) has a relative-position bias table in
/// every layer; plain T5 v1.1 (LTX) has it only in layer 0 and reuses
/// that bias in all layers (HF T5 semantics). Both use gated GELU FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderKind {
    Umt5,
    T5,
}

/// UMT5/T5 architecture parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Umt5Config {
    pub kind: EncoderKind,
    pub vocab: usize,
    pub d_model: usize,
    pub d_kv: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub buckets: usize,
    pub max_distance: usize,
    pub eps: f32,
}

impl Umt5Config {
    /// `google/umt5-xxl`, the encoder of every Wan 2.1 / 2.2 checkpoint.
    pub fn xxl() -> Self {
        Self {
            kind: EncoderKind::Umt5,
            vocab: 256_384,
            d_model: 4096,
            d_kv: 64,
            heads: 64,
            d_ff: 10_240,
            layers: 24,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
        }
    }

    /// `google/t5-v1_1-xxl`, the encoder of LTX-Video.
    pub fn t5_xxl() -> Self {
        Self {
            kind: EncoderKind::T5,
            vocab: 32_128,
            ..Self::xxl()
        }
    }

    /// Parse an HF `config.json`; missing fields fall back to the family
    /// XXL values. `model_type: "t5"` selects plain T5, else UMT5.
    pub fn from_hf_json(json: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(json).map_err(msg("parse config.json"))?;
        let d = if v.get("model_type").and_then(|x| x.as_str()) == Some("t5") {
            Self::t5_xxl()
        } else {
            Self::xxl()
        };
        let u = |key: &str, default: usize| -> usize {
            v.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(default)
        };
        Ok(Self {
            kind: d.kind,
            vocab: u("vocab_size", d.vocab),
            d_model: u("d_model", d.d_model),
            d_kv: u("d_kv", d.d_kv),
            heads: u("num_heads", d.heads),
            d_ff: u("d_ff", d.d_ff),
            layers: u("num_layers", d.layers),
            buckets: u("relative_attention_num_buckets", d.buckets),
            max_distance: u("relative_attention_max_distance", d.max_distance),
            eps: v
                .get("layer_norm_epsilon")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(d.eps),
        })
    }

    fn inner(&self) -> usize {
        self.heads * self.d_kv
    }
}

/// HF `T5Attention._relative_position_bucket`, bidirectional (encoder).
/// Ported from fastwan-text; test values there came from transformers.
pub fn bucket(rel: i64, buckets: usize, max_distance: usize) -> usize {
    let nb = (buckets / 2) as i64;
    let mut b = if rel > 0 { nb } else { 0 };
    let rp = rel.abs();
    let max_exact = nb / 2;
    b += if rp < max_exact {
        rp
    } else {
        let large = max_exact as f64
            + ((rp as f64 / max_exact as f64).ln() / (max_distance as f64 / max_exact as f64).ln()
                * (nb - max_exact) as f64) as i64 as f64;
        (large as i64).min(nb - 1)
    };
    b as usize
}

/// Same prompt cleanup as fastwan-text: unescape common HTML entities,
/// collapse whitespace.
pub fn clean_prompt(p: &str) -> String {
    let p = p
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    p.split_whitespace().collect::<Vec<_>>().join(" ")
}

struct Layer {
    ln0: Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    rel_bias: Option<Tensor>, // [buckets, heads]; T5: layer 0 only
    ln1: Tensor,
    wi_0: Linear,
    wi_1: Linear,
    wo: Linear,
}

struct Model {
    cfg: Umt5Config,
    embed: Tensor, // [vocab, d_model]
    layers: Vec<Layer>,
    final_norm: Tensor,
    device: Device,
    dtype: DType,
}

impl Model {
    fn load(cfg: Umt5Config, vb: &VarBuilder, device: Device) -> Result<Self> {
        let (d, inner) = (cfg.d_model, cfg.inner());
        let get = |shape: (usize, usize), name: &str| {
            vb.get(shape, name).map_err(msg(&format!("weight {name}")))
        };
        let get1 = |n: usize, name: &str| vb.get(n, name).map_err(msg(&format!("weight {name}")));
        let lin = |rows: usize, cols: usize, name: &str| -> Result<Linear> {
            Ok(Linear::new(get((rows, cols), name)?, None))
        };
        let embed_name = if vb.contains_tensor("shared.weight") {
            "shared.weight"
        } else {
            "encoder.embed_tokens.weight"
        };
        let embed = get((cfg.vocab, d), embed_name)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            layers.push(Layer {
                ln0: get1(d, &p("layer.0.layer_norm.weight"))?,
                q: lin(inner, d, &p("layer.0.SelfAttention.q.weight"))?,
                k: lin(inner, d, &p("layer.0.SelfAttention.k.weight"))?,
                v: lin(inner, d, &p("layer.0.SelfAttention.v.weight"))?,
                o: lin(d, inner, &p("layer.0.SelfAttention.o.weight"))?,
                rel_bias: if cfg.kind == EncoderKind::Umt5 || l == 0 {
                    Some(get(
                        (cfg.buckets, cfg.heads),
                        &p("layer.0.SelfAttention.relative_attention_bias.weight"),
                    )?)
                } else {
                    None
                },
                ln1: get1(d, &p("layer.1.layer_norm.weight"))?,
                wi_0: lin(cfg.d_ff, d, &p("layer.1.DenseReluDense.wi_0.weight"))?,
                wi_1: lin(cfg.d_ff, d, &p("layer.1.DenseReluDense.wi_1.weight"))?,
                wo: lin(d, cfg.d_ff, &p("layer.1.DenseReluDense.wo.weight"))?,
            });
        }
        let final_norm = get1(d, "encoder.final_layer_norm.weight")?;
        Ok(Self {
            dtype: embed.dtype(),
            cfg,
            embed,
            layers,
            final_norm,
            device,
        })
    }

    /// RMS norm with f32 internal accumulation (HF T5LayerNorm semantics).
    fn rms(&self, h: &Tensor, w: &Tensor) -> Result<Tensor> {
        candle_nn::ops::rms_norm_slow(h, w, self.cfg.eps).map_err(msg("rms_norm"))
    }

    fn forward(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.iter().any(|ids| ids.is_empty()) {
            return Err(Error::Msg("empty token sequence in batch".into()));
        }
        if let Some(&id) = batch.iter().flatten().max() {
            if id as usize >= c.vocab {
                return Err(Error::Msg(format!("token id {id} outside the vocabulary")));
            }
        }
        let (b, lens) = (
            batch.len(),
            batch.iter().map(|ids| ids.len()).collect::<Vec<_>>(),
        );
        let l = *lens.iter().max().unwrap();
        let (d, inner) = (c.d_model, c.inner());
        let dev = &self.device;
        let fwd = |e: candle_core::Error| Error::Msg(format!("forward: {e}"));

        // Padded ids [B, L] (pad id 0; padded keys are masked out below).
        let mut padded = vec![0u32; b * l];
        for (i, ids) in batch.iter().enumerate() {
            padded[i * l..i * l + ids.len()].copy_from_slice(ids);
        }
        let ids = Tensor::from_vec(padded, (b, l), dev).map_err(fwd)?;
        let mut h = self
            .embed
            .index_select(&ids.flatten_all().map_err(fwd)?, 0)
            .map_err(fwd)?
            .reshape((b, l, d))
            .map_err(fwd)?;

        // Additive key mask [B, 1, 1, L]: 0 for real keys, -inf for padding.
        // Query rows are never fully masked (every sequence has >= 1 real
        // token), so softmax cannot produce NaNs on padded query rows.
        let mut mask = vec![0f32; b * l];
        for (i, &len) in lens.iter().enumerate() {
            for m in &mut mask[i * l + len..(i + 1) * l] {
                *m = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(mask, (b, 1, 1, l), dev)
            .map_err(fwd)?
            .to_dtype(self.dtype)
            .map_err(fwd)?;

        // Relative-position bucket index per (query i, key j): bucket(j - i).
        let bucket_idx: Vec<u32> = (0..l * l)
            .map(|ij| bucket((ij % l) as i64 - (ij / l) as i64, c.buckets, c.max_distance) as u32)
            .collect();
        let bucket_idx = Tensor::from_vec(bucket_idx, l * l, dev).map_err(fwd)?;

        for layer in &self.layers {
            let x = self.rms(&h, &layer.ln0)?;
            let split = |t: Tensor| -> Result<Tensor> {
                t.reshape((b, l, c.heads, c.d_kv))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(fwd)
            };
            let q = split(layer.q.forward(&x).map_err(fwd)?)?;
            let k = split(layer.k.forward(&x).map_err(fwd)?)?;
            let v = split(layer.v.forward(&x).map_err(fwd)?)?;

            // Relative bias: [buckets, heads] -> [1, heads, L, L].
            // UMT5: per layer. T5: layer 0's table reused everywhere.
            let rel_bias = layer
                .rel_bias
                .as_ref()
                .or_else(|| self.layers[0].rel_bias.as_ref())
                .expect("layer 0 always has a relative bias table");
            let bias = rel_bias
                .index_select(&bucket_idx, 0)
                .and_then(|t| t.reshape((l, l, c.heads)))
                .and_then(|t| t.permute((2, 0, 1)))
                .and_then(|t| t.reshape((1, c.heads, l, l)))
                .and_then(|t| t.contiguous())
                .map_err(fwd)?;

            // No 1/sqrt(d_kv) scaling (T5 convention).
            let scores = q
                .matmul(&k.transpose(2, 3).map_err(fwd)?)
                .and_then(|s| s.broadcast_add(&bias))
                .and_then(|s| s.broadcast_add(&mask))
                .map_err(fwd)?;
            let attn = candle_nn::ops::softmax_last_dim(&scores).map_err(fwd)?;
            let ctx = attn
                .matmul(&v)
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.reshape((b, l, inner)))
                .map_err(fwd)?;
            h = (h + layer.o.forward(&ctx).map_err(fwd)?).map_err(fwd)?;

            let x = self.rms(&h, &layer.ln1)?;
            let g = layer
                .wi_0
                .forward(&x)
                .and_then(|t| t.gelu()) // tanh approximation, as HF gelu_new
                .map_err(fwd)?;
            let u = layer.wi_1.forward(&x).map_err(fwd)?;
            let gu = (g * u).map_err(fwd)?;
            h = (h + layer.wo.forward(&gu).map_err(fwd)?).map_err(fwd)?;
        }

        let h = self.rms(&h, &self.final_norm)?;
        let mut out = Vec::with_capacity(b);
        for (i, &len) in lens.iter().enumerate() {
            let data = h
                .narrow(0, i, 1)
                .and_then(|t| t.reshape((l, d)))
                .and_then(|t| t.narrow(0, 0, len))
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.to_device(&Device::Cpu))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(fwd)?;
            out.push(Embedding::new(len, d, data)?);
        }
        Ok(out)
    }
}

/// The candle UMT5/T5 encoder. One forward at a time (interior mutex);
/// tokenize is lock-free.
pub struct CandleEncoder {
    id: String,
    model: Mutex<Model>,
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl CandleEncoder {
    /// Open from a `tokenizer.json` and safetensors weights: either a single
    /// file or a directory of `*.safetensors` shards (sorted by name).
    /// `dtype_bf16`: load/compute in BF16 (CUDA production); else F32
    /// (CPU parity reference).
    pub fn open(
        id: impl Into<String>,
        tokenizer_path: &Path,
        weights_path: &Path,
        cfg: Umt5Config,
        device: DeviceKind,
        dtype_bf16: bool,
    ) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
            .map_err(|e| Error::Msg(format!("tokenizer {}: {e}", tokenizer_path.display())))?;
        let paths = safetensors_paths(weights_path)?;
        let dev = device.to_device()?;
        let dtype = if dtype_bf16 { DType::BF16 } else { DType::F32 };
        // SAFETY: inherited from memmap2; weights files must not be mutated
        // while mapped. They are read-only checkpoints.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&paths, dtype, &dev) }
            .map_err(msg("load safetensors"))?;
        Self::from_parts(id, cfg, &vb, dev, Some(tokenizer))
    }

    /// Build from an already-constructed `VarBuilder` (mmaped safetensors,
    /// tensors map, varmap, ...). `tokenizer: None` makes `tokenize` error;
    /// `encode_batch` still works. This is the test/dev constructor.
    pub fn from_parts(
        id: impl Into<String>,
        cfg: Umt5Config,
        vb: &VarBuilder,
        device: Device,
        tokenizer: Option<tokenizers::Tokenizer>,
    ) -> Result<Self> {
        Ok(Self {
            id: id.into(),
            model: Mutex::new(Model::load(cfg, vb, device)?),
            tokenizer,
        })
    }

    /// Build from a `VarMap`; missing tensors are randomly initialized by
    /// candle (dev/tests only — never a substitute for real weights).
    pub fn from_varmap(
        id: impl Into<String>,
        cfg: Umt5Config,
        varmap: &candle_nn::VarMap,
        dtype: DType,
        device: Device,
        tokenizer: Option<tokenizers::Tokenizer>,
    ) -> Result<Self> {
        let vb = VarBuilder::from_varmap(varmap, dtype, &device);
        Self::from_parts(id, cfg, &vb, device, tokenizer)
    }
}

fn safetensors_paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if path.is_dir() {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Msg(format!(
                "no *.safetensors shards in {}",
                path.display()
            )));
        }
        return Ok(paths);
    }
    Err(Error::Msg(format!(
        "weights path {} is neither a file nor a directory",
        path.display()
    )))
}

impl Encoder for CandleEncoder {
    fn id(&self) -> &str {
        &self.id
    }

    fn dim(&self) -> usize {
        self.model.lock().unwrap().cfg.d_model
    }

    fn max_tokens(&self) -> usize {
        MAX_TOKENS
    }

    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg("encoder built without a tokenizer".into()))?;
        let enc = tokenizer
            .encode(clean_prompt(prompt), true)
            .map_err(|e| Error::Msg(format!("tokenize: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        ids.truncate(MAX_TOKENS);
        Ok(ids)
    }

    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let model = self.model.lock().unwrap();
        model.forward(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn buckets_match_t5() {
        // Values printed by transformers `UMT5Attention._relative_position_bucket`
        // (32 buckets, max distance 128), via fastwan-text.
        let b = |r| bucket(r, 32, 128);
        assert_eq!([b(0), b(1), b(7), b(-1), b(-7)], [0, 17, 23, 1, 7]);
        assert_eq!([b(8), b(-8), b(127), b(-200)], [24, 8, 31, 15]);
        assert_eq!([b(500), b(13), b(-60)], [31, 25, 13]);
    }

    #[test]
    fn device_parse() {
        assert_eq!(DeviceKind::parse("cpu").unwrap(), DeviceKind::Cpu);
        assert_eq!(DeviceKind::parse("cuda").unwrap(), DeviceKind::Cuda(0));
        assert_eq!(DeviceKind::parse("cuda:2").unwrap(), DeviceKind::Cuda(2));
        assert_eq!(
            DeviceKind::parse(" Metal:1 ").unwrap(),
            DeviceKind::Metal(1)
        );
        assert!(DeviceKind::parse("tpu").is_err());
        assert!(DeviceKind::parse("cuda:x").is_err());
        // Without the feature, requesting CUDA is a clear error, not a panic.
        #[cfg(not(feature = "cuda"))]
        assert!(DeviceKind::Cuda(0).to_device().is_err());
    }

    #[test]
    fn config_from_hf_json() {
        let cfg = Umt5Config::from_hf_json(
            r#"{"vocab_size": 32128, "d_model": 768, "num_layers": 12,
                "layer_norm_epsilon": 1e-5}"#,
        )
        .unwrap();
        assert_eq!(cfg.vocab, 32128);
        assert_eq!(cfg.d_model, 768);
        assert_eq!(cfg.layers, 12);
        assert_eq!(cfg.eps, 1e-5);
        // Missing fields fall back to XXL.
        assert_eq!(cfg.d_ff, Umt5Config::xxl().d_ff);
        assert!(Umt5Config::from_hf_json("not json").is_err());
    }

    #[test]
    fn clean_prompt_matches_fastwan() {
        assert_eq!(clean_prompt("  a &amp;  b\n&lt;fox&gt; "), "a & b <fox>");
    }

    #[test]
    fn t5_config_and_missing_layer_bias() {
        let cfg = Umt5Config::from_hf_json(r#"{"model_type":"t5"}"#).unwrap();
        assert_eq!(cfg.kind, EncoderKind::T5);
        assert_eq!(cfg.vocab, 32_128);
        // Tiny T5: layer 1 has no relative_attention_bias tensor; load
        // and forward must still work, reusing layer 0's table.
        let mut cfg = tiny_cfg();
        cfg.kind = EncoderKind::T5;
        let dev = Device::Cpu;
        let (d, inner) = (cfg.d_model, cfg.inner());
        let mut ts: HashMap<String, Tensor> = HashMap::new();
        fn put(
            ts: &mut HashMap<String, Tensor>,
            dev: &Device,
            name: String,
            shape: (usize, usize),
        ) {
            ts.insert(name, Tensor::randn(0f32, 0.05, shape, dev).unwrap());
        }
        put(&mut ts, &dev, "shared.weight".into(), (cfg.vocab, d));
        for l in 0..cfg.layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            ts.insert(
                p("layer.0.layer_norm.weight"),
                Tensor::ones(d, DType::F32, &dev).unwrap(),
            );
            ts.insert(
                p("layer.1.layer_norm.weight"),
                Tensor::ones(d, DType::F32, &dev).unwrap(),
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.q.weight"),
                (inner, d),
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.k.weight"),
                (inner, d),
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.v.weight"),
                (inner, d),
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.o.weight"),
                (d, inner),
            );
            if l == 0 {
                put(
                    &mut ts,
                    &dev,
                    p("layer.0.SelfAttention.relative_attention_bias.weight"),
                    (cfg.buckets, cfg.heads),
                );
            }
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wi_0.weight"),
                (cfg.d_ff, d),
            );
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wi_1.weight"),
                (cfg.d_ff, d),
            );
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wo.weight"),
                (d, cfg.d_ff),
            );
        }
        ts.insert(
            "encoder.final_layer_norm.weight".into(),
            Tensor::ones(d, DType::F32, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(ts, DType::F32, &dev);
        let enc = CandleEncoder::from_parts("t5-tiny@v1", cfg, &vb, dev, None).unwrap();
        let out = enc.encode_batch(&[vec![3, 4, 1], vec![5, 1]]).unwrap();
        assert_eq!(out[0].tokens, 3);
        assert_eq!(out[1].dim, d);
    }

    fn tiny_cfg() -> Umt5Config {
        Umt5Config {
            kind: EncoderKind::Umt5,
            vocab: 128,
            d_model: 64,
            d_kv: 16,
            heads: 4,
            d_ff: 128,
            layers: 2,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
        }
    }

    fn tiny_encoder() -> CandleEncoder {
        let cfg = tiny_cfg();
        let dev = Device::Cpu;
        let (d, inner) = (cfg.d_model, cfg.inner());
        let mut ts: HashMap<String, Tensor> = HashMap::new();
        fn put(
            ts: &mut HashMap<String, Tensor>,
            dev: &Device,
            name: String,
            shape: (usize, usize),
            scale: f32,
        ) {
            ts.insert(name, Tensor::randn(0f32, scale, shape, dev).unwrap());
        }
        put(&mut ts, &dev, "shared.weight".into(), (cfg.vocab, d), 0.05);
        for l in 0..cfg.layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            ts.insert(
                p("layer.0.layer_norm.weight"),
                Tensor::ones(d, DType::F32, &dev).unwrap(),
            );
            ts.insert(
                p("layer.1.layer_norm.weight"),
                Tensor::ones(d, DType::F32, &dev).unwrap(),
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.q.weight"),
                (inner, d),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.k.weight"),
                (inner, d),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.v.weight"),
                (inner, d),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.o.weight"),
                (d, inner),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.0.SelfAttention.relative_attention_bias.weight"),
                (cfg.buckets, cfg.heads),
                0.1,
            );
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wi_0.weight"),
                (cfg.d_ff, d),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wi_1.weight"),
                (cfg.d_ff, d),
                0.05,
            );
            put(
                &mut ts,
                &dev,
                p("layer.1.DenseReluDense.wo.weight"),
                (d, cfg.d_ff),
                0.05,
            );
        }
        ts.insert(
            "encoder.final_layer_norm.weight".into(),
            Tensor::ones(d, DType::F32, &dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(ts, DType::F32, &dev);
        CandleEncoder::from_parts("tiny@v1", cfg, &vb, dev, None).unwrap()
    }

    #[test]
    fn padding_invariance_and_determinism() {
        let enc = tiny_encoder();
        assert_eq!(enc.id(), "tiny@v1");
        assert_eq!(enc.dim(), 64);
        assert_eq!(enc.max_tokens(), 512);
        // No tokenizer in the test constructor.
        assert!(enc.tokenize("hello").is_err());

        let long = vec![3u32, 17, 42, 9, 100, 55, 1];
        let short = vec![8u32, 21, 1];

        let single = enc.encode_batch(std::slice::from_ref(&long)).unwrap();
        assert_eq!((single[0].tokens, single[0].dim), (7, 64));

        // Batched with a shorter sequence: the long sequence is padded to
        // its own length (no pad), the short one is padded to 7. Both must
        // match their single-sequence encodings: padding keys are masked.
        let batched = enc.encode_batch(&[long.clone(), short.clone()]).unwrap();
        assert_eq!((batched[0].tokens, batched[1].tokens), (7, 3));
        let max_diff = single[0]
            .data
            .iter()
            .zip(&batched[0].data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-4, "long seq changed in batch: {max_diff}");

        let single_short = enc.encode_batch(std::slice::from_ref(&short)).unwrap();
        let max_diff = single_short[0]
            .data
            .iter()
            .zip(&batched[1].data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-4, "padded short seq differs: {max_diff}");

        // Determinism: same input, same output, bit for bit.
        let again = enc.encode_batch(std::slice::from_ref(&long)).unwrap();
        assert_eq!(single[0].data, again[0].data);

        // Reversed batch order (padding on the other sequence) also holds.
        let reversed = enc.encode_batch(&[short, long]).unwrap();
        let max_diff = single[0]
            .data
            .iter()
            .zip(&reversed[1].data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_diff < 1e-4, "reversed batch differs: {max_diff}");

        assert!(enc.encode_batch(&[]).unwrap().is_empty());
        assert!(enc.encode_batch(&[vec![]]).is_err());
        assert!(enc.encode_batch(&[vec![10_000]]).is_err()); // outside vocab
    }
}
