//! The four encoder families, one generic forward each over [`Backend`].
//! Math is preserved from the previous candle implementation (itself
//! following fastwan-text / h3-text / ltx-text):
//!
//! - UMT5: per-layer relative-position bias, no attention scaling,
//!   gated GELU-tanh FFN, final RMS norm.
//! - T5 v1.1: relative bias only in layer 0, reused in every layer.
//! - Qwen3-VL-32B (H3): causal GQA, q/k RMS norm, RoPE theta 5e6,
//!   SwiGLU, first 50 layers, no final norm.
//! - Gemma 4 (LTX-2.5): sliding/full layers, k_eq_v on full layers,
//!   proportional RoPE, post-norms, layer_scalar, weightless v-norm,
//!   attention scale 1, 49 stacked states (last final-normed).

use crate::backend::{Act, AttnParams, Backend, Gate, HeadNorm, Rope, Weight};
use crate::weights::WeightSource;
use encoder_core::{Embedding, Encoder, Error, Result};
use std::path::Path;
use std::sync::Mutex;

pub const UMT5_MAX_TOKENS: usize = 512;

// ------------------------------------------------------------- configs

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderKind {
    Umt5,
    T5,
}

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
    /// `feed_forward_proj: "relu"` (original T5, e.g. T5-11B / T5-base):
    /// `wo(relu(wi(x)))`; otherwise the gated-gelu `wo(gelu(wi_0 x) * wi_1 x)`.
    pub relu_ff: bool,
}

impl Umt5Config {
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
            relu_ff: false,
        }
    }
    pub fn t5_xxl() -> Self {
        Self {
            kind: EncoderKind::T5,
            vocab: 32_128,
            ..Self::xxl()
        }
    }
    /// `google/byt5-small` (GLM-Image's and HunyuanVideo 1.5's glyph
    /// encoder): bytes, gated GELU.
    pub fn byt5_small() -> Self {
        Self {
            kind: EncoderKind::T5,
            vocab: 384,
            d_model: 1472,
            d_kv: 64,
            heads: 6,
            d_ff: 3584,
            layers: 12,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
            relu_ff: false,
        }
    }
    /// `t5-base` (Stable Audio Open's conditioner): ReLU FFN.
    pub fn t5_base() -> Self {
        Self {
            kind: EncoderKind::T5,
            vocab: 32_128,
            d_model: 768,
            d_kv: 64,
            heads: 12,
            d_ff: 3072,
            layers: 12,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
            relu_ff: true,
        }
    }
    /// The original T5-11B encoder (Cosmos): ReLU FFN, 128 heads of 128.
    pub fn t5_11b() -> Self {
        Self {
            kind: EncoderKind::T5,
            vocab: 32_128,
            d_model: 1024,
            d_kv: 128,
            heads: 128,
            d_ff: 65_536,
            layers: 24,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
            relu_ff: true,
        }
    }
    pub fn from_hf_json(json: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| Error::Msg(format!("parse config.json: {e}")))?;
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
            // transformers' T5Config defaults to "relu" (t5-base, T5-11B
            // ship no key); UMT5 / T5 v1.1 name "gated-gelu".
            relu_ff: match v.get("feed_forward_proj").and_then(|x| x.as_str()) {
                Some(p) => p == "relu",
                None => v.get("model_type").and_then(|x| x.as_str()) == Some("t5"),
            },
        })
    }
    fn inner(&self) -> usize {
        self.heads * self.d_kv
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QwenConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub output_layer: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub max_tokens: usize,
}

impl QwenConfig {
    pub fn h3() -> Self {
        Self {
            vocab: 151_936,
            hidden: 5120,
            intermediate: 25_600,
            layers: 64,
            output_layer: 50,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            eps: 1e-6,
            rope_theta: 5_000_000.0,
            max_tokens: 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GemmaConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub global_kv_heads: usize,
    pub global_head_dim: usize,
    pub k_eq_v: bool,
    pub full: Vec<bool>,
    pub sliding_window: usize,
    pub local_theta: f64,
    pub global_theta: f64,
    pub global_partial_rotary: f64,
    pub eps: f32,
    pub max_tokens: usize,
}

impl GemmaConfig {
    pub fn ltx25() -> Self {
        Self {
            vocab: 262_144,
            hidden: 3840,
            intermediate: 15_360,
            heads: 16,
            kv_heads: 8,
            head_dim: 256,
            global_kv_heads: 1,
            global_head_dim: 512,
            k_eq_v: true,
            full: (0..48).map(|i| i % 6 == 5).collect(),
            sliding_window: 1024,
            local_theta: 1e4,
            global_theta: 1e6,
            global_partial_rotary: 0.25,
            eps: 1e-6,
            max_tokens: 1024,
        }
    }
    pub fn layers(&self) -> usize {
        self.full.len()
    }
    pub fn states(&self) -> usize {
        self.layers() + 1
    }
    fn attn_dims(&self, l: usize) -> (usize, usize, bool) {
        if self.full[l] {
            (self.global_head_dim, self.global_kv_heads, !self.k_eq_v)
        } else {
            (self.head_dim, self.kv_heads, true)
        }
    }
}

/// HF T5 relative-position bucket, bidirectional (encoder).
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

/// fastwan-text prompt cleanup: unescape common HTML entities, collapse
/// whitespace.
pub fn clean_prompt(p: &str) -> String {
    let p = p
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    p.split_whitespace().collect::<Vec<_>>().join(" ")
}

// ------------------------------------------------------------- helpers

pub(crate) fn pad_batch(batch: &[Vec<u32>], vocab: usize) -> Result<(Vec<u32>, Vec<usize>, usize)> {
    if batch.iter().any(|ids| ids.is_empty()) {
        return Err(Error::Msg("empty token sequence in batch".into()));
    }
    if let Some(&id) = batch.iter().flatten().max() {
        if id as usize >= vocab {
            return Err(Error::Msg(format!("token id {id} outside the vocabulary")));
        }
    }
    let lens: Vec<usize> = batch.iter().map(|ids| ids.len()).collect();
    let seq = *lens.iter().max().unwrap_or(&0);
    let mut ids = vec![0u32; batch.len() * seq];
    for (i, seq_ids) in batch.iter().enumerate() {
        ids[i * seq..i * seq + seq_ids.len()].copy_from_slice(seq_ids);
    }
    Ok((ids, lens, seq))
}

pub(crate) fn to_embeddings(
    rows: Vec<Vec<f32>>,
    lens: &[usize],
    dim: usize,
) -> Result<Vec<Embedding>> {
    rows.into_iter()
        .zip(lens)
        .map(|(data, &len)| Embedding::new(len, dim, data))
        .collect()
}

pub(crate) struct Loader<'a, B: Backend> {
    pub(crate) be: &'a B,
    pub(crate) src: &'a dyn WeightSource,
}

impl<B: Backend> Loader<'_, B> {
    pub(crate) fn w(&self, name: &str, shape: &[usize]) -> Result<Weight<B>> {
        Weight::load(self.be, self.src.get(name, shape)?)
    }
    pub(crate) fn vec(&self, name: &str, n: usize) -> Result<B::Buf> {
        self.be.upload(&self.src.get(name, &[n])?)
    }
    fn scalar(&self, name: &str) -> Result<f32> {
        Ok(self.src.get(name, &[1])?.to_f32()[0])
    }
}

// ------------------------------------------------------------- UMT5/T5

struct Umt5Layer<B: Backend> {
    ln0: B::Buf,
    q: Weight<B>,
    k: Weight<B>,
    v: Weight<B>,
    o: Weight<B>,
    rel_bias: Option<B::Buf>,
    ln1: B::Buf,
    /// `wi_0` (gated) or `wi` (ReLU FFN).
    wi_0: Weight<B>,
    /// Absent for the ReLU FFN.
    wi_1: Option<Weight<B>>,
    wo: Weight<B>,
}

pub struct Umt5Model<B: Backend> {
    cfg: Umt5Config,
    embed: B::Buf,
    layers: Vec<Umt5Layer<B>>,
    final_norm: B::Buf,
}

impl<B: Backend> Umt5Model<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: Umt5Config) -> Result<Self> {
        let ld = Loader { be, src };
        let (d, inner) = (cfg.d_model, cfg.inner());
        let embed_name = if src.contains("shared.weight") {
            "shared.weight"
        } else {
            "encoder.embed_tokens.weight"
        };
        let embed = be.upload(&src.get(embed_name, &[cfg.vocab, d])?)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            layers.push(Umt5Layer {
                ln0: ld.vec(&p("layer.0.layer_norm.weight"), d)?,
                q: ld.w(&p("layer.0.SelfAttention.q.weight"), &[inner, d])?,
                k: ld.w(&p("layer.0.SelfAttention.k.weight"), &[inner, d])?,
                v: ld.w(&p("layer.0.SelfAttention.v.weight"), &[inner, d])?,
                o: ld.w(&p("layer.0.SelfAttention.o.weight"), &[d, inner])?,
                rel_bias: if cfg.kind == EncoderKind::Umt5 || l == 0 {
                    Some(be.upload(&src.get(
                        &p("layer.0.SelfAttention.relative_attention_bias.weight"),
                        &[cfg.buckets, cfg.heads],
                    )?)?)
                } else {
                    None
                },
                ln1: ld.vec(&p("layer.1.layer_norm.weight"), d)?,
                wi_0: if cfg.relu_ff {
                    ld.w(&p("layer.1.DenseReluDense.wi.weight"), &[cfg.d_ff, d])?
                } else {
                    ld.w(&p("layer.1.DenseReluDense.wi_0.weight"), &[cfg.d_ff, d])?
                },
                wi_1: if cfg.relu_ff {
                    None
                } else {
                    Some(ld.w(&p("layer.1.DenseReluDense.wi_1.weight"), &[cfg.d_ff, d])?)
                },
                wo: ld.w(&p("layer.1.DenseReluDense.wo.weight"), &[d, cfg.d_ff])?,
            });
        }
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm: ld.vec("encoder.final_layer_norm.weight", d)?,
        })
    }

    pub fn forward(&self, be: &B, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let (ids, lens, seq) = pad_batch(batch, c.vocab)?;
        let rows = batch.len() * seq;
        let mut h = be.embed(&self.embed, c.d_model, &ids, 1.0)?;
        let buckets: Vec<u32> = (0..seq * seq)
            .map(|ij| {
                bucket(
                    (ij % seq) as i64 - (ij / seq) as i64,
                    c.buckets,
                    c.max_distance,
                ) as u32
            })
            .collect();
        for layer in &self.layers {
            let x = be.rms(&h, rows, c.d_model, Some(&layer.ln0), c.eps)?;
            let q = be.linear(&x, rows, &layer.q)?;
            let k = be.linear(&x, rows, &layer.k)?;
            let v = be.linear(&x, rows, &layer.v)?;
            let rel_bias = layer
                .rel_bias
                .as_ref()
                .or_else(|| self.layers[0].rel_bias.as_ref())
                .expect("layer 0 always has a relative bias table");
            let ctx = be.attention(
                &q,
                &k,
                &v,
                &AttnParams {
                    batch: batch.len(),
                    seq,
                    heads: c.heads,
                    kv_heads: c.heads,
                    head_dim: c.d_kv,
                    scale: 1.0,
                    causal: false,
                    softcap: 0.0,
                },
                &lens,
                Some((rel_bias, &buckets)),
            )?;
            h = be.add(&h, &be.linear(&ctx, rows, &layer.o)?)?;
            let x = be.rms(&h, rows, c.d_model, Some(&layer.ln1), c.eps)?;
            let g = be.linear(&x, rows, &layer.wi_0)?;
            let gu = match &layer.wi_1 {
                Some(wi_1) => be.gate_mul(&g, &be.linear(&x, rows, wi_1)?, Gate::GeluTanh)?,
                None => be.act(&g, Act::Relu)?,
            };
            h = be.add(&h, &be.linear(&gu, rows, &layer.wo)?)?;
        }
        let h = be.rms(&h, rows, c.d_model, Some(&self.final_norm), c.eps)?;
        to_embeddings(
            be.download_trim(&h, &lens, seq, c.d_model)?,
            &lens,
            c.d_model,
        )
    }
}

// ------------------------------------------------------------- Qwen

struct QwenLayer<B: Backend> {
    ln1: B::Buf,
    q: Weight<B>,
    k: Weight<B>,
    v: Weight<B>,
    o: Weight<B>,
    q_norm: B::Buf,
    k_norm: B::Buf,
    ln2: B::Buf,
    gate: Weight<B>,
    up: Weight<B>,
    down: Weight<B>,
}

pub struct QwenModel<B: Backend> {
    cfg: QwenConfig,
    embed: B::Buf,
    layers: Vec<QwenLayer<B>>,
}

const LM: &str = "model.language_model";

impl<B: Backend> QwenModel<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: QwenConfig) -> Result<Self> {
        let ld = Loader { be, src };
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let embed = be.upload(&src.get(&format!("{LM}.embed_tokens.weight"), &[cfg.vocab, h])?)?;
        let mut layers = Vec::with_capacity(cfg.output_layer);
        for l in 0..cfg.output_layer {
            let p = format!("{LM}.layers.{l}");
            layers.push(QwenLayer {
                ln1: ld.vec(&format!("{p}.input_layernorm.weight"), h)?,
                q: ld.w(
                    &format!("{p}.self_attn.q_proj.weight"),
                    &[cfg.heads * hd, h],
                )?,
                k: ld.w(
                    &format!("{p}.self_attn.k_proj.weight"),
                    &[cfg.kv_heads * hd, h],
                )?,
                v: ld.w(
                    &format!("{p}.self_attn.v_proj.weight"),
                    &[cfg.kv_heads * hd, h],
                )?,
                o: ld.w(
                    &format!("{p}.self_attn.o_proj.weight"),
                    &[h, cfg.heads * hd],
                )?,
                q_norm: ld.vec(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                k_norm: ld.vec(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                ln2: ld.vec(&format!("{p}.post_attention_layernorm.weight"), h)?,
                gate: ld.w(&format!("{p}.mlp.gate_proj.weight"), &[cfg.intermediate, h])?,
                up: ld.w(&format!("{p}.mlp.up_proj.weight"), &[cfg.intermediate, h])?,
                down: ld.w(&format!("{p}.mlp.down_proj.weight"), &[h, cfg.intermediate])?,
            });
        }
        Ok(Self { cfg, embed, layers })
    }

    pub fn forward(&self, be: &B, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let (ids, lens, seq) = pad_batch(batch, c.vocab)?;
        let rows = batch.len() * seq;
        let mut h = be.embed(&self.embed, c.hidden, &ids, 1.0)?;
        for layer in &self.layers {
            let x = be.rms(&h, rows, c.hidden, Some(&layer.ln1), c.eps)?;
            let q = be.linear(&x, rows, &layer.q)?;
            let k = be.linear(&x, rows, &layer.k)?;
            let v = be.linear(&x, rows, &layer.v)?;
            let rope = Some(Rope::full(c.rope_theta, c.head_dim));
            let q = be.head_norm_rope(
                &q,
                batch.len(),
                seq,
                c.heads,
                c.head_dim,
                Some(HeadNorm {
                    w: Some(&layer.q_norm),
                    eps: c.eps,
                }),
                rope,
            )?;
            let k = be.head_norm_rope(
                &k,
                batch.len(),
                seq,
                c.kv_heads,
                c.head_dim,
                Some(HeadNorm {
                    w: Some(&layer.k_norm),
                    eps: c.eps,
                }),
                rope,
            )?;
            let ctx = be.attention(
                &q,
                &k,
                &v,
                &AttnParams {
                    batch: batch.len(),
                    seq,
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    scale: 1.0 / (c.head_dim as f32).sqrt(),
                    causal: true,
                    softcap: 0.0,
                },
                &lens,
                None,
            )?;
            h = be.add(&h, &be.linear(&ctx, rows, &layer.o)?)?;
            let x = be.rms(&h, rows, c.hidden, Some(&layer.ln2), c.eps)?;
            let g = be.linear(&x, rows, &layer.gate)?;
            let u = be.linear(&x, rows, &layer.up)?;
            let gu = be.gate_mul(&g, &u, Gate::Silu)?;
            h = be.add(&h, &be.linear(&gu, rows, &layer.down)?)?;
        }
        // Hidden state after output_layer layers, no final norm.
        to_embeddings(be.download_trim(&h, &lens, seq, c.hidden)?, &lens, c.hidden)
    }
}

// ------------------------------------------------------------- Gemma

struct GemmaLayer<B: Backend> {
    full: bool,
    in_ln: B::Buf,
    post_attn_ln: B::Buf,
    pre_ff_ln: B::Buf,
    post_ff_ln: B::Buf,
    q: Weight<B>,
    k: Weight<B>,
    v: Option<Weight<B>>,
    o: Weight<B>,
    q_norm: B::Buf,
    k_norm: B::Buf,
    gate: Weight<B>,
    up: Weight<B>,
    down: Weight<B>,
    scalar: f32,
}

pub struct GemmaModel<B: Backend> {
    cfg: GemmaConfig,
    embed: B::Buf,
    layers: Vec<GemmaLayer<B>>,
    final_norm: B::Buf,
}

impl<B: Backend> GemmaModel<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: GemmaConfig) -> Result<Self> {
        let ld = Loader { be, src };
        let h = cfg.hidden;
        let embed = be.upload(&src.get(&format!("{LM}.embed_tokens.weight"), &[cfg.vocab, h])?)?;
        let final_norm = ld.vec(&format!("{LM}.norm.weight"), h)?;
        let mut layers = Vec::with_capacity(cfg.layers());
        for l in 0..cfg.layers() {
            let p = format!("{LM}.layers.{l}");
            let (hd, kvh, has_v) = cfg.attn_dims(l);
            layers.push(GemmaLayer {
                full: cfg.full[l],
                in_ln: ld.vec(&format!("{p}.input_layernorm.weight"), h)?,
                post_attn_ln: ld.vec(&format!("{p}.post_attention_layernorm.weight"), h)?,
                pre_ff_ln: ld.vec(&format!("{p}.pre_feedforward_layernorm.weight"), h)?,
                post_ff_ln: ld.vec(&format!("{p}.post_feedforward_layernorm.weight"), h)?,
                q: ld.w(
                    &format!("{p}.self_attn.q_proj.weight"),
                    &[cfg.heads * hd, h],
                )?,
                k: ld.w(&format!("{p}.self_attn.k_proj.weight"), &[kvh * hd, h])?,
                v: if has_v {
                    Some(ld.w(&format!("{p}.self_attn.v_proj.weight"), &[kvh * hd, h])?)
                } else {
                    None
                },
                o: ld.w(
                    &format!("{p}.self_attn.o_proj.weight"),
                    &[h, cfg.heads * hd],
                )?,
                q_norm: ld.vec(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                k_norm: ld.vec(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                gate: ld.w(&format!("{p}.mlp.gate_proj.weight"), &[cfg.intermediate, h])?,
                up: ld.w(&format!("{p}.mlp.up_proj.weight"), &[cfg.intermediate, h])?,
                down: ld.w(&format!("{p}.mlp.down_proj.weight"), &[h, cfg.intermediate])?,
                scalar: ld.scalar(&format!("{p}.layer_scalar"))?,
            });
        }
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm,
        })
    }

    pub fn forward(&self, be: &B, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.iter().any(|ids| ids.len() > c.sliding_window) {
            return Err(Error::Msg(format!(
                "sequence longer than sliding window {}",
                c.sliding_window
            )));
        }
        let (ids, lens, seq) = pad_batch(batch, c.vocab)?;
        let rows = batch.len() * seq;
        // Embeddings scaled by sqrt(hidden).
        let mut h = be.embed(&self.embed, c.hidden, &ids, (c.hidden as f32).sqrt())?;
        let mut states: Vec<B::Buf> = Vec::with_capacity(c.states());
        states.push(h.clone());
        for (li, layer) in self.layers.iter().enumerate() {
            let (hd, kvh, _) = c.attn_dims(li);
            let x = be.rms(&h, rows, c.hidden, Some(&layer.in_ln), c.eps)?;
            let q = be.linear(&x, rows, &layer.q)?;
            let k_raw = be.linear(&x, rows, &layer.k)?;
            // k_eq_v: V is the k projection before k_norm.
            let v = match &layer.v {
                Some(v) => be.linear(&x, rows, v)?,
                None => k_raw.clone(),
            };
            let (theta, rotated) = if layer.full {
                (
                    c.global_theta,
                    ((hd / 2) as f64 * c.global_partial_rotary) as usize,
                )
            } else {
                (c.local_theta, hd / 2)
            };
            let rope = Some(Rope {
                theta,
                rotated,
                pos_div: 1.0,
            });
            let q = be.head_norm_rope(
                &q,
                batch.len(),
                seq,
                c.heads,
                hd,
                Some(HeadNorm {
                    w: Some(&layer.q_norm),
                    eps: c.eps,
                }),
                rope,
            )?;
            let k = be.head_norm_rope(
                &k_raw,
                batch.len(),
                seq,
                kvh,
                hd,
                Some(HeadNorm {
                    w: Some(&layer.k_norm),
                    eps: c.eps,
                }),
                rope,
            )?;
            // v RMSNorm without weight, no RoPE.
            let v = be.head_norm_rope(
                &v,
                batch.len(),
                seq,
                kvh,
                hd,
                Some(HeadNorm {
                    w: None,
                    eps: c.eps,
                }),
                None,
            )?;
            let ctx = be.attention(
                &q,
                &k,
                &v,
                &AttnParams {
                    batch: batch.len(),
                    seq,
                    heads: c.heads,
                    kv_heads: kvh,
                    head_dim: hd,
                    scale: 1.0,
                    causal: true,
                    softcap: 0.0,
                },
                &lens,
                None,
            )?;
            let attn_out = be.rms(
                &be.linear(&ctx, rows, &layer.o)?,
                rows,
                c.hidden,
                Some(&layer.post_attn_ln),
                c.eps,
            )?;
            h = be.add(&h, &attn_out)?;
            let x = be.rms(&h, rows, c.hidden, Some(&layer.pre_ff_ln), c.eps)?;
            let g = be.linear(&x, rows, &layer.gate)?;
            let u = be.linear(&x, rows, &layer.up)?;
            let gu = be.gate_mul(&g, &u, Gate::GeluTanh)?;
            let ff_out = be.rms(
                &be.linear(&gu, rows, &layer.down)?,
                rows,
                c.hidden,
                Some(&layer.post_ff_ln),
                c.eps,
            )?;
            h = be.scale(&be.add(&h, &ff_out)?, layer.scalar)?;
            states.push(h.clone());
        }
        // Last recorded state is overwritten with the final-normed output.
        let last = be.rms(&h, rows, c.hidden, Some(&self.final_norm), c.eps)?;
        *states.last_mut().unwrap() = last;
        let stacked = be.stack_states(&states, rows, c.hidden)?;
        let dim = c.states() * c.hidden;
        to_embeddings(be.download_trim(&stacked, &lens, seq, dim)?, &lens, dim)
    }
}

// ------------------------------------------------------------- wrapper

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizeKind {
    /// clean_prompt + special tokens, cap 512 (UMT5/T5).
    Umt5,
    /// Prompt alone, no special tokens (Qwen/H3).
    Raw,
    /// Strip, no special tokens (Gemma 4/LTX-2.5).
    Strip,
    /// `prefix + prompt + suffix`, with or without the tokenizer's special
    /// tokens (chat templates, SANA's instruction, Hunyuan's system text).
    Template {
        prefix: String,
        suffix: String,
        special: bool,
        /// Removed from the prompt first (Flux2's Mistral drops `[IMG]`).
        remove: Option<String>,
    },
    /// Gemma 3 (LTX-2): trimmed, special tokens, `bos` first exactly once.
    Bos { bos: u32 },
    /// ByT5 bytes: UTF-8 byte + 3, EOS 1 appended, padded with 0 to the
    /// cap (EOS kept last on truncation). `glyph`: only the quoted spans
    /// (HunyuanVideo 1.5's `extract_glyph_texts`); none gives no tokens.
    Byt5 { glyph: bool },
    /// CLIP: special tokens (BOS … EOS), truncated with `eos` kept last.
    Clip { eos: u32 },
    /// open_clip's `SimpleTokenizer` packing (MMAudio): whitespace
    /// collapsed and lowercased, the BPE without special tokens between
    /// `sot` and `eot`, truncated with `eot` kept last, padded with 0 to the
    /// cap (every position is encoded).
    OpenClip { sot: u32, eot: u32 },
}

/// open_clip's packing: `sot`, the BPE (any `sot` / `eot` in it dropped),
/// `eot`, truncated to `cap` with `eot` last, padded with 0.
pub fn open_clip_pack(bpe: &[u32], sot: u32, eot: u32, cap: usize) -> Vec<u32> {
    let mut ids = vec![sot];
    ids.extend(bpe.iter().copied().filter(|&t| t != sot && t != eot));
    ids.push(eot);
    if ids.len() > cap {
        ids.truncate(cap);
        if let Some(last) = ids.last_mut() {
            *last = eot;
        }
    }
    ids.resize(cap, 0);
    ids
}

/// HunyuanVideo 1.5's `extract_glyph_texts`: the spans inside ASCII `"…"`
/// or `“…”`, deduplicated when there are several, as `Text "a". Text "b". `.
pub fn extract_glyph_texts(prompt: &str) -> Option<String> {
    let mut found: Vec<String> = Vec::new();
    let mut rest = prompt;
    loop {
        let ascii = rest.find('"');
        let curly = rest.find('\u{201c}');
        let (open, close, width) = match (ascii, curly) {
            (Some(a), Some(c)) if c < a => (c, '\u{201d}', '\u{201c}'.len_utf8()),
            (Some(a), _) => (a, '"', 1),
            (None, Some(c)) => (c, '\u{201d}', '\u{201c}'.len_utf8()),
            (None, None) => break,
        };
        let body = &rest[open + width..];
        match body.find(close) {
            Some(end) => {
                found.push(body[..end].to_string());
                rest = &body[end + close.len_utf8()..];
            }
            // Unclosed: the reference skips the opening mark and goes on.
            None => rest = body,
        }
    }
    if found.is_empty() {
        return None;
    }
    if found.len() > 1 {
        let mut uniq: Vec<String> = Vec::new();
        for t in found {
            if !uniq.contains(&t) {
                uniq.push(t);
            }
        }
        found = uniq;
    }
    let joined = found
        .iter()
        .map(|t| format!("Text \"{t}\""))
        .collect::<Vec<_>>()
        .join(". ");
    Some(format!("{joined}. "))
}

/// Diffusers' `ByT5Tokenizer` ids for `text`, padded to `max_len`.
pub fn byt5_ids(text: &str, max_len: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = text.bytes().map(|b| u32::from(b) + 3).collect();
    ids.push(1);
    if ids.len() > max_len {
        ids.truncate(max_len);
        if let Some(last) = ids.last_mut() {
            *last = 1;
        }
    } else {
        ids.resize(max_len, 0);
    }
    ids
}

/// One encoder: backend + model behind an interior mutex (one forward at
/// a time; tokenize is lock-free), implementing the core `Encoder` trait.
type ForwardFn<B, M> = fn(&M, &B, &[Vec<u32>]) -> Result<Vec<Embedding>>;

pub struct TextEncoder<B: Backend, M> {
    id: String,
    backend: B,
    model: Mutex<M>,
    tokenizer: Option<tokenizers::Tokenizer>,
    dim: usize,
    max_tokens: usize,
    tokenize: TokenizeKind,
    forward: ForwardFn<B, M>,
    /// Pad every sequence to `max_tokens` with this id (Flux2).
    pad: Option<u32>,
    /// Return only the rows before the trailing ids equal to this one
    /// (HunyuanVideo 1.5's glyph mask `id != 0` on an unmasked forward).
    trim_trailing: Option<u32>,
}

impl<B: Backend, M> TextEncoder<B, M> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: impl Into<String>,
        backend: B,
        model: M,
        tokenizer: Option<tokenizers::Tokenizer>,
        dim: usize,
        max_tokens: usize,
        tokenize: TokenizeKind,
        forward: ForwardFn<B, M>,
    ) -> Self {
        Self {
            id: id.into(),
            backend,
            model: Mutex::new(model),
            tokenizer,
            dim,
            max_tokens,
            tokenize,
            forward,
            pad: None,
            trim_trailing: None,
        }
    }

    pub fn with_pad(mut self, pad: u32) -> Self {
        self.pad = Some(pad);
        self
    }

    pub fn with_trim_trailing(mut self, id: u32) -> Self {
        self.trim_trailing = Some(id);
        self
    }

    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg("encoder built without a tokenizer".into()))?;
        Ok(tokenizer
            .encode(text, special)
            .map_err(|e| Error::Msg(format!("tokenize: {e}")))?
            .get_ids()
            .to_vec())
    }
}

impl<B: Backend, M: Send> Encoder for TextEncoder<B, M> {
    fn id(&self) -> &str {
        &self.id
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let mut ids = match &self.tokenize {
            TokenizeKind::Umt5 => self.encode(&clean_prompt(prompt), true)?,
            TokenizeKind::Raw => self.encode(prompt, false)?,
            TokenizeKind::Strip => self.encode(prompt.trim(), false)?,
            TokenizeKind::Template {
                prefix,
                suffix,
                special,
                remove,
            } => {
                let prompt = match remove {
                    Some(r) => prompt.replace(r.as_str(), ""),
                    None => prompt.to_string(),
                };
                self.encode(&format!("{prefix}{prompt}{suffix}"), *special)?
            }
            TokenizeKind::Bos { bos } => {
                let mut ids = self.encode(prompt.trim(), true)?;
                if ids.first() != Some(bos) {
                    ids.insert(0, *bos);
                }
                ids
            }
            TokenizeKind::Byt5 { glyph } => {
                let text = if *glyph {
                    match extract_glyph_texts(prompt) {
                        Some(t) => t,
                        None => return Ok(Vec::new()),
                    }
                } else {
                    prompt.to_string()
                };
                return Ok(byt5_ids(&text, self.max_tokens));
            }
            TokenizeKind::OpenClip { sot, eot } => {
                let cleaned = prompt
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase();
                let bpe = self.encode(&cleaned, false)?;
                return Ok(open_clip_pack(&bpe, *sot, *eot, self.max_tokens));
            }
            TokenizeKind::Clip { eos } => {
                let mut ids = self.encode(prompt, true)?;
                if ids.len() > self.max_tokens {
                    ids.truncate(self.max_tokens);
                    if let Some(last) = ids.last_mut() {
                        *last = *eos;
                    }
                }
                ids
            }
        };
        ids.truncate(self.max_tokens);
        if let Some(pad) = self.pad {
            if ids.is_empty() {
                ids.push(pad);
            }
            ids.resize(self.max_tokens, pad);
        }
        Ok(ids)
    }
    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        // An empty id list (a glyph encoder given no quoted text) is a
        // zero-token embedding; only encoders that can produce one allow it.
        let glyph = matches!(self.tokenize, TokenizeKind::Byt5 { glyph: true });
        if batch.iter().any(|ids| ids.is_empty()) && !glyph {
            return Err(Error::Msg("empty token sequence in batch".into()));
        }
        let live: Vec<Vec<u32>> = batch.iter().filter(|i| !i.is_empty()).cloned().collect();
        let mut out = if live.is_empty() {
            Vec::new()
        } else {
            let model = self.model.lock().unwrap_or_else(|e| e.into_inner());
            (self.forward)(&model, &self.backend, &live)?
        }
        .into_iter();
        batch
            .iter()
            .map(|ids| {
                if ids.is_empty() {
                    return Embedding::new(0, self.dim, Vec::new());
                }
                let mut e = out
                    .next()
                    .ok_or_else(|| Error::Msg("forward returned too few embeddings".into()))?;
                if let Some(t) = self.trim_trailing {
                    let keep = ids.len() - ids.iter().rev().take_while(|&&x| x == t).count();
                    let keep = keep.min(e.tokens);
                    e = Embedding::new(keep, e.dim, e.data[..keep * e.dim].to_vec())?;
                }
                Ok(e)
            })
            .collect()
    }
}

/// The pad token a `transformers` tokenizer declares beside its
/// `tokenizer.json` (`tokenizer_config.json`, else `special_tokens_map.json`;
/// a string or `{content}`), as an id of `tok`. SD3's two CLIP tokenizers
/// differ here (`<|endoftext|>` and `!`), and their padding is encoded.
pub fn declared_pad_id(tok: &tokenizers::Tokenizer, tokenizer_path: &Path) -> Option<u32> {
    let dir = tokenizer_path.parent()?;
    ["tokenizer_config.json", "special_tokens_map.json"]
        .iter()
        .filter_map(|f| std::fs::read_to_string(dir.join(f)).ok())
        .filter_map(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .find_map(|v| {
            let p = v.get("pad_token")?;
            let text = p.as_str().or_else(|| p.get("content")?.as_str())?;
            tok.token_to_id(text)
        })
}

/// Load a `tokenizer.json`; `added` special tokens are appended in order
/// and must land at `first_id`, `first_id + 1`, … (what transformers does
/// with `additional_special_tokens` missing from the file: H3's markers).
pub fn load_tokenizer_with_added(
    path: &Path,
    added: &[&str],
    first_id: u32,
) -> Result<tokenizers::Tokenizer> {
    let mut tok = load_tokenizer(path)?;
    let missing: Vec<&str> = added
        .iter()
        .copied()
        .filter(|t| tok.token_to_id(t).is_none())
        .collect();
    if !missing.is_empty() {
        tok.add_special_tokens(
            missing
                .iter()
                .map(|t| tokenizers::AddedToken::from(*t, true))
                .collect::<Vec<_>>(),
        )
        .map_err(|e| Error::Msg(format!("add H3 tokens: {e}")))?;
    }
    for (i, t) in added.iter().enumerate() {
        let want = first_id + i as u32;
        if tok.token_to_id(t) != Some(want) {
            return Err(Error::Msg(format!(
                "tokenizer {}: {t:?} is id {:?}, expected {want}",
                path.display(),
                tok.token_to_id(t)
            )));
        }
    }
    Ok(tok)
}

/// MiniMax-H3's dialogue / lyrics markers: in `tokenizer_config.json`'s
/// `additional_special_tokens` but not in `tokenizer.json`, so transformers
/// appends them at 151669..=151675.
pub const H3_ADDED_TOKENS: [&str; 7] = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
];
pub const H3_FIRST_ADDED_ID: u32 = 151_669;

pub fn load_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(path)
        .map_err(|e| Error::Msg(format!("tokenizer {}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    #[test]
    fn t5_config_without_feed_forward_proj_is_relu() {
        let base = Umt5Config::from_hf_json(r#"{"model_type":"t5","d_model":768,"num_layers":12}"#)
            .unwrap();
        assert!(base.relu_ff);
        let v11 =
            Umt5Config::from_hf_json(r#"{"model_type":"t5","feed_forward_proj":"gated-gelu"}"#)
                .unwrap();
        assert!(!v11.relu_ff);
        let umt5 = Umt5Config::from_hf_json(r#"{"model_type":"umt5"}"#).unwrap();
        assert!(!umt5.relu_ff);
    }

    use super::*;
    use crate::backend::Cpu;
    use crate::weights::{HostData, HostTensor};
    use std::collections::HashMap;

    /// Deterministic pseudo-random weights (LCG), scale ~0.05.
    fn rand_tensor(shape: &[usize], seed: &mut u64) -> HostTensor {
        let numel: usize = shape.iter().product();
        let data = (0..numel)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((*seed >> 33) as f32) / (1u64 << 31) as f32 - 1.0) * 0.05
            })
            .collect();
        HostTensor {
            shape: shape.to_vec(),
            data: HostData::F32(data),
        }
    }
    fn ones(shape: &[usize]) -> HostTensor {
        HostTensor {
            shape: shape.to_vec(),
            data: HostData::F32(vec![1.0; shape.iter().product()]),
        }
    }
    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn buckets_match_t5() {
        let b = |r| bucket(r, 32, 128);
        assert_eq!([b(0), b(1), b(7), b(-1), b(-7)], [0, 17, 23, 1, 7]);
        assert_eq!([b(8), b(-8), b(127), b(-200)], [24, 8, 31, 15]);
        assert_eq!([b(500), b(13), b(-60)], [31, 25, 13]);
    }

    #[test]
    fn open_clip_packing_matches_mmaudio() {
        assert_eq!(
            open_clip_pack(&[5, 6], 49406, 49407, 6),
            vec![49406, 5, 6, 49407, 0, 0]
        );
        assert_eq!(
            open_clip_pack(&[49406, 1, 2, 3, 4, 5], 49406, 49407, 4),
            vec![49406, 1, 2, 49407]
        );
    }

    #[test]
    fn glyphs_and_byt5_ids_match_hunyuan15() {
        assert_eq!(extract_glyph_texts("no quotes"), None);
        assert_eq!(
            extract_glyph_texts("a sign \"OPEN\" and \u{201c}Café\u{201d} and \"OPEN\"").unwrap(),
            "Text \"OPEN\". Text \"Café\". "
        );
        assert_eq!(
            extract_glyph_texts(r#"just "one""#).unwrap(),
            "Text \"one\". "
        );
        assert_eq!(byt5_ids("ab", 5), vec![100, 101, 1, 0, 0]);
        assert_eq!(byt5_ids("abcdef", 4), vec![100, 101, 102, 1]);
    }

    #[test]
    fn clean_prompt_matches_fastwan() {
        assert_eq!(clean_prompt("  a &amp;  b\n&lt;fox&gt; "), "a & b <fox>");
    }

    #[test]
    fn config_from_hf_json() {
        let cfg = Umt5Config::from_hf_json(
            r#"{"vocab_size":32128,"d_model":768,"num_layers":12,"layer_norm_epsilon":1e-5}"#,
        )
        .unwrap();
        assert_eq!((cfg.vocab, cfg.d_model, cfg.layers), (32128, 768, 12));
        assert_eq!(cfg.eps, 1e-5);
        assert_eq!(cfg.d_ff, Umt5Config::xxl().d_ff);
        assert_eq!(
            Umt5Config::from_hf_json(r#"{"model_type":"t5"}"#)
                .unwrap()
                .kind,
            EncoderKind::T5
        );
        assert!(Umt5Config::from_hf_json("not json").is_err());
    }

    fn tiny_umt5(kind: EncoderKind) -> TextEncoder<Cpu, Umt5Model<Cpu>> {
        let cfg = Umt5Config {
            kind,
            vocab: 128,
            d_model: 64,
            d_kv: 16,
            heads: 4,
            d_ff: 128,
            layers: 2,
            buckets: 32,
            max_distance: 128,
            eps: 1e-6,
            relu_ff: false,
        };
        let (d, inner) = (cfg.d_model, cfg.inner());
        let mut seed = 42u64;
        let mut ts: HashMap<String, HostTensor> = HashMap::new();
        ts.insert(
            "shared.weight".into(),
            rand_tensor(&[cfg.vocab, d], &mut seed),
        );
        for l in 0..cfg.layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            ts.insert(p("layer.0.layer_norm.weight"), ones(&[d]));
            ts.insert(p("layer.1.layer_norm.weight"), ones(&[d]));
            for n in ["q", "k", "v"] {
                ts.insert(
                    p(&format!("layer.0.SelfAttention.{n}.weight")),
                    rand_tensor(&[inner, d], &mut seed),
                );
            }
            ts.insert(
                p("layer.0.SelfAttention.o.weight"),
                rand_tensor(&[d, inner], &mut seed),
            );
            if kind == EncoderKind::Umt5 || l == 0 {
                ts.insert(
                    p("layer.0.SelfAttention.relative_attention_bias.weight"),
                    rand_tensor(&[cfg.buckets, cfg.heads], &mut seed),
                );
            }
            ts.insert(
                p("layer.1.DenseReluDense.wi_0.weight"),
                rand_tensor(&[cfg.d_ff, d], &mut seed),
            );
            ts.insert(
                p("layer.1.DenseReluDense.wi_1.weight"),
                rand_tensor(&[cfg.d_ff, d], &mut seed),
            );
            ts.insert(
                p("layer.1.DenseReluDense.wo.weight"),
                rand_tensor(&[d, cfg.d_ff], &mut seed),
            );
        }
        ts.insert("encoder.final_layer_norm.weight".into(), ones(&[d]));
        let be = Cpu;
        let model = Umt5Model::load(&be, &ts, cfg).unwrap();
        TextEncoder::new(
            "tiny@v1",
            be,
            model,
            None,
            d,
            UMT5_MAX_TOKENS,
            TokenizeKind::Umt5,
            Umt5Model::forward,
        )
    }

    #[test]
    fn umt5_padding_invariance_and_determinism() {
        let enc = tiny_umt5(EncoderKind::Umt5);
        assert_eq!(
            (enc.id(), enc.dim(), enc.max_tokens()),
            ("tiny@v1", 64, 512)
        );
        assert!(enc.tokenize("hello").is_err());
        let long = vec![3u32, 17, 42, 9, 100, 55, 1];
        let short = vec![8u32, 21, 1];
        let single = enc.encode_batch(std::slice::from_ref(&long)).unwrap();
        assert_eq!((single[0].tokens, single[0].dim), (7, 64));
        let batched = enc.encode_batch(&[long.clone(), short.clone()]).unwrap();
        assert!(max_diff(&single[0].data, &batched[0].data) < 1e-4);
        let single_short = enc.encode_batch(std::slice::from_ref(&short)).unwrap();
        assert!(max_diff(&single_short[0].data, &batched[1].data) < 1e-4);
        let reversed = enc.encode_batch(&[short, long.clone()]).unwrap();
        assert!(max_diff(&single[0].data, &reversed[1].data) < 1e-4);
        let again = enc.encode_batch(std::slice::from_ref(&long)).unwrap();
        assert_eq!(single[0].data, again[0].data);
        assert!(enc.encode_batch(&[]).unwrap().is_empty());
        assert!(enc.encode_batch(&[vec![]]).is_err());
        assert_eq!(enc.tokenize.clone(), TokenizeKind::Umt5);
        assert!(enc.encode_batch(&[vec![10_000]]).is_err());
    }

    #[test]
    fn t5_missing_layer_bias() {
        // Layer 1 has no relative_attention_bias tensor; load + forward
        // must work, reusing layer 0's table.
        let enc = tiny_umt5(EncoderKind::T5);
        let out = enc.encode_batch(&[vec![3, 4, 1], vec![5, 1]]).unwrap();
        assert_eq!((out[0].tokens, out[1].dim), (3, 64));
    }

    #[test]
    fn tiny_qwen_forward() {
        let cfg = QwenConfig {
            vocab: 128,
            hidden: 64,
            intermediate: 128,
            layers: 4,
            output_layer: 3,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            eps: 1e-6,
            rope_theta: 5_000_000.0,
            max_tokens: 64,
        };
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let mut seed = 7u64;
        let mut ts: HashMap<String, HostTensor> = HashMap::new();
        ts.insert(
            format!("{LM}.embed_tokens.weight"),
            rand_tensor(&[cfg.vocab, h], &mut seed),
        );
        for l in 0..cfg.output_layer {
            let p = format!("{LM}.layers.{l}");
            ts.insert(format!("{p}.input_layernorm.weight"), ones(&[h]));
            ts.insert(format!("{p}.post_attention_layernorm.weight"), ones(&[h]));
            ts.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[hd]));
            ts.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[hd]));
            ts.insert(
                format!("{p}.self_attn.q_proj.weight"),
                rand_tensor(&[cfg.heads * hd, h], &mut seed),
            );
            ts.insert(
                format!("{p}.self_attn.k_proj.weight"),
                rand_tensor(&[cfg.kv_heads * hd, h], &mut seed),
            );
            ts.insert(
                format!("{p}.self_attn.v_proj.weight"),
                rand_tensor(&[cfg.kv_heads * hd, h], &mut seed),
            );
            ts.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&[h, cfg.heads * hd], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&[cfg.intermediate, h], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&[cfg.intermediate, h], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&[h, cfg.intermediate], &mut seed),
            );
        }
        let be = Cpu;
        let model = QwenModel::load(&be, &ts, cfg).unwrap();
        let enc = TextEncoder::new(
            "qwen-tiny@v1",
            be,
            model,
            None,
            h,
            cfg.max_tokens,
            TokenizeKind::Raw,
            QwenModel::forward,
        );
        let single = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        let batched = enc
            .encode_batch(&[vec![9, 9, 9, 9, 9], vec![3, 4, 1]])
            .unwrap();
        assert_eq!((single[0].tokens, single[0].dim), (3, h));
        assert!(max_diff(&single[0].data, &batched[1].data) < 1e-4);
        let again = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        assert_eq!(single[0].data, again[0].data);
    }

    #[test]
    fn tiny_gemma_forward() {
        let cfg = GemmaConfig {
            vocab: 300,
            hidden: 64,
            intermediate: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            global_kv_heads: 1,
            global_head_dim: 32,
            k_eq_v: true,
            full: vec![false, true, true],
            sliding_window: 16,
            local_theta: 1e4,
            global_theta: 1e6,
            global_partial_rotary: 0.25,
            eps: 1e-6,
            max_tokens: 16,
        };
        let h = cfg.hidden;
        let mut seed = 99u64;
        let mut ts: HashMap<String, HostTensor> = HashMap::new();
        ts.insert(
            format!("{LM}.embed_tokens.weight"),
            rand_tensor(&[cfg.vocab, h], &mut seed),
        );
        ts.insert(format!("{LM}.norm.weight"), ones(&[h]));
        for l in 0..cfg.layers() {
            let p = format!("{LM}.layers.{l}");
            let (hd, kvh, has_v) = cfg.attn_dims(l);
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                ts.insert(format!("{p}.{n}.weight"), ones(&[h]));
            }
            ts.insert(format!("{p}.layer_scalar"), ones(&[1]));
            ts.insert(format!("{p}.self_attn.q_norm.weight"), ones(&[hd]));
            ts.insert(format!("{p}.self_attn.k_norm.weight"), ones(&[hd]));
            ts.insert(
                format!("{p}.self_attn.q_proj.weight"),
                rand_tensor(&[cfg.heads * hd, h], &mut seed),
            );
            ts.insert(
                format!("{p}.self_attn.k_proj.weight"),
                rand_tensor(&[kvh * hd, h], &mut seed),
            );
            if has_v {
                ts.insert(
                    format!("{p}.self_attn.v_proj.weight"),
                    rand_tensor(&[kvh * hd, h], &mut seed),
                );
            }
            ts.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&[h, cfg.heads * hd], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&[cfg.intermediate, h], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&[cfg.intermediate, h], &mut seed),
            );
            ts.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&[h, cfg.intermediate], &mut seed),
            );
        }
        let be = Cpu;
        let model = GemmaModel::load(&be, &ts, cfg.clone()).unwrap();
        let enc = TextEncoder::new(
            "gemma-tiny@v1",
            be,
            model,
            None,
            cfg.states() * h,
            cfg.max_tokens,
            TokenizeKind::Strip,
            GemmaModel::forward,
        );
        assert_eq!(enc.dim(), 4 * 64);
        let single = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        let batched = enc
            .encode_batch(&[vec![9, 9, 9, 9, 9], vec![3, 4, 1]])
            .unwrap();
        assert_eq!(single[0].tokens, 3);
        assert!(max_diff(&single[0].data, &batched[1].data) < 1e-4);
        let again = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        assert_eq!(single[0].data, again[0].data);
    }
}
