//! Gemma 4 text encoder (LTX-2.5): prompt stripped, tokenized without
//! special tokens, output is the stacked hidden states the LTX
//! connectors consume — scaled embeddings, each layer's output, with
//! the last state replaced by the final-normed output (49 states for
//! the 48-layer model). Wire layout: [tokens, states * hidden],
//! token-major, state-major within a token. Math follows ltx-text.

use crate::decoder::*;
use crate::{msg, DeviceKind};
use candle_core::{Device, Tensor};
use candle_nn::{Linear, VarBuilder};
use encoder_core::{Embedding, Encoder, Error, Result};
use std::path::Path;
use std::sync::Mutex;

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
    /// Per layer: true = full attention, false = sliding.
    pub full: Vec<bool>,
    pub sliding_window: usize,
    pub local_theta: f64,
    pub global_theta: f64,
    pub global_partial_rotary: f64,
    pub eps: f32,
    pub max_tokens: usize,
}

impl GemmaConfig {
    /// LTX-2.5's Gemma 4 (`text_encoder/`, 48 layers).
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

struct Layer {
    full: bool,
    in_ln: Tensor,
    post_attn_ln: Tensor,
    pre_ff_ln: Tensor,
    post_ff_ln: Tensor,
    q: Linear,
    k: Linear,
    v: Option<Linear>,
    o: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
    scalar: f32,
}

struct Model {
    cfg: GemmaConfig,
    embed: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    device: Device,
}

const LM: &str = "model.language_model";

impl Model {
    fn load(cfg: GemmaConfig, vb: &VarBuilder, device: Device) -> Result<Self> {
        let w = Weights { vb };
        let h = cfg.hidden;
        let embed = w.get((cfg.vocab, h), &format!("{LM}.embed_tokens.weight"))?;
        let final_norm = w.get1(h, &format!("{LM}.norm.weight"))?;
        let mut layers = Vec::with_capacity(cfg.layers());
        for l in 0..cfg.layers() {
            let p = format!("{LM}.layers.{l}");
            let (hd, kvh, has_v) = cfg.attn_dims(l);
            layers.push(Layer {
                full: cfg.full[l],
                in_ln: w.get1(h, &format!("{p}.input_layernorm.weight"))?,
                post_attn_ln: w.get1(h, &format!("{p}.post_attention_layernorm.weight"))?,
                pre_ff_ln: w.get1(h, &format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ff_ln: w.get1(h, &format!("{p}.post_feedforward_layernorm.weight"))?,
                q: w.lin(cfg.heads * hd, h, &format!("{p}.self_attn.q_proj.weight"))?,
                k: w.lin(kvh * hd, h, &format!("{p}.self_attn.k_proj.weight"))?,
                v: if has_v {
                    Some(w.lin(kvh * hd, h, &format!("{p}.self_attn.v_proj.weight"))?)
                } else {
                    None
                },
                o: w.lin(h, cfg.heads * hd, &format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: w.get1(hd, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: w.get1(hd, &format!("{p}.self_attn.k_norm.weight"))?,
                gate: w.lin(cfg.intermediate, h, &format!("{p}.mlp.gate_proj.weight"))?,
                up: w.lin(cfg.intermediate, h, &format!("{p}.mlp.up_proj.weight"))?,
                down: w.lin(h, cfg.intermediate, &format!("{p}.mlp.down_proj.weight"))?,
                scalar: w.scalar(&format!("{p}.layer_scalar"))?,
            });
        }
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm,
            device,
        })
    }

    fn forward(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        let dev = &self.device;
        if batch.iter().any(|ids| ids.len() > c.sliding_window) {
            return Err(Error::Msg(format!(
                "sequence longer than sliding window {}",
                c.sliding_window
            )));
        }
        let (h0, lens, l) = embed(&self.embed, batch, c.vocab, dev)?;
        let b = batch.len();
        // Embeddings scaled by sqrt(hidden).
        let mut h = (h0 * (c.hidden as f64).sqrt()).map_err(msg("embed scale"))?;
        let mask = causal_mask(&lens, l, h.dtype(), dev)?;
        let mut states: Vec<Tensor> = Vec::with_capacity(c.states());
        states.push(h.clone());
        for (li, layer) in self.layers.iter().enumerate() {
            let (hd, kvh, _) = c.attn_dims(li);
            let x = rms(&h, &layer.in_ln, c.eps)?;
            let q = split_heads(linear_forward(&layer.q, &x)?, b, l, c.heads, hd)?;
            let k_raw = linear_forward(&layer.k, &x)?;
            let k = split_heads(k_raw.clone(), b, l, kvh, hd)?;
            // k_eq_v: V is the k projection before k_norm.
            let v = match &layer.v {
                Some(v) => split_heads(linear_forward(v, &x)?, b, l, kvh, hd)?,
                None => k.clone(),
            };
            let (theta, rotated) = if layer.full {
                (
                    c.global_theta,
                    ((hd / 2) as f64 * c.global_partial_rotary) as usize,
                )
            } else {
                (c.local_theta, hd / 2)
            };
            let q = rope(&rms(&q, &layer.q_norm, c.eps)?, theta, rotated, dev)?;
            let k = rope(&rms(&k, &layer.k_norm, c.eps)?, theta, rotated, dev)?;
            // v RMSNorm without weight.
            let ones = Tensor::ones(hd, v.dtype(), dev).map_err(msg("v norm"))?;
            let v = rms(&v, &ones, c.eps)?;
            let k = repeat_kv(&k, c.heads, kvh)?;
            let v = repeat_kv(&v, c.heads, kvh)?;
            // Attention scaling is 1 in Gemma 4.
            let scores = (q
                .matmul(&k.transpose(2, 3).map_err(msg("attn"))?)
                .and_then(|s| s.broadcast_add(&mask)))
            .map_err(msg("attn"))?;
            let attn = candle_nn::ops::softmax_last_dim(&scores).map_err(msg("softmax"))?;
            let ctx = attn
                .matmul(&v)
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.reshape((b, l, c.heads * hd)))
                .map_err(msg("attn out"))?;
            let attn_out = rms(&linear_forward(&layer.o, &ctx)?, &layer.post_attn_ln, c.eps)?;
            h = (h + attn_out).map_err(msg("residual"))?;

            let x = rms(&h, &layer.pre_ff_ln, c.eps)?;
            let g = linear_forward(&layer.gate, &x)?
                .gelu()
                .map_err(msg("gelu"))?;
            let u = linear_forward(&layer.up, &x)?;
            let gu = (g * u).map_err(msg("geglu"))?;
            let ff_out = rms(&linear_forward(&layer.down, &gu)?, &layer.post_ff_ln, c.eps)?;
            h = ((h + ff_out).map_err(msg("residual"))? * layer.scalar as f64)
                .map_err(msg("layer scalar"))?;
            states.push(h.clone());
        }
        // Last recorded state is overwritten with the final-normed output.
        let last = rms(&h, &self.final_norm, c.eps)?;
        *states.last_mut().unwrap() = last;

        // Stack [B, L, states*hidden], token-major.
        let stacked = Tensor::cat(&states, 2).map_err(msg("stack states"))?;
        // cat along dim gives state-major blocks; reorder to token-major:
        // [B,L,S,H] -> view [B,L,S,H] is what we want per token.
        let stacked = stacked
            .reshape((b, l, c.states(), c.hidden))
            .map_err(msg("stack reshape"))?;
        // states were concatenated as [s0(H), s1(H), ...] per token already
        // because cat dim=2 appends each state's H block per token row.
        let stacked = stacked
            .reshape((b, l, c.states() * c.hidden))
            .map_err(msg("stack reshape"))?;
        trim_rows(&stacked, &lens, l, c.states() * c.hidden)?
            .into_iter()
            .zip(&lens)
            .map(|(data, &len)| Embedding::new(len, c.states() * c.hidden, data))
            .collect()
    }
}

pub struct GemmaEncoder {
    id: String,
    model: Mutex<Model>,
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl GemmaEncoder {
    pub fn open(
        id: impl Into<String>,
        tokenizer_path: &Path,
        weights_path: &Path,
        cfg: GemmaConfig,
        device: DeviceKind,
        dtype_bf16: bool,
    ) -> Result<Self> {
        let tokenizer = load_tokenizer(tokenizer_path)?;
        let dev = device.to_device()?;
        let vb = load_vb(weights_path, dtype_bf16, &dev)?;
        Self::from_parts(id, cfg, &vb, dev, Some(tokenizer))
    }

    pub fn from_parts(
        id: impl Into<String>,
        cfg: GemmaConfig,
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
}

impl Encoder for GemmaEncoder {
    fn id(&self) -> &str {
        &self.id
    }
    fn dim(&self) -> usize {
        let m = self.model.lock().unwrap();
        m.cfg.states() * m.cfg.hidden
    }
    fn max_tokens(&self) -> usize {
        self.model.lock().unwrap().cfg.max_tokens
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg("encoder built without a tokenizer".into()))?;
        // LTX pipeline: strip, no special tokens (tokenizer adds no BOS).
        let enc = tokenizer
            .encode(prompt.trim(), false)
            .map_err(|e| Error::Msg(format!("tokenize: {e}")))?;
        let mut ids = enc.get_ids().to_vec();
        ids.truncate(self.max_tokens());
        Ok(ids)
    }
    fn encode_batch(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        self.model.lock().unwrap().forward(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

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
        let dev = Device::Cpu;
        let h = cfg.hidden;
        let mut ts: HashMap<String, Tensor> = HashMap::new();
        fn put(
            ts: &mut HashMap<String, Tensor>,
            dev: &Device,
            name: String,
            shape: (usize, usize),
        ) {
            ts.insert(name, Tensor::randn(0f32, 0.05, shape, dev).unwrap());
        }
        put(
            &mut ts,
            &dev,
            format!("{LM}.embed_tokens.weight"),
            (cfg.vocab, h),
        );
        ts.insert(
            format!("{LM}.norm.weight"),
            Tensor::ones(h, candle_core::DType::F32, &dev).unwrap(),
        );
        for l in 0..cfg.layers() {
            let p = format!("{LM}.layers.{l}");
            let (hd, kvh, has_v) = cfg.attn_dims(l);
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                ts.insert(
                    format!("{p}.{n}.weight"),
                    Tensor::ones(h, candle_core::DType::F32, &dev).unwrap(),
                );
            }
            ts.insert(
                format!("{p}.layer_scalar"),
                Tensor::ones(1, candle_core::DType::F32, &dev).unwrap(),
            );
            ts.insert(
                format!("{p}.self_attn.q_norm.weight"),
                Tensor::ones(hd, candle_core::DType::F32, &dev).unwrap(),
            );
            ts.insert(
                format!("{p}.self_attn.k_norm.weight"),
                Tensor::ones(hd, candle_core::DType::F32, &dev).unwrap(),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.self_attn.q_proj.weight"),
                (cfg.heads * hd, h),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.self_attn.k_proj.weight"),
                (kvh * hd, h),
            );
            if has_v {
                put(
                    &mut ts,
                    &dev,
                    format!("{p}.self_attn.v_proj.weight"),
                    (kvh * hd, h),
                );
            }
            put(
                &mut ts,
                &dev,
                format!("{p}.self_attn.o_proj.weight"),
                (h, cfg.heads * hd),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.mlp.gate_proj.weight"),
                (cfg.intermediate, h),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.mlp.up_proj.weight"),
                (cfg.intermediate, h),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.mlp.down_proj.weight"),
                (h, cfg.intermediate),
            );
        }
        let vb = VarBuilder::from_tensors(ts, candle_core::DType::F32, &dev);
        let enc = GemmaEncoder::from_parts("gemma-tiny@v1", cfg.clone(), &vb, dev, None).unwrap();
        assert_eq!(enc.dim(), 4 * 64);
        let single = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        let batched = enc
            .encode_batch(&[vec![9, 9, 9, 9, 9], vec![3, 4, 1]])
            .unwrap();
        assert_eq!(single[0].tokens, 3);
        for (a, b) in single[0].data.iter().zip(&batched[1].data) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
