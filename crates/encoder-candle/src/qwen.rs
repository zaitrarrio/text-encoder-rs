//! Qwen3-VL-32B text encoder (MiniMax H3): prompt tokenized alone, no
//! special tokens, first `output_layer` (50) language layers, hidden
//! state out with no final norm. Text-only path; vision references are
//! not served by this endpoint. Math follows h3-text's conditioner.

use crate::decoder::*;
use crate::{msg, DeviceKind};
use candle_core::{Device, Tensor};
use candle_nn::{Linear, VarBuilder};
use encoder_core::{Embedding, Encoder, Error, Result};
use std::path::Path;
use std::sync::Mutex;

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
    /// Qwen3-VL-32B as H3 packs it (`text_encoder/`).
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

struct Layer {
    ln1: Tensor,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    ln2: Tensor,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct Model {
    cfg: QwenConfig,
    embed: Tensor,
    layers: Vec<Layer>,
    device: Device,
}

const LM: &str = "model.language_model";

impl Model {
    fn load(cfg: QwenConfig, vb: &VarBuilder, device: Device) -> Result<Self> {
        let w = Weights { vb };
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let embed = w.get((cfg.vocab, h), &format!("{LM}.embed_tokens.weight"))?;
        let mut layers = Vec::with_capacity(cfg.output_layer);
        for l in 0..cfg.output_layer {
            let p = format!("{LM}.layers.{l}");
            layers.push(Layer {
                ln1: w.get1(h, &format!("{p}.input_layernorm.weight"))?,
                q: w.lin(cfg.heads * hd, h, &format!("{p}.self_attn.q_proj.weight"))?,
                k: w.lin(
                    cfg.kv_heads * hd,
                    h,
                    &format!("{p}.self_attn.k_proj.weight"),
                )?,
                v: w.lin(
                    cfg.kv_heads * hd,
                    h,
                    &format!("{p}.self_attn.v_proj.weight"),
                )?,
                o: w.lin(h, cfg.heads * hd, &format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: w.get1(hd, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: w.get1(hd, &format!("{p}.self_attn.k_norm.weight"))?,
                ln2: w.get1(h, &format!("{p}.post_attention_layernorm.weight"))?,
                gate: w.lin(cfg.intermediate, h, &format!("{p}.mlp.gate_proj.weight"))?,
                up: w.lin(cfg.intermediate, h, &format!("{p}.mlp.up_proj.weight"))?,
                down: w.lin(h, cfg.intermediate, &format!("{p}.mlp.down_proj.weight"))?,
            });
        }
        Ok(Self {
            cfg,
            embed,
            layers,
            device,
        })
    }

    fn forward(&self, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        let dev = &self.device;
        let (mut h, lens, l) = embed(&self.embed, batch, c.vocab, dev)?;
        let b = batch.len();
        let mask = causal_mask(&lens, l, h.dtype(), dev)?;
        let scale = 1.0 / (c.head_dim as f64).sqrt();
        for layer in &self.layers {
            let x = rms(&h, &layer.ln1, c.eps)?;
            let q = split_heads(linear_forward(&layer.q, &x)?, b, l, c.heads, c.head_dim)?;
            let k = split_heads(linear_forward(&layer.k, &x)?, b, l, c.kv_heads, c.head_dim)?;
            let v = split_heads(linear_forward(&layer.v, &x)?, b, l, c.kv_heads, c.head_dim)?;
            let q = rope(
                &rms(&q, &layer.q_norm, c.eps)?,
                c.rope_theta,
                c.head_dim / 2,
                dev,
            )?;
            let k = rope(
                &rms(&k, &layer.k_norm, c.eps)?,
                c.rope_theta,
                c.head_dim / 2,
                dev,
            )?;
            let k = repeat_kv(&k, c.heads, c.kv_heads)?;
            let v = repeat_kv(&v, c.heads, c.kv_heads)?;
            let scores = (q
                .matmul(&k.transpose(2, 3).map_err(msg("attn"))?)
                .and_then(|s| s * scale)
                .and_then(|s| s.broadcast_add(&mask)))
            .map_err(msg("attn"))?;
            let attn = candle_nn::ops::softmax_last_dim(&scores).map_err(msg("softmax"))?;
            let ctx = attn
                .matmul(&v)
                .and_then(|t| t.transpose(1, 2))
                .and_then(|t| t.reshape((b, l, c.heads * c.head_dim)))
                .map_err(msg("attn out"))?;
            h = (h + linear_forward(&layer.o, &ctx)?).map_err(msg("residual"))?;

            let x = rms(&h, &layer.ln2, c.eps)?;
            let g = linear_forward(&layer.gate, &x)?
                .silu()
                .map_err(msg("silu"))?;
            let u = linear_forward(&layer.up, &x)?;
            let gu = (g * u).map_err(msg("swiglu"))?;
            h = (h + linear_forward(&layer.down, &gu)?).map_err(msg("residual"))?;
        }
        // Hidden state after output_layer layers, no final norm.
        trim_rows(&h, &lens, l, c.hidden)?
            .into_iter()
            .zip(&lens)
            .map(|(data, &len)| Embedding::new(len, c.hidden, data))
            .collect()
    }
}

pub struct QwenEncoder {
    id: String,
    model: Mutex<Model>,
    tokenizer: Option<tokenizers::Tokenizer>,
}

impl QwenEncoder {
    pub fn open(
        id: impl Into<String>,
        tokenizer_path: &Path,
        weights_path: &Path,
        cfg: QwenConfig,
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
        cfg: QwenConfig,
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

impl Encoder for QwenEncoder {
    fn id(&self) -> &str {
        &self.id
    }
    fn dim(&self) -> usize {
        self.model.lock().unwrap().cfg.hidden
    }
    fn max_tokens(&self) -> usize {
        self.model.lock().unwrap().cfg.max_tokens
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg("encoder built without a tokenizer".into()))?;
        // H3 presentation, text-only: prompt alone, no special tokens.
        let enc = tokenizer
            .encode(prompt, false)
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
        let dev = Device::Cpu;
        let (h, hd) = (cfg.hidden, cfg.head_dim);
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
        for l in 0..cfg.output_layer {
            let p = format!("{LM}.layers.{l}");
            ts.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones(h, candle_core::DType::F32, &dev).unwrap(),
            );
            ts.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones(h, candle_core::DType::F32, &dev).unwrap(),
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
                (cfg.kv_heads * hd, h),
            );
            put(
                &mut ts,
                &dev,
                format!("{p}.self_attn.v_proj.weight"),
                (cfg.kv_heads * hd, h),
            );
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
        let enc = QwenEncoder::from_parts("qwen-tiny@v1", cfg, &vb, dev, None).unwrap();
        let single = enc.encode_batch(&[vec![3, 4, 1]]).unwrap();
        let batched = enc
            .encode_batch(&[vec![9, 9, 9, 9, 9], vec![3, 4, 1]])
            .unwrap();
        assert_eq!(single[0].tokens, 3);
        assert_eq!(single[0].dim, h);
        // Causal + right-pad mask: batching must not change a sequence.
        for (a, b) in single[0].data.iter().zip(&batched[1].data) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}
