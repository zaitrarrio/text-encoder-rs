//! CLIP text transformer (OpenAI CLIP-L/14, `CLIPTextModel`): token +
//! learned position embeddings, pre-LN layers with biased q/k/v/out and a
//! quick-GELU MLP, causal attention at `head_dim^-0.5`, a final LayerNorm.
//! No text projection (Flux, Kandinsky 5 and Stable Audio read the
//! un-projected outputs).
//!
//! Outputs: every real token's final-LN hidden state, or the *pooled* row:
//! the final-LN state at the first EOS (`argmax(ids)` in HF, the same row
//! since EOS 49407 is the largest id).

use crate::backend::{Act, AttnParams, Backend, Weight};
use crate::models::{pad_batch, Loader};
use crate::weights::WeightSource;
use encoder_core::{Embedding, Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipOutput {
    /// `[tokens, hidden]`, real tokens only.
    Hidden,
    /// `[1, hidden]` at the first EOS.
    Pooled,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClipConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub positions: usize,
    pub eps: f32,
    pub act: Act,
    pub eos: u32,
    pub output: ClipOutput,
}

impl ClipConfig {
    pub fn clip_l(output: ClipOutput) -> Self {
        Self {
            vocab: 49_408,
            hidden: 768,
            intermediate: 3072,
            layers: 12,
            heads: 12,
            positions: 77,
            eps: 1e-5,
            act: Act::QuickGelu,
            eos: 49_407,
            output,
        }
    }

    /// Fields from a `CLIPTextModel` (or full `CLIPModel`'s `text_config`)
    /// `config.json`, defaults from CLIP-L.
    pub fn from_hf_json(json: &str, output: ClipOutput) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| Error::Msg(format!("parse config.json: {e}")))?;
        let v = v.get("text_config").unwrap_or(&v);
        let d = Self::clip_l(output);
        let u = |key: &str, default: usize| -> usize {
            v.get(key)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(default)
        };
        let act = match v.get("hidden_act").and_then(|x| x.as_str()) {
            None | Some("quick_gelu") => Act::QuickGelu,
            Some("gelu") => Act::GeluErf,
            Some(other) => {
                return Err(Error::Msg(format!(
                    "CLIP hidden_act {other:?} is not supported"
                )))
            }
        };
        Ok(Self {
            vocab: u("vocab_size", d.vocab),
            hidden: u("hidden_size", d.hidden),
            intermediate: u("intermediate_size", d.intermediate),
            layers: u("num_hidden_layers", d.layers),
            heads: u("num_attention_heads", d.heads),
            positions: u("max_position_embeddings", d.positions),
            eps: v
                .get("layer_norm_eps")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(d.eps),
            act,
            eos: u("eos_token_id", d.eos as usize) as u32,
            output,
        })
    }

    pub fn out_dim(&self) -> usize {
        self.hidden
    }
}

struct LayerNorm<B: Backend> {
    w: B::Buf,
    b: B::Buf,
}

struct Linear<B: Backend> {
    w: Weight<B>,
    b: B::Buf,
}

struct ClipLayer<B: Backend> {
    ln1: LayerNorm<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    o: Linear<B>,
    ln2: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

pub struct ClipModel<B: Backend> {
    cfg: ClipConfig,
    token: B::Buf,
    position: B::Buf,
    layers: Vec<ClipLayer<B>>,
    final_ln: LayerNorm<B>,
}

impl<B: Backend> ClipModel<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: ClipConfig) -> Result<Self> {
        let ld = Loader { be, src };
        let pre = if src.contains("text_model.embeddings.token_embedding.weight") {
            "text_model."
        } else {
            ""
        };
        let h = cfg.hidden;
        let ln = |name: &str| -> Result<LayerNorm<B>> {
            Ok(LayerNorm {
                w: ld.vec(&format!("{pre}{name}.weight"), h)?,
                b: ld.vec(&format!("{pre}{name}.bias"), h)?,
            })
        };
        let lin = |name: &str, out: usize, inp: usize| -> Result<Linear<B>> {
            Ok(Linear {
                w: ld.w(&format!("{pre}{name}.weight"), &[out, inp])?,
                b: ld.vec(&format!("{pre}{name}.bias"), out)?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("encoder.layers.{l}");
            layers.push(ClipLayer {
                ln1: ln(&format!("{p}.layer_norm1"))?,
                q: lin(&format!("{p}.self_attn.q_proj"), h, h)?,
                k: lin(&format!("{p}.self_attn.k_proj"), h, h)?,
                v: lin(&format!("{p}.self_attn.v_proj"), h, h)?,
                o: lin(&format!("{p}.self_attn.out_proj"), h, h)?,
                ln2: ln(&format!("{p}.layer_norm2"))?,
                fc1: lin(&format!("{p}.mlp.fc1"), cfg.intermediate, h)?,
                fc2: lin(&format!("{p}.mlp.fc2"), h, cfg.intermediate)?,
            });
        }
        Ok(Self {
            token: be.upload(&src.get(
                &format!("{pre}embeddings.token_embedding.weight"),
                &[cfg.vocab, h],
            )?)?,
            position: be.upload(&src.get(
                &format!("{pre}embeddings.position_embedding.weight"),
                &[cfg.positions, h],
            )?)?,
            final_ln: ln("final_layer_norm")?,
            layers,
            cfg,
        })
    }

    pub fn forward(&self, be: &B, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ids) = batch.iter().find(|ids| ids.len() > c.positions) {
            return Err(Error::Msg(format!(
                "CLIP takes at most {} tokens, got {}",
                c.positions,
                ids.len()
            )));
        }
        let (ids, lens, seq) = pad_batch(batch, c.vocab)?;
        let (b, rows, h) = (batch.len(), batch.len() * seq, c.hidden);
        let hd = h / c.heads;
        let positions: Vec<u32> = (0..rows).map(|r| (r % seq) as u32).collect();
        let mut x = be.add(
            &be.embed(&self.token, h, &ids, 1.0)?,
            &be.embed(&self.position, h, &positions, 1.0)?,
        )?;
        let lin = |x: &B::Buf, l: &Linear<B>| -> Result<B::Buf> {
            be.bias_add(&be.linear(x, rows, &l.w)?, rows, &l.b)
        };
        let ln = |x: &B::Buf, n: &LayerNorm<B>| be.layer_norm(x, rows, h, &n.w, &n.b, c.eps);
        for layer in &self.layers {
            let y = ln(&x, &layer.ln1)?;
            let (q, k, v) = (lin(&y, &layer.q)?, lin(&y, &layer.k)?, lin(&y, &layer.v)?);
            let ctx = be.attention(
                &q,
                &k,
                &v,
                &AttnParams {
                    batch: b,
                    seq,
                    heads: c.heads,
                    kv_heads: c.heads,
                    head_dim: hd,
                    scale: (hd as f32).powf(-0.5),
                    causal: true,
                    softcap: 0.0,
                },
                &lens,
                None,
            )?;
            x = be.add(&x, &lin(&ctx, &layer.o)?)?;
            let y = ln(&x, &layer.ln2)?;
            let y = lin(&be.act(&lin(&y, &layer.fc1)?, c.act)?, &layer.fc2)?;
            x = be.add(&x, &y)?;
        }
        let x = ln(&x, &self.final_ln)?;
        let rows_out = be.download_trim(&x, &lens, seq, h)?;
        rows_out
            .into_iter()
            .zip(batch)
            .map(|(data, ids)| match c.output {
                ClipOutput::Hidden => Embedding::new(ids.len(), h, data),
                ClipOutput::Pooled => {
                    let at = ids
                        .iter()
                        .position(|&t| t == c.eos)
                        .unwrap_or(ids.len() - 1);
                    Embedding::new(1, h, data[at * h..(at + 1) * h].to_vec())
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Cpu;
    use crate::weights::{HostData, HostTensor};
    use std::collections::HashMap;

    fn rand_tensor(shape: &[usize], seed: &mut u64) -> HostTensor {
        let numel: usize = shape.iter().product();
        let data = (0..numel)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((*seed >> 33) as f32) / (1u64 << 31) as f32 - 1.0) * 0.2
            })
            .collect();
        HostTensor {
            shape: shape.to_vec(),
            data: HostData::F32(data),
        }
    }

    fn tiny() -> (ClipConfig, HashMap<String, HostTensor>) {
        let cfg = ClipConfig {
            vocab: 50,
            hidden: 16,
            intermediate: 32,
            layers: 2,
            heads: 2,
            positions: 8,
            eps: 1e-5,
            act: Act::QuickGelu,
            eos: 49,
            output: ClipOutput::Hidden,
        };
        let mut seed = 3u64;
        let mut ts = HashMap::new();
        let mut put = |k: &str, s: &[usize]| {
            ts.insert(format!("text_model.{k}"), rand_tensor(s, &mut seed));
        };
        put("embeddings.token_embedding.weight", &[50, 16]);
        put("embeddings.position_embedding.weight", &[8, 16]);
        put("final_layer_norm.weight", &[16]);
        put("final_layer_norm.bias", &[16]);
        for l in 0..2 {
            let p = format!("encoder.layers.{l}");
            for n in ["layer_norm1", "layer_norm2"] {
                put(&format!("{p}.{n}.weight"), &[16]);
                put(&format!("{p}.{n}.bias"), &[16]);
            }
            for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                put(&format!("{p}.self_attn.{n}.weight"), &[16, 16]);
                put(&format!("{p}.self_attn.{n}.bias"), &[16]);
            }
            put(&format!("{p}.mlp.fc1.weight"), &[32, 16]);
            put(&format!("{p}.mlp.fc1.bias"), &[32]);
            put(&format!("{p}.mlp.fc2.weight"), &[16, 32]);
            put(&format!("{p}.mlp.fc2.bias"), &[16]);
        }
        (cfg, ts)
    }

    /// Independent f64 transcription of `CLIPTextTransformer`.
    fn reference(cfg: &ClipConfig, ts: &HashMap<String, HostTensor>, ids: &[u32]) -> Vec<Vec<f64>> {
        let g = |k: &str| -> Vec<f64> {
            ts[&format!("text_model.{k}")]
                .to_f32()
                .iter()
                .map(|&v| v as f64)
                .collect()
        };
        let (h, n, heads) = (cfg.hidden, ids.len(), cfg.heads);
        let hd = h / heads;
        let ln = |x: &[f64], name: &str| -> Vec<f64> {
            let (w, b) = (g(&format!("{name}.weight")), g(&format!("{name}.bias")));
            let m = x.iter().sum::<f64>() / h as f64;
            let var = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / h as f64;
            let inv = 1.0 / (var + cfg.eps as f64).sqrt();
            (0..h).map(|i| (x[i] - m) * inv * w[i] + b[i]).collect()
        };
        let lin = |x: &[f64], name: &str, out: usize| -> Vec<f64> {
            let (w, b) = (g(&format!("{name}.weight")), g(&format!("{name}.bias")));
            (0..out)
                .map(|o| b[o] + (0..x.len()).map(|i| x[i] * w[o * x.len() + i]).sum::<f64>())
                .collect()
        };
        let (tok, pos) = (
            g("embeddings.token_embedding.weight"),
            g("embeddings.position_embedding.weight"),
        );
        let mut xs: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..h)
                    .map(|d| tok[ids[i] as usize * h + d] + pos[i * h + d])
                    .collect()
            })
            .collect();
        for l in 0..cfg.layers {
            let p = format!("encoder.layers.{l}");
            let ys: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| ln(x, &format!("{p}.layer_norm1")))
                .collect();
            let proj = |nm: &str| -> Vec<Vec<f64>> {
                ys.iter()
                    .map(|y| lin(y, &format!("{p}.self_attn.{nm}"), h))
                    .collect()
            };
            let (q, k, v) = (proj("q_proj"), proj("k_proj"), proj("v_proj"));
            for i in 0..n {
                let mut ctx = vec![0f64; h];
                for hh in 0..heads {
                    let s: Vec<f64> = (0..=i)
                        .map(|j| {
                            (0..hd)
                                .map(|e| q[i][hh * hd + e] * k[j][hh * hd + e])
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
                    for (j, sj) in s.iter().enumerate() {
                        for e in 0..hd {
                            ctx[hh * hd + e] += (sj - m).exp() / z * v[j][hh * hd + e];
                        }
                    }
                }
                let o = lin(&ctx, &format!("{p}.self_attn.out_proj"), h);
                xs[i].iter_mut().zip(o).for_each(|(a, b)| *a += b);
            }
            for x in xs.iter_mut() {
                let y = ln(x, &format!("{p}.layer_norm2"));
                let f1: Vec<f64> = lin(&y, &format!("{p}.mlp.fc1"), cfg.intermediate)
                    .iter()
                    .map(|&a| a / (1.0 + (-1.702 * a).exp()))
                    .collect();
                let f2 = lin(&f1, &format!("{p}.mlp.fc2"), h);
                x.iter_mut().zip(f2).for_each(|(a, b)| *a += b);
            }
        }
        xs.iter().map(|x| ln(x, "final_layer_norm")).collect()
    }

    #[test]
    fn hidden_and_pooled_match_the_reference() {
        let (cfg, ts) = tiny();
        let ids = vec![48u32, 5, 9, 49, 0];
        let want = reference(&cfg, &ts, &ids);
        let m = ClipModel::load(&Cpu, &ts, cfg.clone()).unwrap();
        let out = m.forward(&Cpu, std::slice::from_ref(&ids)).unwrap();
        let flat: Vec<f32> = want.iter().flatten().map(|&v| v as f32).collect();
        let d = out[0]
            .data
            .iter()
            .zip(&flat)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(d < 1e-4, "max diff {d}");
        let pooled = ClipModel::load(
            &Cpu,
            &ts,
            ClipConfig {
                output: ClipOutput::Pooled,
                ..cfg
            },
        )
        .unwrap();
        let p = pooled
            .forward(&Cpu, &[vec![1, 2, 3, 4, 5, 6, 7], ids.clone()])
            .unwrap();
        assert_eq!((p[1].tokens, p[1].dim), (1, 16));
        assert_eq!(p[1].data, out[0].data[3 * 16..4 * 16]);
        assert!(m.forward(&Cpu, &[vec![1; 9]]).is_err());
    }

    #[test]
    fn config_reads_text_config() {
        let c = ClipConfig::from_hf_json(
            r#"{"text_config":{"hidden_size":1280,"num_hidden_layers":32,"hidden_act":"gelu"}}"#,
            ClipOutput::Pooled,
        )
        .unwrap();
        assert_eq!((c.hidden, c.layers, c.act), (1280, 32, Act::GeluErf));
        assert_eq!(c.eos, 49_407);
    }
}
