//! CLIP text transformer: token + learned position embeddings, pre-LN
//! layers with biased q/k/v/out and a (quick-)GELU MLP, causal attention at
//! `head_dim^-0.5`, a final LayerNorm. Two weight layouts: HF's
//! `CLIPTextModel[WithProjection]` (`text_model.encoder.layers.*`, OpenAI
//! CLIP-L/14, OpenCLIP bigG as SD3's `text_encoder_2`) and open_clip's own
//! (`transformer.resblocks.*` with a fused `in_proj`; MMAudio's DFN5B
//! ViT-H-14), detected from the keys.
//!
//! Outputs ([`ClipOutput`]): every real token's final-LN hidden state; the
//! *pooled* row (the final-LN state at the first EOS: `argmax(ids)` in HF,
//! the same row since EOS 49407 is the largest id); open_clip's per-token
//! unit vectors over all positions (MMAudio's `patch_clip`); or SD3's pair,
//! the penultimate layer's states (`hidden_states[-2]`, no final norm) for
//! every position followed by one row, the projected pooled vector
//! (`text_embeds`).

use crate::backend::{Act, AttnParams, Backend, Weight};
use crate::models::{pad_batch, Loader};
use crate::weights::{HostData, HostTensor, WeightSource};
use encoder_core::{Embedding, Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipOutput {
    /// `[tokens, hidden]`, real tokens only.
    Hidden,
    /// `[1, hidden]` at the first EOS.
    Pooled,
    /// `[positions, hidden]`: every position's final-LN state, each L2-
    /// normalised (open_clip `encode_text` as MMAudio patches it).
    UnitTokens,
    /// `[tokens + 1, hidden]`: `hidden_states[-2]` of every token, then
    /// `text_projection(pooled)` as the last row (Stable Diffusion 3's
    /// `_get_clip_prompt_embeds`; needs `projection_dim == hidden`).
    Sd3,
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
    /// open_clip ViT-H-14's text tower (MMAudio's DFN5B-CLIP-ViT-H-14-384).
    pub fn open_clip_h14() -> Self {
        Self {
            hidden: 1024,
            intermediate: 4096,
            layers: 24,
            heads: 16,
            ..Self::clip_l(ClipOutput::UnitTokens)
        }
    }

    /// OpenCLIP ViT-bigG/14's text tower (SD3's `text_encoder_2`).
    pub fn clip_g(output: ClipOutput) -> Self {
        Self {
            hidden: 1280,
            intermediate: 5120,
            layers: 32,
            heads: 20,
            act: Act::GeluErf,
            ..Self::clip_l(output)
        }
    }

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
        let vocab = u("vocab_size", d.vocab);
        // Legacy OpenAI configs declare `eos_token_id: 2`; transformers then
        // pools at the highest id (`argmax(input_ids)`), `<|endoftext|>` =
        // the vocabulary's last id.
        let eos = match u("eos_token_id", d.eos as usize) {
            2 => vocab.saturating_sub(1),
            e => e,
        } as u32;
        Ok(Self {
            vocab,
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
            eos,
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
    /// `text_projection.weight` (no bias), for [`ClipOutput::Sd3`].
    projection: Option<Weight<B>>,
}

/// Rows `[from, from + n)` of a `[rows, cols]` tensor (open_clip's fused
/// `in_proj` split into q / k / v).
fn row_slice(t: &HostTensor, from: usize, n: usize) -> HostTensor {
    let cols: usize = t.shape[1..].iter().product::<usize>().max(1);
    let f = t.to_f32();
    let mut shape = t.shape.clone();
    shape[0] = n;
    HostTensor {
        shape,
        data: HostData::F32(f[from * cols..(from + n) * cols].to_vec()),
    }
}

impl<B: Backend> ClipModel<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: ClipConfig) -> Result<Self> {
        if src.contains("transformer.resblocks.0.attn.in_proj_weight") {
            return Self::load_open_clip(be, src, cfg);
        }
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
            projection: if cfg.output == ClipOutput::Sd3 {
                Some(ld.w("text_projection.weight", &[h, h])?)
            } else {
                None
            },
            layers,
            cfg,
        })
    }

    /// open_clip's layout: `token_embedding.weight`, `positional_embedding`,
    /// `transformer.resblocks.{i}.{ln_1, attn.in_proj_*, attn.out_proj,
    /// ln_2, mlp.c_fc, mlp.c_proj}`, `ln_final`.
    fn load_open_clip(be: &B, src: &dyn WeightSource, cfg: ClipConfig) -> Result<Self> {
        if cfg.output == ClipOutput::Sd3 {
            return Err(Error::Msg(
                "SD3 outputs need an HF CLIPTextModelWithProjection, not open_clip weights".into(),
            ));
        }
        let ld = Loader { be, src };
        let h = cfg.hidden;
        let ln = |name: &str| -> Result<LayerNorm<B>> {
            Ok(LayerNorm {
                w: ld.vec(&format!("{name}.weight"), h)?,
                b: ld.vec(&format!("{name}.bias"), h)?,
            })
        };
        let lin = |name: &str, out: usize, inp: usize| -> Result<Linear<B>> {
            Ok(Linear {
                w: ld.w(&format!("{name}.weight"), &[out, inp])?,
                b: ld.vec(&format!("{name}.bias"), out)?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("transformer.resblocks.{l}");
            let w = src.get(&format!("{p}.attn.in_proj_weight"), &[3 * h, h])?;
            let b = src.get(&format!("{p}.attn.in_proj_bias"), &[3 * h])?;
            let part = |i: usize| -> Result<Linear<B>> {
                Ok(Linear {
                    w: Weight::load(be, row_slice(&w, i * h, h))?,
                    b: be.upload(&row_slice(&b, i * h, h))?,
                })
            };
            layers.push(ClipLayer {
                ln1: ln(&format!("{p}.ln_1"))?,
                q: part(0)?,
                k: part(1)?,
                v: part(2)?,
                o: lin(&format!("{p}.attn.out_proj"), h, h)?,
                ln2: ln(&format!("{p}.ln_2"))?,
                fc1: lin(&format!("{p}.mlp.c_fc"), cfg.intermediate, h)?,
                fc2: lin(&format!("{p}.mlp.c_proj"), h, cfg.intermediate)?,
            });
        }
        Ok(Self {
            token: be.upload(&src.get("token_embedding.weight", &[cfg.vocab, h])?)?,
            position: be.upload(&src.get("positional_embedding", &[cfg.positions, h])?)?,
            final_ln: ln("ln_final")?,
            projection: None,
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
        let mut penultimate = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if c.output == ClipOutput::Sd3 && i + 1 == self.layers.len() {
                penultimate = Some(be.download_trim(&x, &lens, seq, h)?);
            }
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
        let first_eos = |ids: &[u32]| {
            ids.iter()
                .position(|&t| t == c.eos)
                .unwrap_or(ids.len() - 1)
        };
        if c.output == ClipOutput::Sd3 {
            let proj = self
                .projection
                .as_ref()
                .ok_or_else(|| Error::Msg("SD3 output without text_projection".into()))?;
            // Gather each prompt's pooled row on the host, project on the device.
            let finals = be.download_trim(&x, &lens, seq, h)?;
            let mut pooled = Vec::with_capacity(b * h);
            for (data, ids) in finals.iter().zip(batch) {
                let at = first_eos(ids);
                pooled.extend_from_slice(&data[at * h..(at + 1) * h]);
            }
            let pooled = be.upload(&HostTensor {
                shape: vec![b, h],
                data: HostData::F32(pooled),
            })?;
            let projected = be.download_trim(&be.linear(&pooled, b, proj)?, &vec![1; b], 1, h)?;
            let hidden = match penultimate {
                Some(p) => p,
                // A one-layer model's hidden_states[-2] is the embeddings.
                None => return Err(Error::Msg("SD3 output needs at least two layers".into())),
            };
            return hidden
                .into_iter()
                .zip(projected)
                .zip(batch)
                .map(|((mut rows, p), ids)| {
                    rows.extend_from_slice(&p);
                    Embedding::new(ids.len() + 1, h, rows)
                })
                .collect();
        }
        let rows_out = be.download_trim(&x, &lens, seq, h)?;
        rows_out
            .into_iter()
            .zip(batch)
            .map(|(mut data, ids)| match c.output {
                ClipOutput::Sd3 => unreachable!("returned above"),
                ClipOutput::UnitTokens => {
                    for row in data.chunks_mut(h) {
                        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                        row.iter_mut().for_each(|v| *v /= n);
                    }
                    Embedding::new(ids.len(), h, data)
                }
                ClipOutput::Hidden => Embedding::new(ids.len(), h, data),
                ClipOutput::Pooled => {
                    let at = first_eos(ids);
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
        reference_states(cfg, ts, ids).1
    }

    /// (`hidden_states` = embeddings then every layer's output, final-LN rows).
    #[allow(clippy::type_complexity)]
    fn reference_states(
        cfg: &ClipConfig,
        ts: &HashMap<String, HostTensor>,
        ids: &[u32],
    ) -> (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) {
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
        let mut states = vec![xs.clone()];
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
            states.push(xs.clone());
        }
        let fin = xs.iter().map(|x| ln(x, "final_layer_norm")).collect();
        (states, fin)
    }

    fn max_diff(a: &[f32], b: impl IntoIterator<Item = f64>) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y as f32).abs())
            .fold(0f32, f32::max)
    }

    /// SD3's pair: `hidden_states[-2]` per token, then `text_projection` of
    /// the final-LN row at the first EOS.
    #[test]
    fn sd3_output_is_the_penultimate_states_and_the_projected_pool() {
        let (mut cfg, mut ts) = tiny();
        cfg.output = ClipOutput::Sd3;
        let mut seed = 11u64;
        ts.insert(
            "text_projection.weight".into(),
            rand_tensor(&[16, 16], &mut seed),
        );
        let ids = vec![48u32, 5, 49, 0, 0];
        let (states, fin) = reference_states(&cfg, &ts, &ids);
        let m = ClipModel::load(&Cpu, &ts, cfg.clone()).unwrap();
        let out = m.forward(&Cpu, std::slice::from_ref(&ids)).unwrap();
        assert_eq!((out[0].tokens, out[0].dim), (ids.len() + 1, 16));
        let pen = &states[cfg.layers - 1];
        assert!(
            max_diff(
                &out[0].data[..ids.len() * 16],
                pen.iter().flatten().copied()
            ) < 1e-4
        );
        let w = ts["text_projection.weight"].to_f32();
        let pooled = &fin[2];
        let proj = (0..16).map(|o| {
            (0..16)
                .map(|i| pooled[i] * w[o * 16 + i] as f64)
                .sum::<f64>()
        });
        assert!(max_diff(&out[0].data[ids.len() * 16..], proj) < 1e-4);
    }

    /// The same tiny model in open_clip's layout (fused `in_proj`, other
    /// names) gives the same states; `UnitTokens` normalises each row.
    #[test]
    fn open_clip_layout_matches_and_unit_tokens_are_normalised() {
        let (mut cfg, ts) = tiny();
        let g = |k: &str| ts[&format!("text_model.{k}")].clone();
        let mut oc: HashMap<String, HostTensor> = HashMap::new();
        oc.insert(
            "token_embedding.weight".into(),
            g("embeddings.token_embedding.weight"),
        );
        oc.insert(
            "positional_embedding".into(),
            g("embeddings.position_embedding.weight"),
        );
        oc.insert("ln_final.weight".into(), g("final_layer_norm.weight"));
        oc.insert("ln_final.bias".into(), g("final_layer_norm.bias"));
        for l in 0..cfg.layers {
            let (hf, o) = (
                format!("encoder.layers.{l}"),
                format!("transformer.resblocks.{l}"),
            );
            for (a, b) in [
                ("layer_norm1", "ln_1"),
                ("layer_norm2", "ln_2"),
                ("self_attn.out_proj", "attn.out_proj"),
                ("mlp.fc1", "mlp.c_fc"),
                ("mlp.fc2", "mlp.c_proj"),
            ] {
                for t in ["weight", "bias"] {
                    oc.insert(format!("{o}.{b}.{t}"), g(&format!("{hf}.{a}.{t}")));
                }
            }
            for (t, shape) in [("weight", vec![48, 16]), ("bias", vec![48])] {
                let data: Vec<f32> = ["q_proj", "k_proj", "v_proj"]
                    .iter()
                    .flat_map(|n| g(&format!("{hf}.self_attn.{n}.{t}")).to_f32())
                    .collect();
                oc.insert(
                    format!("{o}.attn.in_proj_{t}"),
                    HostTensor {
                        shape,
                        data: HostData::F32(data),
                    },
                );
            }
        }
        cfg.output = ClipOutput::UnitTokens;
        let ids = vec![48u32, 5, 9, 49, 0, 0, 0, 0];
        let want = reference(&cfg, &ts, &ids);
        let out = ClipModel::load(&Cpu, &oc, cfg)
            .unwrap()
            .forward(&Cpu, &[ids])
            .unwrap();
        assert_eq!(out[0].tokens, 8);
        let unit = want.iter().flat_map(|r| {
            let n = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            r.iter().map(move |v| v / n).collect::<Vec<_>>()
        });
        assert!(max_diff(&out[0].data, unit) < 1e-4);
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

    #[test]
    fn legacy_eos_2_means_the_last_id() {
        let c = ClipConfig::from_hf_json(
            r#"{"text_config":{"vocab_size":49408,"eos_token_id":2}}"#,
            ClipOutput::Sd3,
        )
        .unwrap();
        assert_eq!(c.eos, 49_407);
    }
}
