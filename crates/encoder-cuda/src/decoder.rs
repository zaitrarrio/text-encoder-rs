//! Decoder-only language models used as text encoders: one causal forward,
//! hidden states out. One implementation covers the families the video
//! models condition on (the same split as fastvideo-rs's `llm.rs`
//! `DecoderConfig`):
//!
//! - Gemma 2 (SANA-Video) and Gemma 3 (LTX-2): `x * (1 + w)` norms (the
//!   offset is folded into the weights at load), four norms per layer,
//!   GELU-tanh, embeddings scaled; Gemma 2 soft-caps the attention logits,
//!   Gemma 3 has q/k norms and linear-scaled RoPE on its global layers.
//! - Qwen3 / Qwen3-VL text (Flux2 klein, Lingbot, Z-Image, the recovered
//!   H3 8B): q/k norms, SwiGLU.
//! - Qwen2.5-VL text (HunyuanVideo 1.5, Kandinsky 5): q/k/v biases, no q/k
//!   norm.
//! - Mistral 3 (Flux2 dev): no biases, no q/k norm.
//!
//! The output is a list of *taps* in HF `output_hidden_states` numbering:
//! tap 0 is the (scaled) embeddings, tap k the residual after layer k, and
//! tap `layers` the final-normed output. Several taps are stacked per token,
//! tap-major (`[tap0 | tap1 | …]`, each `hidden` wide). Layers past the last
//! tap are never loaded.
//!
//! Text-only M-RoPE (Qwen-VL) is a plain rotary: the three axes carry the
//! same position. Sliding windows are not applied: every preset's token cap
//! is within its window, so windowed and plain causal attention agree.

use crate::backend::{AttnParams, Backend, Gate, HeadNorm, Rope, Weight};
use crate::models::{pad_batch, Loader};
use crate::weights::{HostData, HostTensor, WeightSource};
use encoder_core::{Embedding, Error, Result};

/// Which rows of the forward a request gets back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rows {
    /// Every real token.
    Real,
    /// Drop the first `n` rows (a chat template's system prefix).
    Crop(usize),
    /// The ids arrive padded with `pad` to a fixed length; trailing pads are
    /// masked as keys (causal + key padding) but their rows are returned:
    /// the DiT reads all of them (Flux2).
    Padded { pad: u32 },
    /// SANA's `select_index = [0] + range(padded_len - max_seq + 1,
    /// padded_len)`, restricted to real tokens.
    Sana { max_seq: usize, padded_len: usize },
}

/// A low-rank delta folded into chosen linears at load:
/// `W += scale * up @ down` (ComfyUI `lora_down [r, in]`, `lora_up [out, r]`
/// under `layers.N.<suffix>`).
#[derive(Debug, Clone, PartialEq)]
pub struct Lora {
    pub layers: Vec<usize>,
    pub suffixes: Vec<String>,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecoderConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    /// Added to every RMSNorm weight at load (1 for Gemma's `1 + w`).
    pub norm_offset: f32,
    /// Gemma's post-attention and post-FFN norms.
    pub sandwich: bool,
    pub qk_norm: bool,
    pub gate: Gate,
    pub embed_scale: f32,
    pub attn_scale: f32,
    /// Attention logit soft-cap (Gemma 2: 50); 0 = none.
    pub softcap: f32,
    /// One rotary per layer; its length is the model's layer count.
    pub ropes: Vec<Rope>,
    /// Key prefix before `.layers.N`, `.embed_tokens.weight`, `.norm.weight`
    /// (may be empty).
    pub prefix: String,
    /// HF hidden-state indices, ascending.
    pub taps: Vec<usize>,
    pub max_tokens: usize,
    pub rows: Rows,
    pub lora: Option<Lora>,
    /// The recovered H3 8B's conditioning adapter after the tap:
    /// `proj(xn) + up(silu(down(xn)))`, `xn = RMSNorm(x; norm.weight)`,
    /// `(bottleneck, out)` widths.
    pub adapter: Option<(usize, usize)>,
    /// Whether tap `layers` is the final-normed output (HF's last
    /// `hidden_states`); false: the last layer's raw residual (the
    /// recovered H3 8B ships no final norm).
    pub final_norm: bool,
}

impl DecoderConfig {
    pub fn layers(&self) -> usize {
        self.ropes.len()
    }

    /// Width of one returned row.
    pub fn out_dim(&self) -> usize {
        match self.adapter {
            Some((_, out)) => out,
            None => self.taps.len() * self.hidden,
        }
    }

    fn key(&self, rest: &str) -> String {
        if self.prefix.is_empty() {
            rest.to_string()
        } else {
            format!("{}.{rest}", self.prefix)
        }
    }

    /// Use the first prefix whose `embed_tokens.weight` the checkpoint has
    /// (packs differ on `model.` / `model.language_model.` / none).
    pub fn resolve_prefix(&mut self, src: &dyn WeightSource, candidates: &[&str]) -> Result<()> {
        for &p in candidates {
            self.prefix = p.to_string();
            if src.contains(&self.key("embed_tokens.weight")) {
                return Ok(());
            }
        }
        Err(Error::Msg(format!(
            "no embed_tokens.weight under any of the prefixes {candidates:?}"
        )))
    }

    fn validate(&self) -> Result<()> {
        let n = self.layers();
        if self.taps.is_empty()
            || self.taps.windows(2).any(|w| w[0] >= w[1])
            || self.taps.iter().any(|&t| t > n)
        {
            return Err(Error::Msg(format!(
                "taps {:?} must be ascending and within 0..={n}",
                self.taps
            )));
        }
        if self.adapter.is_some() && self.taps.len() != 1 {
            return Err(Error::Msg("the conditioning adapter takes one tap".into()));
        }
        Ok(())
    }
}

/// Gemma's `(i + 1) % 6 == 0` global layers among sliding ones.
fn gemma_ropes(layers: usize, local: Rope, global: Rope, every: usize) -> Vec<Rope> {
    (0..layers)
        .map(|i| if (i + 1) % every == 0 { global } else { local })
        .collect()
}

fn bf16_round(x: f32) -> f32 {
    crate::weights::bf16_to_f32(crate::weights::f32_to_bf16(x))
}

fn qwen(
    vocab: usize,
    hidden: usize,
    intermediate: usize,
    layers: usize,
    (heads, kv_heads): (usize, usize),
    theta: f64,
    qk_norm: bool,
) -> DecoderConfig {
    let head_dim = 128;
    DecoderConfig {
        vocab,
        hidden,
        intermediate,
        heads,
        kv_heads,
        head_dim,
        eps: 1e-6,
        norm_offset: 0.0,
        sandwich: false,
        qk_norm,
        gate: Gate::Silu,
        embed_scale: 1.0,
        attn_scale: (head_dim as f32).powf(-0.5),
        softcap: 0.0,
        ropes: vec![Rope::full(theta, head_dim); layers],
        prefix: "model".into(),
        taps: vec![layers],
        max_tokens: 512,
        rows: Rows::Real,
        lora: None,
        adapter: None,
        final_norm: true,
    }
}

impl DecoderConfig {
    /// Gemma-3-12B text tower (LTX-2 / LTX-2.3): 49 taps (embeddings, 47
    /// layer outputs, the final-normed output), raw (the 19B / 22B
    /// normalisations belong to the consumer's connectors). Embeddings
    /// scaled by bf16(sqrt(3840)) = 62.0, as transformers does for a bf16
    /// checkpoint.
    pub fn gemma3_12b() -> Self {
        let head_dim = 256;
        let layers = 48;
        Self {
            vocab: 262_208,
            hidden: 3840,
            intermediate: 15_360,
            heads: 16,
            kv_heads: 8,
            head_dim,
            eps: 1e-6,
            norm_offset: 1.0,
            sandwich: true,
            qk_norm: true,
            gate: Gate::GeluTanh,
            embed_scale: bf16_round((3840f32).sqrt()),
            attn_scale: (256f32).powf(-0.5),
            softcap: 0.0,
            ropes: gemma_ropes(
                layers,
                Rope::full(1e4, head_dim),
                Rope {
                    pos_div: 8.0,
                    ..Rope::full(1e6, head_dim)
                },
                6,
            ),
            prefix: "language_model.model".into(),
            taps: (0..=layers).collect(),
            max_tokens: 1024,
            rows: Rows::Real,
            lora: None,
            adapter: None,
            final_norm: true,
        }
    }

    /// Gemma-2-2B (SANA-Video): last hidden state after the final norm,
    /// logit soft-cap 50, embeddings ×48. `padded_len` comes from the CHI
    /// template's token count at open time.
    pub fn gemma2_2b_sana(padded_len: usize) -> Self {
        let head_dim = 256;
        let layers = 26;
        Self {
            vocab: 256_000,
            hidden: 2304,
            intermediate: 9216,
            heads: 8,
            kv_heads: 4,
            head_dim,
            eps: 1e-6,
            norm_offset: 1.0,
            sandwich: true,
            qk_norm: false,
            gate: Gate::GeluTanh,
            embed_scale: (2304f32).sqrt(),
            attn_scale: (256f32).powf(-0.5),
            softcap: 50.0,
            ropes: vec![Rope::full(1e4, head_dim); layers],
            prefix: String::new(),
            taps: vec![layers],
            max_tokens: padded_len,
            rows: Rows::Sana {
                max_seq: SANA_MAX_SEQUENCE_LENGTH,
                padded_len,
            },
            lora: None,
            adapter: None,
            final_norm: true,
        }
    }

    /// Qwen2.5-VL-7B text, `hidden_states[-3]` (tap 26, pre-norm), the
    /// system prefix cropped (HunyuanVideo 1.5: 108, Kandinsky 5: 129).
    pub fn qwen25_vl_7b(crop: usize, max_tokens: usize) -> Self {
        let mut c = qwen(152_064, 3584, 18_944, 28, (28, 4), 1e6, false);
        c.taps = vec![26];
        c.rows = Rows::Crop(crop);
        c.max_tokens = max_tokens;
        c
    }

    /// Qwen3-VL-4B text (Lingbot): final-normed output, template prefix
    /// cropped (count computed from the template at open time).
    pub fn qwen3_vl_4b_lingbot(crop: usize) -> Self {
        let mut c = qwen(151_936, 2560, 9728, 36, (32, 8), 5e6, true);
        c.prefix = "model.language_model".into();
        c.rows = Rows::Crop(crop);
        c.max_tokens = LINGBOT_MAX_TOKENS;
        c
    }

    /// Z-Image as fastvideo-rs runs it: the Qwen3-VL-4B text config
    /// (θ = 5e6), `hidden_states[-3]` (tap 34), no crop, 512 tokens.
    pub fn qwen3_4b_zimage() -> Self {
        let mut c = qwen(151_936, 2560, 9728, 36, (32, 8), 5e6, true);
        c.taps = vec![34];
        c
    }

    /// Flux2 klein text encoders: Qwen3-4B / -8B (θ = 1e6), taps 9 / 18 /
    /// 27 stacked, padded to 512 with `<|endoftext|>` (151643).
    pub fn qwen3_flux2(eight_b: bool) -> Self {
        let (hidden, intermediate) = if eight_b {
            (4096, 12_288)
        } else {
            (2560, 9728)
        };
        let mut c = qwen(151_936, hidden, intermediate, 36, (32, 8), 1e6, true);
        c.taps = vec![9, 18, 27];
        c.rows = Rows::Padded { pad: 151_643 };
        c
    }

    /// Mistral-Small-3.1-24B (Flux2 dev): taps 10 / 20 / 30 stacked,
    /// padded to 512 with 0.
    pub fn mistral3_24b_flux2() -> Self {
        let mut c = qwen(131_072, 5120, 32_768, 40, (32, 8), 1e9, false);
        c.eps = 1e-5;
        c.taps = vec![10, 20, 30];
        c.rows = Rows::Padded { pad: 0 };
        c
    }

    /// SearchingMan's recovered Qwen3-VL-8B for MiniMax-H3: 24 layers, ARA
    /// LoRA (r 16, α 16) folded into layers 16–23, the un-normed tap 24,
    /// then the 4096 → 5120 conditioning adapter.
    pub fn qwen3_vl_8b_h3_recovered() -> Self {
        let mut c = qwen(151_936, 4096, 12_288, 24, (32, 8), 5e6, true);
        c.taps = vec![24];
        c.max_tokens = 1024;
        c.lora = Some(Lora {
            layers: (16..24).collect(),
            suffixes: [
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
            .map(String::from)
            .to_vec(),
            // alpha 16 over rank 16.
            scale: 1.0,
        });
        c.adapter = Some((256, 5120));
        c.final_norm = false;
        c
    }
}

/// SANA's `max_sequence_length`.
pub const SANA_MAX_SEQUENCE_LENGTH: usize = 300;
/// Lingbot's tokenizer cap (fastvideo-rs `lingbot/config.rs`).
pub const LINGBOT_MAX_TOKENS: usize = 37_698;

/// SANA's `complex_human_instruction`, joined with `"\n"`; the prompt is
/// appended to it.
pub const SANA_CHI: [&str; 8] = [
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for video generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, motion, and temporal relationships to create vivid and dynamic scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat slowly settling into a curled position, peacefully falling asleep on a warm sunny windowsill, with gentle sunlight filtering through surrounding pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps gradually lighting up, a diverse crowd of people in colorful clothing walking past, and a double-decker bus smoothly passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
];

/// HunyuanVideo 1.5's Qwen system message (fastvideo-rs reuses it for
/// Kandinsky 5 and Z-Image); the prompt follows after `"\n"`.
pub const HUNYUAN_SYSTEM_MESSAGE: &str = "You are a helpful assistant. Describe the video by detailing the following aspects: 1. The main content and theme of the video. 2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. 3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. 4. background environment, light, style and atmosphere. 5. camera angles, movements, and transitions used in the video.";

/// Lingbot's Qwen3-VL prompt template; the prompt replaces `{}`.
pub const LINGBOT_TEMPLATE: &str = "<|im_start|>system\nGiven a user input that may include a text prompt alone, a text prompt with an image reference, or a text prompt with a video reference or a video reference alone, generate an \"Enhanced prompt\" that provides detailed visual descriptions suitable for video generation. Evaluate the level of detail in the user's input: if it is simple, enrich it by adding specifics about colors, shapes, sizes, textures, lighting, motion dynamics, camera movement, temporal progression, and spatial relationships to create vivid, concrete, and temporally coherent scenes to create vivid and concrete scenes. Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";

/// Flux2's Mistral system prompt.
pub const FLUX2_SYSTEM_MESSAGE: &str = "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation.";

struct Layer<B: Backend> {
    in_ln: B::Buf,
    post_attn_ln: B::Buf,
    /// Gemma only: `pre_feedforward_layernorm`, `post_feedforward_layernorm`.
    ff_lns: Option<(B::Buf, B::Buf)>,
    q: Weight<B>,
    k: Weight<B>,
    v: Weight<B>,
    o: Weight<B>,
    qkv_bias: Option<(B::Buf, B::Buf, B::Buf)>,
    qk_norm: Option<(B::Buf, B::Buf)>,
    gate: Weight<B>,
    up: Weight<B>,
    down: Weight<B>,
}

struct Adapter<B: Backend> {
    norm: B::Buf,
    proj: Weight<B>,
    down: Weight<B>,
    up: Weight<B>,
}

pub struct DecoderModel<B: Backend> {
    cfg: DecoderConfig,
    embed: B::Buf,
    layers: Vec<Layer<B>>,
    final_norm: Option<B::Buf>,
    adapter: Option<Adapter<B>>,
}

/// Host `w[out, in] += scale * up[out, r] @ down[r, in]`.
pub fn fold_lora(w: &mut [f32], down: &[f32], up: &[f32], out: usize, inp: usize, scale: f32) {
    let r = down.len() / inp;
    for o in 0..out {
        let row = &mut w[o * inp..(o + 1) * inp];
        for k in 0..r {
            let a = scale * up[o * r + k];
            if a == 0.0 {
                continue;
            }
            for (wv, dv) in row.iter_mut().zip(&down[k * inp..(k + 1) * inp]) {
                *wv += a * dv;
            }
        }
    }
}

impl<B: Backend> DecoderModel<B> {
    pub fn load(be: &B, src: &dyn WeightSource, cfg: DecoderConfig) -> Result<Self> {
        cfg.validate()?;
        let ld = Loader { be, src };
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let norm = |name: &str, n: usize| -> Result<B::Buf> {
            let t = src.get(name, &[n])?;
            if cfg.norm_offset == 0.0 {
                be.upload(&t)
            } else {
                let w: Vec<f32> = t.to_f32().iter().map(|v| v + cfg.norm_offset).collect();
                be.upload_f32(&w)
            }
        };
        let linear = |name: &str, layer: usize, suffix: &str, out: usize, inp: usize| {
            let t = src.get(&format!("{name}.weight"), &[out, inp])?;
            let lora = cfg
                .lora
                .as_ref()
                .filter(|l| l.layers.contains(&layer) && l.suffixes.iter().any(|s| s == suffix));
            let t = match lora {
                None => t,
                Some(l) => {
                    let base = format!("layers.{layer}.{suffix}");
                    let down = src.get_any(&format!("{base}.lora_down.weight"))?;
                    let up = src.get_any(&format!("{base}.lora_up.weight"))?;
                    let fits = matches!(
                        (down.shape.as_slice(), up.shape.as_slice()),
                        ([r, i], [o, r2]) if *i == inp && *o == out && r == r2
                    );
                    if !fits {
                        return Err(Error::Msg(format!(
                            "{base}: lora down {:?} / up {:?} against [{out}, {inp}]",
                            down.shape, up.shape
                        )));
                    }
                    let mut w = t.to_f32();
                    fold_lora(&mut w, &down.to_f32(), &up.to_f32(), out, inp, l.scale);
                    HostTensor {
                        shape: vec![out, inp],
                        data: HostData::F32(w),
                    }
                }
            };
            Weight::load(be, t)
        };
        let embed = be.upload(&src.get(&cfg.key("embed_tokens.weight"), &[cfg.vocab, h])?)?;
        let run = *cfg.taps.last().unwrap_or(&0);
        let run_layers = run.min(cfg.layers());
        let mut layers = Vec::with_capacity(run_layers);
        for l in 0..run_layers {
            let p = cfg.key(&format!("layers.{l}"));
            let lin = |suffix: &str, out: usize, inp: usize| {
                linear(&format!("{p}.{suffix}"), l, suffix, out, inp)
            };
            let bias = |name: &str, n: usize| -> Result<Option<B::Buf>> {
                let key = format!("{p}.self_attn.{name}.bias");
                if src.contains(&key) {
                    Ok(Some(ld.vec(&key, n)?))
                } else {
                    Ok(None)
                }
            };
            let (qb, kb, vb) = (
                bias("q_proj", cfg.heads * hd)?,
                bias("k_proj", cfg.kv_heads * hd)?,
                bias("v_proj", cfg.kv_heads * hd)?,
            );
            let qkv_bias = match (qb, kb, vb) {
                (Some(q), Some(k), Some(v)) => Some((q, k, v)),
                (None, None, None) => None,
                _ => {
                    return Err(Error::Msg(format!(
                        "{p}: q/k/v biases must be all present or all absent"
                    )))
                }
            };
            layers.push(Layer {
                in_ln: norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_attn_ln: norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                ff_lns: if cfg.sandwich {
                    Some((
                        norm(&format!("{p}.pre_feedforward_layernorm.weight"), h)?,
                        norm(&format!("{p}.post_feedforward_layernorm.weight"), h)?,
                    ))
                } else {
                    None
                },
                q: lin("self_attn.q_proj", cfg.heads * hd, h)?,
                k: lin("self_attn.k_proj", cfg.kv_heads * hd, h)?,
                v: lin("self_attn.v_proj", cfg.kv_heads * hd, h)?,
                o: lin("self_attn.o_proj", h, cfg.heads * hd)?,
                qkv_bias,
                qk_norm: if cfg.qk_norm {
                    Some((
                        norm(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                        norm(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                    ))
                } else {
                    None
                },
                gate: lin("mlp.gate_proj", cfg.intermediate, h)?,
                up: lin("mlp.up_proj", cfg.intermediate, h)?,
                down: lin("mlp.down_proj", h, cfg.intermediate)?,
            });
        }
        let final_norm = if run == cfg.layers() && cfg.final_norm {
            Some(norm(&cfg.key("norm.weight"), h)?)
        } else {
            None
        };
        let adapter = match cfg.adapter {
            None => None,
            Some((bottleneck, out)) => Some(Adapter {
                norm: ld.vec("norm.weight", h)?,
                proj: ld.w("proj.weight", &[out, h])?,
                down: ld.w("down.weight", &[bottleneck, h])?,
                up: ld.w("up.weight", &[out, bottleneck])?,
            }),
        };
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm,
            adapter,
        })
    }

    pub fn config(&self) -> &DecoderConfig {
        &self.cfg
    }

    pub fn forward(&self, be: &B, batch: &[Vec<u32>]) -> Result<Vec<Embedding>> {
        let c = &self.cfg;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let (ids, lens, seq) = pad_batch(batch, c.vocab)?;
        // Keys the attention may read: real tokens, or for padded inputs
        // everything before the trailing pads.
        let attend: Vec<usize> = match c.rows {
            Rows::Padded { pad } => batch
                .iter()
                .map(|ids| {
                    let pads = ids.iter().rev().take_while(|&&t| t == pad).count();
                    (ids.len() - pads).max(1)
                })
                .collect(),
            _ => lens.clone(),
        };
        let (b, rows) = (batch.len(), batch.len() * seq);
        let h_dim = c.hidden;
        let mut h = be.embed(&self.embed, h_dim, &ids, c.embed_scale)?;
        let mut states: Vec<B::Buf> = Vec::with_capacity(c.taps.len());
        if c.taps.contains(&0) {
            states.push(h.clone());
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let x = be.rms(&h, rows, h_dim, Some(&layer.in_ln), c.eps)?;
            let mut q = be.linear(&x, rows, &layer.q)?;
            let mut k = be.linear(&x, rows, &layer.k)?;
            let mut v = be.linear(&x, rows, &layer.v)?;
            if let Some((qb, kb, vb)) = &layer.qkv_bias {
                q = be.bias_add(&q, rows, qb)?;
                k = be.bias_add(&k, rows, kb)?;
                v = be.bias_add(&v, rows, vb)?;
            }
            let rope = Some(c.ropes[li]);
            let (qn, kn) = match &layer.qk_norm {
                Some((qw, kw)) => (
                    Some(HeadNorm {
                        w: Some(qw),
                        eps: c.eps,
                    }),
                    Some(HeadNorm {
                        w: Some(kw),
                        eps: c.eps,
                    }),
                ),
                None => (None, None),
            };
            let q = be.head_norm_rope(&q, b, seq, c.heads, c.head_dim, qn, rope)?;
            let k = be.head_norm_rope(&k, b, seq, c.kv_heads, c.head_dim, kn, rope)?;
            let ctx = be.attention(
                &q,
                &k,
                &v,
                &AttnParams {
                    batch: b,
                    seq,
                    heads: c.heads,
                    kv_heads: c.kv_heads,
                    head_dim: c.head_dim,
                    scale: c.attn_scale,
                    causal: true,
                    softcap: c.softcap,
                },
                &attend,
                None,
            )?;
            let mut o = be.linear(&ctx, rows, &layer.o)?;
            let pre_ff = match &layer.ff_lns {
                Some((pre, _)) => {
                    o = be.rms(&o, rows, h_dim, Some(&layer.post_attn_ln), c.eps)?;
                    pre
                }
                None => &layer.post_attn_ln,
            };
            h = be.add(&h, &o)?;
            let x = be.rms(&h, rows, h_dim, Some(pre_ff), c.eps)?;
            let g = be.linear(&x, rows, &layer.gate)?;
            let u = be.linear(&x, rows, &layer.up)?;
            let mut ff = be.linear(&be.gate_mul(&g, &u, c.gate)?, rows, &layer.down)?;
            if let Some((_, post)) = &layer.ff_lns {
                ff = be.rms(&ff, rows, h_dim, Some(post), c.eps)?;
            }
            h = be.add(&h, &ff)?;
            let tap = li + 1;
            if c.taps.contains(&tap) && (tap != c.layers() || !c.final_norm) {
                states.push(h.clone());
            }
        }
        if let Some(fnorm) = &self.final_norm {
            states.push(be.rms(&h, rows, h_dim, Some(fnorm), c.eps)?);
        }
        let mut out = if states.len() == 1 {
            states.pop().unwrap_or(h)
        } else {
            be.stack_states(&states, rows, h_dim)?
        };
        if let Some(a) = &self.adapter {
            let xn = be.rms(&out, rows, h_dim, Some(&a.norm), c.eps)?;
            let direct = be.linear(&xn, rows, &a.proj)?;
            // silu(down) as silu(down) * 1: gate_mul with an all-ones factor
            // would cost a buffer; Gate::Silu on (d, ones) is the same op.
            let d = be.linear(&xn, rows, &a.down)?;
            let ones = be.upload_f32(&vec![1.0; rows * a.down.rows])?;
            let residual = be.linear(&be.gate_mul(&d, &ones, Gate::Silu)?, rows, &a.up)?;
            out = be.add(&direct, &residual)?;
        }
        let dim = c.out_dim();
        let full = be.download_trim(&out, &lens, seq, dim)?;
        full.into_iter()
            .zip(batch)
            .map(|(data, ids)| {
                let keep = keep_rows(&c.rows, ids.len());
                let mut rows_out = Vec::with_capacity(keep.len() * dim);
                for r in &keep {
                    rows_out.extend_from_slice(&data[r * dim..(r + 1) * dim]);
                }
                Embedding::new(keep.len(), dim, rows_out)
            })
            .collect()
    }
}

/// Rows of an `n`-token forward that are returned, in order.
pub fn keep_rows(rows: &Rows, n: usize) -> Vec<usize> {
    match *rows {
        Rows::Real | Rows::Padded { .. } => (0..n).collect(),
        Rows::Crop(k) => (k.min(n)..n).collect(),
        Rows::Sana {
            max_seq,
            padded_len,
        } => {
            let tail = max_seq.saturating_sub(1).min(padded_len.saturating_sub(1));
            std::iter::once(0)
                .chain(padded_len - tail..padded_len)
                .filter(|&p| p < n)
                .collect()
        }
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
                (((*seed >> 33) as f32) / (1u64 << 31) as f32 - 1.0) * 0.1
            })
            .collect();
        HostTensor {
            shape: shape.to_vec(),
            data: HostData::F32(data),
        }
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    /// A tiny checkpoint for `cfg` (every key the loader may read).
    fn tiny_weights(cfg: &DecoderConfig, biases: bool) -> HashMap<String, HostTensor> {
        let (h, hd) = (cfg.hidden, cfg.head_dim);
        let mut seed = 11u64;
        let mut ts = HashMap::new();
        let mut put = |k: String, shape: &[usize], ts: &mut HashMap<String, HostTensor>| {
            ts.insert(k, rand_tensor(shape, &mut seed));
        };
        put(cfg.key("embed_tokens.weight"), &[cfg.vocab, h], &mut ts);
        put(cfg.key("norm.weight"), &[h], &mut ts);
        for l in 0..cfg.layers() {
            let p = cfg.key(&format!("layers.{l}"));
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                put(format!("{p}.{n}.weight"), &[h], &mut ts);
            }
            put(format!("{p}.self_attn.q_norm.weight"), &[hd], &mut ts);
            put(format!("{p}.self_attn.k_norm.weight"), &[hd], &mut ts);
            let (qo, kvo) = (cfg.heads * hd, cfg.kv_heads * hd);
            put(format!("{p}.self_attn.q_proj.weight"), &[qo, h], &mut ts);
            put(format!("{p}.self_attn.k_proj.weight"), &[kvo, h], &mut ts);
            put(format!("{p}.self_attn.v_proj.weight"), &[kvo, h], &mut ts);
            if biases {
                put(format!("{p}.self_attn.q_proj.bias"), &[qo], &mut ts);
                put(format!("{p}.self_attn.k_proj.bias"), &[kvo], &mut ts);
                put(format!("{p}.self_attn.v_proj.bias"), &[kvo], &mut ts);
            }
            put(format!("{p}.self_attn.o_proj.weight"), &[h, qo], &mut ts);
            put(
                format!("{p}.mlp.gate_proj.weight"),
                &[cfg.intermediate, h],
                &mut ts,
            );
            put(
                format!("{p}.mlp.up_proj.weight"),
                &[cfg.intermediate, h],
                &mut ts,
            );
            put(
                format!("{p}.mlp.down_proj.weight"),
                &[h, cfg.intermediate],
                &mut ts,
            );
        }
        ts
    }

    fn tiny(gemma: bool) -> DecoderConfig {
        let hd = 8;
        let mut c = qwen(64, 32, 48, 4, (4, 2), 1e4, !gemma);
        c.head_dim = hd;
        c.ropes = vec![Rope::full(1e4, hd); 4];
        c.prefix = "model".into();
        if gemma {
            c.norm_offset = 1.0;
            c.sandwich = true;
            c.qk_norm = true;
            c.gate = Gate::GeluTanh;
            c.embed_scale = (32f32).sqrt();
            c.softcap = 5.0;
            c.ropes[3] = Rope {
                pos_div: 8.0,
                ..Rope::full(1e6, hd)
            };
        }
        c
    }

    /// Plain-loop reference of one decoder forward over one sequence,
    /// written independently of the backend ops (f64 accumulation).
    fn reference(
        cfg: &DecoderConfig,
        ts: &HashMap<String, HostTensor>,
        ids: &[u32],
    ) -> Vec<Vec<f64>> {
        let g = |k: &str| -> Vec<f64> { ts[k].to_f32().iter().map(|&v| v as f64).collect() };
        let (h, hd, n) = (cfg.hidden, cfg.head_dim, ids.len());
        let off = cfg.norm_offset as f64;
        let rms = |x: &[f64], w: &[f64]| -> Vec<f64> {
            let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (ms + cfg.eps as f64).sqrt();
            x.iter().zip(w).map(|(v, w)| v * inv * (w + off)).collect()
        };
        let mat = |x: &[f64], w: &[f64], out: usize| -> Vec<f64> {
            let inp = x.len();
            (0..out)
                .map(|o| (0..inp).map(|i| x[i] * w[o * inp + i]).sum())
                .collect()
        };
        let rope = |x: &mut [f64], pos: usize, r: &Rope| {
            let half = hd / 2;
            let src = x.to_vec();
            let p = pos as f64 / r.pos_div as f64;
            for i in 0..half {
                let f = if i < r.rotated {
                    1.0 / r.theta.powf(2.0 * i as f64 / hd as f64)
                } else {
                    0.0
                };
                let (s, co) = (p * f).sin_cos();
                x[i] = src[i] * co - src[i + half] * s;
                x[i + half] = src[i + half] * co + src[i] * s;
            }
        };
        let emb = g(&cfg.key("embed_tokens.weight"));
        let mut hs: Vec<Vec<f64>> = ids
            .iter()
            .map(|&t| {
                emb[t as usize * h..(t as usize + 1) * h]
                    .iter()
                    .map(|v| v * cfg.embed_scale as f64)
                    .collect()
            })
            .collect();
        let mut taps = Vec::new();
        if cfg.taps.contains(&0) {
            taps.push(hs.clone());
        }
        for l in 0..cfg.layers() {
            let p = cfg.key(&format!("layers.{l}"));
            let w = |s: &str| g(&format!("{p}.{s}"));
            let xs: Vec<Vec<f64>> = hs
                .iter()
                .map(|x| rms(x, &w("input_layernorm.weight")))
                .collect();
            let proj = |name: &str, out: usize| -> Vec<Vec<f64>> {
                let wt = w(&format!("self_attn.{name}.weight"));
                let bk = format!("{p}.self_attn.{name}.bias");
                xs.iter()
                    .map(|x| {
                        let mut y = mat(x, &wt, out);
                        if ts.contains_key(&bk) {
                            for (yv, bv) in y.iter_mut().zip(g(&bk)) {
                                *yv += bv;
                            }
                        }
                        y
                    })
                    .collect()
            };
            let (q, k, v) = (
                proj("q_proj", cfg.heads * hd),
                proj("k_proj", cfg.kv_heads * hd),
                proj("v_proj", cfg.kv_heads * hd),
            );
            let headed = |x: &[Vec<f64>], heads: usize, nw: &str| -> Vec<Vec<Vec<f64>>> {
                x.iter()
                    .enumerate()
                    .map(|(pos, row)| {
                        (0..heads)
                            .map(|hh| {
                                let mut v = row[hh * hd..(hh + 1) * hd].to_vec();
                                if cfg.qk_norm {
                                    v = rms(&v, &w(nw));
                                }
                                rope(&mut v, pos, &cfg.ropes[l]);
                                v
                            })
                            .collect()
                    })
                    .collect()
            };
            let qh = headed(&q, cfg.heads, "self_attn.q_norm.weight");
            let kh = headed(&k, cfg.kv_heads, "self_attn.k_norm.weight");
            let mut ctx = vec![vec![0f64; cfg.heads * hd]; n];
            for i in 0..n {
                for hh in 0..cfg.heads {
                    let kv = hh * cfg.kv_heads / cfg.heads;
                    let mut s: Vec<f64> = (0..=i)
                        .map(|j| {
                            let d: f64 = (0..hd).map(|e| qh[i][hh][e] * kh[j][kv][e]).sum();
                            let d = d * cfg.attn_scale as f64;
                            if cfg.softcap > 0.0 {
                                cfg.softcap as f64 * (d / cfg.softcap as f64).tanh()
                            } else {
                                d
                            }
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    s.iter_mut().for_each(|x| *x = (*x - m).exp());
                    let z: f64 = s.iter().sum();
                    for (j, pj) in s.iter().enumerate() {
                        for e in 0..hd {
                            ctx[i][hh * hd + e] += pj / z * v[j][kv * hd + e];
                        }
                    }
                }
            }
            let ow = w("self_attn.o_proj.weight");
            for i in 0..n {
                let mut o = mat(&ctx[i], &ow, h);
                if cfg.sandwich {
                    o = rms(&o, &w("post_attention_layernorm.weight"));
                }
                hs[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                let pre = if cfg.sandwich {
                    "pre_feedforward_layernorm.weight"
                } else {
                    "post_attention_layernorm.weight"
                };
                let x = rms(&hs[i], &w(pre));
                let gg = mat(&x, &w("mlp.gate_proj.weight"), cfg.intermediate);
                let uu = mat(&x, &w("mlp.up_proj.weight"), cfg.intermediate);
                let gu: Vec<f64> = gg
                    .iter()
                    .zip(&uu)
                    .map(|(&a, &b)| {
                        let act = match cfg.gate {
                            Gate::Silu => a / (1.0 + (-a).exp()),
                            Gate::GeluTanh => {
                                0.5 * a
                                    * (1.0 + (0.797_884_560_8 * (a + 0.044715 * a * a * a)).tanh())
                            }
                        };
                        act * b
                    })
                    .collect();
                let mut f = mat(&gu, &w("mlp.down_proj.weight"), h);
                if cfg.sandwich {
                    f = rms(&f, &w("post_feedforward_layernorm.weight"));
                }
                hs[i].iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            }
            if cfg.taps.contains(&(l + 1)) && (l + 1 != cfg.layers() || !cfg.final_norm) {
                taps.push(hs.clone());
            }
        }
        if cfg.taps.contains(&cfg.layers()) && cfg.final_norm {
            let nw = g(&cfg.key("norm.weight"));
            taps.push(hs.iter().map(|x| rms(x, &nw)).collect());
        }
        (0..n)
            .map(|i| taps.iter().flat_map(|t| t[i].clone()).collect())
            .collect()
    }

    fn check(cfg: DecoderConfig, biases: bool) {
        let ts = tiny_weights(&cfg, biases);
        let model = DecoderModel::load(&Cpu, &ts, cfg.clone()).unwrap();
        let ids = vec![3u32, 17, 42, 9, 5, 60];
        let out = model.forward(&Cpu, std::slice::from_ref(&ids)).unwrap();
        let want = reference(&cfg, &ts, &ids);
        let keep = keep_rows(&cfg.rows, ids.len());
        assert_eq!(out[0].tokens, keep.len());
        assert_eq!(out[0].dim, cfg.out_dim());
        let want: Vec<f32> = keep
            .iter()
            .flat_map(|&r| want[r].iter().map(|&v| v as f32))
            .collect();
        let d = max_diff(&out[0].data, &want);
        assert!(d < 2e-4, "max diff {d}");
        // Batched with a longer sequence: same rows.
        let other = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let batched = model.forward(&Cpu, &[other, ids.clone()]).unwrap();
        assert!(max_diff(&batched[1].data, &out[0].data) < 1e-4);
    }

    #[test]
    fn qwen3_taps_stack_and_match_the_reference() {
        let mut c = tiny(false);
        c.taps = vec![1, 3, 4];
        check(c, false);
    }

    #[test]
    fn qwen25_biases_crop_and_pre_norm_tap() {
        let mut c = tiny(false);
        c.qk_norm = false;
        c.taps = vec![2];
        c.rows = Rows::Crop(2);
        check(c, true);
    }

    #[test]
    fn gemma_offsets_sandwich_softcap_and_scaled_rope() {
        let mut c = tiny(true);
        c.taps = (0..=4).collect();
        check(c.clone(), false);
        c.taps = vec![4];
        c.prefix = String::new();
        check(c, false);
    }

    #[test]
    fn padded_rows_mask_pad_keys_but_are_returned() {
        let mut c = tiny(false);
        c.rows = Rows::Padded { pad: 0 };
        let ts = tiny_weights(&c, false);
        let model = DecoderModel::load(&Cpu, &ts, c.clone()).unwrap();
        let padded = vec![3u32, 17, 42, 0, 0, 0];
        let out = model.forward(&Cpu, std::slice::from_ref(&padded)).unwrap();
        assert_eq!(out[0].tokens, 6);
        // Real rows equal an unpadded run's (causal, pad keys masked).
        let mut plain = c.clone();
        plain.rows = Rows::Real;
        let m2 = DecoderModel::load(&Cpu, &ts, plain).unwrap();
        let real = m2.forward(&Cpu, &[vec![3u32, 17, 42]]).unwrap();
        assert!(max_diff(&out[0].data[..3 * 32], &real[0].data) < 1e-5);
        // Pad rows attend only to the real keys, so they still vary.
        assert!(out[0].data[3 * 32..].iter().any(|v| v.abs() > 1e-6));
    }

    #[test]
    fn sana_select_index() {
        let rows = Rows::Sana {
            max_seq: 4,
            padded_len: 7,
        };
        assert_eq!(keep_rows(&rows, 5), vec![0, 4]);
        assert_eq!(keep_rows(&rows, 7), vec![0, 4, 5, 6]);
        assert_eq!(keep_rows(&Rows::Crop(2), 5), vec![2, 3, 4]);
    }

    #[test]
    fn last_tap_without_final_norm_is_the_raw_residual() {
        // Tap 3 of a 4-layer model is never normed; a 3-layer model with
        // final_norm off must give the same rows and need no norm weight.
        let mut four = tiny(false);
        four.taps = vec![3];
        let mut ts = tiny_weights(&four, false);
        let mut three = four.clone();
        three.ropes.truncate(3);
        three.final_norm = false;
        let ids = vec![3u32, 17, 42, 9];
        let want = DecoderModel::load(&Cpu, &ts, four)
            .unwrap()
            .forward(&Cpu, std::slice::from_ref(&ids))
            .unwrap();
        ts.remove("model.norm.weight");
        let got = DecoderModel::load(&Cpu, &ts, three)
            .unwrap()
            .forward(&Cpu, std::slice::from_ref(&ids))
            .unwrap();
        assert_eq!(got[0].data, want[0].data);
    }

    #[test]
    fn lora_fold_and_adapter() {
        let mut c = tiny(false);
        c.taps = vec![2];
        c.lora = Some(Lora {
            layers: vec![1],
            suffixes: vec!["mlp.down_proj".into()],
            scale: 0.5,
        });
        c.adapter = Some((4, 12));
        let mut ts = tiny_weights(&c, false);
        let mut seed = 5u64;
        ts.insert(
            "layers.1.mlp.down_proj.lora_down.weight".into(),
            rand_tensor(&[2, 48], &mut seed),
        );
        ts.insert(
            "layers.1.mlp.down_proj.lora_up.weight".into(),
            rand_tensor(&[32, 2], &mut seed),
        );
        for (k, s) in [
            ("norm.weight", vec![32]),
            ("proj.weight", vec![12, 32]),
            ("down.weight", vec![4, 32]),
            ("up.weight", vec![12, 4]),
        ] {
            ts.insert(k.into(), rand_tensor(&s, &mut seed));
        }
        let model = DecoderModel::load(&Cpu, &ts, c.clone()).unwrap();
        let ids = vec![3u32, 17, 42];
        let out = model.forward(&Cpu, std::slice::from_ref(&ids)).unwrap();
        assert_eq!((out[0].tokens, out[0].dim), (3, 12));

        // Reference: fold by hand, run without adapter, apply the adapter.
        let mut folded = ts.clone();
        let key = "model.layers.1.mlp.down_proj.weight";
        let mut w = ts[key].to_f32();
        fold_lora(
            &mut w,
            &ts["layers.1.mlp.down_proj.lora_down.weight"].to_f32(),
            &ts["layers.1.mlp.down_proj.lora_up.weight"].to_f32(),
            32,
            48,
            0.5,
        );
        folded.insert(
            key.into(),
            HostTensor {
                shape: vec![32, 48],
                data: HostData::F32(w),
            },
        );
        let mut plain = c.clone();
        plain.lora = None;
        plain.adapter = None;
        let x = &reference(&plain, &folded, &ids);
        let f = |k: &str| ts[k].to_f32();
        for (i, row) in x.iter().enumerate() {
            let ms = row.iter().map(|v| v * v).sum::<f64>() / 32.0;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            let xn: Vec<f64> = row
                .iter()
                .zip(f("norm.weight"))
                .map(|(v, w)| v * inv * w as f64)
                .collect();
            let lin = |w: &[f32], out: usize, x: &[f64]| -> Vec<f64> {
                (0..out)
                    .map(|o| (0..x.len()).map(|j| x[j] * w[o * x.len() + j] as f64).sum())
                    .collect()
            };
            let d: Vec<f64> = lin(&f("down.weight"), 4, &xn)
                .iter()
                .map(|a| a / (1.0 + (-a).exp()))
                .collect();
            let y: Vec<f64> = lin(&f("proj.weight"), 12, &xn)
                .iter()
                .zip(lin(&f("up.weight"), 12, &d))
                .map(|(a, b)| a + b)
                .collect();
            let got = &out[0].data[i * 12..(i + 1) * 12];
            let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
            assert!(max_diff(got, &y) < 2e-4, "row {i}");
        }
    }

    #[test]
    fn presets_are_consistent() {
        for c in [
            DecoderConfig::gemma3_12b(),
            DecoderConfig::gemma2_2b_sana(500),
            DecoderConfig::qwen25_vl_7b(108, 1108),
            DecoderConfig::qwen3_vl_4b_lingbot(140),
            DecoderConfig::qwen3_4b_zimage(),
            DecoderConfig::qwen3_flux2(false),
            DecoderConfig::qwen3_flux2(true),
            DecoderConfig::mistral3_24b_flux2(),
            DecoderConfig::qwen3_vl_8b_h3_recovered(),
        ] {
            c.validate().unwrap();
        }
        assert_eq!(DecoderConfig::gemma3_12b().out_dim(), 49 * 3840);
        assert_eq!(DecoderConfig::gemma3_12b().embed_scale, 62.0);
        assert_eq!(DecoderConfig::mistral3_24b_flux2().out_dim(), 15_360);
        assert_eq!(DecoderConfig::qwen3_flux2(true).out_dim(), 12_288);
        assert_eq!(DecoderConfig::qwen3_vl_8b_h3_recovered().out_dim(), 5120);
        let g = DecoderConfig::gemma3_12b();
        assert_eq!(g.ropes[5].pos_div, 8.0);
        assert_eq!(g.ropes[4].theta, 1e4);
    }
}
