//! Every encoder the service serves, by id: architecture, prompt handling
//! and which rows come back. An id is a contract: a different template,
//! tap or row rule is a different embedding space and needs a new id (or a
//! new `@vN`).
//!
//! The pipeline-level choices (templates, taps, crops, padding) follow
//! fastvideo-rs's local encoders, which these endpoints replace; where
//! that code departs from its upstream reference, the preset says so.

use crate::backend::{Backend, Cpu};
use crate::clip::{ClipConfig, ClipModel, ClipOutput};
use crate::decoder::{
    DecoderConfig, DecoderModel, FLUX2_SYSTEM_MESSAGE, HUNYUAN_SYSTEM_MESSAGE, LINGBOT_TEMPLATE,
    SANA_CHI, SANA_MAX_SEQUENCE_LENGTH,
};
use crate::models::{
    declared_pad_id, load_tokenizer, load_tokenizer_with_added, TextEncoder, TokenizeKind,
    Umt5Config, Umt5Model, H3_ADDED_TOKENS, H3_FIRST_ADDED_ID,
};
use crate::weights::{Safetensors, WeightSource};
use crate::DeviceKind;
use encoder_core::{Encoder, Error, Result};
use std::path::Path;

/// What a preset is, for registries, mocks and docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetInfo {
    /// Versioned id, `{model}/{recipe}@vN` (`encoder_core::naming`); the
    /// endpoint path is `/v1/{id}`.
    pub id: &'static str,
    pub model: &'static str,
    pub consumers: &'static str,
    /// Width of one returned row.
    pub dim: usize,
    /// Token cap (rows returned may be fewer: crops, selections).
    pub max_tokens: usize,
    /// Value for `ENCODER_KIND` on the server.
    pub kind: &'static str,
}

const fn p(
    id: &'static str,
    model: &'static str,
    consumers: &'static str,
    dim: usize,
    max_tokens: usize,
    kind: &'static str,
) -> PresetInfo {
    PresetInfo {
        id,
        model,
        consumers,
        dim,
        max_tokens,
        kind,
    }
}

/// Every served encoder.
pub const PRESETS: &[PresetInfo] = &[
    p(
        "umt5-xxl/wan@v1",
        "UMT5-XXL encoder",
        "fastwan, longlive, fastvideo-rs (Wan, LongCat)",
        4096,
        512,
        "umt5",
    ),
    p(
        "t5-v1.1-xxl/default@v1",
        "T5 v1.1 XXL encoder",
        "fastvideo-rs (Flux, SD3.5, LTX-1)",
        4096,
        512,
        "t5",
    ),
    p(
        "t5-11b/cosmos@v1",
        "T5-11B encoder (ReLU FFN)",
        "fastvideo-rs (Cosmos)",
        1024,
        512,
        "t5",
    ),
    p(
        "qwen3-vl-32b/h3@v1",
        "Qwen3-VL-32B text, tap 50",
        "h3-rs, fastvideo-rs (H3)",
        5120,
        1024,
        "qwen3vl",
    ),
    p(
        "gemma-4-12b/ltx2.5@v1",
        "Gemma 4 (LTX-2.5), 49 stacked states",
        "ltx-rs, fastvideo-rs (LTX-2.5)",
        49 * 3840,
        1024,
        "gemma4",
    ),
    p(
        "gemma-3-12b/ltx2@v1",
        "Gemma-3-12B, 49 stacked states",
        "fastvideo-rs (LTX-2 / 2.3)",
        49 * 3840,
        1024,
        "gemma-3-12b",
    ),
    p(
        "qwen3-vl-8b/h3-recovered@v1",
        "recovered Qwen3-VL-8B + ARA + adapter",
        "fastvideo-rs (H3 recovered 8B)",
        5120,
        1024,
        "qwen3-vl-8b-h3",
    ),
    p(
        "qwen3-vl-4b/lingbot@v1",
        "Qwen3-VL-4B text, final norm, template cropped",
        "fastvideo-rs (Lingbot)",
        2560,
        37_698,
        "qwen3-vl-4b-lingbot",
    ),
    p(
        "qwen2.5-vl-7b/hunyuan1.5@v1",
        "Qwen2.5-VL-7B text, hidden_states[-3], crop 108",
        "fastvideo-rs (HunyuanVideo 1.5)",
        3584,
        1108,
        "qwen2.5-vl-7b-hunyuan15",
    ),
    p(
        "qwen2.5-vl-7b/kandinsky5@v1",
        "Qwen2.5-VL-7B text, hidden_states[-3], crop 129",
        "fastvideo-rs (Kandinsky 5)",
        3584,
        641,
        "qwen2.5-vl-7b-kandinsky5",
    ),
    p(
        "qwen3-4b/z-image@v1",
        "Qwen3(-VL)-4B text, hidden_states[-3]",
        "fastvideo-rs (Z-Image)",
        2560,
        512,
        "qwen3-4b-zimage",
    ),
    p(
        "qwen3-4b/flux2-klein@v1",
        "Qwen3-4B, taps 9/18/27, padded 512",
        "fastvideo-rs (Flux2 klein 4B)",
        3 * 2560,
        512,
        "qwen3-4b-flux2",
    ),
    p(
        "qwen3-8b/flux2-klein@v1",
        "Qwen3-8B, taps 9/18/27, padded 512",
        "fastvideo-rs (Flux2 klein 9B)",
        3 * 4096,
        512,
        "qwen3-8b-flux2",
    ),
    p(
        "mistral-small-3.1-24b/flux2-dev@v1",
        "Mistral-Small-3.1-24B, taps 10/20/30, padded 512",
        "fastvideo-rs (Flux2 dev)",
        3 * 5120,
        512,
        "mistral3-24b-flux2",
    ),
    p(
        "gemma-2-2b/sana@v1",
        "Gemma-2-2B, final norm, SANA select_index",
        "fastvideo-rs (SANA-Video)",
        2304,
        600,
        "gemma-2-2b-sana",
    ),
    p(
        "byt5-small/default@v1",
        "ByT5-small, whole prompt, 256 rows unmasked",
        "fastvideo-rs (GLM-Image)",
        1472,
        256,
        "byt5-small",
    ),
    p(
        "byt5-small/glyph@v1",
        "ByT5-small, quoted glyph text, rows id != 0",
        "fastvideo-rs (HunyuanVideo 1.5)",
        1472,
        256,
        "byt5-small-glyph",
    ),
    p(
        "clip-vit-l-14/default@v1",
        "CLIP-L/14 text, final-LN hidden",
        "fastvideo-rs (Stable Audio fallback)",
        768,
        77,
        "clip-l",
    ),
    p(
        "clip-vit-l-14/pooled@v1",
        "CLIP-L/14 text, pooled at EOS",
        "fastvideo-rs (Flux, Kandinsky 5)",
        768,
        77,
        "clip-l-pooled",
    ),
    p(
        "clip-vit-l-14/sd3@v1",
        "CLIP-L/14 text, hidden_states[-2] x 77 + projected pooled row",
        "fastvideo-rs (SD3.5)",
        768,
        77,
        "clip-l-sd3",
    ),
    p(
        "clip-vit-bigg-14/sd3@v1",
        "OpenCLIP bigG/14 text, hidden_states[-2] x 77 + projected pooled row",
        "fastvideo-rs (SD3.5)",
        1280,
        77,
        "clip-g-sd3",
    ),
    p(
        "clip-vit-h-14-dfn5b/mmaudio@v1",
        "open_clip ViT-H-14 text (DFN5B), 77 unit-norm token rows",
        "fastvideo-rs (MMAudio)",
        1024,
        77,
        "openclip-h14",
    ),
    p(
        "t5-base/stable-audio@v1",
        "T5-base encoder (ReLU FFN)",
        "fastvideo-rs (Stable Audio Open)",
        768,
        128,
        "t5-base",
    ),
];

pub fn info(id: &str) -> Option<&'static PresetInfo> {
    let id = encoder_core::naming::canonical(id);
    PRESETS.iter().find(|p| p.id == id)
}

/// The preset whose `kind` this is (`ENCODER_KIND`).
pub fn by_kind(kind: &str) -> Option<&'static PresetInfo> {
    PRESETS.iter().find(|p| p.kind == kind)
}

enum Spec {
    Decoder(DecoderConfig),
    Clip(ClipConfig),
    T5(Umt5Config),
}

struct Plan {
    spec: Spec,
    tokenize: TokenizeKind,
    pad: Option<u32>,
    trim_trailing: Option<u32>,
    dim: usize,
    max_tokens: usize,
}

fn read_config(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("config.json")).ok()
}

fn encode_len(tok: &tokenizers::Tokenizer, text: &str, special: bool) -> Result<usize> {
    Ok(tok
        .encode(text, special)
        .map_err(|e| Error::Msg(format!("tokenize: {e}")))?
        .get_ids()
        .len())
}

fn template(prefix: &str, suffix: &str, special: bool) -> TokenizeKind {
    TokenizeKind::Template {
        prefix: prefix.to_string(),
        suffix: suffix.to_string(),
        special,
        remove: None,
    }
}

/// Open a preset by `ENCODER_KIND` (see [`PRESETS`]) with its weights at
/// `weights` (file or shard directory; `config.json` beside the shards is
/// read for the T5 / CLIP kinds) and `tokenizer.json` at `tokenizer`
/// (unused by ByT5).
pub fn open_kind(
    kind: &str,
    id: impl Into<String>,
    tokenizer: &Path,
    weights: &Path,
    device: DeviceKind,
) -> Result<Box<dyn Encoder>> {
    by_kind(kind).ok_or_else(|| {
        Error::Msg(format!(
            "unknown encoder kind {kind:?} (want one of {})",
            PRESETS
                .iter()
                .map(|p| p.kind)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })?;
    let byt5 = kind.starts_with("byt5");
    let tok = if byt5 {
        None
    } else if kind == "qwen3-vl-8b-h3" {
        Some(load_tokenizer_with_added(
            tokenizer,
            &H3_ADDED_TOKENS,
            H3_FIRST_ADDED_ID,
        )?)
    } else {
        Some(load_tokenizer(tokenizer)?)
    };
    let src = Safetensors::open(weights)?;
    let dir = if weights.is_dir() {
        weights.to_path_buf()
    } else {
        weights.parent().map(Path::to_path_buf).unwrap_or_default()
    };
    let need_tok = || {
        tok.as_ref()
            .ok_or_else(|| Error::Msg("tokenizer required".into()))
    };
    let decoder = |mut cfg: DecoderConfig, prefixes: &[&str], tokenize: TokenizeKind| {
        cfg.resolve_prefix(&src, prefixes)?;
        Ok::<Plan, Error>(Plan {
            dim: cfg.out_dim(),
            max_tokens: cfg.max_tokens,
            pad: None,
            trim_trailing: None,
            spec: Spec::Decoder(cfg),
            tokenize,
        })
    };
    let plan = match kind {
        "gemma-3-12b" => decoder(
            DecoderConfig::gemma3_12b(),
            &["language_model.model", "model.language_model", "model"],
            TokenizeKind::Bos { bos: 2 },
        )?,
        "qwen3-vl-8b-h3" => decoder(
            DecoderConfig::qwen3_vl_8b_h3_recovered(),
            &["model", "model.language_model"],
            TokenizeKind::Raw,
        )?,
        "qwen3-vl-4b-lingbot" => {
            let (prefix, suffix) = LINGBOT_TEMPLATE
                .split_once("{}")
                .ok_or_else(|| Error::Msg("lingbot template has no {}".into()))?;
            let crop = encode_len(need_tok()?, prefix, false)?;
            decoder(
                DecoderConfig::qwen3_vl_4b_lingbot(crop),
                &["model.language_model", "model"],
                template(prefix, suffix, false),
            )?
        }
        "qwen2.5-vl-7b-hunyuan15" | "qwen2.5-vl-7b-kandinsky5" => {
            let cfg = if kind.ends_with("hunyuan15") {
                DecoderConfig::qwen25_vl_7b(108, 1000 + 108)
            } else {
                DecoderConfig::qwen25_vl_7b(129, 129 + 512)
            };
            decoder(
                cfg,
                // HunyuanVideo 1.5 ships the text tower unprefixed.
                &["model", "model.language_model", ""],
                template(&format!("{HUNYUAN_SYSTEM_MESSAGE}\n"), "", true),
            )?
        }
        "qwen3-4b-zimage" => decoder(
            DecoderConfig::qwen3_4b_zimage(),
            &["model", "model.language_model"],
            template(&format!("{HUNYUAN_SYSTEM_MESSAGE}\n"), "", true),
        )?,
        "qwen3-4b-flux2" | "qwen3-8b-flux2" => {
            let mut plan = decoder(
                DecoderConfig::qwen3_flux2(kind == "qwen3-8b-flux2"),
                &["model", "", "model.language_model", "language_model.model"],
                template(
                    "<|im_start|>user\n",
                    "<|im_end|>\n<|im_start|>assistant\n",
                    false,
                ),
            )?;
            plan.pad = Some(151_643);
            plan
        }
        "mistral3-24b-flux2" => {
            let mut plan = decoder(
                DecoderConfig::mistral3_24b_flux2(),
                &[
                    "",
                    "model",
                    "language_model.model",
                    "model.language_model.model",
                    "language_model",
                    "model.language_model",
                ],
                TokenizeKind::Template {
                    prefix: format!("[SYSTEM_PROMPT]{FLUX2_SYSTEM_MESSAGE}[/SYSTEM_PROMPT][INST]"),
                    suffix: "[/INST]".into(),
                    special: false,
                    remove: Some("[IMG]".into()),
                },
            )?;
            plan.pad = Some(0);
            plan
        }
        "gemma-2-2b-sana" => {
            let chi = SANA_CHI.join("\n");
            let padded_len = encode_len(need_tok()?, &chi, true)? + SANA_MAX_SEQUENCE_LENGTH - 2;
            decoder(
                DecoderConfig::gemma2_2b_sana(padded_len),
                &["", "model"],
                template(&chi, "", true),
            )?
        }
        "byt5-small" | "byt5-small-glyph" => {
            let glyph = kind == "byt5-small-glyph";
            let cfg = match read_config(&dir) {
                Some(j) => Umt5Config::from_hf_json(&j)?,
                None => Umt5Config::byt5_small(),
            };
            Plan {
                dim: cfg.d_model,
                max_tokens: 256,
                pad: None,
                trim_trailing: glyph.then_some(0),
                spec: Spec::T5(cfg),
                tokenize: TokenizeKind::Byt5 { glyph },
            }
        }
        "clip-l" | "clip-l-pooled" => {
            let out = if kind == "clip-l" {
                ClipOutput::Hidden
            } else {
                ClipOutput::Pooled
            };
            let cfg = match read_config(&dir) {
                Some(j) => ClipConfig::from_hf_json(&j, out)?,
                None => ClipConfig::clip_l(out),
            };
            Plan {
                dim: cfg.out_dim(),
                max_tokens: cfg.positions,
                pad: None,
                trim_trailing: None,
                tokenize: TokenizeKind::Clip { eos: cfg.eos },
                spec: Spec::Clip(cfg),
            }
        }
        "clip-l-sd3" | "clip-g-sd3" => {
            let cfg = match read_config(&dir) {
                Some(j) => ClipConfig::from_hf_json(&j, ClipOutput::Sd3)?,
                None if kind == "clip-g-sd3" => ClipConfig::clip_g(ClipOutput::Sd3),
                None => ClipConfig::clip_l(ClipOutput::Sd3),
            };
            // SD3 pads to 77 with the tokenizer's own pad token and encodes
            // the padding (no attention mask).
            let pad = need_tok().map(|t| declared_pad_id(t, tokenizer).unwrap_or(cfg.eos))?;
            Plan {
                dim: cfg.out_dim(),
                max_tokens: cfg.positions,
                pad: Some(pad),
                trim_trailing: None,
                tokenize: TokenizeKind::Clip { eos: cfg.eos },
                spec: Spec::Clip(cfg),
            }
        }
        "openclip-h14" => {
            let cfg = ClipConfig::open_clip_h14();
            Plan {
                dim: cfg.out_dim(),
                max_tokens: cfg.positions,
                pad: None,
                trim_trailing: None,
                tokenize: TokenizeKind::OpenClip {
                    sot: 49_406,
                    eot: cfg.eos,
                },
                spec: Spec::Clip(cfg),
            }
        }
        "t5-base" => {
            let cfg = match read_config(&dir) {
                Some(j) => Umt5Config::from_hf_json(&j)?,
                None => Umt5Config::t5_base(),
            };
            Plan {
                dim: cfg.d_model,
                max_tokens: 128,
                pad: None,
                trim_trailing: None,
                spec: Spec::T5(cfg),
                // Stable Audio: the prompt as given, with </s>; no cleaning.
                tokenize: template("", "", true),
            }
        }
        other => {
            return Err(Error::Msg(format!(
                "encoder kind {other:?} opens through open_umt5 / open_qwen / open_gemma"
            )))
        }
    };
    match device {
        DeviceKind::Cpu => finish(Cpu, id.into(), tok, &src, plan),
        DeviceKind::Cuda(n) => {
            #[cfg(feature = "cuda")]
            {
                finish(
                    crate::cuda::CudaBackend::new(n)?,
                    id.into(),
                    tok,
                    &src,
                    plan,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = n;
                Err(Error::Msg(
                    "cuda requested but encoder-cuda was built without the `cuda` feature".into(),
                ))
            }
        }
    }
}

fn finish<B: Backend + 'static>(
    be: B,
    id: String,
    tok: Option<tokenizers::Tokenizer>,
    src: &dyn WeightSource,
    plan: Plan,
) -> Result<Box<dyn Encoder>>
where
    B::Buf: 'static,
{
    fn wrap<B: Backend, M: Send + 'static>(
        enc: TextEncoder<B, M>,
        pad: Option<u32>,
        trim: Option<u32>,
    ) -> TextEncoder<B, M> {
        let enc = match pad {
            Some(p) => enc.with_pad(p),
            None => enc,
        };
        match trim {
            Some(t) => enc.with_trim_trailing(t),
            None => enc,
        }
    }
    let Plan {
        spec,
        tokenize,
        pad,
        trim_trailing,
        dim,
        max_tokens,
    } = plan;
    Ok(match spec {
        Spec::Decoder(cfg) => {
            let m = DecoderModel::load(&be, src, cfg)?;
            Box::new(wrap(
                TextEncoder::new(
                    id,
                    be,
                    m,
                    tok,
                    dim,
                    max_tokens,
                    tokenize,
                    DecoderModel::forward,
                ),
                pad,
                trim_trailing,
            ))
        }
        Spec::Clip(cfg) => {
            let m = ClipModel::load(&be, src, cfg)?;
            Box::new(wrap(
                TextEncoder::new(
                    id,
                    be,
                    m,
                    tok,
                    dim,
                    max_tokens,
                    tokenize,
                    ClipModel::forward,
                ),
                pad,
                trim_trailing,
            ))
        }
        Spec::T5(cfg) => {
            let m = Umt5Model::load(&be, src, cfg)?;
            Box::new(wrap(
                TextEncoder::new(
                    id,
                    be,
                    m,
                    tok,
                    dim,
                    max_tokens,
                    tokenize,
                    Umt5Model::forward,
                ),
                pad,
                trim_trailing,
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_kinds_are_unique_and_versioned() {
        for (i, a) in PRESETS.iter().enumerate() {
            assert!(a.id.contains('@'), "{}", a.id);
            for b in &PRESETS[i + 1..] {
                assert_ne!(a.id, b.id);
                if a.kind != "t5" {
                    assert_ne!(a.kind, b.kind, "{}", a.id);
                }
            }
        }
        assert_eq!(info("gemma-3-12b/ltx2@v1").unwrap().dim, 49 * 3840);
        assert_eq!(
            by_kind("clip-l-pooled").unwrap().id,
            "clip-vit-l-14/pooled@v1"
        );
    }

    #[test]
    fn dims_agree_with_the_configs() {
        let d = |k: &str| by_kind(k).unwrap().dim;
        assert_eq!(d("gemma-3-12b"), DecoderConfig::gemma3_12b().out_dim());
        assert_eq!(
            d("qwen3-vl-8b-h3"),
            DecoderConfig::qwen3_vl_8b_h3_recovered().out_dim()
        );
        assert_eq!(
            d("qwen3-vl-4b-lingbot"),
            DecoderConfig::qwen3_vl_4b_lingbot(0).out_dim()
        );
        assert_eq!(
            d("qwen2.5-vl-7b-hunyuan15"),
            DecoderConfig::qwen25_vl_7b(0, 1).out_dim()
        );
        assert_eq!(
            d("qwen3-4b-zimage"),
            DecoderConfig::qwen3_4b_zimage().out_dim()
        );
        assert_eq!(
            d("qwen3-4b-flux2"),
            DecoderConfig::qwen3_flux2(false).out_dim()
        );
        assert_eq!(
            d("qwen3-8b-flux2"),
            DecoderConfig::qwen3_flux2(true).out_dim()
        );
        assert_eq!(
            d("mistral3-24b-flux2"),
            DecoderConfig::mistral3_24b_flux2().out_dim()
        );
        assert_eq!(
            d("gemma-2-2b-sana"),
            DecoderConfig::gemma2_2b_sana(1).out_dim()
        );
        assert_eq!(d("byt5-small"), Umt5Config::byt5_small().d_model);
        assert_eq!(
            info("t5-11b/cosmos@v1").unwrap().dim,
            Umt5Config::t5_11b().d_model
        );
        assert_eq!(d("clip-l"), ClipConfig::clip_l(ClipOutput::Hidden).hidden);
        assert_eq!(d("clip-g-sd3"), ClipConfig::clip_g(ClipOutput::Sd3).hidden);
        assert_eq!(d("openclip-h14"), ClipConfig::open_clip_h14().hidden);
        assert_eq!(d("t5-base"), Umt5Config::t5_base().d_model);
    }

    #[test]
    fn unknown_kind_is_an_error() {
        let e = open_kind(
            "nope",
            "x@v1",
            Path::new("t.json"),
            Path::new("w"),
            DeviceKind::Cpu,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(e.contains("unknown encoder kind"), "{e}");
    }

    /// A tiny ByT5 written as `config.json` + F32 safetensors, opened
    /// through `open_kind` on the CPU: the glyph encoder returns the rows
    /// of the quoted text (+ EOS) of the same unmasked forward the plain
    /// one runs on the whole prompt, and nothing without quotes.
    #[test]
    fn byt5_presets_open_from_disk_and_follow_the_row_rules() {
        let (d, dkv, h, ff, layers) = (8usize, 4usize, 2usize, 16usize, 2usize);
        let mut names: Vec<(String, Vec<usize>)> = vec![
            ("shared.weight".into(), vec![384, d]),
            ("encoder.final_layer_norm.weight".into(), vec![d]),
        ];
        for l in 0..layers {
            let p = |s: &str| format!("encoder.block.{l}.{s}");
            for (n, sh) in [
                ("layer.0.layer_norm.weight", vec![d]),
                ("layer.0.SelfAttention.q.weight", vec![h * dkv, d]),
                ("layer.0.SelfAttention.k.weight", vec![h * dkv, d]),
                ("layer.0.SelfAttention.v.weight", vec![h * dkv, d]),
                ("layer.0.SelfAttention.o.weight", vec![d, h * dkv]),
                ("layer.1.layer_norm.weight", vec![d]),
                ("layer.1.DenseReluDense.wi_0.weight", vec![ff, d]),
                ("layer.1.DenseReluDense.wi_1.weight", vec![ff, d]),
                ("layer.1.DenseReluDense.wo.weight", vec![d, ff]),
            ] {
                names.push((p(n), sh));
            }
            if l == 0 {
                names.push((
                    p("layer.0.SelfAttention.relative_attention_bias.weight"),
                    vec![32, h],
                ));
            }
        }
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        let mut seed = 0x9e37_79b9u32;
        for (name, shape) in &names {
            let n: usize = shape.iter().product();
            let begin = data.len();
            for _ in 0..n {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
                let v = if name.contains("layer_norm") {
                    1.0 + v
                } else {
                    v
                };
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let dir = std::env::temp_dir().join(format!("byt5-preset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"model_type":"t5","vocab_size":384,"d_model":{d},"d_kv":{dkv},"num_heads":{h},"d_ff":{ff},"num_layers":{layers},"feed_forward_proj":"gated-gelu"}}"#
            ),
        )
        .unwrap();
        let none = Path::new("unused-tokenizer.json");
        let plain = open_kind(
            "byt5-small",
            "byt5-small/default@v1",
            none,
            &dir,
            DeviceKind::Cpu,
        )
        .unwrap();
        let glyph = open_kind(
            "byt5-small-glyph",
            "byt5-small/glyph@v1",
            none,
            &dir,
            DeviceKind::Cpu,
        )
        .unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(plain.dim(), d);
        let ids = plain.tokenize("a sign").unwrap();
        assert_eq!(ids.len(), 256);
        assert_eq!(plain.encode_batch(&[ids]).unwrap()[0].tokens, 256);

        assert!(glyph.tokenize("no quotes here").unwrap().is_empty());
        let prompt = "a sign reading \"OPEN\"";
        let gids = glyph.tokenize(prompt).unwrap();
        let text = crate::models::extract_glyph_texts(prompt).unwrap();
        assert_eq!(gids, crate::models::byt5_ids(&text, 256));
        let out = glyph.encode_batch(&[gids.clone(), Vec::new()]).unwrap();
        assert_eq!(out[0].tokens, text.len() + 1);
        assert_eq!(out[1].tokens, 0);
        let full = plain.encode_batch(&[gids]).unwrap();
        assert_eq!(&full[0].data[..out[0].data.len()], &out[0].data[..]);
    }

    #[test]
    fn every_preset_follows_the_naming_convention() {
        use encoder_core::naming;
        assert_eq!(PRESETS.len(), naming::LEGACY.len());
        for p in PRESETS {
            assert!(naming::is_well_formed(p.id), "{}", p.id);
            assert!(
                naming::LEGACY.iter().any(|(new, _)| *new == p.id),
                "{} missing from naming::LEGACY",
                p.id
            );
        }
    }

    #[test]
    fn the_gateway_registers_every_preset() {
        let js = include_str!("../../../deploy/cloudflare/gateway.js");
        for p in PRESETS {
            assert!(
                js.contains(&format!("encoder_id: \"{}\"", p.id)),
                "{}",
                p.id
            );
        }
        for (new, old) in encoder_core::naming::LEGACY {
            let alias = old.split('@').next().unwrap();
            assert!(js.contains(&format!("  \"{alias}\": \"{new}\"")), "{alias}");
        }
    }
}
