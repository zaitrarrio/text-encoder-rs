//! Text-encoder backends with no candle: a pure-Rust CPU reference
//! (parity oracle, `DEVICE=cpu`) and an own cudarc 0.17 CUDA backend
//! (bf16 buffers, cuBLAS GEMMs, NVRTC kernels — the same approach and
//! cudarc version as the fastvideo models; CUDA 13.4).
//!
//! Families: UMT5-XXL / T5 v1.1 XXL / T5-11B / ByT5 (`models`), Qwen3-VL-32B
//! text-only (H3, layer-50 hidden), Gemma 4 stacked states (LTX-2.5), the
//! generic decoder-only stack (`decoder`: Gemma 2 / 3, Qwen 2.5 / 3 / 3-VL
//! text, Mistral 3) and CLIP's text tower (`clip`). `presets` names every
//! served id and opens the newer ones (`open_kind`).
//!
//! Exclusion: there is no Metal backend. The previous candle crate
//! provided one; dropping candle drops Metal. CPU and CUDA only.
//!
//! Status: CPU tiny-config tests verified. CUDA runtime and real-weight
//! parity are NOT yet verified (no GPU on the dev VM); that gate runs
//! on the first GPU box against the CPU reference in this crate.

pub mod backend;
pub mod clip;
pub mod decoder;
pub mod models;
pub mod presets;
pub mod weights;

#[cfg(feature = "cuda")]
pub mod cuda;

pub use backend::{Backend, Cpu};

/// Free and total bytes of CUDA device `index` (`cuMemGetInfo`); `None`
/// without the `cuda` feature or a usable device. Synchronizes the device
/// first.
pub fn device_memory(index: usize) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        let ctx = cudarc::driver::CudaContext::new(index).ok()?;
        ctx.bind_to_thread().ok()?;
        // Pending stream-ordered frees (an evicted encoder's buffers) return
        // their memory only once the device has caught up.
        ctx.synchronize().ok()?;
        let (free, total) = cudarc::driver::result::mem_get_info().ok()?;
        Some((free as u64, total as u64))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = index;
        None
    }
}

pub use models::{
    bucket, clean_prompt, EncoderKind, GemmaConfig, GemmaModel, QwenConfig, QwenModel, TextEncoder,
    TokenizeKind, Umt5Config, Umt5Model, UMT5_MAX_TOKENS,
};
pub use presets::{open_kind, PresetInfo, PRESETS};
pub use weights::{HostData, HostTensor, Safetensors, WeightSource};

use encoder_core::{Encoder, Error, Result};
use std::path::Path;

/// Where the encoder runs. `cuda` requires the `cuda` cargo feature;
/// requesting it without the feature is a clear error, not a panic.
/// There is no Metal device (see crate docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Cuda(usize),
}

impl DeviceKind {
    /// Accepts "cpu", "cuda", "cuda:N".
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
            "metal" => Err(Error::Msg(
                "metal is not supported: encoder-cuda has no Metal backend (CPU and CUDA only)"
                    .into(),
            )),
            _ => Err(Error::Msg(format!(
                "unknown device {s:?} (want cpu, cuda[:N])"
            ))),
        }
    }
}

macro_rules! open_encoder {
    ($name:ident, $cfg_ty:ty, $model:ident, $dim:expr, $max:expr, $tok:expr, $load:expr) => {
        /// Open from a `tokenizer.json` and safetensors weights (single
        /// file or shard directory). `dtype_bf16` is accepted for env
        /// compatibility: CUDA always computes bf16, CPU always f32.
        pub fn $name(
            id: impl Into<String>,
            tokenizer_path: &Path,
            weights_path: &Path,
            cfg: $cfg_ty,
            device: DeviceKind,
            _dtype_bf16: bool,
        ) -> Result<Box<dyn Encoder>> {
            let tokenizer = Some($load(tokenizer_path)?);
            let src = Safetensors::open(weights_path)?;
            let id = id.into();
            match device {
                DeviceKind::Cpu => {
                    let be = Cpu;
                    let model = <$model<backend::Cpu>>::load(&be, &src, cfg.clone())?;
                    Ok(Box::new(TextEncoder::new(
                        id,
                        be,
                        model,
                        tokenizer,
                        $dim(&cfg),
                        $max(&cfg),
                        $tok,
                        <$model<backend::Cpu>>::forward,
                    )))
                }
                DeviceKind::Cuda(n) => {
                    #[cfg(feature = "cuda")]
                    {
                        let be = cuda::CudaBackend::new(n)?;
                        let model = <$model<cuda::CudaBackend>>::load(&be, &src, cfg.clone())?;
                        Ok(Box::new(TextEncoder::new(
                            id,
                            be,
                            model,
                            tokenizer,
                            $dim(&cfg),
                            $max(&cfg),
                            $tok,
                            <$model<cuda::CudaBackend>>::forward,
                        )))
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = n;
                        Err(Error::Msg(
                            "cuda requested but encoder-cuda was built without the `cuda` feature"
                                .into(),
                        ))
                    }
                }
            }
        }
    };
}

open_encoder!(
    open_umt5,
    Umt5Config,
    Umt5Model,
    |c: &Umt5Config| c.d_model,
    |_: &Umt5Config| UMT5_MAX_TOKENS,
    TokenizeKind::Umt5,
    models::load_tokenizer
);

open_encoder!(
    open_qwen,
    QwenConfig,
    QwenModel,
    |c: &QwenConfig| c.hidden,
    |c: &QwenConfig| c.max_tokens,
    TokenizeKind::Raw,
    // H3's processor adds its seven markers after the Qwen vocabulary.
    |p: &Path| models::load_tokenizer_with_added(
        p,
        &models::H3_ADDED_TOKENS,
        models::H3_FIRST_ADDED_ID
    )
);
open_encoder!(
    open_gemma,
    GemmaConfig,
    GemmaModel,
    |c: &GemmaConfig| c.states() * c.hidden,
    |c: &GemmaConfig| c.max_tokens,
    TokenizeKind::Strip,
    models::load_tokenizer
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parse() {
        assert_eq!(DeviceKind::parse("cpu").unwrap(), DeviceKind::Cpu);
        assert_eq!(DeviceKind::parse("cuda").unwrap(), DeviceKind::Cuda(0));
        assert_eq!(DeviceKind::parse("cuda:2").unwrap(), DeviceKind::Cuda(2));
        // Metal was dropped with candle: clear error, named exclusion.
        let e = DeviceKind::parse("metal").unwrap_err().to_string();
        assert!(e.contains("no Metal"), "{e}");
        assert!(DeviceKind::parse("tpu").is_err());
        assert!(DeviceKind::parse("cuda:x").is_err());
    }
}
