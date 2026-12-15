//! Shared decoder-encoder helpers (Qwen3-VL for H3, Gemma 4 for LTX-2.5):
//! causal padded attention plumbing, rotate-half RoPE, RMS norm.

use crate::msg;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use encoder_core::{Error, Result};
use std::path::Path;

pub(crate) fn load_vb(
    weights_path: &Path,
    dtype_bf16: bool,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let paths = crate::safetensors_paths(weights_path)?;
    let dtype = if dtype_bf16 { DType::BF16 } else { DType::F32 };
    // SAFETY: inherited from memmap2; weights files must not be mutated
    // while mapped. They are read-only checkpoints.
    unsafe { VarBuilder::from_mmaped_safetensors(&paths, dtype, device) }
        .map_err(msg("load safetensors"))
}

pub(crate) fn load_tokenizer(path: &Path) -> Result<tokenizers::Tokenizer> {
    tokenizers::Tokenizer::from_file(path)
        .map_err(|e| Error::Msg(format!("tokenizer {}: {e}", path.display())))
}

pub(crate) struct Weights<'a> {
    pub vb: &'a VarBuilder<'a>,
}

impl Weights<'_> {
    pub fn get(&self, shape: (usize, usize), name: &str) -> Result<Tensor> {
        self.vb
            .get(shape, name)
            .map_err(msg(&format!("weight {name}")))
    }
    pub fn get1(&self, n: usize, name: &str) -> Result<Tensor> {
        self.vb.get(n, name).map_err(msg(&format!("weight {name}")))
    }
    pub fn lin(&self, rows: usize, cols: usize, name: &str) -> Result<Linear> {
        Ok(Linear::new(self.get((rows, cols), name)?, None))
    }
    pub fn scalar(&self, name: &str) -> Result<f32> {
        self.vb
            .get(1, name)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_vec1::<f32>())
            .map(|v| v[0])
            .map_err(msg(&format!("weight {name}")))
    }
}

pub(crate) fn rms(h: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
    candle_nn::ops::rms_norm_slow(h, w, eps).map_err(msg("rms_norm"))
}

/// Additive mask [B,1,L,L]: 0 where key <= query and key is real, -inf else.
pub(crate) fn causal_mask(lens: &[usize], l: usize, dtype: DType, dev: &Device) -> Result<Tensor> {
    let b = lens.len();
    let mut mask = vec![f32::NEG_INFINITY; b * l * l];
    for (i, &len) in lens.iter().enumerate() {
        for q in 0..l {
            for k in 0..l.min(len) {
                if k <= q {
                    mask[(i * l + q) * l + k] = 0.0;
                }
            }
        }
    }
    Tensor::from_vec(mask, (b, 1, l, l), dev)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(msg("causal mask"))
}

/// Padded embedding lookup: ids [B,L] -> [B,L,hidden].
pub(crate) fn embed(
    table: &Tensor,
    batch: &[Vec<u32>],
    vocab: usize,
    dev: &Device,
) -> Result<(Tensor, Vec<usize>, usize)> {
    if batch.is_empty() || batch.iter().any(|ids| ids.is_empty()) {
        return Err(Error::Msg("empty token sequence in batch".into()));
    }
    if let Some(&id) = batch.iter().flatten().max() {
        if id as usize >= vocab {
            return Err(Error::Msg(format!("token id {id} outside the vocabulary")));
        }
    }
    let lens: Vec<usize> = batch.iter().map(|ids| ids.len()).collect();
    let l = *lens.iter().max().unwrap();
    let mut padded = vec![0u32; batch.len() * l];
    for (i, ids) in batch.iter().enumerate() {
        padded[i * l..i * l + ids.len()].copy_from_slice(ids);
    }
    let ids = Tensor::from_vec(padded, (batch.len(), l), dev).map_err(msg("ids"))?;
    let hidden = table.dims()[1];
    let h = table
        .index_select(&ids.flatten_all().map_err(msg("ids"))?, 0)
        .and_then(|t| t.reshape((batch.len(), l, hidden)))
        .map_err(msg("embed"))?;
    Ok((h, lens, l))
}

/// Rotate-half RoPE on x [B,H,L,hd]. `rotated_pairs` < hd/2 leaves the
/// remaining pairs unrotated (Gemma 4 full-attention proportional RoPE).
pub(crate) fn rope(x: &Tensor, theta: f64, rotated_pairs: usize, dev: &Device) -> Result<Tensor> {
    let (_, _, l, hd) = x.dims4().map_err(msg("rope dims"))?;
    let half = hd / 2;
    let mut cos = vec![0f32; l * half];
    let mut sin = vec![0f32; l * half];
    for pos in 0..l {
        for i in 0..half {
            let inv = if i < rotated_pairs {
                (1.0 / theta.powf((2 * i) as f64 / hd as f64)) as f32
            } else {
                0.0
            };
            let a = pos as f32 * inv;
            cos[pos * half + i] = a.cos();
            sin[pos * half + i] = a.sin();
        }
    }
    let cos = Tensor::from_vec(cos, (1, 1, l, half), dev)
        .and_then(|t| t.to_dtype(x.dtype()))
        .map_err(msg("rope cos"))?;
    let sin = Tensor::from_vec(sin, (1, 1, l, half), dev)
        .and_then(|t| t.to_dtype(x.dtype()))
        .map_err(msg("rope sin"))?;
    let x1 = x.narrow(3, 0, half).map_err(msg("rope"))?;
    let x2 = x.narrow(3, half, half).map_err(msg("rope"))?;
    let o1 = (x1.broadcast_mul(&cos).map_err(msg("rope"))?
        - x2.broadcast_mul(&sin).map_err(msg("rope"))?)
    .map_err(msg("rope"))?;
    let o2 = (x2.broadcast_mul(&cos).map_err(msg("rope"))?
        + x1.broadcast_mul(&sin).map_err(msg("rope"))?)
    .map_err(msg("rope"))?;
    Tensor::cat(&[&o1, &o2], 3).map_err(msg("rope cat"))
}

/// [B,L,heads*hd] -> [B,heads,L,hd]
pub(crate) fn split_heads(
    t: Tensor,
    b: usize,
    l: usize,
    heads: usize,
    hd: usize,
) -> Result<Tensor> {
    t.reshape((b, l, heads, hd))
        .and_then(|t| t.transpose(1, 2))
        .and_then(|t| t.contiguous())
        .map_err(msg("split heads"))
}

/// Repeat KV heads to match query heads (GQA): [B,kv,L,hd] -> [B,heads,L,hd].
pub(crate) fn repeat_kv(t: &Tensor, heads: usize, kv_heads: usize) -> Result<Tensor> {
    if heads == kv_heads {
        return Ok(t.clone());
    }
    let (b, _, l, hd) = t.dims4().map_err(msg("repeat_kv dims"))?;
    let rep = heads / kv_heads;
    t.reshape((b, kv_heads, 1, l, hd))
        .and_then(|t| t.broadcast_as((b, kv_heads, rep, l, hd)))
        .and_then(|t| t.reshape((b, heads, l, hd)))
        .and_then(|t| t.contiguous())
        .map_err(msg("repeat_kv"))
}

/// Trim [B,L,dim] rows to per-sequence f32 vectors.
pub(crate) fn trim_rows(h: &Tensor, lens: &[usize], l: usize, dim: usize) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(lens.len());
    for (i, &len) in lens.iter().enumerate() {
        let data = h
            .narrow(0, i, 1)
            .and_then(|t| t.reshape((l, dim)))
            .and_then(|t| t.narrow(0, 0, len))
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.to_device(&Device::Cpu))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(msg("trim"))?;
        out.push(data);
    }
    Ok(out)
}

pub(crate) fn linear_forward(lin: &Linear, x: &Tensor) -> Result<Tensor> {
    lin.forward(x).map_err(msg("linear"))
}
