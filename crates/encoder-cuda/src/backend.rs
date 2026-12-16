//! Backend ops shared by all four encoder forwards. Buffers are flat
//! row-major `[rows, dim]`; the model code tracks shapes. Two impls:
//! [`Cpu`] (f32, the parity reference) and, behind the `cuda` feature,
//! the cudarc backend (bf16 buffers, cuBLAS GEMMs, NVRTC kernels — the
//! fastvideo approach).

use crate::weights::HostTensor;
use encoder_core::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// gelu_tanh(a) * b (UMT5/T5, Gemma)
    GeluTanh,
    /// silu(a) * b (Qwen SwiGLU)
    Silu,
}

/// Elementwise activation (no gate): CLIP's MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// x * sigmoid(1.702 x) (OpenAI CLIP)
    QuickGelu,
    /// exact erf GELU
    GeluErf,
    /// max(x, 0) (original T5's DenseReluDense)
    Relu,
}

/// Rotate-half RoPE: the first `rotated` frequency pairs rotate (the rest
/// stay, Gemma's proportional RoPE), positions divided by `pos_div`
/// (HF "linear" rope scaling; 1 otherwise).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub rotated: usize,
    pub pos_div: f32,
}

impl Rope {
    pub fn full(theta: f64, head_dim: usize) -> Self {
        Self {
            theta,
            rotated: head_dim / 2,
            pos_div: 1.0,
        }
    }
}

/// Per-head RMS norm before the rotation: `None` skips the norm.
pub struct HeadNorm<'a, Buf> {
    pub w: Option<&'a Buf>,
    pub eps: f32,
}

impl<Buf> Clone for HeadNorm<'_, Buf> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Buf> Copy for HeadNorm<'_, Buf> {}

#[derive(Debug, Clone, Copy)]
pub struct AttnParams {
    pub batch: usize,
    pub seq: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Score scale (1.0 for UMT5/T5/Gemma, 1/sqrt(head_dim) for Qwen).
    pub scale: f32,
    pub causal: bool,
    /// Gemma 2 logit soft-capping: `cap * tanh(s / cap)` after scaling;
    /// 0 disables.
    pub softcap: f32,
}

/// A resident weight: backend buffer plus its `[rows, cols]` shape
/// (vectors are `[n, 1]`).
pub struct Weight<B: Backend + ?Sized> {
    pub buf: B::Buf,
    pub rows: usize,
    pub cols: usize,
}

pub trait Backend: Send + Sync {
    type Buf: Clone + Send;

    fn upload(&self, t: &HostTensor) -> Result<Self::Buf>;
    fn upload_f32(&self, data: &[f32]) -> Result<Self::Buf>;

    /// Embedding gather: ids [rows] -> [rows, dim], multiplied by `scale`.
    fn embed(&self, table: &Self::Buf, dim: usize, ids: &[u32], scale: f32) -> Result<Self::Buf>;
    /// y[rows, out] = x[rows, in] @ w[out, in]^T
    fn linear(&self, x: &Self::Buf, rows: usize, w: &Weight<Self>) -> Result<Self::Buf>;
    /// RMS norm over each row of [rows, dim]; `w` is [dim] or None (ones).
    fn rms(
        &self,
        x: &Self::Buf,
        rows: usize,
        dim: usize,
        w: Option<&Self::Buf>,
        eps: f32,
    ) -> Result<Self::Buf>;
    /// LayerNorm (mean and variance) over each row, `w * x̂ + b`.
    fn layer_norm(
        &self,
        x: &Self::Buf,
        rows: usize,
        dim: usize,
        w: &Self::Buf,
        b: &Self::Buf,
        eps: f32,
    ) -> Result<Self::Buf>;
    /// x[rows, dim] + bias[dim] broadcast over rows.
    fn bias_add(&self, x: &Self::Buf, rows: usize, bias: &Self::Buf) -> Result<Self::Buf>;
    fn act(&self, x: &Self::Buf, act: Act) -> Result<Self::Buf>;
    /// Optional per-head RMS norm, then optional rotate-half RoPE, on
    /// x[batch*seq, heads*head_dim]; position = index within the sequence.
    #[allow(clippy::too_many_arguments)]
    fn head_norm_rope(
        &self,
        x: &Self::Buf,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        norm: Option<HeadNorm<'_, Self::Buf>>,
        rope: Option<Rope>,
    ) -> Result<Self::Buf>;
    /// Attention: q[batch*seq, heads*hd], k/v[batch*seq, kv_heads*hd] ->
    /// ctx[batch*seq, heads*hd]. Keys at positions >= lens[b] are masked;
    /// `causal` also masks keys after the query. `rel_bias` is the UMT5/T5
    /// [buckets, heads] table with per-(query,key) bucket indices
    /// [seq*seq] (host), added to scores before softmax.
    fn attention(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        p: &AttnParams,
        lens: &[usize],
        rel_bias: Option<(&Self::Buf, &[u32])>,
    ) -> Result<Self::Buf>;
    fn add(&self, a: &Self::Buf, b: &Self::Buf) -> Result<Self::Buf>;
    fn scale(&self, a: &Self::Buf, s: f32) -> Result<Self::Buf>;
    fn gate_mul(&self, a: &Self::Buf, b: &Self::Buf, gate: Gate) -> Result<Self::Buf>;
    /// Gemma stacked states: each state [rows, hidden] -> one
    /// [rows, states*hidden], token-major, state-major within a token.
    fn stack_states(&self, states: &[Self::Buf], rows: usize, hidden: usize) -> Result<Self::Buf>;
    /// Download [batch*seq, dim] and trim each sequence to its real length.
    fn download_trim(
        &self,
        x: &Self::Buf,
        lens: &[usize],
        seq: usize,
        dim: usize,
    ) -> Result<Vec<Vec<f32>>>;
}

impl<B: Backend + ?Sized> Weight<B> {
    pub fn load(be: &B, t: HostTensor) -> Result<Self> {
        let (rows, cols) = match t.shape.as_slice() {
            [r, c] => (*r, *c),
            [n] => (*n, 1),
            other => {
                return Err(encoder_core::Error::Msg(format!(
                    "weight shape {other:?} is not 1-D or 2-D"
                )))
            }
        };
        Ok(Self {
            buf: be.upload(&t)?,
            rows,
            cols,
        })
    }
}

// ---------------------------------------------------------------- CPU

/// Pure-Rust f32 reference backend. This is the parity oracle for the
/// CUDA path and the `DEVICE=cpu` runtime.
#[derive(Debug, Default, Clone, Copy)]
pub struct Cpu;

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn erf(x: f32) -> f32 {
    erf64(x as f64) as f32
}

/// Double-precision erf (Numerical Recipes `erfc` Chebyshev fit,
/// relative error < 1.2e-7, ample for an f32 reference).
pub(crate) fn erf64(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 {
        1.0 - r
    } else {
        r - 1.0
    }
}

pub(crate) fn act_f32(x: f32, act: Act) -> f32 {
    match act {
        Act::QuickGelu => x / (1.0 + (-1.702 * x).exp()),
        Act::GeluErf => 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2)),
        Act::Relu => x.max(0.0),
    }
}

impl Backend for Cpu {
    type Buf = Vec<f32>;

    fn upload(&self, t: &HostTensor) -> Result<Vec<f32>> {
        Ok(t.to_f32())
    }
    fn upload_f32(&self, data: &[f32]) -> Result<Vec<f32>> {
        Ok(data.to_vec())
    }

    fn embed(&self, table: &Vec<f32>, dim: usize, ids: &[u32], scale: f32) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len() * dim);
        for &id in ids {
            let row = &table[id as usize * dim..(id as usize + 1) * dim];
            out.extend(row.iter().map(|v| v * scale));
        }
        Ok(out)
    }

    fn linear(&self, x: &Vec<f32>, rows: usize, w: &Weight<Self>) -> Result<Vec<f32>> {
        let (out_dim, in_dim) = (w.rows, w.cols);
        let mut y = vec![0f32; rows * out_dim];
        // Row-parallel with std threads; each output row is independent.
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(rows.max(1));
        if threads <= 1 || rows * out_dim < 1 << 16 {
            matmul_rows(x, &w.buf, &mut y, 0, rows, in_dim, out_dim);
        } else {
            let chunk = rows.div_ceil(threads);
            std::thread::scope(|s| {
                for (i, ychunk) in y.chunks_mut(chunk * out_dim).enumerate() {
                    let start = i * chunk;
                    let n = ychunk.len() / out_dim;
                    s.spawn(move || matmul_rows(x, &w.buf, ychunk, start, n, in_dim, out_dim));
                }
            });
        }
        Ok(y)
    }

    fn rms(
        &self,
        x: &Vec<f32>,
        rows: usize,
        dim: usize,
        w: Option<&Vec<f32>>,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (i, &v) in row.iter().enumerate() {
                let wi = w.map_or(1.0, |w| w[i]);
                out[r * dim + i] = v * inv * wi;
            }
        }
        Ok(out)
    }

    fn layer_norm(
        &self,
        x: &Vec<f32>,
        rows: usize,
        dim: usize,
        w: &Vec<f32>,
        b: &Vec<f32>,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let mean = row.iter().sum::<f32>() / dim as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for (i, &v) in row.iter().enumerate() {
                out[r * dim + i] = (v - mean) * inv * w[i] + b[i];
            }
        }
        Ok(out)
    }

    fn bias_add(&self, x: &Vec<f32>, rows: usize, bias: &Vec<f32>) -> Result<Vec<f32>> {
        let dim = bias.len();
        debug_assert_eq!(x.len(), rows * dim);
        Ok(x.iter()
            .enumerate()
            .map(|(i, v)| v + bias[i % dim])
            .collect())
    }

    fn act(&self, x: &Vec<f32>, act: Act) -> Result<Vec<f32>> {
        Ok(x.iter().map(|&v| act_f32(v, act)).collect())
    }

    fn head_norm_rope(
        &self,
        x: &Vec<f32>,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        norm: Option<HeadNorm<'_, Vec<f32>>>,
        rope: Option<Rope>,
    ) -> Result<Vec<f32>> {
        let dim = heads * head_dim;
        let mut out = vec![0f32; batch * seq * dim];
        let half = head_dim / 2;
        let mut normed = vec![0f32; head_dim];
        for b in 0..batch {
            for pos in 0..seq {
                for h in 0..heads {
                    let base = ((b * seq + pos) * heads + h) * head_dim;
                    let row = &x[base..base + head_dim];
                    match norm {
                        Some(n) => {
                            let ms = row.iter().map(|v| v * v).sum::<f32>() / head_dim as f32;
                            let inv = 1.0 / (ms + n.eps).sqrt();
                            for (i, &v) in row.iter().enumerate() {
                                normed[i] = v * inv * n.w.map_or(1.0, |w| w[i]);
                            }
                        }
                        None => normed.copy_from_slice(row),
                    }
                    if let Some(r) = rope {
                        let src = normed.clone();
                        let p = pos as f64 / r.pos_div as f64;
                        for i in 0..half {
                            let inv_freq = if i < r.rotated {
                                1.0 / r.theta.powf((2 * i) as f64 / head_dim as f64)
                            } else {
                                0.0
                            };
                            let a = (p * inv_freq) as f32;
                            let (sin, cos) = a.sin_cos();
                            normed[i] = src[i] * cos - src[i + half] * sin;
                            normed[i + half] = src[i + half] * cos + src[i] * sin;
                        }
                    }
                    out[base..base + head_dim].copy_from_slice(&normed);
                }
            }
        }
        Ok(out)
    }

    fn attention(
        &self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        p: &AttnParams,
        lens: &[usize],
        rel_bias: Option<(&Vec<f32>, &[u32])>,
    ) -> Result<Vec<f32>> {
        let (b_sz, seq, hd) = (p.batch, p.seq, p.head_dim);
        let mut ctx = vec![0f32; b_sz * seq * p.heads * hd];
        for b in 0..b_sz {
            for h in 0..p.heads {
                let kvh = h * p.kv_heads / p.heads;
                for i in 0..seq {
                    let qrow = &q[((b * seq + i) * p.heads + h) * hd..][..hd];
                    let mut scores = vec![f32::NEG_INFINITY; seq];
                    for (j, score) in scores.iter_mut().enumerate() {
                        if j >= lens[b] || (p.causal && j > i) {
                            continue;
                        }
                        let krow = &k[((b * seq + j) * p.kv_heads + kvh) * hd..][..hd];
                        let mut s: f32 = qrow.iter().zip(krow).map(|(a, b)| a * b).sum();
                        s *= p.scale;
                        if p.softcap > 0.0 {
                            s = p.softcap * (s / p.softcap).tanh();
                        }
                        if let Some((bias, buckets)) = rel_bias {
                            s += bias[buckets[i * seq + j] as usize * p.heads + h];
                        }
                        *score = s;
                    }
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - max).exp();
                        denom += *s;
                    }
                    let out = &mut ctx[((b * seq + i) * p.heads + h) * hd..][..hd];
                    for (j, &wgt) in scores.iter().enumerate() {
                        if wgt == 0.0 {
                            continue;
                        }
                        let vrow = &v[((b * seq + j) * p.kv_heads + kvh) * hd..][..hd];
                        let a = wgt / denom;
                        for d in 0..hd {
                            out[d] += a * vrow[d];
                        }
                    }
                }
            }
        }
        Ok(ctx)
    }

    fn add(&self, a: &Vec<f32>, b: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(a.iter().zip(b).map(|(x, y)| x + y).collect())
    }
    fn scale(&self, a: &Vec<f32>, s: f32) -> Result<Vec<f32>> {
        Ok(a.iter().map(|x| x * s).collect())
    }
    fn gate_mul(&self, a: &Vec<f32>, b: &Vec<f32>, gate: Gate) -> Result<Vec<f32>> {
        Ok(a.iter()
            .zip(b)
            .map(|(&x, &y)| match gate {
                Gate::GeluTanh => gelu_tanh(x) * y,
                Gate::Silu => silu(x) * y,
            })
            .collect())
    }
    fn stack_states(&self, states: &[Vec<f32>], rows: usize, hidden: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; rows * states.len() * hidden];
        for (s, state) in states.iter().enumerate() {
            for r in 0..rows {
                let dst = (r * states.len() + s) * hidden;
                out[dst..dst + hidden].copy_from_slice(&state[r * hidden..(r + 1) * hidden]);
            }
        }
        Ok(out)
    }
    fn download_trim(
        &self,
        x: &Vec<f32>,
        lens: &[usize],
        seq: usize,
        dim: usize,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(lens
            .iter()
            .enumerate()
            .map(|(b, &len)| x[b * seq * dim..(b * seq + len) * dim].to_vec())
            .collect())
    }
}

fn matmul_rows(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    start_row: usize,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    for r in 0..rows {
        let xrow = &x[(start_row + r) * in_dim..(start_row + r + 1) * in_dim];
        let yrow = &mut y[r * out_dim..(r + 1) * out_dim];
        for (o, yv) in yrow.iter_mut().enumerate() {
            let wrow = &w[o * in_dim..(o + 1) * in_dim];
            *yv = xrow.iter().zip(wrow).map(|(a, b)| a * b).sum();
        }
    }
}
