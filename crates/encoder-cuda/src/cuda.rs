//! CUDA backend on cudarc 0.17 — same version and approach as the
//! fastvideo models: dynamic-loading, cuBLAS bf16 GEMMs (f32 compute),
//! NVRTC-compiled kernels for norm/softmax/RoPE/gating/gather, weights
//! resident on device in bf16, one stream, event tracking disabled.
//!
//! NOT runtime-verified yet: no GPU on the dev VM. The CPU backend in
//! this crate is the parity reference for the first GPU run.

use crate::backend::{AttnParams, Backend, Gate, Weight};
use crate::weights::HostTensor;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use encoder_core::{Error, Result};
use half::bf16;
use std::collections::HashMap;
use std::sync::Arc;

fn cerr<E: std::fmt::Display>(ctx: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Msg(format!("cuda {ctx}: {e}"))
}

const KERNEL_SRC: &str = r#"
#include <cuda_bf16.h>
#include <math.h>

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

extern "C" __global__ void embed_gather(const __nv_bfloat16* table, const unsigned int* ids,
                                        __nv_bfloat16* out, int rows, int dim, float scale) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* src = table + (size_t)ids[r] * dim;
    __nv_bfloat16* dst = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = f2bf(bf2f(src[i]) * scale);
}

extern "C" __global__ void rms_rows(const __nv_bfloat16* x, const __nv_bfloat16* w, int has_w,
                                    __nv_bfloat16* out, int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* row = x + (size_t)r * dim;
    __shared__ float sdata[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { float v = bf2f(row[i]); acc += v * v; }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / (float)dim + eps);
    __nv_bfloat16* dst = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float wi = has_w ? bf2f(w[i]) : 1.0f;
        dst[i] = f2bf(bf2f(row[i]) * inv * wi);
    }
}

// x [batch*seq, heads*hd]: per-head RMS norm, then rotate-half RoPE when
// rotated > 0 (pairs >= rotated stay unrotated: Gemma proportional RoPE).
extern "C" __global__ void head_norm_rope(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                          int has_w, __nv_bfloat16* out, int batch, int seq,
                                          int heads, int hd, float eps, double theta,
                                          int rotated) {
    int idx = blockIdx.x;  // (batch*seq*heads) rows
    int total = batch * seq * heads;
    if (idx >= total) return;
    int pos = (idx / heads) % seq;
    const __nv_bfloat16* row = x + (size_t)idx * hd;
    __shared__ float sdata[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) { float v = bf2f(row[i]); acc += v * v; }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / (float)hd + eps);
    __nv_bfloat16* dst = out + (size_t)idx * hd;
    int half = hd / 2;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float wi = has_w ? bf2f(w[i]) : 1.0f;
        float v = bf2f(row[i]) * inv * wi;
        if (rotated > 0) {
            int pair = i < half ? i : i - half;
            float inv_freq = pair < rotated
                ? (float)(1.0 / pow(theta, (2.0 * pair) / (double)hd)) : 0.0f;
            float a = (float)pos * inv_freq;
            float c = cosf(a), s = sinf(a);
            int j = i < half ? i + half : i - half;
            float wj = has_w ? bf2f(w[j]) : 1.0f;
            float vj = bf2f(row[j]) * inv * wj;
            v = (i < half) ? (v * c - vj * s) : (v * c + vj * s);
        }
        dst[i] = f2bf(v);
    }
}

extern "C" __global__ void add(const __nv_bfloat16* a, const __nv_bfloat16* b,
                               __nv_bfloat16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(bf2f(a[i]) + bf2f(b[i]));
}

extern "C" __global__ void scale(const __nv_bfloat16* a, __nv_bfloat16* out, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(bf2f(a[i]) * s);
}

// kind 0 = gelu_tanh(a)*b, 1 = silu(a)*b
extern "C" __global__ void gate_mul(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                    __nv_bfloat16* out, int n, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = bf2f(a[i]);
    float g = kind == 0
        ? 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)))
        : x / (1.0f + expf(-x));
    out[i] = f2bf(g * bf2f(b[i]));
}

// x [batch, seq, heads, hd] -> y [batch, heads, seq, hd]; when kv_heads <
// heads the source head is h*kv_heads/heads (GQA expansion).
extern "C" __global__ void transpose_heads(const __nv_bfloat16* x, __nv_bfloat16* y,
                                           int batch, int seq, int heads, int kv_heads, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * heads * seq * hd;
    if (idx >= total) return;
    int d = idx % hd;
    int pos = (idx / hd) % seq;
    int h = (idx / (hd * seq)) % heads;
    int b = idx / (hd * seq * heads);
    int kvh = h * kv_heads / heads;
    y[idx] = x[(((size_t)b * seq + pos) * kv_heads + kvh) * hd + d];
}

// ctx_t [batch, heads, hd, seq] -> y [batch, seq, heads, hd]
extern "C" __global__ void transpose_ctx(const __nv_bfloat16* x, __nv_bfloat16* y,
                                         int batch, int seq, int heads, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * heads * hd;
    if (idx >= total) return;
    int d = idx % hd;
    int h = (idx / hd) % heads;
    int pos = (idx / (hd * heads)) % seq;
    int b = idx / (hd * heads * seq);
    y[idx] = x[(((size_t)b * heads + h) * hd + d) * seq + pos];
}

// In-place softmax over score rows [batch*heads*seq, seq], applying the
// score scale, optional UMT5/T5 relative bias, padding mask (lens) and
// causal mask. bias is [buckets, heads]; bucket_idx is [seq*seq].
extern "C" __global__ void softmax_rows(__nv_bfloat16* scores, const int* lens,
                                        const __nv_bfloat16* bias, const unsigned int* bucket_idx,
                                        int has_bias, int batch, int seq, int heads,
                                        int causal, float scale) {
    int row = blockIdx.x;
    int total = batch * heads * seq;
    if (row >= total) return;
    int i = row % seq;
    int h = (row / seq) % heads;
    int b = row / (seq * heads);
    __nv_bfloat16* s = scores + (size_t)row * seq;
    __shared__ float sdata[256];
    float mx = -1e30f;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float v = -1e30f;
        if (j < lens[b] && (!causal || j <= i)) {
            v = bf2f(s[j]) * scale;
            if (has_bias) v += bf2f(bias[(size_t)bucket_idx[i * seq + j] * heads + h]);
        }
        mx = fmaxf(mx, v);
    }
    sdata[threadIdx.x] = mx;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + t]);
        __syncthreads();
    }
    mx = sdata[0];
    float acc = 0.0f;
    for (int j = threadIdx.x; j < seq; j += blockDim.x) {
        float v = 0.0f;
        if (j < lens[b] && (!causal || j <= i)) {
            float sv = bf2f(s[j]) * scale;
            if (has_bias) sv += bf2f(bias[(size_t)bucket_idx[i * seq + j] * heads + h]);
            v = expf(sv - mx);
        }
        // Stash unnormalized probs back as bf16; renormalized below.
        s[j] = f2bf(v);
        acc += v;
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) sdata[threadIdx.x] += sdata[threadIdx.x + t];
        __syncthreads();
    }
    float inv = 1.0f / sdata[0];
    for (int j = threadIdx.x; j < seq; j += blockDim.x) s[j] = f2bf(bf2f(s[j]) * inv);
}

// Copy one state [rows, hidden] into stacked [rows, states*hidden] at
// state offset s.
extern "C" __global__ void stack_state(const __nv_bfloat16* state, __nv_bfloat16* out,
                                       int rows, int hidden, int states, int s) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden) return;
    int r = idx / hidden;
    int d = idx % hidden;
    out[((size_t)r * states + s) * hidden + d] = state[idx];
}
"#;

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    fns: HashMap<&'static str, CudaFunction>,
}

// One stream, forwards serialized by the encoder's interior mutex;
// uploads happen at load. Same stance as fastvideo's DeviceContext.
unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn new(device_index: usize) -> Result<Self> {
        let ctx = CudaContext::new(device_index).map_err(cerr("context"))?;
        unsafe { ctx.disable_event_tracking() };
        let _ = ctx.set_blocking_synchronize();
        let (sm_major, sm_minor) = ctx.compute_capability().unwrap_or((8, 0));
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(cerr("cublas"))?;
        // CompileOptions.arch is &'static str; map known SMs, else let
        // NVRTC default to the device arch.
        let arch = match (sm_major, sm_minor) {
            (8, 0) => Some("compute_80"),
            (8, 6) => Some("compute_86"),
            (8, 9) => Some("compute_89"),
            (9, 0) => Some("compute_90"),
            (10, 0) => Some("compute_100"),
            (12, 0) => Some("compute_120"),
            _ => None,
        };
        let opts = CompileOptions {
            arch,
            use_fast_math: Some(false),
            ftz: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            fmad: Some(true),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).map_err(cerr("nvrtc"))?;
        let module = ctx.load_module(ptx).map_err(cerr("load module"))?;
        let mut fns = HashMap::new();
        for name in [
            "embed_gather",
            "rms_rows",
            "head_norm_rope",
            "add",
            "scale",
            "gate_mul",
            "transpose_heads",
            "transpose_ctx",
            "softmax_rows",
            "stack_state",
        ] {
            fns.insert(
                name,
                module.load_function(name).map_err(cerr("load function"))?,
            );
        }
        Ok(Self {
            ctx,
            stream,
            blas,
            fns,
        })
    }

    fn launch(&self, name: &str, grid: u32, block: u32) -> LaunchConfig {
        let _ = name;
        LaunchConfig {
            grid_dim: (grid.max(1), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

macro_rules! launch {
    ($be:expr, $name:expr, $cfg:expr; $($arg:expr),+ $(,)?) => {{
        let f = &$be.fns[$name];
        let mut builder = $be.stream.launch_builder(f);
        $( builder.arg($arg); )+
        unsafe { builder.launch($cfg) }.map(|_| ()).map_err(cerr($name))
    }};
}

fn grid_for(n: usize, block: u32) -> u32 {
    (n as u32).div_ceil(block)
}

impl Backend for CudaBackend {
    type Buf = CudaSlice<bf16>;

    fn upload(&self, t: &HostTensor) -> Result<CudaSlice<bf16>> {
        let bits = t.to_bf16_bits();
        let host: Vec<bf16> = bits.iter().map(|&b| bf16::from_bits(b)).collect();
        self.stream.memcpy_stod(&host).map_err(cerr("upload"))
    }
    fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<bf16>> {
        let host: Vec<bf16> = data.iter().map(|&x| bf16::from_f32(x)).collect();
        self.stream.memcpy_stod(&host).map_err(cerr("upload"))
    }

    fn embed(
        &self,
        table: &CudaSlice<bf16>,
        dim: usize,
        ids: &[u32],
        scale: f32,
    ) -> Result<CudaSlice<bf16>> {
        let rows = ids.len();
        let ids_dev = self.stream.memcpy_stod(ids).map_err(cerr("ids"))?;
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(rows * dim)
            .map_err(cerr("alloc"))?;
        let (rows_i, dim_i) = (rows as i32, dim as i32);
        launch!(self, "embed_gather", self.launch("embed_gather", rows as u32, 256);
            table, &ids_dev, &mut out, &rows_i, &dim_i, &scale)?;
        Ok(out)
    }

    fn linear(
        &self,
        x: &CudaSlice<bf16>,
        rows: usize,
        w: &Weight<Self>,
    ) -> Result<CudaSlice<bf16>> {
        // Y[rows,out] row-major; cuBLAS column-major computes
        // Y^T = W @ X^T with W stored [out,in] row-major = [in,out] col.
        let (out_dim, in_dim) = (w.rows, w.cols);
        let mut y = self
            .stream
            .alloc_zeros::<bf16>(rows * out_dim)
            .map_err(cerr("alloc"))?;
        let cfg = GemmConfig {
            transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
            transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            m: out_dim as i32,
            n: rows as i32,
            k: in_dim as i32,
            alpha: bf16::from_f32(1.0),
            lda: in_dim as i32,
            ldb: in_dim as i32,
            beta: bf16::from_f32(0.0),
            ldc: out_dim as i32,
        };
        unsafe { self.blas.gemm(cfg, &w.buf, x, &mut y) }.map_err(cerr("gemm"))?;
        Ok(y)
    }

    fn rms(
        &self,
        x: &CudaSlice<bf16>,
        rows: usize,
        dim: usize,
        w: Option<&CudaSlice<bf16>>,
        eps: f32,
    ) -> Result<CudaSlice<bf16>> {
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(rows * dim)
            .map_err(cerr("alloc"))?;
        let dummy = self.stream.alloc_zeros::<bf16>(1).map_err(cerr("alloc"))?;
        let (rows_i, dim_i, has_w) = (rows as i32, dim as i32, w.is_some() as i32);
        launch!(self, "rms_rows", self.launch("rms_rows", rows as u32, 256);
            x, w.unwrap_or(&dummy), &has_w, &mut out, &rows_i, &dim_i, &eps)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn head_norm_rope(
        &self,
        x: &CudaSlice<bf16>,
        batch: usize,
        seq: usize,
        heads: usize,
        head_dim: usize,
        w: Option<&CudaSlice<bf16>>,
        eps: f32,
        rope: Option<(f64, usize)>,
    ) -> Result<CudaSlice<bf16>> {
        let rows = batch * seq * heads;
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(batch * seq * heads * head_dim)
            .map_err(cerr("alloc"))?;
        let dummy = self.stream.alloc_zeros::<bf16>(1).map_err(cerr("alloc"))?;
        let (theta, rotated) = rope.map_or((0.0f64, 0i32), |(t, r)| (t, r as i32));
        let (b_i, s_i, h_i, hd_i, has_w) = (
            batch as i32,
            seq as i32,
            heads as i32,
            head_dim as i32,
            w.is_some() as i32,
        );
        launch!(self, "head_norm_rope", self.launch("head_norm_rope", rows as u32, 256);
            x, w.unwrap_or(&dummy), &has_w, &mut out, &b_i, &s_i, &h_i, &hd_i, &eps, &theta, &rotated)?;
        Ok(out)
    }

    fn attention(
        &self,
        q: &CudaSlice<bf16>,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        p: &AttnParams,
        lens: &[usize],
        rel_bias: Option<(&CudaSlice<bf16>, &[u32])>,
    ) -> Result<CudaSlice<bf16>> {
        let (batch, seq, heads, kv, hd) = (p.batch, p.seq, p.heads, p.kv_heads, p.head_dim);
        let bh = batch * heads;
        let transpose = |x: &CudaSlice<bf16>, src_heads: usize| -> Result<CudaSlice<bf16>> {
            let mut y = self
                .stream
                .alloc_zeros::<bf16>(batch * heads * seq * hd)
                .map_err(cerr("alloc"))?;
            let (b_i, s_i, h_i, kv_i, hd_i) = (
                batch as i32,
                seq as i32,
                heads as i32,
                src_heads as i32,
                hd as i32,
            );
            launch!(self, "transpose_heads",
                self.launch("transpose_heads", grid_for(batch * heads * seq * hd, 256), 256);
                x, &mut y, &b_i, &s_i, &h_i, &kv_i, &hd_i)?;
            Ok(y)
        };
        let q_t = transpose(q, heads)?;
        let k_t = transpose(k, kv)?;
        let v_t = transpose(v, kv)?;

        // scores^T = K @ Q^T per (batch, head), strided batched.
        let mut scores = self
            .stream
            .alloc_zeros::<bf16>(bh * seq * seq)
            .map_err(cerr("alloc"))?;
        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                m: seq as i32,
                n: seq as i32,
                k: hd as i32,
                alpha: bf16::from_f32(1.0),
                lda: hd as i32,
                ldb: hd as i32,
                beta: bf16::from_f32(0.0),
                ldc: seq as i32,
            },
            batch_size: bh as i32,
            stride_a: (seq * hd) as i64,
            stride_b: (seq * hd) as i64,
            stride_c: (seq * seq) as i64,
        };
        unsafe { self.blas.gemm_strided_batched(cfg, &k_t, &q_t, &mut scores) }
            .map_err(cerr("attn scores gemm"))?;

        let lens_i: Vec<i32> = lens.iter().map(|&l| l as i32).collect();
        let lens_dev = self.stream.memcpy_stod(&lens_i).map_err(cerr("lens"))?;
        let dummy_bf = self.stream.alloc_zeros::<bf16>(1).map_err(cerr("alloc"))?;
        let dummy_u32 = self.stream.alloc_zeros::<u32>(1).map_err(cerr("alloc"))?;
        let (bias_dev, buckets_dev, has_bias) = match rel_bias {
            Some((bias, buckets)) => (
                bias.clone(),
                self.stream.memcpy_stod(buckets).map_err(cerr("buckets"))?,
                1i32,
            ),
            None => (dummy_bf, dummy_u32, 0i32),
        };
        let (b_i, s_i, h_i, causal_i) = (batch as i32, seq as i32, heads as i32, p.causal as i32);
        launch!(self, "softmax_rows", self.launch("softmax_rows", (bh * seq) as u32, 256);
            &mut scores, &lens_dev, &bias_dev, &buckets_dev, &has_bias,
            &b_i, &s_i, &h_i, &causal_i, &p.scale)?;

        // ctx_t = V^T @ P^T per (batch, head): [hd, seq] row-major.
        let mut ctx_t = self
            .stream
            .alloc_zeros::<bf16>(bh * hd * seq)
            .map_err(cerr("alloc"))?;
        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N,
                m: hd as i32,
                n: seq as i32,
                k: seq as i32,
                alpha: bf16::from_f32(1.0),
                lda: hd as i32,
                ldb: seq as i32,
                beta: bf16::from_f32(0.0),
                ldc: hd as i32,
            },
            batch_size: bh as i32,
            stride_a: (seq * hd) as i64,
            stride_b: (seq * seq) as i64,
            stride_c: (hd * seq) as i64,
        };
        unsafe {
            self.blas
                .gemm_strided_batched(cfg, &v_t, &scores, &mut ctx_t)
        }
        .map_err(cerr("attn ctx gemm"))?;

        let mut ctx = self
            .stream
            .alloc_zeros::<bf16>(batch * seq * heads * hd)
            .map_err(cerr("alloc"))?;
        let (b_i, s_i, h_i, hd_i) = (batch as i32, seq as i32, heads as i32, hd as i32);
        launch!(self, "transpose_ctx",
            self.launch("transpose_ctx", grid_for(batch * seq * heads * hd, 256), 256);
            &ctx_t, &mut ctx, &b_i, &s_i, &h_i, &hd_i)?;
        Ok(ctx)
    }

    fn add(&self, a: &CudaSlice<bf16>, b: &CudaSlice<bf16>) -> Result<CudaSlice<bf16>> {
        let n = a.len();
        let mut out = self.stream.alloc_zeros::<bf16>(n).map_err(cerr("alloc"))?;
        let n_i = n as i32;
        launch!(self, "add", self.launch("add", grid_for(n, 256), 256);
            a, b, &mut out, &n_i)?;
        Ok(out)
    }
    fn scale(&self, a: &CudaSlice<bf16>, s: f32) -> Result<CudaSlice<bf16>> {
        let n = a.len();
        let mut out = self.stream.alloc_zeros::<bf16>(n).map_err(cerr("alloc"))?;
        let n_i = n as i32;
        launch!(self, "scale", self.launch("scale", grid_for(n, 256), 256);
            a, &mut out, &n_i, &s)?;
        Ok(out)
    }
    fn gate_mul(
        &self,
        a: &CudaSlice<bf16>,
        b: &CudaSlice<bf16>,
        gate: Gate,
    ) -> Result<CudaSlice<bf16>> {
        let n = a.len();
        let mut out = self.stream.alloc_zeros::<bf16>(n).map_err(cerr("alloc"))?;
        let (n_i, kind) = (
            n as i32,
            match gate {
                Gate::GeluTanh => 0i32,
                Gate::Silu => 1i32,
            },
        );
        launch!(self, "gate_mul", self.launch("gate_mul", grid_for(n, 256), 256);
            a, b, &mut out, &n_i, &kind)?;
        Ok(out)
    }
    fn stack_states(
        &self,
        states: &[CudaSlice<bf16>],
        rows: usize,
        hidden: usize,
    ) -> Result<CudaSlice<bf16>> {
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(rows * states.len() * hidden)
            .map_err(cerr("alloc"))?;
        let (rows_i, hidden_i, states_i) = (rows as i32, hidden as i32, states.len() as i32);
        for (s, state) in states.iter().enumerate() {
            let s_i = s as i32;
            launch!(self, "stack_state",
                self.launch("stack_state", grid_for(rows * hidden, 256), 256);
                state, &mut out, &rows_i, &hidden_i, &states_i, &s_i)?;
        }
        Ok(out)
    }
    fn download_trim(
        &self,
        x: &CudaSlice<bf16>,
        lens: &[usize],
        seq: usize,
        dim: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let host = self.stream.memcpy_dtov(x).map_err(cerr("download"))?;
        self.ctx.synchronize().map_err(cerr("synchronize"))?;
        Ok(lens
            .iter()
            .enumerate()
            .map(|(b, &len)| {
                host[b * seq * dim..(b * seq + len) * dim]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect()
            })
            .collect())
    }
}
