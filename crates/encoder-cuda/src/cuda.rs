//! CUDA backend on cudarc 0.17 — same version and approach as the
//! fastvideo models: dynamic-loading, cuBLAS bf16 GEMMs (f32 compute),
//! kernels for norm/softmax/RoPE/gating/gather (AOT cubins per SM when
//! shipped in the image, NVRTC fallback otherwise), weights
//! resident on device in bf16, one stream, event tracking disabled.
//!
//! NOT runtime-verified yet: no GPU on the dev VM. The CPU backend in
//! this crate is the parity reference for the first GPU run.

use crate::backend::{Act, AttnParams, Backend, Gate, HeadNorm, Rope, Weight};
use crate::weights::HostTensor;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use encoder_core::{Error, Result};
use half::bf16;
use std::collections::HashMap;
use std::sync::Arc;

fn cerr<E: std::fmt::Display>(ctx: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Msg(format!("cuda {ctx}: {e}"))
}

const KERNEL_SRC: &str = include_str!("../kernels/kernels.cu");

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

/// Where NVRTC finds `cuda_bf16.h` when no cubin fits: the directories
/// in `NVRTC_INCLUDE_DIRS` (`:`-separated), then `$CUDA_HOME/include` and
/// `/usr/local/cuda/include` when they hold the header. A runtime-only
/// image (no toolkit headers) points the first at e.g. pip's
/// `nvidia/cuda_runtime/include`.
fn nvrtc_include_paths() -> Vec<String> {
    let mut dirs: Vec<String> = std::env::var("NVRTC_INCLUDE_DIRS")
        .map(|v| {
            v.split(':')
                .filter(|d| !d.is_empty())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    let home = std::env::var("CUDA_HOME").map(|h| format!("{h}/include"));
    for d in home
        .into_iter()
        .chain(["/usr/local/cuda/include".to_string()])
    {
        if std::path::Path::new(&d).join("cuda_bf16.h").is_file() && !dirs.contains(&d) {
            dirs.push(d);
        }
    }
    dirs
}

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
            include_paths: nvrtc_include_paths(),
            ..Default::default()
        };
        // AOT first: the image ships cubins for known SMs (built by
        // scripts/build-cubins.sh with the same flags as the NVRTC opts
        // above); load_module on a file path is cuModuleLoad, which
        // accepts a cubin directly. Unknown SM or missing cubin falls
        // back to NVRTC compiling kernels.cu for the actual device.
        let cubin_dir = std::env::var("KERNEL_CUBIN_DIR")
            .unwrap_or_else(|_| "/usr/local/share/text-encoder/kernels".to_string());
        let cubin =
            std::path::Path::new(&cubin_dir).join(format!("sm{}{}.cubin", sm_major, sm_minor));
        let module = if cubin.is_file() {
            eprintln!("cuda kernels: AOT cubin {}", cubin.display());
            ctx.load_module(Ptx::from_file(&cubin))
                .map_err(cerr("load cubin"))?
        } else {
            eprintln!(
                "cuda kernels: NVRTC compile for sm_{}{} (no cubin at {})",
                sm_major,
                sm_minor,
                cubin.display()
            );
            let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).map_err(cerr("nvrtc"))?;
            ctx.load_module(ptx).map_err(cerr("load module"))?
        };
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
            "layer_norm_rows",
            "bias_add",
            "act",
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

    fn layer_norm(
        &self,
        x: &CudaSlice<bf16>,
        rows: usize,
        dim: usize,
        w: &CudaSlice<bf16>,
        b: &CudaSlice<bf16>,
        eps: f32,
    ) -> Result<CudaSlice<bf16>> {
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(rows * dim)
            .map_err(cerr("alloc"))?;
        let (rows_i, dim_i) = (rows as i32, dim as i32);
        launch!(self, "layer_norm_rows", self.launch("layer_norm_rows", rows as u32, 256);
            x, w, b, &mut out, &rows_i, &dim_i, &eps)?;
        Ok(out)
    }

    fn bias_add(
        &self,
        x: &CudaSlice<bf16>,
        rows: usize,
        bias: &CudaSlice<bf16>,
    ) -> Result<CudaSlice<bf16>> {
        let dim = bias.len();
        let n = rows * dim;
        let mut out = self.stream.alloc_zeros::<bf16>(n).map_err(cerr("alloc"))?;
        let (n_i, dim_i) = (n as i32, dim as i32);
        launch!(self, "bias_add", self.launch("bias_add", grid_for(n, 256), 256);
            x, bias, &mut out, &n_i, &dim_i)?;
        Ok(out)
    }

    fn act(&self, x: &CudaSlice<bf16>, act: Act) -> Result<CudaSlice<bf16>> {
        let n = x.len();
        let mut out = self.stream.alloc_zeros::<bf16>(n).map_err(cerr("alloc"))?;
        let (n_i, kind) = (
            n as i32,
            match act {
                Act::QuickGelu => 0i32,
                Act::GeluErf => 1i32,
                Act::Relu => 2i32,
            },
        );
        launch!(self, "act", self.launch("act", grid_for(n, 256), 256);
            x, &mut out, &n_i, &kind)?;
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
        norm: Option<HeadNorm<'_, CudaSlice<bf16>>>,
        rope: Option<Rope>,
    ) -> Result<CudaSlice<bf16>> {
        let rows = batch * seq * heads;
        let mut out = self
            .stream
            .alloc_zeros::<bf16>(batch * seq * heads * head_dim)
            .map_err(cerr("alloc"))?;
        let dummy = self.stream.alloc_zeros::<bf16>(1).map_err(cerr("alloc"))?;
        let (theta, rotated, pos_div) = rope.map_or((0.0f64, 0i32, 1.0f32), |r| {
            (r.theta, r.rotated as i32, r.pos_div)
        });
        let w = norm.and_then(|n| n.w);
        let eps = norm.map_or(0.0f32, |n| n.eps);
        let (b_i, s_i, h_i, hd_i, has_w, do_norm) = (
            batch as i32,
            seq as i32,
            heads as i32,
            head_dim as i32,
            w.is_some() as i32,
            norm.is_some() as i32,
        );
        launch!(self, "head_norm_rope", self.launch("head_norm_rope", rows as u32, 256);
            x, w.unwrap_or(&dummy), &has_w, &do_norm, &mut out, &b_i, &s_i, &h_i, &hd_i, &eps,
            &theta, &rotated, &pos_div)?;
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
            &b_i, &s_i, &h_i, &causal_i, &p.scale, &p.softcap)?;

        // ctx_t = (P V)^T column-major per (batch, head) = P V row-major [seq, hd].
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
