#include <cuda_bf16.h>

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

// x [batch*seq, heads*hd]: optional per-head RMS norm (do_norm), then
// rotate-half RoPE when rotated > 0 (pairs >= rotated stay unrotated:
// Gemma proportional RoPE); positions divided by pos_div (linear scaling).
extern "C" __global__ void head_norm_rope(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                          int has_w, int do_norm, __nv_bfloat16* out, int batch,
                                          int seq, int heads, int hd, float eps, double theta,
                                          int rotated, float pos_div) {
    int idx = blockIdx.x;  // (batch*seq*heads) rows
    int total = batch * seq * heads;
    if (idx >= total) return;
    int pos = (idx / heads) % seq;
    const __nv_bfloat16* row = x + (size_t)idx * hd;
    __shared__ float sdata[256];
    float inv = 1.0f;
    if (do_norm) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < hd; i += blockDim.x) { float v = bf2f(row[i]); acc += v * v; }
        sdata[threadIdx.x] = acc;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
            __syncthreads();
        }
        inv = rsqrtf(sdata[0] / (float)hd + eps);
    }
    __nv_bfloat16* dst = out + (size_t)idx * hd;
    int half = hd / 2;
    double p = (double)pos / (double)pos_div;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float wi = (do_norm && has_w) ? bf2f(w[i]) : 1.0f;
        float v = bf2f(row[i]) * inv * wi;
        if (rotated > 0) {
            int pair = i < half ? i : i - half;
            double inv_freq = pair < rotated ? 1.0 / pow(theta, (2.0 * pair) / (double)hd) : 0.0;
            float a = (float)(p * inv_freq);
            float c = cosf(a), s = sinf(a);
            int j = i < half ? i + half : i - half;
            float wj = (do_norm && has_w) ? bf2f(w[j]) : 1.0f;
            float vj = bf2f(row[j]) * inv * wj;
            v = (i < half) ? (v * c - vj * s) : (v * c + vj * s);
        }
        dst[i] = f2bf(v);
    }
}

// LayerNorm over rows: (x - mean) / sqrt(var + eps) * w + b.
extern "C" __global__ void layer_norm_rows(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                           const __nv_bfloat16* b, __nv_bfloat16* out,
                                           int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* row = x + (size_t)r * dim;
    __shared__ float sdata[256];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += bf2f(row[i]);
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)dim;
    __syncthreads();
    acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = bf2f(row[i]) - mean;
        acc += d * d;
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / (float)dim + eps);
    __nv_bfloat16* dst = out + (size_t)r * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        dst[i] = f2bf((bf2f(row[i]) - mean) * inv * bf2f(w[i]) + bf2f(b[i]));
}

extern "C" __global__ void bias_add(const __nv_bfloat16* x, const __nv_bfloat16* bias,
                                    __nv_bfloat16* out, int n, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2bf(bf2f(x[i]) + bf2f(bias[i % dim]));
}

// kind 0 = quick_gelu x*sigmoid(1.702x), 1 = erf GELU, 2 = ReLU
extern "C" __global__ void act(const __nv_bfloat16* x, __nv_bfloat16* out, int n, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf2f(x[i]);
    float y = kind == 0   ? v / (1.0f + expf(-1.702f * v))
              : kind == 1 ? 0.5f * v * (1.0f + erff(v * 0.70710678118654752f))
                          : fmaxf(v, 0.0f);
    out[i] = f2bf(y);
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

// ctx_t [batch, heads, seq, hd] -> y [batch, seq, heads, hd]. The P·V GEMM
// computes (P V)^T column-major (m = hd, ldc = hd), which is P V row-major:
// [seq, hd] per (batch, head).
extern "C" __global__ void transpose_ctx(const __nv_bfloat16* x, __nv_bfloat16* y,
                                         int batch, int seq, int heads, int hd) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * heads * hd;
    if (idx >= total) return;
    int d = idx % hd;
    int h = (idx / hd) % heads;
    int pos = (idx / (hd * heads)) % seq;
    int b = idx / (hd * heads * seq);
    y[idx] = x[(((size_t)b * heads + h) * seq + pos) * hd + d];
}

// In-place softmax over score rows [batch*heads*seq, seq], applying the
// score scale, optional UMT5/T5 relative bias, padding mask (lens) and
// causal mask. bias is [buckets, heads]; bucket_idx is [seq*seq].
extern "C" __global__ void softmax_rows(__nv_bfloat16* scores, const int* lens,
                                        const __nv_bfloat16* bias, const unsigned int* bucket_idx,
                                        int has_bias, int batch, int seq, int heads,
                                        int causal, float scale, float softcap) {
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
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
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
            if (softcap > 0.0f) sv = softcap * tanhf(sv / softcap);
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
