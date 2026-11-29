// =============================================================================
// Flash-EML-KAN: Native Fused CUDA C++ Kernels (Forward + Analytical Backward)
// Supports FP32 and BF16 (with FP32 register accumulation), Zero 3D Tensor
// Materialization, Zero Warp Divergence, Hardware SFU rsqrtf/expf/logf.
// Compiled at runtime via NVIDIA NVRTC (zero MSVC / host-compiler dependency).
// =============================================================================

extern "C" {

// -----------------------------------------------------------------------------
// Branchless BF16 <-> FP32 conversion (zero external header dependency)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    // Round-to-nearest-even (handles NaN preservation)
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    unsigned int nan_mask = ((u & 0x7FFFFFFFu) > 0x7F800000u) ? 0x0040u : 0u;
    u += rounding_bias;
    return (unsigned short)((u >> 16) | nan_mask);
}

// -----------------------------------------------------------------------------
// Branchless mathematical primitives matching Bounded Bilinear EML-KAN Eq.(1)-(4)
//   psi_tau(u)      = u * (1 + (u/tau)^4)^(-1/4)
//   E_tau(u)        = exp(psi_tau(u))
//   E'_tau(u)       = E_tau(u) * (1 + (u/tau)^4)^(-5/4)
//   L_{beta,del}(v) = log(softplus(beta*v)/beta + delta)
//   L'_{beta,del}(v)= sigmoid(beta*v) / (softplus(beta*v)/beta + delta)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void eval_exp_fwd(
    float u, float inv_tau, float &E_out
) {
    float s = u * inv_tau;
    float s2 = s * s;
    float q = 1.0f + s2 * s2;
    float q_m14 = rsqrtf(sqrtf(q));
    E_out = expf(u * q_m14);
}

__device__ __forceinline__ void eval_exp_fwd_bwd(
    float u, float inv_tau, float &E_out, float &dE_du
) {
    float s = u * inv_tau;
    float s2 = s * s;
    float q = 1.0f + s2 * s2;
    float q_m14 = rsqrtf(sqrtf(q));
    float E = expf(u * q_m14);
    E_out = E;
    dE_du = E * (q_m14 / q);
}

__device__ __forceinline__ void eval_log_fwd(
    float v, float beta, float inv_beta, float delta, float &L_out
) {
    float t = beta * v;
    float sp = (fmaxf(t, 0.0f) + log1pf(expf(-fabsf(t)))) * inv_beta;
    L_out = logf(sp + delta);
}

__device__ __forceinline__ void eval_log_fwd_bwd(
    float v, float beta, float inv_beta, float delta, float &L_out, float &dL_dv
) {
    float t = beta * v;
    float em = expf(-fabsf(t));
    float sp = (fmaxf(t, 0.0f) + log1pf(em)) * inv_beta;
    float denom = sp + delta;
    // Branchless predicated sigmoid (exact for all finite t)
    float sig = (t >= 0.0f) ? (1.0f / (1.0f + em)) : (em / (1.0f + em));
    L_out = logf(denom);
    dL_dv = sig / denom;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// =============================================================================
// 1A. FUSED FORWARD KERNEL (FP32) — Narrow D_out < 16
//     Warp-per-sample coalesced reduction across D_in!
//     Each warp (32 lanes) processes one (n, j) with 100% unit-stride X loads.
//     Grid: (ceil(N / 8), D_out) | Block: (32, 8) = 256 threads
// =============================================================================
__global__ void flash_eml_fwd_narrow_f32(
    const float* __restrict__ X,     // (N, D_in)
    const float* __restrict__ w0,    // (D_in, D_out)
    const float* __restrict__ we,    // (K, D_in, D_out)
    const float* __restrict__ wl,    // (K, D_in, D_out)
    const float* __restrict__ a,     // (K, D_in, D_out)
    const float* __restrict__ b,     // (K, D_in, D_out)
    const float* __restrict__ c,     // (K, D_in, D_out)
    const float* __restrict__ d,     // (K, D_in, D_out)
    const float* __restrict__ bias,  // (D_out,)
    float* __restrict__ Y,           // (N, D_out)
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int j = blockIdx.y;
    if (n >= N || j >= D_out) return;

    float acc = 0.0f;
    int stride_k = D_in * D_out;
    const float* x_row = X + ((long long)n) * D_in;

    for (int i = lane; i < D_in; i += 32) {
        float z = x_row[i];
        int ij = i * D_out + j;
        if (use_bypass) {
            acc = fmaf(z, w0[ij], acc);
        }
        for (int k = 0; k < K; ++k) {
            int idx = k * stride_k + ij;
            float u = fmaf(a[idx], z, b[idx]);
            float v = fmaf(c[idx], z, d[idx]);
            float ek, lk;
            eval_exp_fwd(u, inv_tau, ek);
            eval_log_fwd(v, beta, inv_beta, delta, lk);
            acc = fmaf(we[idx], ek, acc);
            acc = fmaf(-wl[idx], lk, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[((long long)n) * D_out + j] = acc + bias[j];
    }
}

// =============================================================================
// 1B. FUSED FORWARD KERNEL (FP32) — 2D Shared-Memory Tiled (Wide D_out >= 16)
//     100% coalesced X loads into SMEM, 100% coalesced weight & Y accesses!
//     Grid: (ceil(N / 8), ceil(D_out / 32)) | Block: (32, 8) = 256 threads
//     (N along gridDim.x supports N > 500M without hitting 65535 gridDim.y cap!)
// =============================================================================
__global__ void flash_eml_fwd_tiled_f32(
    const float* __restrict__ X,
    const float* __restrict__ w0,
    const float* __restrict__ we,
    const float* __restrict__ wl,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    const float* __restrict__ d,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    constexpr int BN = 32; // D_out tile (coalesced along tx)
    constexpr int BM = 8;  // N tile (along ty)
    constexpr int BK = 32; // D_in tile in SMEM
    __shared__ float sX[BM][BK + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int n = blockIdx.x * BM + ty;
    int j = blockIdx.y * BN + tx;
    bool valid_j = (j < D_out);
    bool valid_n = (n < N);

    float acc = valid_j ? bias[j] : 0.0f;
    int stride_k = D_in * D_out;

    for (int i0 = 0; i0 < D_in; i0 += BK) {
        int i_load = i0 + tx;
        sX[ty][tx] = (valid_n && i_load < D_in) ? X[((long long)n) * D_in + i_load] : 0.0f;
        __syncthreads();

        int i_lim = (D_in - i0 < BK) ? (D_in - i0) : BK;
        if (valid_j && valid_n) {
            for (int ii = 0; ii < i_lim; ++ii) {
                float z = sX[ty][ii];
                int ij = (i0 + ii) * D_out + j;
                if (use_bypass) {
                    acc = fmaf(z, w0[ij], acc);
                }
                for (int k = 0; k < K; ++k) {
                    int idx = k * stride_k + ij;
                    float u = fmaf(a[idx], z, b[idx]);
                    float v = fmaf(c[idx], z, d[idx]);
                    float ek, lk;
                    eval_exp_fwd(u, inv_tau, ek);
                    eval_log_fwd(v, beta, inv_beta, delta, lk);
                    acc = fmaf(we[idx], ek, acc);
                    acc = fmaf(-wl[idx], lk, acc);
                }
            }
        }
        __syncthreads();
    }
    if (valid_n && valid_j) {
        Y[((long long)n) * D_out + j] = acc;
    }
}

// =============================================================================
// 1C. FUSED FORWARD KERNEL (BF16 I/O + FP32 Register Accumulation)
// =============================================================================
__global__ void flash_eml_fwd_tiled_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ w0,
    const unsigned short* __restrict__ we,
    const unsigned short* __restrict__ wl,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ c,
    const unsigned short* __restrict__ d,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ Y,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    constexpr int BN = 32;
    constexpr int BM = 8;
    constexpr int BK = 32;
    __shared__ float sX[BM][BK + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int n = blockIdx.x * BM + ty;
    int j = blockIdx.y * BN + tx;
    bool valid_j = (j < D_out);
    bool valid_n = (n < N);

    float acc = valid_j ? bf16_to_f32(bias[j]) : 0.0f;
    int stride_k = D_in * D_out;

    for (int i0 = 0; i0 < D_in; i0 += BK) {
        int i_load = i0 + tx;
        sX[ty][tx] = (valid_n && i_load < D_in) ? bf16_to_f32(X[((long long)n) * D_in + i_load]) : 0.0f;
        __syncthreads();

        int i_lim = (D_in - i0 < BK) ? (D_in - i0) : BK;
        if (valid_j && valid_n) {
            for (int ii = 0; ii < i_lim; ++ii) {
                float z = sX[ty][ii];
                int ij = (i0 + ii) * D_out + j;
                if (use_bypass) {
                    acc = fmaf(z, bf16_to_f32(w0[ij]), acc);
                }
                for (int k = 0; k < K; ++k) {
                    int idx = k * stride_k + ij;
                    float u = fmaf(bf16_to_f32(a[idx]), z, bf16_to_f32(b[idx]));
                    float v = fmaf(bf16_to_f32(c[idx]), z, bf16_to_f32(d[idx]));
                    float ek, lk;
                    eval_exp_fwd(u, inv_tau, ek);
                    eval_log_fwd(v, beta, inv_beta, delta, lk);
                    acc = fmaf(bf16_to_f32(we[idx]), ek, acc);
                    acc = fmaf(-bf16_to_f32(wl[idx]), lk, acc);
                }
            }
        }
        __syncthreads();
    }
    if (valid_n && valid_j) {
        Y[((long long)n) * D_out + j] = f32_to_bf16(acc);
    }
}

__global__ void flash_eml_fwd_narrow_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ w0,
    const unsigned short* __restrict__ we,
    const unsigned short* __restrict__ wl,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ c,
    const unsigned short* __restrict__ d,
    const unsigned short* __restrict__ bias,
    unsigned short* __restrict__ Y,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int j = blockIdx.y;
    if (n >= N || j >= D_out) return;

    float acc = 0.0f;
    int stride_k = D_in * D_out;
    const unsigned short* x_row = X + ((long long)n) * D_in;

    for (int i = lane; i < D_in; i += 32) {
        float z = bf16_to_f32(x_row[i]);
        int ij = i * D_out + j;
        if (use_bypass) {
            acc = fmaf(z, bf16_to_f32(w0[ij]), acc);
        }
        for (int k = 0; k < K; ++k) {
            int idx = k * stride_k + ij;
            float u = fmaf(bf16_to_f32(a[idx]), z, bf16_to_f32(b[idx]));
            float v = fmaf(bf16_to_f32(c[idx]), z, bf16_to_f32(d[idx]));
            float ek, lk;
            eval_exp_fwd(u, inv_tau, ek);
            eval_log_fwd(v, beta, inv_beta, delta, lk);
            acc = fmaf(bf16_to_f32(we[idx]), ek, acc);
            acc = fmaf(-bf16_to_f32(wl[idx]), lk, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[((long long)n) * D_out + j] = f32_to_bf16(acc + bf16_to_f32(bias[j]));
    }
}

// =============================================================================
// 2A. FUSED BACKWARD WRT INPUT X — Dual Dispatch, Zero Atomics, 100% Coalesced!
//     (a) flash_eml_bwd_x_coalesced_{f32,bf16} (D_out >= 8):
//         Each warp (32 lanes) processes ONE (n, i) across all j = lane..D_out-1!
//         100% unit-stride coalesced loads of dY[n, j] AND all 7 weight arrays!
//         Grid: (ceil(N / 8), D_in) | Block: (32, 8) = 256 threads
//     (b) flash_eml_bwd_x_{f32,bf16} (D_out < 8, e.g. Layer 2 D_out=1):
//         2D Tiled along D_in (100% coalesced X and dX).
// =============================================================================
__global__ void flash_eml_bwd_x_coalesced_f32(
    const float* __restrict__ X,
    const float* __restrict__ dY,
    const float* __restrict__ w0,
    const float* __restrict__ we,
    const float* __restrict__ wl,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    const float* __restrict__ d,
    float* __restrict__ dX,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int i = blockIdx.y;
    if (n >= N || i >= D_in) return;

    float z = X[((long long)n) * D_in + i];
    const float* dy_row = dY + ((long long)n) * D_out;
    int row_off = i * D_out;
    int stride_k = D_in * D_out;
    float dx_acc = 0.0f;

    for (int j = lane; j < D_out; j += 32) {
        float dy = dy_row[j];
        int ij = row_off + j;
        float slope = use_bypass ? w0[ij] : 0.0f;
        for (int k = 0; k < K; ++k) {
            int idx = k * stride_k + ij;
            float ak = a[idx];
            float ck = c[idx];
            float u = fmaf(ak, z, b[idx]);
            float v = fmaf(ck, z, d[idx]);
            float ek, dek, lk, dlk;
            eval_exp_fwd_bwd(u, inv_tau, ek, dek);
            eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
            slope = fmaf(we[idx] * ak, dek, slope);
            slope = fmaf(-wl[idx] * ck, dlk, slope);
        }
        dx_acc = fmaf(dy, slope, dx_acc);
    }
    dx_acc = warp_reduce_sum(dx_acc);
    if (lane == 0) {
        dX[((long long)n) * D_in + i] = dx_acc;
    }
}

__global__ void flash_eml_bwd_x_coalesced_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ w0,
    const unsigned short* __restrict__ we,
    const unsigned short* __restrict__ wl,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ c,
    const unsigned short* __restrict__ d,
    unsigned short* __restrict__ dX,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    int lane = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    int i = blockIdx.y;
    if (n >= N || i >= D_in) return;

    float z = bf16_to_f32(X[((long long)n) * D_in + i]);
    const unsigned short* dy_row = dY + ((long long)n) * D_out;
    int row_off = i * D_out;
    int stride_k = D_in * D_out;
    float dx_acc = 0.0f;

    for (int j = lane; j < D_out; j += 32) {
        float dy = bf16_to_f32(dy_row[j]);
        int ij = row_off + j;
        float slope = use_bypass ? bf16_to_f32(w0[ij]) : 0.0f;
        for (int k = 0; k < K; ++k) {
            int idx = k * stride_k + ij;
            float ak = bf16_to_f32(a[idx]);
            float ck = bf16_to_f32(c[idx]);
            float u = fmaf(ak, z, bf16_to_f32(b[idx]));
            float v = fmaf(ck, z, bf16_to_f32(d[idx]));
            float ek, dek, lk, dlk;
            eval_exp_fwd_bwd(u, inv_tau, ek, dek);
            eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
            slope = fmaf(bf16_to_f32(we[idx]) * ak, dek, slope);
            slope = fmaf(-bf16_to_f32(wl[idx]) * ck, dlk, slope);
        }
        dx_acc = fmaf(dy, slope, dx_acc);
    }
    dx_acc = warp_reduce_sum(dx_acc);
    if (lane == 0) {
        dX[((long long)n) * D_in + i] = f32_to_bf16(dx_acc);
    }
}

__global__ void flash_eml_bwd_x_f32(
    const float* __restrict__ X,
    const float* __restrict__ dY,
    const float* __restrict__ w0,
    const float* __restrict__ we,
    const float* __restrict__ wl,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    const float* __restrict__ d,
    float* __restrict__ dX,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    constexpr int BI = 32;
    constexpr int BM = 8;
    constexpr int BJ = 32;
    __shared__ float sdY[BM][BJ + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int n = blockIdx.x * BM + ty;
    int i = blockIdx.y * BI + tx;
    bool valid_i = (i < D_in);
    bool valid_n = (n < N);

    float z = (valid_n && valid_i) ? X[((long long)n) * D_in + i] : 0.0f;
    float dx_acc = 0.0f;
    int stride_k = D_in * D_out;

    for (int j0 = 0; j0 < D_out; j0 += BJ) {
        int j_load = j0 + tx;
        sdY[ty][tx] = (valid_n && j_load < D_out) ? dY[((long long)n) * D_out + j_load] : 0.0f;
        __syncthreads();

        int j_lim = (D_out - j0 < BJ) ? (D_out - j0) : BJ;
        if (valid_n && valid_i) {
            for (int jj = 0; jj < j_lim; ++jj) {
                float dy = sdY[ty][jj];
                int ij = i * D_out + (j0 + jj);
                float slope = use_bypass ? w0[ij] : 0.0f;
                for (int k = 0; k < K; ++k) {
                    int idx = k * stride_k + ij;
                    float ak = a[idx];
                    float ck = c[idx];
                    float u = fmaf(ak, z, b[idx]);
                    float v = fmaf(ck, z, d[idx]);
                    float ek, dek, lk, dlk;
                    eval_exp_fwd_bwd(u, inv_tau, ek, dek);
                    eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
                    slope = fmaf(we[idx] * ak, dek, slope);
                    slope = fmaf(-wl[idx] * ck, dlk, slope);
                }
                dx_acc = fmaf(dy, slope, dx_acc);
            }
        }
        __syncthreads();
    }
    if (valid_n && valid_i) {
        dX[((long long)n) * D_in + i] = dx_acc;
    }
}

__global__ void flash_eml_bwd_x_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ w0,
    const unsigned short* __restrict__ we,
    const unsigned short* __restrict__ wl,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ c,
    const unsigned short* __restrict__ d,
    unsigned short* __restrict__ dX,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass
) {
    constexpr int BI = 32;
    constexpr int BM = 8;
    constexpr int BJ = 32;
    __shared__ float sdY[BM][BJ + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int n = blockIdx.x * BM + ty;
    int i = blockIdx.y * BI + tx;
    bool valid_i = (i < D_in);
    bool valid_n = (n < N);

    float z = (valid_n && valid_i) ? bf16_to_f32(X[((long long)n) * D_in + i]) : 0.0f;
    float dx_acc = 0.0f;
    int stride_k = D_in * D_out;

    for (int j0 = 0; j0 < D_out; j0 += BJ) {
        int j_load = j0 + tx;
        sdY[ty][tx] = (valid_n && j_load < D_out) ? bf16_to_f32(dY[((long long)n) * D_out + j_load]) : 0.0f;
        __syncthreads();

        int j_lim = (D_out - j0 < BJ) ? (D_out - j0) : BJ;
        if (valid_n && valid_i) {
            for (int jj = 0; jj < j_lim; ++jj) {
                float dy = sdY[ty][jj];
                int ij = i * D_out + (j0 + jj);
                float slope = use_bypass ? bf16_to_f32(w0[ij]) : 0.0f;
                for (int k = 0; k < K; ++k) {
                    int idx = k * stride_k + ij;
                    float ak = bf16_to_f32(a[idx]);
                    float ck = bf16_to_f32(c[idx]);
                    float u = fmaf(ak, z, bf16_to_f32(b[idx]));
                    float v = fmaf(ck, z, bf16_to_f32(d[idx]));
                    float ek, dek, lk, dlk;
                    eval_exp_fwd_bwd(u, inv_tau, ek, dek);
                    eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
                    slope = fmaf(bf16_to_f32(we[idx]) * ak, dek, slope);
                    slope = fmaf(-bf16_to_f32(wl[idx]) * ck, dlk, slope);
                }
                dx_acc = fmaf(dy, slope, dx_acc);
            }
        }
        __syncthreads();
    }
    if (valid_n && valid_i) {
        dX[((long long)n) * D_in + i] = f32_to_bf16(dx_acc);
    }
}

// =============================================================================
// 2B. FUSED BACKWARD WRT ALL WEIGHTS (w0, we, wl, a, b, c, d) — Split-N Parallel
//     Each block handles ONE (i, j) edge across a slice of N samples, accumulating
//     in FP32 registers + fast warp-shuffle + SMEM reduction.
//     Zero 3D activations saved! Full SM saturation for BOTH small & large layers!
//     Grid: (D_out, D_in, split_n) | Block: (256, 1, 1)
// =============================================================================
__global__ void flash_eml_bwd_w_f32(
    const float* __restrict__ X,
    const float* __restrict__ dY,
    const float* __restrict__ we,
    const float* __restrict__ wl,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    const float* __restrict__ d,
    float* __restrict__ dw0,  // (D_in, D_out) FP32 accum buffer
    float* __restrict__ dwe,  // (K, D_in, D_out)
    float* __restrict__ dwl,
    float* __restrict__ da,
    float* __restrict__ db,
    float* __restrict__ dc,
    float* __restrict__ dd,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass, int split_n
) {
    int j = blockIdx.x;
    int i = blockIdx.y;
    int sp = blockIdx.z;
    if (j >= D_out || i >= D_in) return;

    int tid = threadIdx.x;
    int chunk = (N + split_n - 1) / split_n;
    int n_start = sp * chunk;
    int n_end = n_start + chunk;
    if (n_end > N) n_end = N;

    int ij = i * D_out + j;
    int stride_k = D_in * D_out;
    const float* x_row = X + ((long long)i) * N;
    const float* dy_row = dY + ((long long)j) * N;

    // Block-level warp reduction via small SMEM buffer (8 warps)
    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;

    auto reduce_and_store = [&](float val, float* dst) {
        val = warp_reduce_sum(val);
        if (lane == 0) smem[warp] = val;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                if (split_n == 1) *dst = v;
                else atomicAdd(dst, v);
            }
        }
        __syncthreads();
    };

    // Zero-spill scalar loop over k = 0..K-1 (keeps 100% of accumulators in physical registers!)
    for (int k = 0; k < K; ++k) {
        int idx = k * stride_k + ij;
        float r_we = we[idx];
        float r_wl = wl[idx];
        float r_a  = a[idx];
        float r_b  = b[idx];
        float r_c  = c[idx];
        float r_d  = d[idx];
        float g_we = 0.0f, g_wl = 0.0f, g_a = 0.0f, g_b = 0.0f, g_c = 0.0f, g_d = 0.0f;
        float g_w0 = 0.0f;
        bool do_w0 = (k == 0 && use_bypass);

        for (int n = n_start + tid; n < n_end; n += blockDim.x) {
            float z = x_row[n];
            float dy = dy_row[n];
            if (do_w0) {
                g_w0 = fmaf(dy, z, g_w0);
            }
            float u = fmaf(r_a, z, r_b);
            float v = fmaf(r_c, z, r_d);
            float ek, dek, lk, dlk;
            eval_exp_fwd_bwd(u, inv_tau, ek, dek);
            eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
            float gu = dy * r_we * dek;
            float gv = -dy * r_wl * dlk;
            g_we = fmaf(dy, ek, g_we);
            g_wl = fmaf(-dy, lk, g_wl);
            g_a  = fmaf(gu, z, g_a);
            g_b  += gu;
            g_c  = fmaf(gv, z, g_c);
            g_d  += gv;
        }
        if (do_w0) {
            reduce_and_store(g_w0, dw0 + ij);
        }
        reduce_and_store(g_we, dwe + idx);
        reduce_and_store(g_wl, dwl + idx);
        reduce_and_store(g_a,  da + idx);
        reduce_and_store(g_b,  db + idx);
        reduce_and_store(g_c,  dc + idx);
        reduce_and_store(g_d,  dd + idx);
    }
}

__global__ void flash_eml_bwd_w_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ we,
    const unsigned short* __restrict__ wl,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    const unsigned short* __restrict__ c,
    const unsigned short* __restrict__ d,
    float* __restrict__ dw0,  // Accumulate strictly in FP32!
    float* __restrict__ dwe,
    float* __restrict__ dwl,
    float* __restrict__ da,
    float* __restrict__ db,
    float* __restrict__ dc,
    float* __restrict__ dd,
    int N, int D_in, int D_out, int K,
    float inv_tau, float beta, float inv_beta, float delta, int use_bypass, int split_n
) {
    int j = blockIdx.x;
    int i = blockIdx.y;
    int sp = blockIdx.z;
    if (j >= D_out || i >= D_in) return;

    int tid = threadIdx.x;
    int chunk = (N + split_n - 1) / split_n;
    int n_start = sp * chunk;
    int n_end = n_start + chunk;
    if (n_end > N) n_end = N;

    int ij = i * D_out + j;
    int stride_k = D_in * D_out;
    const unsigned short* x_row = X + ((long long)i) * N;
    const unsigned short* dy_row = dY + ((long long)j) * N;

    __shared__ float smem[8];
    int lane = tid & 31;
    int warp = tid >> 5;

    auto reduce_and_store = [&](float val, float* dst) {
        val = warp_reduce_sum(val);
        if (lane == 0) smem[warp] = val;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                if (split_n == 1) *dst = v;
                else atomicAdd(dst, v);
            }
        }
        __syncthreads();
    };

    for (int k = 0; k < K; ++k) {
        int idx = k * stride_k + ij;
        float r_we = bf16_to_f32(we[idx]);
        float r_wl = bf16_to_f32(wl[idx]);
        float r_a  = bf16_to_f32(a[idx]);
        float r_b  = bf16_to_f32(b[idx]);
        float r_c  = bf16_to_f32(c[idx]);
        float r_d  = bf16_to_f32(d[idx]);
        float g_we = 0.0f, g_wl = 0.0f, g_a = 0.0f, g_b = 0.0f, g_c = 0.0f, g_d = 0.0f;
        float g_w0 = 0.0f;
        bool do_w0 = (k == 0 && use_bypass);

        for (int n = n_start + tid; n < n_end; n += blockDim.x) {
            float z = bf16_to_f32(x_row[n]);
            float dy = bf16_to_f32(dy_row[n]);
            if (do_w0) {
                g_w0 = fmaf(dy, z, g_w0);
            }
            float u = fmaf(r_a, z, r_b);
            float v = fmaf(r_c, z, r_d);
            float ek, dek, lk, dlk;
            eval_exp_fwd_bwd(u, inv_tau, ek, dek);
            eval_log_fwd_bwd(v, beta, inv_beta, delta, lk, dlk);
            float gu = dy * r_we * dek;
            float gv = -dy * r_wl * dlk;
            g_we = fmaf(dy, ek, g_we);
            g_wl = fmaf(-dy, lk, g_wl);
            g_a  = fmaf(gu, z, g_a);
            g_b  += gu;
            g_c  = fmaf(gv, z, g_c);
            g_d  += gv;
        }
        if (do_w0) {
            reduce_and_store(g_w0, dw0 + ij);
        }
        reduce_and_store(g_we, dwe + idx);
        reduce_and_store(g_wl, dwl + idx);
        reduce_and_store(g_a,  da + idx);
        reduce_and_store(g_b,  db + idx);
        reduce_and_store(g_c,  dc + idx);
        reduce_and_store(g_d,  dd + idx);
    }
}

// =============================================================================
// 3. FUSED BOUNDED BILINEAR CROSS-NODE AUGMENTATION: H_aug = [H, psi(h_{2r})*psi(h_{2r+1})]
//    2D Coalesced Forward + Backward (Block=(32, 8), 100% unit-stride row access!)
// =============================================================================
__global__ void flash_bilinear_aug_fwd_f32(
    const float* __restrict__ H,     // (N, W)
    float* __restrict__ H_aug,       // (N, W + M)
    int N, int W, int M, float inv_rho
) {
    int tx = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= N) return;
    int W_aug = W + M;
    const float* h_row = H + ((long long)n) * W;
    float* o_row = H_aug + ((long long)n) * W_aug;
    for (int j = tx; j < W; j += 32) {
        o_row[j] = h_row[j];
    }
    for (int r = tx; r < M; r += 32) {
        float h1 = h_row[2 * r];
        float h2 = h_row[2 * r + 1];
        float s1 = h1 * inv_rho; float q1 = 1.0f + (s1 * s1) * (s1 * s1);
        float s2 = h2 * inv_rho; float q2 = 1.0f + (s2 * s2) * (s2 * s2);
        float p1 = h1 * rsqrtf(sqrtf(q1));
        float p2 = h2 * rsqrtf(sqrtf(q2));
        o_row[W + r] = p1 * p2;
    }
}

__global__ void flash_bilinear_aug_bwd_f32(
    const float* __restrict__ H,       // (N, W)
    const float* __restrict__ dH_aug,  // (N, W + M)
    float* __restrict__ dH,            // (N, W)
    int N, int W, int M, float inv_rho
) {
    int tx = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= N) return;
    int W_aug = W + M;
    const float* h_row = H + ((long long)n) * W;
    const float* g_row = dH_aug + ((long long)n) * W_aug;
    float* o_row = dH + ((long long)n) * W;
    for (int r = tx; r < M; r += 32) {
        float gp = g_row[W + r];
        float h1 = h_row[2 * r];
        float h2 = h_row[2 * r + 1];
        float s1 = h1 * inv_rho; float q1 = 1.0f + (s1 * s1) * (s1 * s1);
        float s2 = h2 * inv_rho; float q2 = 1.0f + (s2 * s2) * (s2 * s2);
        float q1_m14 = rsqrtf(sqrtf(q1));
        float q2_m14 = rsqrtf(sqrtf(q2));
        float p1 = h1 * q1_m14;
        float p2 = h2 * q2_m14;
        float dp1 = q1_m14 / q1;
        float dp2 = q2_m14 / q2;
        o_row[2 * r]     = g_row[2 * r]     + gp * p2 * dp1;
        o_row[2 * r + 1] = g_row[2 * r + 1] + gp * p1 * dp2;
    }
    if ((2 * M < W) && tx == 0) {
        o_row[W - 1] = g_row[W - 1];
    }
}

__global__ void flash_bilinear_aug_fwd_bf16(
    const unsigned short* __restrict__ H,
    unsigned short* __restrict__ H_aug,
    int N, int W, int M, float inv_rho
) {
    int tx = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= N) return;
    int W_aug = W + M;
    const unsigned short* h_row = H + ((long long)n) * W;
    unsigned short* o_row = H_aug + ((long long)n) * W_aug;
    for (int j = tx; j < W; j += 32) {
        o_row[j] = h_row[j];
    }
    for (int r = tx; r < M; r += 32) {
        float h1 = bf16_to_f32(h_row[2 * r]);
        float h2 = bf16_to_f32(h_row[2 * r + 1]);
        float s1 = h1 * inv_rho; float q1 = 1.0f + (s1 * s1) * (s1 * s1);
        float s2 = h2 * inv_rho; float q2 = 1.0f + (s2 * s2) * (s2 * s2);
        float p1 = h1 * rsqrtf(sqrtf(q1));
        float p2 = h2 * rsqrtf(sqrtf(q2));
        o_row[W + r] = f32_to_bf16(p1 * p2);
    }
}

__global__ void flash_bilinear_aug_bwd_bf16(
    const unsigned short* __restrict__ H,
    const unsigned short* __restrict__ dH_aug,
    unsigned short* __restrict__ dH,
    int N, int W, int M, float inv_rho
) {
    int tx = threadIdx.x;
    int n = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= N) return;
    int W_aug = W + M;
    const unsigned short* h_row = H + ((long long)n) * W;
    const unsigned short* g_row = dH_aug + ((long long)n) * W_aug;
    unsigned short* o_row = dH + ((long long)n) * W;
    for (int r = tx; r < M; r += 32) {
        float gp = bf16_to_f32(g_row[W + r]);
        float h1 = bf16_to_f32(h_row[2 * r]);
        float h2 = bf16_to_f32(h_row[2 * r + 1]);
        float s1 = h1 * inv_rho; float q1 = 1.0f + (s1 * s1) * (s1 * s1);
        float s2 = h2 * inv_rho; float q2 = 1.0f + (s2 * s2) * (s2 * s2);
        float q1_m14 = rsqrtf(sqrtf(q1));
        float q2_m14 = rsqrtf(sqrtf(q2));
        float p1 = h1 * q1_m14;
        float p2 = h2 * q2_m14;
        float dp1 = q1_m14 / q1;
        float dp2 = q2_m14 / q2;
        float g1 = bf16_to_f32(g_row[2 * r])     + gp * p2 * dp1;
        float g2 = bf16_to_f32(g_row[2 * r + 1]) + gp * p1 * dp2;
        o_row[2 * r]     = f32_to_bf16(g1);
        o_row[2 * r + 1] = f32_to_bf16(g2);
    }
    if ((2 * M < W) && tx == 0) {
        o_row[W - 1] = g_row[W - 1];
    }
}

} // extern "C"
