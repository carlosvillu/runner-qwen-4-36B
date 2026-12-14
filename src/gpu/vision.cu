/*
 * vision.cu — Qwen4 vision tower kernels (see vision.cuh).
 * Tensor-core paths use mma.sync m16n8k16 bf16 x bf16 -> fp32 with ldmatrix and cp.async.
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "vision.cuh"

#define FULL 0xffffffffu

static __device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
static __device__ __forceinline__ void cp16_zfill(unsigned dst, const void *src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
static __device__ __forceinline__ void ldm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
static __device__ __forceinline__ void ldm_x4_t(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
static __device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((unsigned)v << 16); }
static __device__ __forceinline__ uint16_t f2bf(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
static __device__ __forceinline__ unsigned pack_bf2(float a, float b) {
    return (unsigned)f2bf(a) | ((unsigned)f2bf(b) << 16);
}
static __device__ __forceinline__ float gelu_tanh(float x) {
    const float k = 0.7978845608028654f;   /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}
static __device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

/* ================================================================ GEMM
 * block 128x128, BK 32, 3 stages, 8 warps (2 x 4), warp tile 64 x 32.  Shared rows padded to 40 elements. */
#define VG_BM 128
#define VG_BN 128
#define VG_BK 32
#define VG_LD 40
#define VG_ST 3
#define VG_STAGE_ELEMS ((VG_BM + VG_BN) * VG_LD)
#define VG_SMEM (VG_ST * VG_STAGE_ELEMS * 2)

static __global__ void __launch_bounds__(256) k_vis_gemm(int M, int N, int K, const uint16_t *__restrict__ A,
                                                         const uint16_t *__restrict__ W, const uint16_t *__restrict__ bias,
                                                         int act, int epi, float *of, uint16_t *ob) {
    extern __shared__ __align__(16) uint16_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.y * VG_BM, n0 = blockIdx.x * VG_BN;
    const int wm = warp >> 2, wn = warp & 3;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;
    const int nk = (K + VG_BK - 1) / VG_BK;
    auto load = [&](int st, int kt) {
        uint16_t *sA = sm + st * VG_STAGE_ELEMS, *sB = sA + VG_BM * VG_LD;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int c = tid + i * 256, r = c >> 2, ch = c & 3, k = kt * VG_BK + ch * 8;
            const bool va = (m0 + r < M) && (k < K), vb = (n0 + r < N) && (k < K);
            cp16_zfill(smem_u32(sA + r * VG_LD + ch * 8), va ? A + (size_t)(m0 + r) * K + k : A, va);
            cp16_zfill(smem_u32(sB + r * VG_LD + ch * 8), vb ? W + (size_t)(n0 + r) * K + k : W, vb);
        }
    };
#pragma unroll
    for (int s = 0; s < VG_ST - 1; s++) {
        if (s < nk) load(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < nk; kt++) {
        cp_wait<VG_ST - 2>();
        __syncthreads();
        const int nx = kt + VG_ST - 1;
        if (nx < nk) load(nx % VG_ST, nx);
        cp_commit();
        const uint16_t *sA = sm + (kt % VG_ST) * VG_STAGE_ELEMS, *sB = sA + VG_BM * VG_LD;
#pragma unroll
        for (int kk = 0; kk < VG_BK; kk += 16) {
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                const int row = wm * 64 + mi * 16 + (lane & 15), col = kk + (lane >> 4) * 8;
                ldm_x4(smem_u32(sA + row * VG_LD + col), a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
            }
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int n = wn * 32 + p * 16 + (lane >> 4) * 8 + (lane & 7), k = kk + ((lane >> 3) & 1) * 8;
                ldm_x4(smem_u32(sB + n * VG_LD + k), b[2 * p][0], b[2 * p][1], b[2 * p + 1][0], b[2 * p + 1][1]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int nj = 0; nj < 4; nj++)
                    mma_bf16(acc[mi][nj], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[nj][0], b[nj][1]);
        }
    }
    cp_wait<0>();
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            const int col = n0 + wn * 32 + nj * 8 + (lane & 3) * 2;
            if (col >= N) continue;
            const float b0 = bias ? bf2f(bias[col]) : 0.0f, b1 = bias ? bf2f(bias[col + 1]) : 0.0f;
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int row = m0 + wm * 64 + mi * 16 + (lane >> 2) + hf * 8;
                if (row >= M) continue;
                float v0 = acc[mi][nj][2 * hf] + b0, v1 = acc[mi][nj][2 * hf + 1] + b1;
                if (act == QW_VIS_ACT_GELU_TANH) { v0 = gelu_tanh(v0); v1 = gelu_tanh(v1); }
                else if (act == QW_VIS_ACT_GELU_ERF) { v0 = gelu_erf(v0); v1 = gelu_erf(v1); }
                const size_t o = (size_t)row * N + col;
                if (epi == QW_VIS_EPI_BF16) {
                    *reinterpret_cast<unsigned *>(ob + o) = pack_bf2(v0, v1);
                } else if (epi == QW_VIS_EPI_RESID) {
                    float2 *p = reinterpret_cast<float2 *>(of + o);
                    float2 r = *p;
                    r.x += v0; r.y += v1;
                    *p = r;
                } else {
                    *reinterpret_cast<float2 *>(of + o) = make_float2(v0, v1);
                }
            }
        }
}

extern "C" int qw_vis_gemm(int M, int N, int K, const uint16_t *A, const uint16_t *W, const uint16_t *bias, int act,
                           int epi, float *out_f32, uint16_t *out_bf16, cudaStream_t s) {
    if (M <= 0 || N <= 0 || (K & 7) || (N & 1)) return -1;
    static int init = 0;
    if (!init) {
        if (cudaFuncSetAttribute(k_vis_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, VG_SMEM) != cudaSuccess) return -1;
        init = 1;
    }
    dim3 g((N + VG_BN - 1) / VG_BN, (M + VG_BM - 1) / VG_BM);
    k_vis_gemm<<<g, 256, VG_SMEM, s>>>(M, N, K, A, W, bias, act, epi, out_f32, out_bf16);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ LayerNorm (one warp per row) */
static __global__ void __launch_bounds__(256) k_vis_ln(int N, const float *__restrict__ x, const uint16_t *__restrict__ w,
                                                       const uint16_t *__restrict__ b, uint16_t *__restrict__ y) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float *xr = x + (size_t)row * QW_VIS_D;
    float v[36], s = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; i++) { v[i] = xr[lane + 32 * i]; s += v[i]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    const float mean = s / QW_VIS_D;
    float q = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; i++) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(FULL, q, o);
    const float r = rsqrtf(q / QW_VIS_D + 1e-6f);
    uint16_t *yr = y + (size_t)row * QW_VIS_D;
#pragma unroll
    for (int i = 0; i < 36; i++) {
        const int c = lane + 32 * i;
        yr[c] = f2bf((v[i] - mean) * r * bf2f(w[c]) + bf2f(b[c]));
    }
}
extern "C" int qw_vis_layernorm(int N, const float *x, const uint16_t *w, const uint16_t *b, uint16_t *y, cudaStream_t s) {
    k_vis_ln<<<(N + 7) / 8, 256, 0, s>>>(N, x, w, b, y);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ patch embedding (fp32 tiled GEMM) */
static __global__ void __launch_bounds__(256) k_vis_patch(int N, const float *__restrict__ px, const float *__restrict__ Wf,
                                                          const float *__restrict__ bias, float *__restrict__ x) {
    __shared__ float sa[16][65], sb[16][65];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < QW_VIS_PATCH_IN; k0 += 16) {
        for (int i = threadIdx.x; i < 16 * 64; i += 256) {
            const int kk = i & 15, rr = i >> 4, k = k0 + kk;
            const int n = r0 + rr;
            sa[kk][rr] = n < N ? px[(size_t)n * QW_VIS_PATCH_IN + k] : 0.0f;
            sb[kk][rr] = Wf[(size_t)(c0 + rr) * QW_VIS_PATCH_IN + k];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = sa[kk][ty * 4 + i]; b[i] = sb[kk][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int n = r0 + ty * 4 + i;
        if (n >= N) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int c = c0 + tx * 4 + j;
            x[(size_t)n * QW_VIS_D + c] = acc[i][j] + bias[c];
        }
    }
}
extern "C" int qw_vis_patch_embed(int N, const float *px, const float *Wf, const float *bias, float *x, cudaStream_t s) {
    dim3 g(QW_VIS_D / 64, (N + 63) / 64);
    k_vis_patch<<<g, 256, 0, s>>>(N, px, Wf, bias, x);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ position embedding */
static __global__ void k_vis_pos(int N, const int32_t *__restrict__ idx, const float *__restrict__ w,
                                 const uint16_t *__restrict__ pe, float *__restrict__ x) {
    const int n = blockIdx.x;
    for (int c = threadIdx.x; c < QW_VIS_D; c += blockDim.x) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) s += bf2f(pe[(size_t)idx[n * 4 + k] * QW_VIS_D + c]) * w[n * 4 + k];
        x[(size_t)n * QW_VIS_D + c] += s;
    }
}
extern "C" int qw_vis_pos_add(int N, const int32_t *idx, const float *w, const uint16_t *pe, float *x, cudaStream_t s) {
    k_vis_pos<<<N, 288, 0, s>>>(N, idx, w, pe, x);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ 2D RoPE (in place, q and k) */
static __global__ void k_vis_rope(int N, uint16_t *__restrict__ q, uint16_t *__restrict__ k, const int32_t *__restrict__ pos) {
    const int n = blockIdx.x, t = threadIdx.x;          /* 576 threads: head t/36, pair t%36 */
    const int h = t / 36, i = t % 36, j = i % 18;
    const float inv = 1.0f / powf(10000.0f, (float)(2 * j) / 36.0f);
    const float p = (float)pos[n * 2 + (i < 18 ? 0 : 1)];
    float sn, cs;
    sincosf(p * inv, &sn, &cs);
#pragma unroll
    for (int part = 0; part < 2; part++) {
        uint16_t *v = (part ? k : q) + (size_t)n * QW_VIS_D + h * QW_VIS_HD;
        const float x1 = bf2f(v[i]), x2 = bf2f(v[i + 36]);
        v[i] = f2bf(x1 * cs - x2 * sn);
        v[i + 36] = f2bf(x2 * cs + x1 * sn);
    }
}
extern "C" int qw_vis_rope(int N, uint16_t *q, uint16_t *k, const int32_t *pos, cudaStream_t s) {
    k_vis_rope<<<N, 576, 0, s>>>(N, q, k, pos);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ attention (flash, non-causal)
 * block = 64 queries x 1 head, 4 warps (16 query rows each); key tiles of 64; head dim 72 padded to 80
 * (zero columns) in shared memory rows of 88 elements. */
#define VA_Q 64
#define VA_K 64
#define VA_LD 88
static __global__ void __launch_bounds__(128) k_vis_attn(int N, const uint16_t *__restrict__ Q, const uint16_t *__restrict__ K,
                                                        const uint16_t *__restrict__ V, uint16_t *__restrict__ out) {
    __shared__ __align__(16) uint16_t sQ[VA_Q * VA_LD], sK[VA_K * VA_LD], sV[VA_K * VA_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q0 = blockIdx.x * VA_Q, h = blockIdx.y;
    const size_t RS = QW_VIS_D;
    /* zero the padding columns 72..87 of Q and K (and V: keeps the discarded outputs finite) */
    for (int i = tid; i < VA_Q * 16; i += 128) {
        const int r = i >> 4, c = 72 + (i & 15);
        sQ[r * VA_LD + c] = 0; sK[r * VA_LD + c] = 0; sV[r * VA_LD + c] = 0;
    }
    for (int c = tid; c < VA_Q * 9; c += 128) {
        const int r = c / 9, ch = c % 9;
        const bool v = q0 + r < N;
        cp16_zfill(smem_u32(sQ + r * VA_LD + ch * 8), v ? Q + (size_t)(q0 + r) * RS + h * QW_VIS_HD + ch * 8 : Q, v);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    unsigned qa[5][4];
#pragma unroll
    for (int ks = 0; ks < 5; ks++)
        ldm_x4(smem_u32(sQ + (warp * 16 + (lane & 15)) * VA_LD + ks * 16 + (lane >> 4) * 8), qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
    float o[10][4];
#pragma unroll
    for (int i = 0; i < 10; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const float sc = 0.11785113019775792f * 1.4426950408889634f;   /* 72^-0.5 * log2(e) */
    for (int k0 = 0; k0 < N; k0 += VA_K) {
        __syncthreads();
        for (int c = tid; c < VA_K * 9; c += 128) {
            const int r = c / 9, ch = c % 9;
            const bool v = k0 + r < N;
            const size_t off = (size_t)(k0 + r) * RS + h * QW_VIS_HD + ch * 8;
            cp16_zfill(smem_u32(sK + r * VA_LD + ch * 8), v ? K + off : K, v);
            cp16_zfill(smem_u32(sV + r * VA_LD + ch * 8), v ? V + off : V, v);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[i][e] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 5; ks++)
#pragma unroll
            for (int p = 0; p < 4; p++) {
                unsigned b0, b1, b2, b3;
                const int key = p * 16 + (lane >> 4) * 8 + (lane & 7), d = ks * 16 + ((lane >> 3) & 1) * 8;
                ldm_x4(smem_u32(sK + key * VA_LD + d), b0, b1, b2, b3);
                mma_bf16(s[2 * p], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma_bf16(s[2 * p + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nj = 0; nj < 8; nj++) {
            const int key = k0 + nj * 8 + (lane & 3) * 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool valid = key + (e & 1) < N;
                s[nj][e] = valid ? s[nj][e] * sc : -INFINITY;
            }
            mx0 = fmaxf(mx0, fmaxf(s[nj][0], s[nj][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nj][2], s[nj][3]));
        }
#pragma unroll
        for (int o2 = 1; o2 < 4; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(FULL, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(FULL, mx1, o2));
        }
        const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
        const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
        m0 = n0; m1 = n1;
        l0 *= a0; l1 *= a1;
#pragma unroll
        for (int i = 0; i < 10; i++) { o[i][0] *= a0; o[i][1] *= a0; o[i][2] *= a1; o[i][3] *= a1; }
#pragma unroll
        for (int nj = 0; nj < 8; nj++) {
            s[nj][0] = exp2f(s[nj][0] - n0); s[nj][1] = exp2f(s[nj][1] - n0);
            s[nj][2] = exp2f(s[nj][2] - n1); s[nj][3] = exp2f(s[nj][3] - n1);
            l0 += s[nj][0] + s[nj][1];
            l1 += s[nj][2] + s[nj][3];
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const unsigned pa0 = pack_bf2(s[2 * kk][0], s[2 * kk][1]), pa1 = pack_bf2(s[2 * kk][2], s[2 * kk][3]);
            const unsigned pa2 = pack_bf2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pa3 = pack_bf2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int q = 0; q < 5; q++) {
                unsigned b0, b1, b2, b3;
                const int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), d = q * 16 + (lane >> 4) * 8;
                ldm_x4_t(smem_u32(sV + key * VA_LD + d), b0, b1, b2, b3);
                mma_bf16(o[2 * q], pa0, pa1, pa2, pa3, b0, b1);
                mma_bf16(o[2 * q + 1], pa0, pa1, pa2, pa3, b2, b3);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
        l0 += __shfl_xor_sync(FULL, l0, o2);
        l1 += __shfl_xor_sync(FULL, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int r0 = q0 + warp * 16 + (lane >> 2), r1 = r0 + 8;
#pragma unroll
    for (int nd = 0; nd < 9; nd++) {
        const int d = nd * 8 + (lane & 3) * 2;
        if (r0 < N) *reinterpret_cast<unsigned *>(out + (size_t)r0 * QW_VIS_D + h * QW_VIS_HD + d) = pack_bf2(o[nd][0] * i0, o[nd][1] * i0);
        if (r1 < N) *reinterpret_cast<unsigned *>(out + (size_t)r1 * QW_VIS_D + h * QW_VIS_HD + d) = pack_bf2(o[nd][2] * i1, o[nd][3] * i1);
    }
}
extern "C" int qw_vis_attention(int N, const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *out,
                                cudaStream_t s) {
    dim3 g((N + VA_Q - 1) / VA_Q, QW_VIS_HEADS);
    k_vis_attn<<<g, 128, 0, s>>>(N, q, k, v, out);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* ================================================================ LLM embedding rows */
static __global__ void k_vis_embed_rows(const int32_t *__restrict__ rows, const float *__restrict__ emb, float *__restrict__ h) {
    const int i = blockIdx.x;
    const float4 *src = reinterpret_cast<const float4 *>(emb + (size_t)i * QW_VIS_OUT);
    float4 *dst = reinterpret_cast<float4 *>(h + (size_t)rows[i] * 4 * QW_VIS_OUT);
    for (int c = threadIdx.x; c < QW_VIS_OUT / 4; c += blockDim.x) {
        const float4 v = src[c];
#pragma unroll
        for (int st = 0; st < 4; st++) dst[st * (QW_VIS_OUT / 4) + c] = v;
    }
}
extern "C" int qw_vis_embed_rows(int n, const int32_t *rows, const float *emb, float *h, cudaStream_t s) {
    if (n <= 0) return 0;
    k_vis_embed_rows<<<n, 256, 0, s>>>(rows, emb, h);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}
