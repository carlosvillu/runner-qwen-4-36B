/*
 * core_common.cuh — internal device helpers shared by the core kernels
 * (core_*.cu).  Not part of the public API (see core.cuh).
 *
 * Math functions: accurate libdevice versions only (expf, rsqrtf, sincosf,
 * log1pf).  Never compile these files with --use_fast_math.
 */
#ifndef QW_GPU_CORE_COMMON_CUH
#define QW_GPU_CORE_COMMON_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "../model.h"
#include "core.cuh"

#define QW_FULL_MASK 0xffffffffu

/* ------------------------------------------------------------ activations */
static __device__ __forceinline__ float qw_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float qw_silu(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float qw_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/* ------------------------------------------------------------ reductions */
static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(QW_FULL_MASK, v, o);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(QW_FULL_MASK, v, o));
    return v;
}

/* Sum of N independent values over the whole block (blockDim.x = NW*32).
 * sm: shared scratch of at least NW*N floats.  All threads get the result.
 * Contains two __syncthreads (safe to call repeatedly with the same sm).   */
template <int NW, int N>
static __device__ __forceinline__ void block_sum_n(float (&v)[N], float *sm) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = warp_sum(v[i]);
    __syncthreads();                 /* protect sm from a previous use */
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; i++) sm[i * NW + wid] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; i++) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; w++) s += sm[i * NW + w];
        v[i] = s;
    }
}
template <int NW>
static __device__ __forceinline__ float block_sum(float v, float *sm) {
    float a[1] = {v};
    block_sum_n<NW, 1>(a, sm);
    return a[0];
}

/* --------------------------------------------------------- q8 vectors
 * Format (shared with gemv.cuh): vector of n elements = int8 qs[n] followed
 * by float2 ds[n/32] = (d, d*sum(q)).  d = amax/127, q = rint(x/d).
 * Each thread holds E consecutive elements; the G = 32/E lanes that hold one
 * 32-block are consecutive lanes aligned to G.  `qs` points at the start of
 * the vector, `ds` at its float2 array, `blk` is the 32-block index of the
 * group this thread belongs to.  Must be called by the full warp.          */
template <int E>
static __device__ __forceinline__ void q8_store(const float *v, int8_t *qs, float2 *ds, int blk) {
    constexpr int G = 32 / E;
    const int gl = threadIdx.x & (G - 1);
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < E; i++) a = fmaxf(a, fabsf(v[i]));
#pragma unroll
    for (int o = G / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(QW_FULL_MASK, a, o));
    const float d = a / 127.0f;
    int sum = 0;
    int q[E];
#pragma unroll
    for (int i = 0; i < E; i++) {
        q[i] = a > 0.0f ? __float2int_rn(v[i] / d) : 0;
        sum += q[i];
    }
#pragma unroll
    for (int o = G / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(QW_FULL_MASK, sum, o);
    int8_t *dst = qs + blk * 32 + gl * E;
    if (E == 4) {
        char4 c = make_char4((signed char)q[0], (signed char)q[1], (signed char)q[2], (signed char)q[3]);
        *reinterpret_cast<char4 *>(dst) = c;
    } else {
#pragma unroll
        for (int i = 0; i < E; i++) dst[i] = (int8_t)q[i];
    }
    if (gl == 0) ds[blk] = make_float2(d, d * (float)sum);
}
static __device__ __forceinline__ int8_t *q8_qs(void *base, int n, int t) {
    return reinterpret_cast<int8_t *>(base) + (size_t)t * ((size_t)n + (size_t)n / 4);
}
static __device__ __forceinline__ float2 *q8_ds(void *base, int n, int t) {
    return reinterpret_cast<float2 *>(q8_qs(base, n, t) + n);
}

/* ------------------------------------------------------------------ RoPE
 * inv_freq: exact fp32 bit patterns of torch-CPU (spec 01 §6.2).          */
static __constant__ uint32_t qw_inv_freq_bits[32] = {
    0x3f800000u, 0x3f1ab32bu, 0x3ebaf81bu, 0x3e61f835u, 0x3e088d77u, 0x3da50956u, 0x3d47763fu, 0x3cf11177u,
    0x3c91ad39u, 0x3c301052u, 0x3bd4ca15u, 0x3b80967du, 0x3b1b690du, 0x3abbd3edu, 0x3a6301e2u, 0x3a092e02u,
    0x39a5cb60u, 0x394860c1u, 0x38f22ce2u, 0x3892587eu, 0x3830df52u, 0x37d5c441u, 0x37812dabu, 0x371c1fc4u,
    0x36bcb0c1u, 0x36640cc6u, 0x3609cf4au, 0x35a68e4cu, 0x35494c57u, 0x34f3499du, 0x3493048eu, 0x3431af44u};

/* cos/sin of pos*inv_freq[k], fp32 (accurate sincosf). */
static __device__ __forceinline__ void qw_rope_cs(int pos, int k, float *c, float *s) {
    const float f = __fmul_rn((float)pos, __uint_as_float(qw_inv_freq_bits[k]));
    sincosf(f, s, c);
}

/* Apply rotate-half RoPE (pairs d, d+32 over dims 0..63) in place on a head
 * vector x[D] held in shared memory.  Threads 0..31 each own one pair.
 * Caller synchronizes before and after.                                    */
static __device__ __forceinline__ void qw_rope_pair_smem(float *x, int pos, int d) {
    float c, s;
    qw_rope_cs(pos, d, &c, &s);
    const float x0 = x[d], x1 = x[d + 32];
    x[d] = x0 * c - x1 * s;
    x[d + 32] = x1 * c + x0 * s;
}

/* interleaved M-RoPE (mrope_section [11, 11, 10]): frequency k uses the h position if k % 3 == 1 and
 * k < 33, the w position if k % 3 == 2 and k < 30, else the t position (spec 01 §6, image tokens). */
static __device__ __forceinline__ void qw_rope_pair_smem3(float *x, int pt, int ph, int pw, int d) {
    const int pos = (d % 3 == 1 && d < 33) ? ph : (d % 3 == 2 && d < 30) ? pw : pt;
    qw_rope_pair_smem(x, pos, d);
}

#define QW_CUDA_LAUNCH_CHECK() (cudaPeekAtLastError() == cudaSuccess ? 0 : -1)

#endif
