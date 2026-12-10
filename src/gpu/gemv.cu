/*
 * gemv.cu — CUDA decode matvec kernels for the RTX 4060 Ti (sm_89).
 * See gemv.cuh for the API.
 *
 * Design (batch-1 decode is purely DRAM bound, ~288 GB/s peak):
 *  - Generic GEMV: one CTA = 128 threads = a tile of R consecutive rows.  The
 *    rows of a tile are one contiguous byte range of the matrix; it is copied
 *    to shared memory with 16-byte cp.async (perfectly coalesced, 16 B
 *    aligned, no dependency on the 34 / 210-byte block alignment of Q8_0 /
 *    Q6_K), then each warp computes rows from shared memory.  R is chosen so
 *    the tile is ~16 KB: several CTAs per SM keep >50 KB of loads in flight
 *    per SM, far more than needed to cover DRAM latency.
 *  - Work unit ("item") = 64 consecutive weights of a row (2 Q8_0 blocks, or a
 *    pair of 32-sub-blocks of a K-quant super-block, or a quarter of a Q6_K
 *    half-super-block).  A row of `cols` has cols/64 items; lpr = min(32,
 *    items) lanes share a row, 32/lpr rows per warp pass.
 *  - int8 activation path: dp4a of weight quants with the q8 activation,
 *    scales applied in fp32 per 32 (Q6_K: per 16) weights.
 *  - Batched (prefill) variant: the same tile is reused for T tokens; each
 *    decoded weight item is applied to TB tokens at a time.
 *  - Fused launch: up to 8 matrices with the same input, one CTA range per
 *    matrix (kernel parameters by value -> graph capturable).
 *  - MoE: two kernels with direct 16-byte global loads (Q4_K / Q5_K blocks
 *    are 16-byte aligned): gate_up + silu*up + q8 quantization, then down for
 *    the 8 slots with a fixed-order weighted sum (deterministic).
 *  - Router: BF16 GEMV + one-CTA softmax / top-8 kernel (exact, deterministic).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "../rq_format.h"
#include "gemv.cuh"
#include "gemm.cuh"

#define NT      128          /* threads per GEMV CTA                       */
#define NWARPS  (NT / 32)
#define FULL    0xffffffffu
static int TILE_TARGET = 6 * 1024;  /* bytes of weights per CTA tile        */
#define SMEM_MAX (96 * 1024)
#define TYPE_ANY (-1)

/* ================================================================ helpers */
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ float h2f(uint32_t h) {
    return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu)));
}
__device__ __forceinline__ float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
/* fp32 -> bf16 round-to-nearest-even (finite inputs), returned as fp32 */
__device__ __forceinline__ float round_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(u);
}
/* 4 words (16 bytes) from a 2-byte aligned shared-memory address (reads up
 * to 4 bytes past the end; tiles are padded).                             */
__device__ __forceinline__ void lds16_al2(const uint8_t *p, uint32_t o[4]) {
    const uintptr_t a = (uintptr_t)p;
    const uint32_t *w = (const uint32_t *)(a & ~(uintptr_t)3);
    const uint32_t sh = (uint32_t)(a & 3) * 8;
    uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    o[0] = __funnelshift_r(w0, w1, sh);
    o[1] = __funnelshift_r(w1, w2, sh);
    o[2] = __funnelshift_r(w2, w3, sh);
    o[3] = __funnelshift_r(w3, w4, sh);
}
__device__ __forceinline__ int dp4(int a, int b, int c) { return __dp4a(a, b, c); }

/* 6-bit scale / min of sub-block j (0..7) from the 12 packed bytes s[]     */
__device__ __forceinline__ void kq_scale_min(int j, const uint8_t *s, int &sc, int &m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

/* ======================================================== activation views */
struct ActQ {          /* one q8 vector */
    const int8_t *qs;
    const float2 *ds;
};
struct ActF {
    const float *x;
};
/* per-item activation registers */
struct AQ  { int4 x0, x1, x2, x3; float4 ds; };   /* 64 int8 + (d,s) of 2 blocks */
struct AQ6 { int4 x[4]; float d[4]; };            /* 4 x 16 int8 + 4 block d     */
struct AF  { float4 x[16]; };                     /* 64 fp32                    */

__device__ __forceinline__ AQ load_aq(const ActQ &a, int it) {
    const int4 *xp = (const int4 *)(a.qs + 64 * it);
    AQ r;
    r.x0 = __ldg(xp); r.x1 = __ldg(xp + 1); r.x2 = __ldg(xp + 2); r.x3 = __ldg(xp + 3);
    r.ds = __ldg((const float4 *)(a.ds + 2 * it));
    return r;
}
__device__ __forceinline__ AF load_af(const ActF &a, int it) {
    const float4 *xp = (const float4 *)(a.x + 64 * it);
    AF r;
#pragma unroll
    for (int k = 0; k < 16; k++) r.x[k] = __ldg(xp + k);
    return r;
}

/* =================================================================== items
 * Each type: struct with
 *   void load(const uint8_t *row, int it)    -- decode item `it` of a row
 *                                               held in shared memory
 *   typedef AI; static AI load_act(act, it)   -- activation registers of item
 *   float dot(const AI &) const
 * Item it covers weights [64*it, 64*it + 64) of the row.                    */

struct ItemQ8_0 {      /* 2 blocks of 34 bytes, item at byte 68*it (4-aligned) */
    int q[16];
    float d0, d1;
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint32_t *p = (const uint32_t *)(row + 68 * it);
        uint32_t r[17];
#pragma unroll
        for (int k = 0; k < 17; k++) r[k] = p[k];
        d0 = h2f(r[0]);
        d1 = h2f(r[8] >> 16);
#pragma unroll
        for (int k = 0; k < 8; k++) q[k] = (int)__funnelshift_r(r[k], r[k + 1], 16);
#pragma unroll
        for (int k = 0; k < 8; k++) q[8 + k] = (int)r[9 + k];
    }
    typedef AQ AI;
    static const bool PRE2 = true;
    static __device__ __forceinline__ AI load_act(const ActQ &a, int it) { return load_aq(a, it); }
    __device__ __forceinline__ float dot(const AI &A) const {
        const int4 x0 = A.x0, x1 = A.x1, x2 = A.x2, x3 = A.x3;
        const float4 ds = A.ds;
        int s0 = dp4(q[0], x0.x, 0); s0 = dp4(q[1], x0.y, s0); s0 = dp4(q[2], x0.z, s0); s0 = dp4(q[3], x0.w, s0);
        s0 = dp4(q[4], x1.x, s0); s0 = dp4(q[5], x1.y, s0); s0 = dp4(q[6], x1.z, s0); s0 = dp4(q[7], x1.w, s0);
        int s1 = dp4(q[8], x2.x, 0); s1 = dp4(q[9], x2.y, s1); s1 = dp4(q[10], x2.z, s1); s1 = dp4(q[11], x2.w, s1);
        s1 = dp4(q[12], x3.x, s1); s1 = dp4(q[13], x3.y, s1); s1 = dp4(q[14], x3.z, s1); s1 = dp4(q[15], x3.w, s1);
        return d0 * ds.x * (float)s0 + d1 * ds.z * (float)s1;
    }
};

/* Q4_K / Q5_K item: super-block sb = it/4, chunk j = it%4 -> sub-blocks 2j
 * (low nibbles) and 2j+1 (high nibbles), 32 weights each.                  */
struct ItemKQ {
    int lo[8], hi[8];
    float a0, a1, b0, b1;   /* d*sc, dmin*m for the two sub-blocks           */
    __device__ __forceinline__ void set_scales(uint4 h, int j) {
        const float d = h2f(h.x), dmin = h2f(h.x >> 16);
        const uint32_t sw[3] = {h.y, h.z, h.w};
        const uint8_t *s = (const uint8_t *)sw;
        int sc, m;
        kq_scale_min(2 * j, s, sc, m);
        a0 = d * (float)sc; b0 = dmin * (float)m;
        kq_scale_min(2 * j + 1, s, sc, m);
        a1 = d * (float)sc; b1 = dmin * (float)m;
    }
    typedef AQ AI;
    static const bool PRE2 = true;
    static __device__ __forceinline__ AI load_act(const ActQ &a, int it) { return load_aq(a, it); }
    __device__ __forceinline__ float dot(const AI &A) const {
        const int4 x0 = A.x0, x1 = A.x1, x2 = A.x2, x3 = A.x3;
        const float4 ds = A.ds;
        int s0 = dp4(lo[0], x0.x, 0); s0 = dp4(lo[1], x0.y, s0); s0 = dp4(lo[2], x0.z, s0); s0 = dp4(lo[3], x0.w, s0);
        s0 = dp4(lo[4], x1.x, s0); s0 = dp4(lo[5], x1.y, s0); s0 = dp4(lo[6], x1.z, s0); s0 = dp4(lo[7], x1.w, s0);
        int s1 = dp4(hi[0], x2.x, 0); s1 = dp4(hi[1], x2.y, s1); s1 = dp4(hi[2], x2.z, s1); s1 = dp4(hi[3], x2.w, s1);
        s1 = dp4(hi[4], x3.x, s1); s1 = dp4(hi[5], x3.y, s1); s1 = dp4(hi[6], x3.z, s1); s1 = dp4(hi[7], x3.w, s1);
        return a0 * ds.x * (float)s0 + a1 * ds.z * (float)s1 - (b0 * ds.y + b1 * ds.w);
    }
};

struct ItemQ4_K : ItemKQ {
    /* from raw parts (shared or registers) */
    __device__ __forceinline__ void set(uint4 h, uint4 qa, uint4 qb, int j) {
        set_scales(h, j);
        const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            lo[k] = (int)(qw[k] & 0x0F0F0F0Fu);
            hi[k] = (int)((qw[k] >> 4) & 0x0F0F0F0Fu);
        }
    }
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint8_t *b = row + 144 * (it >> 2);
        const int j = it & 3;
        set(*(const uint4 *)b, *(const uint4 *)(b + 16 + 32 * j), *(const uint4 *)(b + 32 + 32 * j), j);
    }
};

struct ItemQ5_K : ItemKQ {
    __device__ __forceinline__ void set(uint4 h, uint4 ha, uint4 hb, uint4 qa, uint4 qb, int j) {
        set_scales(h, j);
        const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const uint32_t hw[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            lo[k] = (int)((qw[k] & 0x0F0F0F0Fu) | (((hw[k] >> (2 * j)) & 0x01010101u) << 4));
            hi[k] = (int)(((qw[k] >> 4) & 0x0F0F0F0Fu) | (((hw[k] >> (2 * j + 1)) & 0x01010101u) << 4));
        }
    }
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint8_t *b = row + 176 * (it >> 2);
        const int j = it & 3;
        set(*(const uint4 *)b, *(const uint4 *)(b + 16), *(const uint4 *)(b + 32),
            *(const uint4 *)(b + 48 + 32 * j), *(const uint4 *)(b + 64 + 32 * j), j);
    }
};

/* Q6_K item: sb = it/4, half h = (it/2)%2, lq = (it%2)*16: weights
 * h*128 + 32g + lq + [0,16) for g = 0..3, scale sc[8h + lq/16 + 2g].        */
struct ItemQ6_K {
    int q[16];          /* q[4g + k]: signed (q - 32), group g               */
    float s[4];         /* d * sc[g]                                         */
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint8_t *b = row + 210 * (it >> 2);
        const int h = (it >> 1) & 1, lq = (it & 1) * 16;
        uint32_t A[4], B[4], H[4];
        lds16_al2(b + 64 * h + lq, A);
        lds16_al2(b + 64 * h + 32 + lq, B);
        lds16_al2(b + 128 + 32 * h + lq, H);
        const float d = h2f(*(const uint16_t *)(b + 208));
        const int8_t *sc = (const int8_t *)(b + 192 + 8 * h + (lq >> 4));
#pragma unroll
        for (int g = 0; g < 4; g++) s[g] = d * (float)sc[2 * g];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t q0 = (A[k] & 0x0F0F0F0Fu) | ((H[k] & 0x03030303u) << 4);
            const uint32_t q1 = (B[k] & 0x0F0F0F0Fu) | (((H[k] >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((A[k] >> 4) & 0x0F0F0F0Fu) | (((H[k] >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((B[k] >> 4) & 0x0F0F0F0Fu) | (((H[k] >> 6) & 0x03030303u) << 4);
            q[0 + k] = (int)__vsubss4(q0, 0x20202020u);
            q[4 + k] = (int)__vsubss4(q1, 0x20202020u);
            q[8 + k] = (int)__vsubss4(q2, 0x20202020u);
            q[12 + k] = (int)__vsubss4(q3, 0x20202020u);
        }
    }
    typedef AQ6 AI;
    static const bool PRE2 = true;
    static __device__ __forceinline__ AI load_act(const ActQ &a, int it) {
        const int sb = it >> 2, h = (it >> 1) & 1, lq = (it & 1) * 16;
        const int base = 256 * sb + 128 * h;
        AI A;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            A.x[g] = __ldg((const int4 *)(a.qs + base + 32 * g + lq));
            A.d[g] = __ldg(&a.ds[(base >> 5) + g].x);
        }
        return A;
    }
    __device__ __forceinline__ float dot(const AI &A) const {
        float r = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int4 x = A.x[g];
            const float dx = A.d[g];
            int sg = dp4(q[4 * g + 0], x.x, 0);
            sg = dp4(q[4 * g + 1], x.y, sg);
            sg = dp4(q[4 * g + 2], x.z, sg);
            sg = dp4(q[4 * g + 3], x.w, sg);
            r += s[g] * dx * (float)sg;
        }
        return r;
    }
};

/* Q6_P item = one block_q6_p (64 weights, 52 bytes at 52*it, 4-aligned):
 * two 32-blocks, q signed = 6-bit - 32, layout in rq_format.h.             */
struct ItemQ6_P {
    int q[16];
    float d0, d1;
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint32_t *p = (const uint32_t *)(row + 52 * it);
        uint32_t r[13];
#pragma unroll
        for (int k = 0; k < 13; k++) r[k] = p[k];
        d0 = h2f(r[0]);
        d1 = h2f(r[0] >> 16);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t h = r[9 + (k & 3)];
            const uint32_t lo = (r[1 + k] & 0x0F0F0F0Fu) | (((h >> (2 * (k >> 2))) & 0x03030303u) << 4);
            const uint32_t hi = ((r[1 + k] >> 4) & 0x0F0F0F0Fu) | (((h >> (4 + 2 * (k >> 2))) & 0x03030303u) << 4);
            q[k] = (int)__vsubss4(lo, 0x20202020u);
            q[8 + k] = (int)__vsubss4(hi, 0x20202020u);
        }
    }
    typedef AQ AI;
    static const bool PRE2 = true;
    static __device__ __forceinline__ AI load_act(const ActQ &a, int it) { return load_aq(a, it); }
    __device__ __forceinline__ float dot(const AI &A) const {
        const int4 x0 = A.x0, x1 = A.x1, x2 = A.x2, x3 = A.x3;
        const float4 ds = A.ds;
        int s0 = dp4(q[0], x0.x, 0); s0 = dp4(q[1], x0.y, s0); s0 = dp4(q[2], x0.z, s0); s0 = dp4(q[3], x0.w, s0);
        s0 = dp4(q[4], x1.x, s0); s0 = dp4(q[5], x1.y, s0); s0 = dp4(q[6], x1.z, s0); s0 = dp4(q[7], x1.w, s0);
        int s1 = dp4(q[8], x2.x, 0); s1 = dp4(q[9], x2.y, s1); s1 = dp4(q[10], x2.z, s1); s1 = dp4(q[11], x2.w, s1);
        s1 = dp4(q[12], x3.x, s1); s1 = dp4(q[13], x3.y, s1); s1 = dp4(q[14], x3.z, s1); s1 = dp4(q[15], x3.w, s1);
        return d0 * ds.x * (float)s0 + d1 * ds.z * (float)s1;
    }
};

struct ItemBF16 {      /* 64 bf16 = 128 bytes */
    float w[64];
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const uint4 *p = (const uint4 *)(row + 128 * it);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint4 v = p[k];
            w[8 * k + 0] = __uint_as_float(v.x << 16); w[8 * k + 1] = __uint_as_float(v.x & 0xffff0000u);
            w[8 * k + 2] = __uint_as_float(v.y << 16); w[8 * k + 3] = __uint_as_float(v.y & 0xffff0000u);
            w[8 * k + 4] = __uint_as_float(v.z << 16); w[8 * k + 5] = __uint_as_float(v.z & 0xffff0000u);
            w[8 * k + 6] = __uint_as_float(v.w << 16); w[8 * k + 7] = __uint_as_float(v.w & 0xffff0000u);
        }
    }
    typedef AF AI;
    static const bool PRE2 = false;
    static __device__ __forceinline__ AI load_act(const ActF &a, int it) { return load_af(a, it); }
    __device__ __forceinline__ float dot(const AI &A) const {
        float r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k += 2) {
            const float4 u = A.x[k], v = A.x[k + 1];
            r0 = fmaf(w[4 * k + 0], u.x, r0); r0 = fmaf(w[4 * k + 1], u.y, r0);
            r0 = fmaf(w[4 * k + 2], u.z, r0); r0 = fmaf(w[4 * k + 3], u.w, r0);
            r1 = fmaf(w[4 * k + 4], v.x, r1); r1 = fmaf(w[4 * k + 5], v.y, r1);
            r1 = fmaf(w[4 * k + 6], v.z, r1); r1 = fmaf(w[4 * k + 7], v.w, r1);
        }
        return r0 + r1;
    }
};

struct ItemF32 {       /* 64 fp32 = 256 bytes */
    float w[64];
    __device__ __forceinline__ void load(const uint8_t *row, int it) {
        const float4 *p = (const float4 *)(row + 256 * it);
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const float4 v = p[k];
            w[4 * k + 0] = v.x; w[4 * k + 1] = v.y; w[4 * k + 2] = v.z; w[4 * k + 3] = v.w;
        }
    }
    typedef AF AI;
    static const bool PRE2 = false;
    static __device__ __forceinline__ AI load_act(const ActF &a, int it) { return load_af(a, it); }
    __device__ __forceinline__ float dot(const AI &A) const {
        float r0 = 0.f, r1 = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k += 2) {
            const float4 u = A.x[k], v = A.x[k + 1];
            r0 = fmaf(w[4 * k + 0], u.x, r0); r0 = fmaf(w[4 * k + 1], u.y, r0);
            r0 = fmaf(w[4 * k + 2], u.z, r0); r0 = fmaf(w[4 * k + 3], u.w, r0);
            r1 = fmaf(w[4 * k + 4], v.x, r1); r1 = fmaf(w[4 * k + 5], v.y, r1);
            r1 = fmaf(w[4 * k + 6], v.z, r1); r1 = fmaf(w[4 * k + 7], v.w, r1);
        }
        return r0 + r1;
    }
};

template <int TYPE> struct ItemOf;
template <> struct ItemOf<RQ_Q8_0> { typedef ItemQ8_0 T; typedef ActQ A; };
template <> struct ItemOf<RQ_Q4_K> { typedef ItemQ4_K T; typedef ActQ A; };
template <> struct ItemOf<RQ_Q5_K> { typedef ItemQ5_K T; typedef ActQ A; };
template <> struct ItemOf<RQ_Q6_K> { typedef ItemQ6_K T; typedef ActQ A; };
template <> struct ItemOf<RQ_Q6_P> { typedef ItemQ6_P T; typedef ActQ A; };
template <> struct ItemOf<RQ_BF16> { typedef ItemBF16 T; typedef ActF A; };
template <> struct ItemOf<RQ_F32>  { typedef ItemF32  T; typedef ActF A; };

/* ============================================================ GEMV kernel */
struct GemvParams {
    const uint8_t *W[RQ_GEMV_MAX_MATS];
    float *y[RQ_GEMV_MAX_MATS];
    int type[RQ_GEMV_MAX_MATS];
    int rows[RQ_GEMV_MAX_MATS];
    int R[RQ_GEMV_MAX_MATS];        /* rows per CTA tile                      */
    int cta_end[RQ_GEMV_MAX_MATS];  /* exclusive prefix of CTA counts         */
    int ldy[RQ_GEMV_MAX_MATS];
    int nd, cols, T;
    const float *x; int ldx;         /* fp32 activations                       */
    const int8_t *xq; int qstride;   /* q8 vectors                             */
};

__host__ __device__ static inline size_t row_bytes(int type, int cols) {
    switch (type) {
    case RQ_Q8_0: return (size_t)cols / 32 * 34;
    case RQ_Q4_K: return (size_t)cols / 256 * 144;
    case RQ_Q5_K: return (size_t)cols / 256 * 176;
    case RQ_Q6_K: return (size_t)cols / 256 * 210;
    case RQ_Q6_P: return (size_t)cols / 64 * 52;
    case RQ_BF16: return (size_t)cols * 2;
    case RQ_F32:  return (size_t)cols * 4;
    default: return 0;
    }
}

template <int TYPE> __device__ __forceinline__ typename ItemOf<TYPE>::A make_act(const GemvParams &p, int t);
template <> __device__ __forceinline__ ActQ make_act<RQ_Q8_0>(const GemvParams &p, int t) {
    const int8_t *b = p.xq + (size_t)t * p.qstride; return ActQ{b, (const float2 *)(b + p.cols)};
}
template <> __device__ __forceinline__ ActQ make_act<RQ_Q4_K>(const GemvParams &p, int t) { return make_act<RQ_Q8_0>(p, t); }
template <> __device__ __forceinline__ ActQ make_act<RQ_Q5_K>(const GemvParams &p, int t) { return make_act<RQ_Q8_0>(p, t); }
template <> __device__ __forceinline__ ActQ make_act<RQ_Q6_K>(const GemvParams &p, int t) { return make_act<RQ_Q8_0>(p, t); }
template <> __device__ __forceinline__ ActQ make_act<RQ_Q6_P>(const GemvParams &p, int t) { return make_act<RQ_Q8_0>(p, t); }
template <> __device__ __forceinline__ ActF make_act<RQ_BF16>(const GemvParams &p, int t) { return ActF{p.x + (size_t)t * p.ldx}; }
template <> __device__ __forceinline__ ActF make_act<RQ_F32>(const GemvParams &p, int t) { return ActF{p.x + (size_t)t * p.ldx}; }

/* Issue the async copy of rows [row0, row0+nr) into shared memory; returns
 * the shared pointer of row0 (the copy is waited for in tile_run).         */
__device__ __forceinline__ const uint8_t *tile_issue(uint8_t *smem, const uint8_t *W, size_t rb, int row0, int nr) {
    const uintptr_t s = (uintptr_t)(W + (size_t)row0 * rb);
    const uintptr_t sa = s & ~(uintptr_t)15;
    const uintptr_t e = (s + (size_t)nr * rb + 15) & ~(uintptr_t)15;
    const int nchunks = (int)((e - sa) >> 4);
    for (int i = threadIdx.x; i < nchunks; i += blockDim.x) cp_async16(smem + 16 * i, (const void *)(sa + 16 * (size_t)i));
    return smem + (s - sa);
}

/* Wait for the tile, compute rows [row0, row0+nr).  For T == 1 the lane's
 * activation items are fetched before waiting (overlaps the weight load).  */
template <int TYPE, int TB>
__device__ __forceinline__ void tile_run(const GemvParams &p, const uint8_t *tile, size_t rb,
                                         int nr, int row0, float *y, int ldy) {
    typedef typename ItemOf<TYPE>::T Item;
    typedef typename Item::AI AI;
    const int items = p.cols >> 6;
    const int lpr = items >= 32 ? 32 : items;   /* items is a power of two when < 32 */
    const int rpp = 32 / lpr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int sub = lane / lpr, li = lane % lpr;

    /* Long rows, fewer rows than warps (tile of 1-2 rows): split each row over wpr warps (otherwise only
     * nr of the nw warps work, each looping over items/32 items); per-warp partials summed in fixed order. */
    int wpr = nr > 0 && nw % nr == 0 ? nw / nr : 1;
    while (wpr > 1 && 32 * wpr > items) wpr >>= 1;
#ifdef RQ_NO_SPLIT
    wpr = 1;
#endif
    if (lpr == 32 && wpr > 1) {
        __shared__ float red[NWARPS][TB];
        const int r = warp / wpr, wi = warp % wpr, g = wi * 32 + lane, stride = 32 * wpr;
        const bool on = r < nr;
        const uint8_t *row = tile + (size_t)(on ? r : 0) * rb;
        if (TB == 1) {
            const typename ItemOf<TYPE>::A act = make_act<TYPE>(p, 0);
            const AI pre0 = Item::load_act(act, g);
            cp_async_wait_all();
            __syncthreads();
            float acc = 0.0f;
            if (on) {
                { Item w; w.load(row, g); acc += w.dot(pre0); }
                for (int it = g + stride; it < items; it += stride) {
                    Item w2; w2.load(row, it);
                    acc += w2.dot(Item::load_act(act, it));
                }
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
            if (lane == 0) red[warp][0] = acc;
            __syncthreads();
            if (on && wi == 0 && lane == 0) {
                float v = red[warp][0];
                for (int k = 1; k < wpr; k++) v += red[warp + k][0];
                y[row0 + r] = v;
            }
            return;
        }
        cp_async_wait_all();
        __syncthreads();
        const int T = p.T;
        for (int t0 = 0; t0 < T; t0 += TB) {
            float acc[TB];
#pragma unroll
            for (int k = 0; k < TB; k++) acc[k] = 0.0f;
            if (on)
                for (int it = g; it < items; it += stride) {
                    Item w;
                    w.load(row, it);
#pragma unroll
                    for (int k = 0; k < TB; k++)
                        if (t0 + k < T) acc[k] += w.dot(Item::load_act(make_act<TYPE>(p, t0 + k), it));
                }
#pragma unroll
            for (int k = 0; k < TB; k++) {
                float v = acc[k];
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
                if (lane == 0) red[warp][k] = v;
            }
            __syncthreads();
            if (on && wi == 0 && lane < TB && t0 + lane < T) {
                float v = red[warp][lane];
                for (int k = 1; k < wpr; k++) v += red[warp + k][lane];
                y[(size_t)(t0 + lane) * ldy + row0 + r] = v;
            }
            __syncthreads();
        }
        return;
    }

    if (TB == 1) {
        const typename ItemOf<TYPE>::A act = make_act<TYPE>(p, 0);
        const bool has1 = li + lpr < items;
        const AI pre0 = Item::load_act(act, li);
        AI pre1;
        if (Item::PRE2 && has1) pre1 = Item::load_act(act, li + lpr);
        cp_async_wait_all();
        __syncthreads();
        for (int r0 = warp * rpp; r0 < nr; r0 += nw * rpp) {
            const int r = r0 + sub;
            const bool valid = r < nr;
            float acc = 0.0f;
            if (valid) {
                const uint8_t *row = tile + (size_t)r * rb;
                { Item w; w.load(row, li); acc += w.dot(pre0); }
                if (has1) {
                    Item w; w.load(row, li + lpr);
                    acc += w.dot(Item::PRE2 ? pre1 : Item::load_act(act, li + lpr));
                    for (int it = li + 2 * lpr; it < items; it += lpr) {
                        Item w2; w2.load(row, it);
                        acc += w2.dot(Item::load_act(act, it));
                    }
                }
            }
            for (int o = lpr >> 1; o > 0; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
            if (valid && li == 0) y[row0 + r] = acc;
        }
        return;
    }

    cp_async_wait_all();
    __syncthreads();
    const int T = p.T;
    for (int r0 = warp * rpp; r0 < nr; r0 += nw * rpp) {
        const int r = r0 + sub;
        const bool valid = r < nr;
        const uint8_t *row = tile + (size_t)(valid ? r : 0) * rb;
        for (int t0 = 0; t0 < T; t0 += TB) {
            float acc[TB];
#pragma unroll
            for (int k = 0; k < TB; k++) acc[k] = 0.0f;
            if (valid) {
                for (int it = li; it < items; it += lpr) {
                    Item w;
                    w.load(row, it);
#pragma unroll
                    for (int k = 0; k < TB; k++)
                        if (t0 + k < T) acc[k] += w.dot(Item::load_act(make_act<TYPE>(p, t0 + k), it));
                }
            }
#pragma unroll
            for (int k = 0; k < TB; k++) {
                float v = acc[k];
                for (int o = lpr >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
                acc[k] = v;
            }
            if (valid && li == 0) {
#pragma unroll
                for (int k = 0; k < TB; k++)
                    if (t0 + k < T) y[(size_t)(t0 + k) * ldy + row0 + r] = acc[k];
            }
        }
    }
}

template <int TYPE, int TB>
__global__ void __launch_bounds__(NT) gemv_kernel(const __grid_constant__ GemvParams p) {
    extern __shared__ __align__(16) uint8_t smem[];
    int d = 0;
    if (TYPE == TYPE_ANY || p.nd > 1)
        while ((int)blockIdx.x >= p.cta_end[d]) d++;
    const int cta0 = d ? p.cta_end[d - 1] : 0;
    const int R = p.R[d];
    const int row0 = ((int)blockIdx.x - cta0) * R;
    const int nr = min(R, p.rows[d] - row0);
    const int type = TYPE == TYPE_ANY ? p.type[d] : TYPE;
    const size_t rb = row_bytes(type, p.cols);
    const uint8_t *tile = tile_issue(smem, p.W[d], rb, row0, nr);
    float *y = p.y[d];
    const int ldy = p.ldy[d];
    if (TYPE != TYPE_ANY) {
        tile_run<(TYPE == TYPE_ANY ? RQ_F32 : TYPE), TB>(p, tile, rb, nr, row0, y, ldy);
    } else {
        switch (type) {
        case RQ_Q8_0: tile_run<RQ_Q8_0, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_Q4_K: tile_run<RQ_Q4_K, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_Q5_K: tile_run<RQ_Q5_K, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_Q6_K: tile_run<RQ_Q6_K, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_Q6_P: tile_run<RQ_Q6_P, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_BF16: tile_run<RQ_BF16, TB>(p, tile, rb, nr, row0, y, ldy); break;
        case RQ_F32:  tile_run<RQ_F32, TB>(p, tile, rb, nr, row0, y, ldy); break;
        }
    }
}

/* ======================================================== quantize kernel */
__global__ void __launch_bounds__(256) quantize_q8_kernel(const float *__restrict__ x, int ldx, int n, int T,
                                                          int8_t *__restrict__ xq, int qstride) {
    const int nb = n >> 5;
    const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (gw >= nb * T) return;
    const int t = gw / nb, b = gw - t * nb;
    const float v = x[(size_t)t * ldx + 32 * b + (threadIdx.x & 31)];
    int8_t *q = xq + (size_t)t * qstride;
    rq_q8_quantize_warp32(v, q + 32 * b, (float2 *)(q + n) + b);
}

/* ============================================================ host side */
static int g_init = 0;

template <int TYPE, int TB> static void set_attr() {
    cudaFuncSetAttribute(gemv_kernel<TYPE, TB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX + 64);
    if (TB > 1) {
        const char *e = getenv("RQ_GEMV_CARVE");
        if (e) cudaFuncSetAttribute(gemv_kernel<TYPE, TB>, cudaFuncAttributePreferredSharedMemoryCarveout, atoi(e));
    }
}
template <int TB> static void set_attr_all() {
    set_attr<RQ_Q8_0, TB>(); set_attr<RQ_Q4_K, TB>(); set_attr<RQ_Q5_K, TB>();
    set_attr<RQ_Q6_K, TB>(); set_attr<RQ_Q6_P, TB>(); set_attr<RQ_BF16, TB>(); set_attr<RQ_F32, TB>();
    set_attr<TYPE_ANY, TB>();
}

/* --- int8 tensor-core GEMM dispatch (src/gpu/gemm.cu).  Weak references:
 * gemv.cu still links (dp4a path only) when gemm.cu is not in the link.    */
extern "C" int rq_gemm_init(void) __attribute__((weak));
extern "C" int rq_gemm_q8_0_multi(const rq_gemv_mat *mats, int n_mats, int cols, int T, const void *xq,
                                  cudaStream_t s) __attribute__((weak));
static int g_gemm_min_t = RQ_GEMM_MIN_T_DEFAULT;
static int g_q6_expand = 0;         /* RQ_Q6_EXPAND=1: old path (expand to Q8_0 in the workspace, then GEMM) */
static int g_q6_gemm_min_t = 24;   /* Q6_P batched calls from this T: expand to Q8_0 + GEMM (measured crossover) */
extern "C" void rq_gemv_set_gemm_min_t(int t) { g_gemm_min_t = t; }
extern "C" int rq_gemv_get_gemm_min_t(void) { return g_gemm_min_t; }

extern "C" int rq_gemv_init(void) {
    if (g_init) return 0;
    { const char *e = getenv("RQ_GEMV_TILE"); if (e && atoi(e) > 0) TILE_TARGET = atoi(e); }
    { const char *e = getenv("RQ_GEMM_MIN_T"); if (e && atoi(e) > 0) g_gemm_min_t = atoi(e); }
    { const char *e = getenv("RQ_Q6_GEMM_MIN_T"); if (e && atoi(e) > 0) g_q6_gemm_min_t = atoi(e); }
    { const char *e = getenv("RQ_Q6_EXPAND"); if (e) g_q6_expand = atoi(e) != 0; }
    set_attr_all<1>(); set_attr_all<4>(); set_attr_all<8>();
    if (rq_gemm_init && rq_gemm_init()) return -1;
    g_init = 1;
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

static int type_ok(int type, int cols) {
    const int items = cols / 64;
    if (items < 32 && (items & (items - 1))) return 0;   /* lanes per row must divide 32 */
    switch (type) {
    case RQ_Q8_0: case RQ_Q6_P: case RQ_BF16: case RQ_F32: return cols > 0 && cols % 64 == 0;
    case RQ_Q4_K: case RQ_Q5_K: case RQ_Q6_K: return cols > 0 && cols % 256 == 0;
    default: return 0;
    }
}
static int is_qtype(int type) {
    return type == RQ_Q8_0 || type == RQ_Q4_K || type == RQ_Q5_K || type == RQ_Q6_K || type == RQ_Q6_P;
}

/* rows per CTA tile for a matrix */
static int tile_rows(int type, int cols, int rows) {
    const size_t rb = row_bytes(type, cols);
    const int items = cols / 64;
    const int lpr = items >= 32 ? 32 : items;
    const int rpc = NWARPS * (32 / lpr);           /* rows per CTA pass        */
    int R;
    if (rb * rpc > (size_t)TILE_TARGET) {
        /* long rows: fewer rows than warps (some warps idle; compute is
         * negligible) -> more, smaller CTAs spread the loads over all SMs */
        R = (int)(TILE_TARGET / rb);
        if (R < 1) R = 1;
        while (R > 1 && rb * R > (size_t)SMEM_MAX - 32) R--;
    } else {
        R = (int)(TILE_TARGET / rb) / rpc * rpc;
        if (R < rpc) R = rpc;
    }
    if (R > rows) R = rows;
    return R;
}

static int launch(GemvParams &p, int all_type, int TB, cudaStream_t s) {
    if (!g_init && rq_gemv_init()) return -1;
    size_t smem = 0;
    int ctas = 0;
    for (int d = 0; d < p.nd; d++) {
        const size_t b = row_bytes(p.type[d], p.cols) * p.R[d] + 32;
        if (b > smem) smem = b;
        ctas += (p.rows[d] + p.R[d] - 1) / p.R[d];
        p.cta_end[d] = ctas;
    }
    smem = (smem + 15) & ~(size_t)15;
    if (smem > SMEM_MAX + 64) return -1;
#define LAUNCH_T(TY)                                                          \
    do {                                                                      \
        if (TB == 1) gemv_kernel<TY, 1><<<ctas, NT, smem, s>>>(p);            \
        else if (TB == 4) gemv_kernel<TY, 4><<<ctas, NT, smem, s>>>(p);       \
        else gemv_kernel<TY, 8><<<ctas, NT, smem, s>>>(p);                    \
    } while (0)
    switch (all_type) {
    case RQ_Q8_0: LAUNCH_T(RQ_Q8_0); break;
    case RQ_Q4_K: LAUNCH_T(RQ_Q4_K); break;
    case RQ_Q5_K: LAUNCH_T(RQ_Q5_K); break;
    case RQ_Q6_K: LAUNCH_T(RQ_Q6_K); break;
    case RQ_Q6_P: LAUNCH_T(RQ_Q6_P); break;
    case RQ_BF16: LAUNCH_T(RQ_BF16); break;
    case RQ_F32:  LAUNCH_T(RQ_F32); break;
    default:      LAUNCH_T(TYPE_ANY); break;
    }
#undef LAUNCH_T
    return 0;
}

static int build_and_launch(const rq_gemv_mat *mats, int n, int cols, int T,
                            const float *x, int ldx, const void *xq, cudaStream_t s) {
    if (n < 1 || n > RQ_GEMV_MAX_MATS || T < 1) return -1;
    GemvParams p;
    p.nd = n; p.cols = cols; p.T = T;
    p.x = x; p.ldx = ldx;
    p.xq = (const int8_t *)xq; p.qstride = (int)rq_q8_bytes(cols);
    int all_type = mats[0].type;
    for (int d = 0; d < n; d++) {
        const rq_gemv_mat *m = &mats[d];
        if (!type_ok(m->type, cols) || m->rows < 1 || !m->W || !m->y) return -1;
        if (is_qtype(m->type) ? !xq : !x) return -1;
        if (((uintptr_t)m->W & 15) != 0) return -1;
        if (m->type != all_type) all_type = TYPE_ANY;
        p.W[d] = (const uint8_t *)m->W;
        p.y[d] = m->y;
        p.type[d] = m->type;
        p.rows[d] = m->rows;
        p.ldy[d] = m->ldy > 0 ? m->ldy : m->rows;
        p.R[d] = tile_rows(m->type, cols, m->rows);
    }
    for (int d = n; d < RQ_GEMV_MAX_MATS; d++) {
        p.W[d] = 0; p.y[d] = 0; p.type[d] = 0; p.rows[d] = 0; p.R[d] = 1; p.cta_end[d] = 0x7fffffff; p.ldy[d] = 0;
    }
    const int TB = T == 1 ? 1 : (T <= 4 ? 4 : 8);
    return launch(p, all_type, TB, s);
}

/* Batched entry: RQ_Q8_0 matrices go to the tensor-core GEMM when T is large
 * enough (one GEMM launch for all of them), the others (and everything for
 * small T / unsupported shapes) to the dp4a GEMV.  The dp4a launch (which
 * validates its arguments before launching) is issued first so a bad
 * argument launches nothing.                                               */
/* Q6_P -> Q8_0 expansion (exact: q8 = q6 - 32, d8 = d6) for the tensor-core GEMM at large T.
 * One thread per block_q6_p -> two block_q8_0 (68 bytes, 4-aligned).                        */
__global__ void __launch_bounds__(256) q6p_expand_kernel(const uint32_t *__restrict__ in, uint32_t *__restrict__ out,
                                                         size_t nb) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    const uint32_t *p = in + 13 * i;
    uint32_t r[13];
#pragma unroll
    for (int k = 0; k < 13; k++) r[k] = __ldg(p + k);
    uint32_t q[16];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t h = r[9 + (k & 3)];
        q[k] = __vsubss4((r[1 + k] & 0x0F0F0F0Fu) | (((h >> (2 * (k >> 2))) & 0x03030303u) << 4), 0x20202020u);
        q[8 + k] = __vsubss4(((r[1 + k] >> 4) & 0x0F0F0F0Fu) | (((h >> (4 + 2 * (k >> 2))) & 0x03030303u) << 4),
                             0x20202020u);
    }
    uint32_t *o = out + 17 * i;
    o[0] = (r[0] & 0xffffu) | (q[0] << 16);
#pragma unroll
    for (int k = 1; k < 8; k++) o[k] = (q[k - 1] >> 16) | (q[k] << 16);
    o[8] = (q[7] >> 16) | (r[0] & 0xffff0000u);
#pragma unroll
    for (int k = 0; k < 8; k++) o[9 + k] = q[8 + k];
}
static void *g_q6_ws; static size_t g_q6_ws_bytes;
extern "C" void rq_gemv_set_q6_ws(void *ws, size_t bytes) { g_q6_ws = ws; g_q6_ws_bytes = bytes; }
extern "C" size_t rq_q6p_expanded_bytes(int rows, int cols) { return (size_t)rows * (cols / 32) * 34; }

static int batched_dispatch(const rq_gemv_mat *mats, int n, int cols, int T, const float *x, int ldx,
                            const void *xq, cudaStream_t s) {
    if (!g_init && rq_gemv_init()) return -1;
    /* Q6_P straight into the tensor-core GEMM (Q6 variant: same math as the exact Q8_0 expansion) */
    if (!g_q6_expand && rq_gemm_q8_0_multi && T >= g_q6_gemm_min_t && xq && cols > 0 && cols % 256 == 0 &&
        ((uintptr_t)xq & 15) == 0 && n >= 1 && n <= RQ_GEMV_MAX_MATS && (size_t)T * rq_q8_bytes(cols) <= RQ_GEMM_MAX_OFFSET) {
        rq_gemv_mat q6[RQ_GEMV_MAX_MATS], o[RQ_GEMV_MAX_MATS];
        int n6 = 0, no = 0;
        for (int d = 0; d < n; d++) {
            const rq_gemv_mat *m = &mats[d];
            if (m->type == RQ_Q6_P && m->W && m->y && m->rows >= 1 && ((uintptr_t)m->W & 15) == 0 &&
                (size_t)m->rows * ((size_t)cols / 64 * 52) <= RQ_GEMM_MAX_OFFSET)
                q6[n6++] = *m;
            else o[no++] = *m;
        }
        if (n6) {
            if (no && batched_dispatch(o, no, cols, T, x, ldx, xq, s)) return -1;
            return rq_gemm_q8_0_multi(q6, n6, cols, T, xq, s);
        }
    }
    if (g_q6_expand && g_q6_ws && T >= g_q6_gemm_min_t && n >= 1 && n <= RQ_GEMV_MAX_MATS && cols > 0 && cols % 64 == 0) {
        size_t need = 0;
        int any = 0;
        for (int d = 0; d < n; d++)
            if (mats[d].type == RQ_Q6_P && mats[d].W) { any = 1; need += (rq_q6p_expanded_bytes(mats[d].rows, cols) + 255) & ~(size_t)255; }
        if (any && need <= g_q6_ws_bytes) {
            rq_gemv_mat e[RQ_GEMV_MAX_MATS];
            size_t off = 0;
            for (int d = 0; d < n; d++) {
                e[d] = mats[d];
                if (mats[d].type != RQ_Q6_P || !mats[d].W) continue;
                const size_t nb = (size_t)mats[d].rows * (cols / 64);
                uint8_t *dst = (uint8_t *)g_q6_ws + off;
                q6p_expand_kernel<<<(unsigned)((nb + 255) / 256), 256, 0, s>>>((const uint32_t *)mats[d].W,
                                                                               (uint32_t *)dst, nb);
                e[d].W = dst; e[d].type = RQ_Q8_0;
                off += (rq_q6p_expanded_bytes(mats[d].rows, cols) + 255) & ~(size_t)255;
            }
            return batched_dispatch(e, n, cols, T, x, ldx, xq, s);   /* no Q6_P left: no recursion past one level */
        }
    }
    if (rq_gemm_q8_0_multi && T >= g_gemm_min_t && xq && cols > 0 && cols % 256 == 0 &&
        ((uintptr_t)xq & 15) == 0 && n >= 1 && n <= RQ_GEMV_MAX_MATS &&
        (size_t)T * rq_q8_bytes(cols) <= RQ_GEMM_MAX_OFFSET) {
        rq_gemv_mat q[RQ_GEMV_MAX_MATS], o[RQ_GEMV_MAX_MATS];
        int nq = 0, no = 0;
        for (int d = 0; d < n; d++) {
            const rq_gemv_mat *m = &mats[d];
            if (m->type == RQ_Q8_0 && m->W && m->y && m->rows >= 1 && ((uintptr_t)m->W & 15) == 0 &&
                (size_t)m->rows * ((size_t)cols / 32 * 34) <= RQ_GEMM_MAX_OFFSET)
                q[nq++] = *m;
            else o[no++] = *m;
        }
        if (nq) {
            if (no && build_and_launch(o, no, cols, T, x, ldx, xq, s)) return -1;
            return rq_gemm_q8_0_multi(q, nq, cols, T, xq, s);
        }
    }
    return build_and_launch(mats, n, cols, T, x, ldx, xq, s);
}

extern "C" int rq_quantize_q8(const float *x, int ldx, int n, int T, void *xq, cudaStream_t s) {
    if (!x || !xq || n <= 0 || n % 32 || T < 1 || ldx < n) return -1;
    const int warps = (n / 32) * T;
    quantize_q8_kernel<<<(warps + 7) / 8, 256, 0, s>>>(x, ldx, n, T, (int8_t *)xq, (int)rq_q8_bytes(n));
    return 0;
}

extern "C" int rq_gemv(int type, const void *W, int rows, int cols, const float *x, const void *xq,
                       float *y, cudaStream_t s) {
    rq_gemv_mat m = {W, y, type, rows, rows};
    return build_and_launch(&m, 1, cols, 1, x, cols, xq, s);
}

extern "C" int rq_gemv_batched(int type, const void *W, int rows, int cols, int T, const float *x, int ldx,
                               const void *xq, float *y, int ldy, cudaStream_t s) {
    rq_gemv_mat m = {W, y, type, rows, ldy > 0 ? ldy : rows};
    return batched_dispatch(&m, 1, cols, T, x, ldx > 0 ? ldx : cols, xq, s);
}

extern "C" int rq_gemv_multi(const rq_gemv_mat *mats, int n_mats, int cols, const float *x, const void *xq,
                             cudaStream_t s) {
    return build_and_launch(mats, n_mats, cols, 1, x, cols, xq, s);
}

extern "C" int rq_gemv_multi_batched(const rq_gemv_mat *mats, int n_mats, int cols, int T, const float *x,
                                     int ldx, const void *xq, cudaStream_t s) {
    return batched_dispatch(mats, n_mats, cols, T, x, ldx > 0 ? ldx : cols, xq, s);
}

/* ================================================================ router */
#define TOPK_NT  256        /* threads of the top-k block                    */
#define TOPK_KPT 4          /* experts per thread: n_experts <= 1024         */

/* warp argmax by (value desc, index asc) */
__device__ __forceinline__ void warp_argmax(float &v, int &i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(FULL, v, o);
        const int oi = __shfl_xor_sync(FULL, i, o);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

/* Block-wide (TOPK_NT threads) softmax + top-8 of one logits row.
 * Thread tid owns experts tid + k*TOPK_NT.  Exact and deterministic: the
 * selection is the top 8 of (p desc, index asc), fixed reduction trees.     */
__device__ void topk_block(const float *logits, int n, int *ids, float *wout, bool coherent) {
    constexpr int NW = TOPK_NT / 32;
    __shared__ float red[NW];
    __shared__ unsigned s_gmax[NW][RQ_MOE_TOPK];
    __shared__ int s_cnt;
    __shared__ float s_cp[32];
    __shared__ int s_ci[32];
    __shared__ float cand_p[NW * RQ_MOE_TOPK];
    __shared__ int cand_i[NW * RQ_MOE_TOPK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float p[TOPK_KPT];
    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < TOPK_KPT; k++) {
        const int e = tid + k * TOPK_NT;
        float l = -INFINITY;
        if (e < n) l = round_bf16(coherent ? __ldcg(logits + e) : logits[e]);
        p[k] = l;
        m = fmaxf(m, l);
    }
    if (tid == 0) s_cnt = 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int k = 1; k < NW; k++) m = fmaxf(m, red[k]);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK_KPT; k++) {
        if (tid + k * TOPK_NT < n) { p[k] = expf(p[k] - m); sum += p[k]; }
        else p[k] = 0.0f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(FULL, sum, o);
    __syncthreads();                       /* everyone has read red[] (max) */
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; k++) sum += red[k];
    /* p (>= 0) for owned experts, -1 for none; group g = tid % 8 max      */
    unsigned gm = 0u;
#pragma unroll
    for (int k = 0; k < TOPK_KPT; k++) {
        if (tid + k * TOPK_NT < n) { p[k] = p[k] / sum; gm = max(gm, __float_as_uint(p[k])); }
        else p[k] = -1.0f;
    }
    gm = max(gm, __shfl_xor_sync(FULL, gm, 8));
    gm = max(gm, __shfl_xor_sync(FULL, gm, 16));
    if (lane < RQ_MOE_TOPK) s_gmax[warp][lane] = gm;
    __syncthreads();
    /* ---- fast path: tau = min over the 8 groups of the group max (n >= 8:
     * every group is non-empty, so >= 8 values reach tau).  Typically only
     * ~10-30 values do: compact them, rank them exactly with one warp.     */
    unsigned tau = 0xffffffffu;
#pragma unroll
    for (int g = 0; g < RQ_MOE_TOPK; g++) {
        unsigned x = s_gmax[0][g];
#pragma unroll
        for (int w = 1; w < NW; w++) x = max(x, s_gmax[w][g]);
        tau = min(tau, x);
    }
#pragma unroll
    for (int k = 0; k < TOPK_KPT; k++) {
        const bool c = p[k] >= 0.0f && __float_as_uint(p[k]) >= tau;
        const unsigned b = __ballot_sync(FULL, c);
        if (b) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_cnt, __popc(b));
            base = __shfl_sync(FULL, base, 0);
            const int pos = base + __popc(b & ((1u << lane) - 1u));
            if (c && pos < 32) { s_cp[pos] = p[k]; s_ci[pos] = tid + k * TOPK_NT; }
        }
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt <= 32) {
        if (warp == 0) {
            const float v = lane < cnt ? s_cp[lane] : -1.0f;
            const int i = lane < cnt ? s_ci[lane] : 0x7fffffff;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; j++) {
                const float vj = __shfl_sync(FULL, v, j);
                const int ij = __shfl_sync(FULL, i, j);
                rank += (vj > v) || (vj == v && ij < i);
            }
            /* lane r < 8 fetches the value of rank r */
            const unsigned sel = __ballot_sync(FULL, lane < cnt && rank < RQ_MOE_TOPK);
            float myv = 0.0f; int myi = 0;
            float ssum = 0.0f;
#pragma unroll
            for (int r = 0; r < RQ_MOE_TOPK; r++) {
                /* source lane holding rank r */
                const unsigned hit = __ballot_sync(FULL, (sel >> lane & 1u) && rank == r);
                const int src = __ffs(hit) - 1;
                const float vr = __shfl_sync(FULL, v, src);
                const int ir = __shfl_sync(FULL, i, src);
                ssum += vr;                                   /* sequential, selection order */
                if (lane == r) { myv = vr; myi = ir; }
            }
            if (lane < RQ_MOE_TOPK) {
                ids[lane] = myi;
                wout[lane] = round_bf16(myv / ssum);
            }
        }
        return;
    }
    /* ---- slow path (many exact ties): per-warp top-8, then merge */
    for (int r = 0; r < RQ_MOE_TOPK; r++) {
        float bv = -2.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int k = 0; k < TOPK_KPT; k++)
            if (p[k] > bv) { bv = p[k]; bi = tid + k * TOPK_NT; }   /* ascending e: lowest idx kept on ties */
        warp_argmax(bv, bi);
        if (lane == 0) { cand_p[warp * RQ_MOE_TOPK + r] = bv; cand_i[warp * RQ_MOE_TOPK + r] = bi; }
#pragma unroll
        for (int k = 0; k < TOPK_KPT; k++)
            if (tid + k * TOPK_NT == bi) p[k] = -1.0f;
    }
    __syncthreads();
    if (warp != 0) return;
    constexpr int CPL = NW * RQ_MOE_TOPK / 32;   /* candidates per lane */
    float cv[CPL]; int ci[CPL];
#pragma unroll
    for (int c = 0; c < CPL; c++) { cv[c] = cand_p[lane + 32 * c]; ci[c] = cand_i[lane + 32 * c]; }
    float ssum = 0.0f, myv = 0.0f;
    int myi = 0;
#pragma unroll
    for (int r = 0; r < RQ_MOE_TOPK; r++) {
        float bv = -2.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int c = 0; c < CPL; c++)
            if (cv[c] > bv || (cv[c] == bv && ci[c] < bi)) { bv = cv[c]; bi = ci[c]; }
        warp_argmax(bv, bi);
        ssum += bv;
        if (lane == r) { myv = bv; myi = bi; }
#pragma unroll
        for (int c = 0; c < CPL; c++) if (ci[c] == bi && cv[c] >= -1.0f) cv[c] = -2.0f;
    }
    if (lane < RQ_MOE_TOPK) {
        ids[lane] = myi;
        wout[lane] = round_bf16(myv / ssum);
    }
}

__global__ void __launch_bounds__(TOPK_NT) router_topk_kernel(const float *logits, int n, int *ids, float *w) {
    const int t = blockIdx.x;
    topk_block(logits + (size_t)t * n, n, ids + RQ_MOE_TOPK * t, w + RQ_MOE_TOPK * t, false);
}

/* Router logits for T <= 4 tokens: BF16 [rows x 2048] (+ one optional extra row W2, e.g. the shared-expert
 * gate) times fp32 x.  One warp per row, 8 rows per CTA: every warp issues its whole 4 KB row (8 x 16 B
 * per lane) before x is staged in shared memory, so the full matrix is in flight at once.          */
template <int T>
__global__ void __launch_bounds__(256) router_bf16_kernel(const uint16_t *__restrict__ W, const uint16_t *__restrict__ W2,
                                                          int rows, const float *__restrict__ x, int ldx,
                                                          float *__restrict__ out, int ldo, float *__restrict__ out2) {
    __shared__ float4 xs[T][512];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const uint16_t *w = row < rows ? W + (size_t)row * 2048 : (row == rows ? W2 : nullptr);
    uint4 wv[8];
    if (w) {
#pragma unroll
        for (int j = 0; j < 8; j++) wv[j] = __ldg((const uint4 *)w + lane + 32 * j);
    }
    for (int i = threadIdx.x; i < T * 512; i += 256) xs[i >> 9][i & 511] = __ldg((const float4 *)(x + (size_t)(i >> 9) * ldx) + (i & 511));
    __syncthreads();
    if (!w) return;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int c = lane + 32 * j;   /* 8 weights 8c .. 8c+7 */
        const uint4 v = wv[j];
        const float w0 = bf2f(v.x & 0xffffu), w1 = __uint_as_float(v.x & 0xffff0000u);
        const float w2 = bf2f(v.y & 0xffffu), w3 = __uint_as_float(v.y & 0xffff0000u);
        const float w4 = bf2f(v.z & 0xffffu), w5 = __uint_as_float(v.z & 0xffff0000u);
        const float w6 = bf2f(v.w & 0xffffu), w7 = __uint_as_float(v.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float4 a = xs[t][2 * c], b = xs[t][2 * c + 1];
            float r = acc[t];
            r = fmaf(w0, a.x, r); r = fmaf(w1, a.y, r); r = fmaf(w2, a.z, r); r = fmaf(w3, a.w, r);
            r = fmaf(w4, b.x, r); r = fmaf(w5, b.y, r); r = fmaf(w6, b.z, r); r = fmaf(w7, b.w, r);
            acc[t] = r;
        }
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
        if (lane == 0) {
            if (row < rows) out[(size_t)t * ldo + row] = v;
            else out2[t] = v;
        }
    }
}
extern "C" int rq_router_bf16(const void *W, const void *W2, int rows, int T, const float *x, int ldx, float *out,
                              int ldo, float *out2, cudaStream_t s) {
    if (!W || !x || !out || T < 1 || T > 4 || (W2 && !out2) || ldx < 2048) return -1;
    const int n = rows + (W2 ? 1 : 0), grid = (n + 7) / 8;
    const uint16_t *a = (const uint16_t *)W, *b = (const uint16_t *)W2;
    switch (T) {
    case 1: router_bf16_kernel<1><<<grid, 256, 0, s>>>(a, b, rows, x, ldx, out, ldo, out2); break;
    case 2: router_bf16_kernel<2><<<grid, 256, 0, s>>>(a, b, rows, x, ldx, out, ldo, out2); break;
    case 3: router_bf16_kernel<3><<<grid, 256, 0, s>>>(a, b, rows, x, ldx, out, ldo, out2); break;
    default: router_bf16_kernel<4><<<grid, 256, 0, s>>>(a, b, rows, x, ldx, out, ldo, out2); break;
    }
    return 0;
}

/* Router GEMM for prefill (T > 4): Y[t][n] = x[t] . W[n] (BF16 rows, fp32 x and accumulation), n < rows
 * -> out[t*ldo+n], the optional extra row W2 -> out2[t].  32 tokens x 64 rows per 128-thread CTA, each
 * thread 4x4 outputs, K in steps of 32 through shared memory (the GEMV path re-read W every 8 tokens). */
#define RG_BM 32
#define RG_BN 64
#define RG_BK 32
__global__ void __launch_bounds__(128) router_bf16_gemm_kernel(const uint16_t *__restrict__ W, const uint16_t *__restrict__ W2,
                                                              int rows, int T, const float *__restrict__ x, int ldx,
                                                              float *__restrict__ out, int ldo, float *__restrict__ out2) {
    __shared__ float xs[RG_BK][RG_BM + 4];
    __shared__ float ws[RG_BK][RG_BN + 4];
    const int n_all = rows + (W2 ? 1 : 0);
    const int t0 = blockIdx.x * RG_BM, n0 = blockIdx.y * RG_BN;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;      /* tx: 4 rows each, ty: 4 tokens each */
    /* loaders: x tile 32 tokens x 32 k (two float4 per thread), W tile 64 rows x 32 k (two uint4 = 16 bf16) */
    const int xl_t = tid >> 2, xl_k = (tid & 3) * 8;                /* token, k offset (8 floats) */
    const int wl_n = tid >> 1, wl_k = (tid & 1) * 16;               /* row, k offset (16 bf16) */
    const int gt = t0 + xl_t, gn = n0 + wl_n;
    const float *xr = gt < T ? x + (size_t)gt * ldx : NULL;
    const uint16_t *wr = gn < rows ? W + (size_t)gn * 2048 : (gn < n_all ? W2 : NULL);
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < 2048; k0 += RG_BK) {
        float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
        if (xr) { xa = *(const float4 *)(xr + k0 + xl_k); xb = *(const float4 *)(xr + k0 + xl_k + 4); }
        uint4 wa = make_uint4(0, 0, 0, 0), wb = wa;
        if (wr) { wa = __ldg((const uint4 *)(wr + k0 + wl_k)); wb = __ldg((const uint4 *)(wr + k0 + wl_k + 8)); }
        __syncthreads();
        xs[xl_k + 0][xl_t] = xa.x; xs[xl_k + 1][xl_t] = xa.y; xs[xl_k + 2][xl_t] = xa.z; xs[xl_k + 3][xl_t] = xa.w;
        xs[xl_k + 4][xl_t] = xb.x; xs[xl_k + 5][xl_t] = xb.y; xs[xl_k + 6][xl_t] = xb.z; xs[xl_k + 7][xl_t] = xb.w;
        const uint32_t wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            ws[wl_k + 2 * i][wl_n] = __uint_as_float(wv[i] << 16);
            ws[wl_k + 2 * i + 1][wl_n] = __uint_as_float(wv[i] & 0xffff0000u);
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < RG_BK; k++) {
            const float4 a = *(const float4 *)&xs[k][ty * 4];
            const float4 b = *(const float4 *)&ws[k][tx * 4];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int t = t0 + ty * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = n0 + tx * 4 + j;
            if (n < rows) out[(size_t)t * ldo + n] = acc[i][j];
            else if (n < n_all) out2[t] = acc[i][j];
        }
    }
}

extern "C" int rq_router_bf16_gemm(const void *W, const void *W2, int rows, int T, const float *x, int ldx, float *out,
                                   int ldo, float *out2, cudaStream_t s) {
    if (!W || !x || !out || T < 1 || (W2 && !out2) || ldx < 2048 || (ldx & 3) || ((uintptr_t)x & 15)) return -1;
    const int n = rows + (W2 ? 1 : 0);
    dim3 grid((T + RG_BM - 1) / RG_BM, (n + RG_BN - 1) / RG_BN);
    router_bf16_gemm_kernel<<<grid, 128, 0, s>>>((const uint16_t *)W, (const uint16_t *)W2, rows, T, x, ldx, out, ldo, out2);
    return 0;
}

extern "C" int rq_router_topk(const float *logits, int T, int n_experts, int *ids, float *w, cudaStream_t s) {
    if (!logits || !ids || !w || T < 1 || n_experts < RQ_MOE_TOPK || n_experts > TOPK_KPT * TOPK_NT) return -1;
    router_topk_kernel<<<T, TOPK_NT, 0, s>>>(logits, n_experts, ids, w);
    return 0;
}

extern "C" int rq_router(const void *Wg, int n_experts, int cols, const float *x, float *logits_ws,
                         unsigned *counter, int *ids, float *w, cudaStream_t s) {
    (void)counter;   /* kept for API stability: the one-kernel variant (last CTA does
                        the top-k) measured slower than gemv + top-k kernels      */
    if (!Wg || !x || !logits_ws || !ids || !w) return -1;
    if (n_experts < RQ_MOE_TOPK || n_experts > TOPK_KPT * TOPK_NT) return -1;
    if (rq_gemv(RQ_BF16, Wg, n_experts, cols, x, NULL, logits_ws, s)) return -1;
    router_topk_kernel<<<1, TOPK_NT, 0, s>>>(logits_ws, n_experts, ids, w);
    return 0;
}

/* ======================================================= HC up + mix (T = 1)
 * One kernel for the tail of a hyper-connection block at T = 1, replacing hc_post_down + the up GEMV +
 * hc_mix:  a = q8(silu(d/4)) (computed by every CTA from d[256]),  u = W_up a  with W_up rows permuted to
 * (position j, stream s) order (row 4j+s = original row 2048s+j, Q6_P, 208 B/row), and in the epilogue
 * mix[j] = sum_s sigmoid(u[4j+s]) * nx[2048s+j] / 4 (+ its q8 block, + winj from the norm partials).
 * u never goes to memory.  Grid 64 CTAs x 256 threads: CTA = 32 positions = 128 rows = one q8 block of
 * mix; warp = 16 rows (2 passes of 8), 4 lanes per row (one 64-weight item each).                     */
#define HCU_J 32
template <int T>
__global__ void __launch_bounds__(256) hc_up_mix_kernel(const uint8_t *__restrict__ W, const float *__restrict__ d,
                                                        const float *__restrict__ nx, const float *__restrict__ bpart,
                                                        int npart, float *__restrict__ mix, int8_t *__restrict__ mixq,
                                                        float *__restrict__ winj) {
    __shared__ __align__(16) int8_t aqs[T][256];
    __shared__ __align__(16) float2 ads[T][8];
    __shared__ float smix[T][HCU_J];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int it = lane & 3, rl = lane >> 2;
    const int j0 = blockIdx.x * HCU_J;
    const size_t rb = 208;
    /* weights first (the DRAM latency overlaps the activation quantization) */
    const uint8_t *base = W + (size_t)(4 * j0 + 16 * warp) * rb + 52 * it;
    uint32_t r0[13], r1[13];
#pragma unroll
    for (int k = 0; k < 13; k++) {
        r0[k] = __ldcs((const uint32_t *)(base + (size_t)rl * rb) + k);
        r1[k] = __ldcs((const uint32_t *)(base + (size_t)(8 + rl) * rb) + k);
    }
#pragma unroll
    for (int t = 0; t < T; t++) {   /* a = silu(d/4) -> q8 (same arithmetic as k_hc_post_down + q8_store) */
        const float x = __ldg(d + 256 * t + threadIdx.x) / 4.0f;
        const float a = x / (1.0f + expf(-x));
        rq_q8_quantize_warp32(a, aqs[t] + 32 * warp, ads[t] + warp);
    }
    __syncthreads();
    float v[2][T];
#pragma unroll
    for (int p = 0; p < 2; p++) {
        const uint32_t *r = p ? r1 : r0;
        ItemQ6_P q;
        q.d0 = h2f(r[0]); q.d1 = h2f(r[0] >> 16);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t h = r[9 + (k & 3)];
            const uint32_t lo = (r[1 + k] & 0x0F0F0F0Fu) | (((h >> (2 * (k >> 2))) & 0x03030303u) << 4);
            const uint32_t hi = ((r[1 + k] >> 4) & 0x0F0F0F0Fu) | (((h >> (4 + 2 * (k >> 2))) & 0x03030303u) << 4);
            q.q[k] = (int)__vsubss4(lo, 0x20202020u);
            q.q[8 + k] = (int)__vsubss4(hi, 0x20202020u);
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            AQ A;
            const int4 *xp = (const int4 *)(aqs[t] + 64 * it);
            A.x0 = xp[0]; A.x1 = xp[1]; A.x2 = xp[2]; A.x3 = xp[3];
            A.ds = *(const float4 *)(ads[t] + 2 * it);
            float x = q.dot(A);
            x += __shfl_xor_sync(FULL, x, 1);
            x += __shfl_xor_sync(FULL, x, 2);
            v[p][t] = x;
        }
    }
    /* rows 16w + 8p + rl, rl = 4g + s: position jl = 4w + 2p + g, stream s; gather the 4 streams at lane 16g */
    const int g = lane >> 4;
#pragma unroll
    for (int p = 0; p < 2; p++)
#pragma unroll
        for (int t = 0; t < T; t++) {
            float us[4];
#pragma unroll
            for (int ss = 0; ss < 4; ss++) us[ss] = __shfl_sync(FULL, v[p][t], 16 * g + 4 * ss);
            if ((lane & 15) == 0) {
                const int jl = 4 * warp + 2 * p + g, j = j0 + jl;
                float acc = 0.0f;
#pragma unroll
                for (int ss = 0; ss < 4; ss++) acc += 1.0f / (1.0f + expf(-us[ss])) * __ldg(nx + (size_t)t * 8192 + ss * 2048 + j);
                const float m = acc / 4.0f;
                mix[(size_t)t * 2048 + j] = m;
                smix[t][jl] = m;
            }
        }
    if (mixq || winj) __syncthreads();
    if (mixq && warp < T) {   /* q8 vector t at mixq + t * (2048 + 512) */
        int8_t *q = mixq + (size_t)warp * (2048 + 512);
        rq_q8_quantize_warp32(smix[warp][lane], q + j0, (float2 *)(q + 2048) + blockIdx.x);
    }
    if (winj && blockIdx.x == 0 && threadIdx.x < 4 * T) {
        const int t = threadIdx.x >> 2, k = threadIdx.x & 3;
        float b = 0.0f;
        for (int i = 0; i < npart; i++) b += bpart[(t * npart + i) * 4 + k];
        winj[t * 4 + k] = 2.0f * (1.0f / (1.0f + expf(-b / 4.0f)));
    }
}

extern "C" int rq_hc_up_mix(int T, const void *W_perm, const float *d, const float *nx, const float *bpart, int npart,
                            float *mix, void *mix_q8, float *winj, cudaStream_t s) {
    if (T < 1 || T > 3 || !W_perm || !d || !nx || !mix || (winj && (!bpart || npart <= 0))) return -1;
    const uint8_t *W = (const uint8_t *)W_perm;
    int8_t *q = (int8_t *)mix_q8;
    if (T == 1) hc_up_mix_kernel<1><<<2048 / HCU_J, 256, 0, s>>>(W, d, nx, bpart, npart, mix, q, winj);
    else if (T == 2) hc_up_mix_kernel<2><<<2048 / HCU_J, 256, 0, s>>>(W, d, nx, bpart, npart, mix, q, winj);
    else hc_up_mix_kernel<3><<<2048 / HCU_J, 256, 0, s>>>(W, d, nx, bpart, npart, mix, q, winj);
    return 0;
}

/* ================================================================ MoE */
#define MOE_GU_ROWS 32      /* gate rows (and up rows) per CTA = one q8 block of h */
#define MOE_GU_NT   256
#define MOE_DN_ROWS 16      /* down rows per CTA */
#define MOE_DN_NT   256     /* 8 warps = 8 slots */
#define MOE_HQ_BYTES (RQ_MOE_INTER + RQ_MOE_INTER / 4)   /* q8 vector of h: 640 B */

/* Phase 1: grid (512/32, 8 slots).  Warp w: gate rows g0 + 4w .. +3 and the
 * matching up rows; lane = item (2048 cols = 32 items).  Then 32 threads
 * form h = silu(g) * u and quantize it as one q8 block.                     */
__global__ void __launch_bounds__(MOE_GU_NT) moe_gate_up_kernel(const rq_expert_ptrs *__restrict__ table,
                                                                int layer, int n_experts, const int *__restrict__ ids,
                                                                const int8_t *__restrict__ xq, int8_t *__restrict__ hq) {
    __shared__ float gs[MOE_GU_ROWS], us[MOE_GU_ROWS];
    const int slot = blockIdx.y;
    const int e = ids[slot];
    const uint8_t *W = (const uint8_t *)table[(size_t)layer * n_experts + e].gate_up;
    if (!W) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g0 = blockIdx.x * MOE_GU_ROWS;
    const ActQ act{xq, (const float2 *)(xq + RQ_MOE_HIDDEN)};
    const size_t rb = RQ_MOE_HIDDEN / 256 * 144;   /* 1152 */
    const int sb = lane >> 2, j = lane & 3;
    /* issue all loads first: 8 rows x 3 x 16 B */
    uint4 h[8], qa[8], qb[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int r = g0 + 4 * warp + (k & 3) + (k >> 2) * RQ_MOE_INTER;
        const uint8_t *b = W + (size_t)r * rb + 144 * sb;
        h[k] = __ldcs((const uint4 *)b);
        qa[k] = __ldcs((const uint4 *)(b + 16 + 32 * j));
        qb[k] = __ldcs((const uint4 *)(b + 32 + 32 * j));
    }
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        ItemQ4_K it;
        it.set(h[k], qa[k], qb[k], j);
        v[k] = it.dot(load_aq(act, lane));
    }
#pragma unroll
    for (int k = 0; k < 8; k++)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_xor_sync(FULL, v[k], o);
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) { gs[4 * warp + k] = v[k]; us[4 * warp + k] = v[4 + k]; }
    }
    __syncthreads();
    if (warp == 0) {
        const float g = gs[lane], u = us[lane];
        const float a = g / (1.0f + expf(-g)) * u;
        int8_t *q = hq + (size_t)slot * MOE_HQ_BYTES;
        rq_q8_quantize_warp32(a, q + g0, (float2 *)(q + RQ_MOE_INTER) + blockIdx.x);
    }
}

/* Phase 2: grid 2048/16.  Warp w = slot w: 16 rows (4 passes of 4 rows, 8
 * lanes per row = 8 items of 512 cols).  Fixed-order sum over slots.        */
__global__ void __launch_bounds__(MOE_DN_NT) moe_down_kernel(const rq_expert_ptrs *__restrict__ table, int layer,
                                                             int n_experts, const int *__restrict__ ids,
                                                             const float *__restrict__ wts,
                                                             const int8_t *__restrict__ hq, float *__restrict__ out,
                                                             int accumulate) {
    __shared__ float part[RQ_MOE_TOPK][MOE_DN_ROWS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = warp;
    const int r0 = blockIdx.x * MOE_DN_ROWS;
    const int e = ids[slot];
    const uint8_t *W = (const uint8_t *)table[(size_t)layer * n_experts + e].down;
    const uint8_t *G = (const uint8_t *)table[(size_t)layer * n_experts + e].gate_up;
    if (W && G) {
        const size_t rb = RQ_MOE_INTER / 256 * 176;   /* 352 */
        const int sub = lane >> 3, li = lane & 7;
        const int sb = li >> 2, j = li & 3;
        const int8_t *q = hq + (size_t)slot * MOE_HQ_BYTES;
        const ActQ act{q, (const float2 *)(q + RQ_MOE_INTER)};
        uint4 h[4], ha[4], hb[4], qa[4], qb[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int r = r0 + 4 * k + sub;
            const uint8_t *b = W + (size_t)r * rb + 176 * sb;
            h[k] = __ldcs((const uint4 *)b);
            ha[k] = __ldcs((const uint4 *)(b + 16));
            hb[k] = __ldcs((const uint4 *)(b + 32));
            qa[k] = __ldcs((const uint4 *)(b + 48 + 32 * j));
            qb[k] = __ldcs((const uint4 *)(b + 64 + 32 * j));
        }
        const float ws = wts[slot];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            ItemQ5_K it;
            it.set(h[k], ha[k], hb[k], qa[k], qb[k], j);
            float v = it.dot(load_aq(act, li));
            v += __shfl_xor_sync(FULL, v, 4);
            v += __shfl_xor_sync(FULL, v, 2);
            v += __shfl_xor_sync(FULL, v, 1);
            if (li == 0) part[slot][4 * k + sub] = ws * v;
        }
    } else if (lane < MOE_DN_ROWS) {
        part[slot][lane] = 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < MOE_DN_ROWS) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < RQ_MOE_TOPK; k++) s += part[k][threadIdx.x];
        float *o = out + r0 + threadIdx.x;
        *o = accumulate ? *o + s : s;
    }
}

extern "C" size_t rq_moe_ws_bytes(void) { return (size_t)RQ_MOE_TOPK * MOE_HQ_BYTES; }

/* ---------------------------------------------------------------- MoE, T <= 4 tokens
 * Same arithmetic as rq_moe_decode per token (bit-identical results), but each distinct
 * expert's weights are read once for all the tokens routed to it (speculative verify).
 * Slot i = 8t + k (token t, top-k rank k).  Every CTA derives the distinct-expert list
 * (in order of first occurrence) from ids with one warp.                                */
#define MOE_MT_MAXT 4
#define MOE_MT_SLOTS (RQ_MOE_TOPK * MOE_MT_MAXT)   /* 32 */
struct MoeUniq { int n_u; int uexp[MOE_MT_SLOTS]; int su[MOE_MT_SLOTS]; };
static __device__ __forceinline__ void moe_uniq_warp(const int *__restrict__ ids, int n, int lane, MoeUniq &u) {
    const int e = lane < n ? ids[lane] : -1;
    int f = lane;                                    /* first occurrence of my expert */
    for (int j = 0; j < MOE_MT_SLOTS; j++) {
        const int ej = __shfl_sync(FULL, e, j);
        if (j < lane && ej == e && f == lane) f = j;
    }
    const unsigned fm = __ballot_sync(FULL, lane < n && f == lane);
    if (lane < n) {
        const int ui = __popc(fm & ((1u << f) - 1u));
        u.su[lane] = ui;
        if (f == lane) u.uexp[ui] = e;
    }
    if (lane == 0) u.n_u = __popc(fm);
}

__global__ void __launch_bounds__(MOE_GU_NT) moe_gate_up_multi_kernel(const rq_expert_ptrs *__restrict__ table,
                                                                      int layer, int n_experts, int T,
                                                                      const int *__restrict__ ids,
                                                                      const int8_t *__restrict__ xq,
                                                                      int8_t *__restrict__ hq) {
    __shared__ float gs[MOE_GU_ROWS], us[MOE_GU_ROWS];
    __shared__ MoeUniq U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = T * RQ_MOE_TOPK;
    if (warp == 0) moe_uniq_warp(ids, n, lane, U);
    __syncthreads();
    const int u = blockIdx.y;
    if (u >= U.n_u) return;
    const uint8_t *W = (const uint8_t *)table[(size_t)layer * n_experts + U.uexp[u]].gate_up;
    if (!W) return;
    const int g0 = blockIdx.x * MOE_GU_ROWS;
    const size_t rb = RQ_MOE_HIDDEN / 256 * 144;
    const int sb = lane >> 2, j = lane & 3;
    uint4 h[8], qa[8], qb[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int r = g0 + 4 * warp + (k & 3) + (k >> 2) * RQ_MOE_INTER;
        const uint8_t *b = W + (size_t)r * rb + 144 * sb;
        h[k] = __ldcs((const uint4 *)b);
        qa[k] = __ldcs((const uint4 *)(b + 16 + 32 * j));
        qb[k] = __ldcs((const uint4 *)(b + 32 + 32 * j));
    }
    for (int i = 0; i < n; i++) {
        if (U.su[i] != u) continue;                  /* uniform across the CTA */
        const int8_t *x = xq + (size_t)(i / RQ_MOE_TOPK) * (RQ_MOE_HIDDEN + RQ_MOE_HIDDEN / 4);
        const ActQ act{x, (const float2 *)(x + RQ_MOE_HIDDEN)};
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            ItemQ4_K it;
            it.set(h[k], qa[k], qb[k], j);
            v[k] = it.dot(load_aq(act, lane));
        }
#pragma unroll
        for (int k = 0; k < 8; k++)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v[k] += __shfl_xor_sync(FULL, v[k], o);
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 4; k++) { gs[4 * warp + k] = v[k]; us[4 * warp + k] = v[4 + k]; }
        }
        __syncthreads();
        if (warp == 0) {
            const float g = gs[lane], uu = us[lane];
            const float a = g / (1.0f + expf(-g)) * uu;
            int8_t *q = hq + (size_t)i * MOE_HQ_BYTES;
            rq_q8_quantize_warp32(a, q + g0, (float2 *)(q + RQ_MOE_INTER) + blockIdx.x);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(MOE_DN_NT) moe_down_multi_kernel(const rq_expert_ptrs *__restrict__ table, int layer,
                                                                   int n_experts, int T, const int *__restrict__ ids,
                                                                   const float *__restrict__ wts,
                                                                   const int8_t *__restrict__ hq, float *__restrict__ out) {
    __shared__ float part[MOE_MT_SLOTS][MOE_DN_ROWS];
    __shared__ MoeUniq U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = T * RQ_MOE_TOPK;
    if (warp == 0) moe_uniq_warp(ids, n, lane, U);
    __syncthreads();
    const int r0 = blockIdx.x * MOE_DN_ROWS;
    const size_t rb = RQ_MOE_INTER / 256 * 176;
    const int sub = lane >> 3, li = lane & 7;
    const int sb = li >> 2, j = li & 3;
    for (int u = warp; u < U.n_u; u += MOE_DN_NT / 32) {
        const int e = U.uexp[u];
        const uint8_t *W = (const uint8_t *)table[(size_t)layer * n_experts + e].down;
        const uint8_t *G = (const uint8_t *)table[(size_t)layer * n_experts + e].gate_up;
        if (W && G) {
            uint4 h[4], ha[4], hb[4], qa[4], qb[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int r = r0 + 4 * k + sub;
                const uint8_t *b = W + (size_t)r * rb + 176 * sb;
                h[k] = __ldcs((const uint4 *)b);
                ha[k] = __ldcs((const uint4 *)(b + 16));
                hb[k] = __ldcs((const uint4 *)(b + 32));
                qa[k] = __ldcs((const uint4 *)(b + 48 + 32 * j));
                qb[k] = __ldcs((const uint4 *)(b + 64 + 32 * j));
            }
            for (int i = 0; i < n; i++) {
                if (U.su[i] != u) continue;          /* uniform across the warp */
                const int8_t *q = hq + (size_t)i * MOE_HQ_BYTES;
                const ActQ act{q, (const float2 *)(q + RQ_MOE_INTER)};
                const float ws = wts[i];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    ItemQ5_K it;
                    it.set(h[k], ha[k], hb[k], qa[k], qb[k], j);
                    float v = it.dot(load_aq(act, li));
                    v += __shfl_xor_sync(FULL, v, 4);
                    v += __shfl_xor_sync(FULL, v, 2);
                    v += __shfl_xor_sync(FULL, v, 1);
                    if (li == 0) part[i][4 * k + sub] = ws * v;
                }
            }
        } else if (lane < MOE_DN_ROWS) {
            for (int i = 0; i < n; i++)
                if (U.su[i] == u) part[i][lane] = 0.0f;
        }
    }
    __syncthreads();
    if (threadIdx.x < MOE_DN_ROWS * T) {
        const int t = threadIdx.x / MOE_DN_ROWS, r = threadIdx.x % MOE_DN_ROWS;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < RQ_MOE_TOPK; k++) s += part[RQ_MOE_TOPK * t + k][r];
        out[(size_t)t * RQ_MOE_HIDDEN + r0 + r] = s;
    }
}

extern "C" size_t rq_moe_multi_ws_bytes(int T) { return (size_t)T * RQ_MOE_TOPK * MOE_HQ_BYTES; }

extern "C" int rq_moe_decode_multi(const rq_expert_ptrs *table, int layer, int n_experts, int T, const int *ids,
                                   const float *w, const void *xq, float *out, void *ws, cudaStream_t s) {
    if (!table || !ids || !w || !xq || !out || !ws || layer < 0 || n_experts < 1 || T < 1 || T > MOE_MT_MAXT)
        return -1;
    moe_gate_up_multi_kernel<<<dim3(RQ_MOE_INTER / MOE_GU_ROWS, T * RQ_MOE_TOPK), MOE_GU_NT, 0, s>>>(
        table, layer, n_experts, T, ids, (const int8_t *)xq, (int8_t *)ws);
    moe_down_multi_kernel<<<RQ_MOE_HIDDEN / MOE_DN_ROWS, MOE_DN_NT, 0, s>>>(table, layer, n_experts, T, ids, w,
                                                                            (const int8_t *)ws, out);
    return 0;
}


extern "C" int rq_moe_decode(const rq_expert_ptrs *table, int layer, int n_experts, const int *ids, const float *w,
                             const void *xq, float *out, int accumulate, void *ws, cudaStream_t s) {
    if (!table || !ids || !w || !xq || !out || !ws || layer < 0 || n_experts < 1) return -1;
    moe_gate_up_kernel<<<dim3(RQ_MOE_INTER / MOE_GU_ROWS, RQ_MOE_TOPK), MOE_GU_NT, 0, s>>>(
        table, layer, n_experts, ids, (const int8_t *)xq, (int8_t *)ws);
    moe_down_kernel<<<RQ_MOE_HIDDEN / MOE_DN_ROWS, MOE_DN_NT, 0, s>>>(table, layer, n_experts, ids, w,
                                                                      (const int8_t *)ws, out, accumulate);
    return 0;
}
