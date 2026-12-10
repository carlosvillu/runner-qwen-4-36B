/*
 * cpu_moe.c — routed-expert FFN on the CPU for Qwen4-35B-A3B (see cpu_moe.h).
 *
 * Target: Ryzen 7 7800X3D (Zen 4, AVX-512 F/BW/VL/VNNI/VBMI), gcc-12
 * -O3 -march=znver4.
 *
 * Kernel design (one Q4_K/Q5_K block = 256 weights, 8 sub-blocks of 32):
 *   qs[0..63]   : low nibbles = sub-blocks 0 | 2, high nibbles = 1 | 3
 *   qs[64..127] : low nibbles = sub-blocks 4 | 6, high nibbles = 5 | 7
 * The activation block (Q8K) stores its sub-blocks in the order
 * 0,2,1,3,4,6,5,7, so each of the 4 nibble vectors (64 x u8) multiplies one
 * contiguous 64-byte activation vector (64 x s8):
 *   p   = vpmaddubsw(nibbles, act)                 64 -> 32 x s16 (no sat.)
 *   acc = vpdpwssd(acc, p, scale16)                32 -> 16 x s32, sub-block
 *                                                  scale applied per word
 * The 6-bit scales/mins are decoded with a few xmm ops and expanded to the
 * per-word scale vectors with vpermb. The min term
 *   -dmin * sum_j m_j * sum_{i in j} a_i
 * uses the per-sub-block activation sums (precomputed, scaled by d_a) and is
 * folded into the same fp32 accumulator with a masked FMA, so each output
 * needs a single horizontal reduction.
 */
#define _GNU_SOURCE
#include "cpu_moe.h"

#include <errno.h>
#include <immintrin.h>
#include <limits.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "model.h"
#include "rq_format.h"

#define H     QW_HIDDEN        /* 2048 */
#define FF    QW_MOE_INTER     /* 512  */
#define NB_GU (H / QK_K)       /* 8 blocks per gate_up row */
#define NB_DN (FF / QK_K)      /* 2 blocks per down row    */
#define BS4   ((int)sizeof(block_q4_K))   /* 144 */
#define BS5   ((int)sizeof(block_q5_K))   /* 176 */
#define ROW_GU (NB_GU * BS4)   /* 1152 bytes */
#define ROW_DN (NB_DN * BS5)   /* 352 bytes  */
#define Q8K_H  CPU_MOE_Q8K_BYTES(H)
#define Q8K_FF CPU_MOE_Q8K_BYTES(FF)

#define ALWAYS_INLINE static inline __attribute__((always_inline))
#define CACHE_ALIGN _Alignas(64)

_Static_assert(H % QK_K == 0 && FF % QK_K == 0, "dims");

/* ===================================================================== */
/*                        activation quantization                         */
/* ===================================================================== */

/* sub-block j of a 256-block is stored at slot q8k_slot[j] (self-inverse) */
static const int q8k_slot[8] = {0, 2, 1, 3, 4, 6, 5, 7};

ALWAYS_INLINE float *q8k_d(uint8_t *base, int K) { return (float *)(base + K); }
ALWAYS_INLINE float *q8k_bsf(uint8_t *base, int K) { return (float *)(base + K) + K / QK_K; }

/* quantize block b (256 floats at x) of a K-vector into base */
static inline void q8k_quant_block(const float *x, uint8_t *base, int K, int b) {
    __m512 v[16];
    __m512 amax = _mm512_setzero_ps();
    for (int i = 0; i < 16; i++) {
        v[i] = _mm512_loadu_ps(x + 16 * i);
        amax = _mm512_max_ps(amax, _mm512_abs_ps(v[i]));
    }
    const float am = _mm512_reduce_max_ps(amax);
    const float d = am / 127.0f;
    const float id = am > 0.0f ? 127.0f / am : 0.0f;
    const __m512 idv = _mm512_set1_ps(id);
    int8_t *qs = (int8_t *)base + b * QK_K;
    float *bsf = q8k_bsf(base, K) + b * 8;
    q8k_d(base, K)[b] = d;
    for (int j = 0; j < 8; j++) {
        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v[2 * j], idv));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v[2 * j + 1], idv));
        /* |q| <= 127 by construction; clamp anyway (rounding / NaN safety) */
        q0 = _mm512_max_epi32(_mm512_min_epi32(q0, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
        q1 = _mm512_max_epi32(_mm512_min_epi32(q1, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
        int8_t *dst = qs + 32 * q8k_slot[j];
        _mm_storeu_si128((__m128i *)dst, _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(dst + 16), _mm512_cvtepi32_epi8(q1));
        bsf[j] = d * (float)_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
    }
}

void cpu_moe_quantize_q8k(const float *x, void *dst, int K) {
    for (int b = 0; b < K / QK_K; b++) q8k_quant_block(x + b * QK_K, (uint8_t *)dst, K, b);
}

void cpu_moe_dequantize_q8k(const void *src, float *x, int K) {
    const int8_t *qs = (const int8_t *)src;
    const float *d = (const float *)((const uint8_t *)src + K);
    for (int b = 0; b < K / QK_K; b++)
        for (int j = 0; j < 8; j++)
            for (int i = 0; i < 32; i++)
                x[b * QK_K + 32 * j + i] = d[b] * (float)qs[b * QK_K + 32 * q8k_slot[j] + i];
}

/* ---------------------------------------------------------- vector silu */
ALWAYS_INLINE __m512 exp512(__m512 x) {
    /* exp(x) = 2^n * e^r, |r| <= ln2/2, degree-6 Taylor (rel err ~2e-7) */
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.5f)), _mm512_set1_ps(-88.5f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-06f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

/* dst[i] = silu(g[i]) * u[i], n % 16 == 0 */
static inline void silu_mul(const float *g, const float *u, float *dst, int n) {
    for (int i = 0; i < n; i += 16) {
        const __m512 gv = _mm512_loadu_ps(g + i);
        const __m512 e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), gv));
        const __m512 s = _mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(s, _mm512_loadu_ps(u + i)));
    }
}

/* ===================================================================== */
/*                            dot-product kernels                          */
/* ===================================================================== */

/* bytes [sc0..sc7, m0..m7] from the 16-byte block header {d,dmin,scales[12]} */
ALWAYS_INLINE __m128i kq_scales(__m128i h) {
    /* a = bytes 4..7, b = 8..11, c = 12..15 of the header
     * sc[0..3] = a & 63            sc[4..7] = (c & 15) | ((a >> 2) & 0x30)
     * m [0..3] = b & 63            m [4..7] = (c >> 4) | ((b >> 2) & 0x30) */
    const __m128i sh1 = _mm_setr_epi8(4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i sh2 = _mm_setr_epi8(-1, -1, -1, -1, 4, 5, 6, 7, -1, -1, -1, -1, 8, 9, 10, 11);
    __m128i v1 = _mm_shuffle_epi8(h, sh1);
    v1 = _mm_srlv_epi32(v1, _mm_setr_epi32(0, 0, 0, 4));
    v1 = _mm_and_si128(v1, _mm_setr_epi32(0x3f3f3f3f, 0x0f0f0f0f, 0x3f3f3f3f, 0x0f0f0f0f));
    __m128i v2 = _mm_srli_epi32(_mm_shuffle_epi8(h, sh2), 2);
    /* v1 | (v2 & 0x30) */
    return _mm_ternarylogic_epi32(v1, v2, _mm_set1_epi32(0x30303030), 0xF8);
}

/* word vector: words 0..15 = scale[jlo], words 16..31 = scale[jhi] */
ALWAYS_INLINE __m512i kq_scale_vec(__m512i scz, int jlo, int jhi) {
    const __m512i idx = _mm512_mask_blend_epi16(0xFFFF0000u, _mm512_set1_epi16((short)jlo),
                                                _mm512_set1_epi16((short)jhi));
    return _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, idx, scz);
}

/*
 * Tile kernel: y[r*C + c] = dot(rows[r], xq[c]) for r < R, c < C.
 * Q5: 0 = Q4_K, 1 = Q5_K. nb = blocks per row, K = nb*256 (layout of xq).
 * All of Q5, R, C, nb, K are compile-time constants after inlining.
 */
ALWAYS_INLINE void kq_tile(const int Q5, const int R, const int C,
                           const uint8_t *const *rows, const int nb,
                           const uint8_t *const *xq, const int K, float *y) {
    const int BS = Q5 ? BS5 : BS4;
    const int QS = Q5 ? 48 : 16;
    __m512 acc[4][8];
#pragma GCC unroll 8
    for (int r = 0; r < R; r++)
#pragma GCC unroll 8
        for (int c = 0; c < C; c++) acc[r][c] = _mm512_setzero_ps();

    const __m512i m4 = _mm512_set1_epi8(0x0F);
    const __m512i c16 = _mm512_set1_epi8(0x10);

#pragma GCC unroll 1
    for (int b = 0; b < nb; b++) {
#pragma GCC unroll 8
        for (int r = 0; r < R; r++) {
            const uint8_t *blk = rows[r] + (size_t)b * BS;
            const __m128i hdr = _mm_loadu_si128((const __m128i *)blk);
            const __m128i sc = kq_scales(hdr);
            const __m512i scz = _mm512_castsi128_si512(sc);
            const __m512i S0 = kq_scale_vec(scz, 0, 2);
            const __m512i S1 = kq_scale_vec(scz, 1, 3);
            const __m512i S2 = kq_scale_vec(scz, 4, 6);
            const __m512i S3 = kq_scale_vec(scz, 5, 7);
            const __m128 dd = _mm_cvtph_ps(hdr);              /* d, dmin */
            const __m512 dw = _mm512_broadcastss_ps(dd);
            const __m512 dmin = _mm512_broadcastss_ps(_mm_movehdup_ps(dd));
            /* mins as float (lanes 8..15 are 0) times dmin */
            const __m512 mf = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_srli_si128(sc, 8))), dmin);

            const __m512i q0 = _mm512_loadu_si512((const void *)(blk + QS));
            const __m512i q1 = _mm512_loadu_si512((const void *)(blk + QS + 64));
            __m512i l0 = _mm512_and_si512(q0, m4);
            __m512i h0 = _mm512_and_si512(_mm512_srli_epi16(q0, 4), m4);
            __m512i l1 = _mm512_and_si512(q1, m4);
            __m512i h1 = _mm512_and_si512(_mm512_srli_epi16(q1, 4), m4);
            if (Q5) {
                const __m512i qh = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(blk + 16)));
                const __m512i M0 = _mm512_mask_blend_epi8(0xFFFFFFFF00000000ull, _mm512_set1_epi8(0x01), _mm512_set1_epi8(0x04));
                const __m512i M1 = _mm512_mask_blend_epi8(0xFFFFFFFF00000000ull, _mm512_set1_epi8(0x02), _mm512_set1_epi8(0x08));
                const __m512i M2 = _mm512_mask_blend_epi8(0xFFFFFFFF00000000ull, _mm512_set1_epi8(0x10), _mm512_set1_epi8(0x40));
                const __m512i M3 = _mm512_mask_blend_epi8(0xFFFFFFFF00000000ull, _mm512_set1_epi8(0x20), _mm512_set1_epi8((char)0x80));
                l0 = _mm512_mask_add_epi8(l0, _mm512_test_epi8_mask(qh, M0), l0, c16);
                h0 = _mm512_mask_add_epi8(h0, _mm512_test_epi8_mask(qh, M1), h0, c16);
                l1 = _mm512_mask_add_epi8(l1, _mm512_test_epi8_mask(qh, M2), l1, c16);
                h1 = _mm512_mask_add_epi8(h1, _mm512_test_epi8_mask(qh, M3), h1, c16);
            }
#pragma GCC unroll 8
            for (int c = 0; c < C; c++) {
                const int8_t *a = (const int8_t *)xq[c] + b * QK_K;
                const float *xd = (const float *)(xq[c] + K);
                const float *bsf = xd + K / QK_K + b * 8;
                const __m512i p0 = _mm512_maddubs_epi16(l0, _mm512_loadu_si512((const void *)(a)));
                const __m512i p1 = _mm512_maddubs_epi16(h0, _mm512_loadu_si512((const void *)(a + 64)));
                const __m512i p2 = _mm512_maddubs_epi16(l1, _mm512_loadu_si512((const void *)(a + 128)));
                const __m512i p3 = _mm512_maddubs_epi16(h1, _mm512_loadu_si512((const void *)(a + 192)));
                __m512i is = _mm512_madd_epi16(p0, S0);
                is = _mm512_dpwssd_epi32(is, p1, S1);
                is = _mm512_dpwssd_epi32(is, p2, S2);
                is = _mm512_dpwssd_epi32(is, p3, S3);
                const __m512 s = _mm512_mul_ps(dw, _mm512_set1_ps(xd[b]));
                acc[r][c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(is), s, acc[r][c]);
                acc[r][c] = _mm512_mask3_fnmadd_ps(mf, _mm512_maskz_loadu_ps(0xFF, bsf), acc[r][c], 0x00FF);
            }
        }
    }
#pragma GCC unroll 8
    for (int r = 0; r < R; r++)
#pragma GCC unroll 8
        for (int c = 0; c < C; c++) y[r * C + c] = _mm512_reduce_add_ps(acc[r][c]);
}

/* ---------------------------------------------- 256-bit (ymm) variant */
ALWAYS_INLINE void kq_tile_ymm(const int Q5, const int R,
                               const uint8_t *const *rows, const int nb,
                               const uint8_t *xq, const int K, float *y) {
    const int BS = Q5 ? BS5 : BS4;
    const int QS = Q5 ? 48 : 16;
    __m256 acc[4];
#pragma GCC unroll 8
    for (int r = 0; r < R; r++) acc[r] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i c16 = _mm256_set1_epi8(0x10);
    const float *xd = (const float *)(xq + K);
#pragma GCC unroll 1
    for (int b = 0; b < nb; b++) {
        const int8_t *a = (const int8_t *)xq + b * QK_K;
        const float *bsf = xd + K / QK_K + b * 8;
#pragma GCC unroll 8
        for (int r = 0; r < R; r++) {
            const uint8_t *blk = rows[r] + (size_t)b * BS;
            const __m128i hdr = _mm_loadu_si128((const __m128i *)blk);
            const __m128i sc = kq_scales(hdr);
            const __m256i scy = _mm256_broadcastsi128_si256(sc);
            const __m128 dd = _mm_cvtph_ps(hdr);
            const __m256 dw = _mm256_broadcastss_ps(dd);
            const __m256 dmin = _mm256_broadcastss_ps(_mm_movehdup_ps(dd));
            const __m256 mf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(sc, 8))), dmin);
            __m256i qh = _mm256_setzero_si256();
            if (Q5) qh = _mm256_loadu_si256((const __m256i *)(blk + 16));
            __m256i is = _mm256_setzero_si256();
#pragma GCC unroll 4
            for (int ch = 0; ch < 4; ch++) {
                const __m256i q = _mm256_loadu_si256((const __m256i *)(blk + QS + 32 * ch));
                __m256i lo = _mm256_and_si256(q, m4);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                if (Q5) {
                    lo = _mm256_mask_add_epi8(lo, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(1 << (2 * ch)))), lo, c16);
                    hi = _mm256_mask_add_epi8(hi, _mm256_test_epi8_mask(qh, _mm256_set1_epi8((char)(2 << (2 * ch)))), hi, c16);
                }
                const int jl = 2 * ch, jh = 2 * ch + 1;
                const __m256i Sl = _mm256_shuffle_epi8(scy, _mm256_set1_epi16((short)(0x8000 | jl)));
                const __m256i Sh = _mm256_shuffle_epi8(scy, _mm256_set1_epi16((short)(0x8000 | jh)));
                const __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(a + 32 * q8k_slot[jl])));
                const __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(a + 32 * q8k_slot[jh])));
                is = _mm256_dpwssd_epi32(is, pl, Sl);
                is = _mm256_dpwssd_epi32(is, ph, Sh);
            }
            const __m256 s = _mm256_mul_ps(dw, _mm256_set1_ps(xd[b]));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is), s, acc[r]);
            acc[r] = _mm256_fnmadd_ps(mf, _mm256_loadu_ps(bsf), acc[r]);
        }
    }
#pragma GCC unroll 8
    for (int r = 0; r < R; r++) {
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[r]), _mm256_extractf128_ps(acc[r], 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        v = _mm_add_ss(v, _mm_movehdup_ps(v));
        y[r] = _mm_cvtss_f32(v);
    }
}

static int g_ymm = 0;
void cpu_moe_set_ymm(int on) { g_ymm = on ? 1 : 0; }

/* decode kernels: 4 rows x 1 activation vector */
static __attribute__((noinline)) void k_gu4(const uint8_t *const *rows, const uint8_t *xq, float *y) {
    kq_tile(0, 4, 1, rows, NB_GU, &xq, H, y);
}
static __attribute__((noinline)) void k_dn4(const uint8_t *const *rows, const uint8_t *xq, float *y) {
    kq_tile(1, 4, 1, rows, NB_DN, &xq, FF, y);
}
static __attribute__((noinline)) void k_gu4_ymm(const uint8_t *const *rows, const uint8_t *xq, float *y) {
    kq_tile_ymm(0, 4, rows, NB_GU, xq, H, y);
}
static __attribute__((noinline)) void k_dn4_ymm(const uint8_t *const *rows, const uint8_t *xq, float *y) {
    kq_tile_ymm(1, 4, rows, NB_DN, xq, FF, y);
}

/* generic (test) entry: rows of nb blocks, R in {1,4}, C in 1..8 */
#define KQ_CASE(Q, R, C) kq_tile(Q, R, C, rows, nb, xq, nb * QK_K, y); return
static void kq_generic(int q5, int R, int C, const uint8_t *const *rows, int nb,
                       const uint8_t *const *xq, float *y) {
    if (R == 4 && C == 1) { if (q5) { KQ_CASE(1, 4, 1); } else { KQ_CASE(0, 4, 1); } }
    if (q5) {
        switch (C) {
        case 1: KQ_CASE(1, 1, 1); case 2: KQ_CASE(1, 1, 2); case 3: KQ_CASE(1, 1, 3);
        case 4: KQ_CASE(1, 1, 4); case 5: KQ_CASE(1, 1, 5); case 6: KQ_CASE(1, 1, 6);
        case 7: KQ_CASE(1, 1, 7); default: KQ_CASE(1, 1, 8);
        }
    } else {
        switch (C) {
        case 1: KQ_CASE(0, 1, 1); case 2: KQ_CASE(0, 1, 2); case 3: KQ_CASE(0, 1, 3);
        case 4: KQ_CASE(0, 1, 4); case 5: KQ_CASE(0, 1, 5); case 6: KQ_CASE(0, 1, 6);
        case 7: KQ_CASE(0, 1, 7); default: KQ_CASE(0, 1, 8);
        }
    }
}

/* batch kernels with the layer's fixed K: 1 row x C (1..8) columns */
#define KB_CASE(Q, NB, C) kq_tile(Q, 1, C, &row, NB, xq, (NB) * QK_K, y); return
static __attribute__((noinline)) void k_gu_cols(const uint8_t *row, const uint8_t *const *xq, int C, float *y) {
    switch (C) {
    case 1: KB_CASE(0, NB_GU, 1); case 2: KB_CASE(0, NB_GU, 2); case 3: KB_CASE(0, NB_GU, 3);
    case 4: KB_CASE(0, NB_GU, 4); case 5: KB_CASE(0, NB_GU, 5); case 6: KB_CASE(0, NB_GU, 6);
    case 7: KB_CASE(0, NB_GU, 7); default: KB_CASE(0, NB_GU, 8);
    }
}
static __attribute__((noinline)) void k_dn_cols(const uint8_t *row, const uint8_t *const *xq, int C, float *y) {
    switch (C) {
    case 1: KB_CASE(1, NB_DN, 1); case 2: KB_CASE(1, NB_DN, 2); case 3: KB_CASE(1, NB_DN, 3);
    case 4: KB_CASE(1, NB_DN, 4); case 5: KB_CASE(1, NB_DN, 5); case 6: KB_CASE(1, NB_DN, 6);
    case 7: KB_CASE(1, NB_DN, 7); default: KB_CASE(1, NB_DN, 8);
    }
}

void cpu_moe_matvec(int is_q5, const void *W, int rows, int K, const void *xq, float *y) {
    const int nb = K / QK_K;
    const size_t rb = (size_t)nb * (is_q5 ? BS5 : BS4);
    const uint8_t *w = (const uint8_t *)W;
    const uint8_t *xp = (const uint8_t *)xq;
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t *rp[4] = {w + r * rb, w + (r + 1) * rb, w + (r + 2) * rb, w + (r + 3) * rb};
        if (g_ymm && nb == NB_GU && !is_q5) { k_gu4_ymm(rp, xp, y + r); continue; }
        if (g_ymm && nb == NB_DN && is_q5) { k_dn4_ymm(rp, xp, y + r); continue; }
        kq_generic(is_q5, 4, 1, rp, nb, &xp, y + r);
    }
    for (; r < rows; r++) {
        const uint8_t *rp[1] = {w + r * rb};
        kq_generic(is_q5, 1, 1, rp, nb, &xp, y + r);
    }
}

void cpu_moe_matmul(int is_q5, const void *W, int rows, int K, const void *const *xq, int ncols, float *y) {
    const int nb = K / QK_K;
    const size_t rb = (size_t)nb * (is_q5 ? BS5 : BS4);
    for (int r = 0; r < rows; r++) {
        const uint8_t *rp[1] = {(const uint8_t *)W + r * rb};
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int C = ncols - c0 < 8 ? ncols - c0 : 8;
            float t[8];
            kq_generic(is_q5, 1, C, rp, nb, (const uint8_t *const *)xq + c0, t);
            for (int c = 0; c < C; c++) y[(size_t)(c0 + c) * rows + r] = t[c];
        }
    }
}

/* ===================================================================== */
/*                               thread pool                               */
/* ===================================================================== */

typedef void (*job_fn)(int tid);

typedef struct { CACHE_ALIGN int v; } padded_int;

static struct {
    int nthreads;
    int started;
    pthread_t th[CPU_MOE_MAX_THREADS];
    CACHE_ALIGN atomic_uint gen;          /* job generation (futex word) */
    CACHE_ALIGN atomic_int sleepers;
    CACHE_ALIGN atomic_int done;
    CACHE_ALIGN atomic_int bar_count;
    CACHE_ALIGN atomic_int bar_sense;
    CACHE_ALIGN job_fn fn;
    int quit;
    unsigned gen0;
    long spin_ns;
    padded_int lsense[CPU_MOE_MAX_THREADS];
} P = {.spin_ns = 20000000L};

static inline long now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000L + ts.tv_nsec;
}

static void futex_wait(atomic_uint *addr, unsigned val) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}
static void futex_wake_all(atomic_uint *addr) {
    syscall(SYS_futex, (unsigned *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

static void barrier(int tid) {
    const int s = !P.lsense[tid].v;
    P.lsense[tid].v = s;
    if (atomic_fetch_add_explicit(&P.bar_count, 1, memory_order_acq_rel) == P.nthreads - 1) {
        atomic_store_explicit(&P.bar_count, 0, memory_order_relaxed);
        atomic_store_explicit(&P.bar_sense, s, memory_order_release);
    } else {
        while (atomic_load_explicit(&P.bar_sense, memory_order_acquire) != s) _mm_pause();
    }
}

int cpu_moe_pin_current_thread(int cpu) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    return pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
}

static unsigned g_flags;

static void *worker_main(void *arg) {
    const int tid = (int)(intptr_t)arg;
    if (!(g_flags & CPU_MOE_NO_PIN)) cpu_moe_pin_current_thread(tid);
    unsigned my = P.gen0;   /* generation at pool creation (not the current one:
                               a job may already have been posted) */
    for (;;) {
        unsigned g;
        long t0 = 0;
        int it = 0;
        while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == my) {
            _mm_pause();
            if ((++it & 255) == 0) {
                const long t = now_ns();
                if (!t0) t0 = t;
                else if (t - t0 > P.spin_ns) {
                    atomic_fetch_add(&P.sleepers, 1);
                    while ((g = atomic_load(&P.gen)) == my) futex_wait(&P.gen, my);
                    atomic_fetch_sub(&P.sleepers, 1);
                    break;
                }
            }
        }
        my = g;
        if (P.quit) break;
        P.fn(tid);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
    return NULL;
}

/* run fn on all threads (caller = tid 0), return when all are done */
static void pool_run(job_fn fn) {
    P.fn = fn;
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    atomic_fetch_add(&P.gen, 1);                       /* seq_cst: Dekker with sleepers */
    if (atomic_load(&P.sleepers) > 0) futex_wake_all(&P.gen);
    fn(0);
    while (atomic_load_explicit(&P.done, memory_order_acquire) != P.nthreads - 1) _mm_pause();
}

static void ping_job(int tid) { (void)tid; }
void cpu_moe_ping(void) { if (P.started) pool_run(ping_job); }

void cpu_moe_set_spin_us(int us) { P.spin_ns = (long)us * 1000L; }
int cpu_moe_n_threads(void) { return P.nthreads; }

void cpu_moe_shutdown(void) {
    if (!P.started) return;
    P.quit = 1;
    atomic_fetch_add(&P.gen, 1);
    futex_wake_all(&P.gen);
    for (int i = 1; i < P.nthreads; i++) pthread_join(P.th[i], NULL);
    P.quit = 0;
    P.started = 0;
    P.nthreads = 0;
}

int cpu_moe_init_ex(int n_threads, unsigned flags) {
    if (n_threads < 1 || n_threads > CPU_MOE_MAX_THREADS) return -1;
    cpu_moe_shutdown();
    g_flags = flags;
    P.nthreads = n_threads;
    atomic_store(&P.bar_count, 0);
    atomic_store(&P.bar_sense, 0);
    for (int i = 0; i < CPU_MOE_MAX_THREADS; i++) P.lsense[i].v = 0;
    P.gen0 = atomic_load(&P.gen);
    if (!(flags & (CPU_MOE_NO_PIN | CPU_MOE_NO_PIN_CALLER))) cpu_moe_pin_current_thread(0);
    for (int i = 1; i < n_threads; i++) {
        if (pthread_create(&P.th[i], NULL, worker_main, (void *)(intptr_t)i) != 0) {
            P.nthreads = i;
            cpu_moe_shutdown();
            return -1;
        }
    }
    P.started = 1;
    return 0;
}

int cpu_moe_init(int n_threads) { return cpu_moe_init_ex(n_threads, 0); }

/* ===================================================================== */
/*                                 decode                                  */
/* ===================================================================== */

static struct {
    const uint8_t *gu[CPU_MOE_MAX_DECODE];
    const uint8_t *dn[CPU_MOE_MAX_DECODE];
    float w[CPU_MOE_MAX_DECODE];
    int n;
    float *out;
    CACHE_ALIGN uint8_t xq[Q8K_H];
    CACHE_ALIGN float g[CPU_MOE_MAX_DECODE][FF];
    CACHE_ALIGN float u[CPU_MOE_MAX_DECODE][FF];
    CACHE_ALIGN float act[CPU_MOE_MAX_THREADS][QK_K];
    CACHE_ALIGN uint8_t aq[CPU_MOE_MAX_DECODE][Q8K_FF];
    CACHE_ALIGN atomic_int cnt[CPU_MOE_MAX_DECODE][2];
} D;

/* `rows` rows of block h (256 rows) of expert e are done; quantize if last */
static inline void dec_flush(int tid, int e, int h, int rows) {
    if (rows <= 0) return;
    if (atomic_fetch_add_explicit(&D.cnt[e][h], rows, memory_order_acq_rel) + rows == QK_K) {
        atomic_store_explicit(&D.cnt[e][h], 0, memory_order_relaxed);
        float *a = D.act[tid];
        silu_mul(D.g[e] + h * QK_K, D.u[e] + h * QK_K, a, QK_K);
        q8k_quant_block(a, D.aq[e], FF, h);
    }
}

static void dec_job(int tid) {
    const int T = P.nthreads, n = D.n;
    const int ymm = g_ymm;
    /* ---- phase 1: gate/up row pairs (unit = 2 pairs = 4 rows) */
    const int units = n * FF / 2;
    const int u0 = (int)((long)units * tid / T), u1 = (int)((long)units * (tid + 1) / T);
    int ce = -1, ch = -1, crow = 0;
    for (int u = u0; u < u1; u++) {
        const int p = 2 * u, e = p / FF, r = p % FF, h = r / QK_K;
        if (e != ce || h != ch) { dec_flush(tid, ce, ch, crow); ce = e; ch = h; crow = 0; }
        const uint8_t *base = D.gu[e];
        const uint8_t *rp[4] = {base + (size_t)r * ROW_GU, base + (size_t)(r + 1) * ROW_GU,
                                base + (size_t)(FF + r) * ROW_GU, base + (size_t)(FF + r + 1) * ROW_GU};
        float y[4];
        if (ymm) k_gu4_ymm(rp, D.xq, y); else k_gu4(rp, D.xq, y);
        D.g[e][r] = y[0]; D.g[e][r + 1] = y[1];
        D.u[e][r] = y[2]; D.u[e][r + 1] = y[3];
        crow += 2;
    }
    dec_flush(tid, ce, ch, crow);
    barrier(tid);
    /* ---- phase 2: down rows, thread owns output rows [r0, r1) */
    const int g4 = H / 4;
    const int r0 = 4 * (int)((long)g4 * tid / T), r1 = 4 * (int)((long)g4 * (tid + 1) / T);
    float *out = D.out;
    for (int e = 0; e < n; e++) {
        const uint8_t *base = D.dn[e];
        const float w = D.w[e];
        for (int r = r0; r < r1; r += 4) {
            const uint8_t *rp[4] = {base + (size_t)r * ROW_DN, base + (size_t)(r + 1) * ROW_DN,
                                    base + (size_t)(r + 2) * ROW_DN, base + (size_t)(r + 3) * ROW_DN};
            float y[4];
            if (ymm) k_dn4_ymm(rp, D.aq[e], y); else k_dn4(rp, D.aq[e], y);
            const __m128 yv = _mm_mul_ps(_mm_loadu_ps(y), _mm_set1_ps(w));
            if (e == 0) _mm_storeu_ps(out + r, yv);
            else _mm_storeu_ps(out + r, _mm_add_ps(_mm_loadu_ps(out + r), yv));
        }
    }
}

void cpu_moe_run_decode(const void *const *gate_up_ptrs, const void *const *down_ptrs,
                        const float *weights, int n, const float *x, float *out) {
    if (n <= 0 || !P.started) {
        if (n > 0) { /* pool not initialised: run single threaded */
            cpu_moe_init_ex(1, CPU_MOE_NO_PIN);
        } else {
            memset(out, 0, H * sizeof(float));
            return;
        }
    }
    if (n > CPU_MOE_MAX_DECODE) n = CPU_MOE_MAX_DECODE;
    for (int i = 0; i < n; i++) {
        D.gu[i] = (const uint8_t *)gate_up_ptrs[i];
        D.dn[i] = (const uint8_t *)down_ptrs[i];
        D.w[i] = weights[i];
    }
    D.n = n;
    D.out = out;
    cpu_moe_quantize_q8k(x, D.xq, H);
    pool_run(dec_job);
}

/* ===================================================================== */
/*                                  batch                                  */
/* ===================================================================== */

#define B_PAIRS_TILE 32                 /* gate/up row pairs per phase-1 unit */
#define B_UNITS_PER_EXPERT (FF / B_PAIRS_TILE)
#define B_ROWS_TILE  32                 /* down rows per phase-2 unit        */

static struct {
    int cap_tok, cap_asg, cap_exp;
    uint8_t *xq;      /* [cap_tok][Q8K_H]   */
    float *g, *u;     /* [cap_asg][FF]      */
    uint8_t *aq;      /* [cap_asg][Q8K_FF]  */
    float *act;       /* [nthreads max][QK_K] */
    atomic_int *cnt;  /* [cap_exp][2]       */
    int *elist;       /* [cap_exp] non-empty experts */
    /* job */
    const uint8_t *const *gu, *const *dn;
    const int32_t *off, *tok;
    const float *tw, *x;
    float *out;
    int n_tok, n_live;
    CACHE_ALIGN atomic_int next1;
    CACHE_ALIGN atomic_int next2;
} B;

static void *xaligned(size_t n) {
    void *p = NULL;
    n = (n + 63) & ~(size_t)63;
    if (posix_memalign(&p, 64, n ? n : 64)) return NULL;
    return p;
}

static int batch_reserve(int ntok, int nasg, int nexp) {
    if (ntok > B.cap_tok) {
        free(B.xq);
        B.xq = xaligned((size_t)ntok * Q8K_H);
        B.cap_tok = B.xq ? ntok : 0;
        if (!B.xq) return -1;
    }
    if (nasg > B.cap_asg) {
        free(B.g); free(B.u); free(B.aq);
        B.g = xaligned((size_t)nasg * FF * 4);
        B.u = xaligned((size_t)nasg * FF * 4);
        B.aq = xaligned((size_t)nasg * Q8K_FF);
        B.cap_asg = (B.g && B.u && B.aq) ? nasg : 0;
        if (!B.cap_asg) return -1;
    }
    if (nexp > B.cap_exp) {
        free(B.cnt); free(B.elist);
        B.cnt = xaligned((size_t)nexp * 2 * sizeof(atomic_int));
        B.elist = xaligned((size_t)nexp * sizeof(int));
        B.cap_exp = (B.cnt && B.elist) ? nexp : 0;
        if (!B.cap_exp) return -1;
        for (int i = 0; i < 2 * nexp; i++) atomic_init(&B.cnt[i], 0);
    }
    if (!B.act) {
        B.act = xaligned((size_t)CPU_MOE_MAX_THREADS * QK_K * 4);
        if (!B.act) return -1;
    }
    return 0;
}

int cpu_moe_reserve_batch(int max_tokens, int max_assign) {
    return batch_reserve(max_tokens, max_assign, 256);
}

static void bat_job(int tid) {
    const int T = P.nthreads;
    /* ---- phase 0: quantize inputs, clear outputs */
    {
        const int t0 = (int)((long)B.n_tok * tid / T), t1 = (int)((long)B.n_tok * (tid + 1) / T);
        for (int t = t0; t < t1; t++) {
            cpu_moe_quantize_q8k(B.x + (size_t)t * H, B.xq + (size_t)t * Q8K_H, H);
            memset(B.out + (size_t)t * H, 0, H * sizeof(float));
        }
    }
    barrier(tid);
    /* ---- phase 1: gate/up, dynamic units (expert, 32 row pairs) */
    const int n1 = B.n_live * B_UNITS_PER_EXPERT;
    for (;;) {
        const int unit = atomic_fetch_add_explicit(&B.next1, 1, memory_order_relaxed);
        if (unit >= n1) break;
        const int e = B.elist[unit / B_UNITS_PER_EXPERT];
        const int p0 = (unit % B_UNITS_PER_EXPERT) * B_PAIRS_TILE;
        const int a0 = B.off[e], m = B.off[e + 1] - a0;
        const uint8_t *base = B.gu[e];
        for (int c0 = 0; c0 < m; c0 += 8) {
            const int C = m - c0 < 8 ? m - c0 : 8;
            const uint8_t *xp[8];
            for (int c = 0; c < C; c++) xp[c] = B.xq + (size_t)B.tok[a0 + c0 + c] * Q8K_H;
            for (int r = p0; r < p0 + B_PAIRS_TILE; r++) {
                float yg[8], yu[8];
                k_gu_cols(base + (size_t)r * ROW_GU, xp, C, yg);
                k_gu_cols(base + (size_t)(FF + r) * ROW_GU, xp, C, yu);
                for (int c = 0; c < C; c++) {
                    const size_t a = (size_t)(a0 + c0 + c);
                    B.g[a * FF + r] = yg[c];
                    B.u[a * FF + r] = yu[c];
                }
            }
        }
        const int h = p0 / QK_K;
        atomic_int *cn = &B.cnt[2 * e + h];
        if (atomic_fetch_add_explicit(cn, B_PAIRS_TILE, memory_order_acq_rel) + B_PAIRS_TILE == QK_K) {
            atomic_store_explicit(cn, 0, memory_order_relaxed);
            float *act = B.act + (size_t)tid * QK_K;
            for (int i = 0; i < m; i++) {
                const size_t a = (size_t)(a0 + i);
                silu_mul(B.g + a * FF + h * QK_K, B.u + a * FF + h * QK_K, act, QK_K);
                q8k_quant_block(act, B.aq + a * Q8K_FF, FF, h);
            }
        }
    }
    barrier(tid);
    /* ---- phase 2: down, dynamic units of 32 output rows (all experts) */
    const int n2 = H / B_ROWS_TILE;
    for (;;) {
        const int unit = atomic_fetch_add_explicit(&B.next2, 1, memory_order_relaxed);
        if (unit >= n2) break;
        const int r0 = unit * B_ROWS_TILE;
        for (int li = 0; li < B.n_live; li++) {
            const int e = B.elist[li];
            const int a0 = B.off[e], m = B.off[e + 1] - a0;
            const uint8_t *base = B.dn[e];
            for (int c0 = 0; c0 < m; c0 += 8) {
                const int C = m - c0 < 8 ? m - c0 : 8;
                const uint8_t *xp[8];
                float *op[8];
                float wv[8];
                for (int c = 0; c < C; c++) {
                    const int a = a0 + c0 + c;
                    xp[c] = B.aq + (size_t)a * Q8K_FF;
                    op[c] = B.out + (size_t)B.tok[a] * H;
                    wv[c] = B.tw[a];
                }
                for (int r = r0; r < r0 + B_ROWS_TILE; r++) {
                    float y[8];
                    k_dn_cols(base + (size_t)r * ROW_DN, xp, C, y);
                    for (int c = 0; c < C; c++) op[c][r] += wv[c] * y[c];
                }
            }
        }
    }
}

int cpu_moe_run_batch(const void *const *gate_up_ptrs, const void *const *down_ptrs, int n_experts,
                      const int32_t *tok_off, const int32_t *tok_ids, const float *tok_w,
                      int n_tokens, const float *x, float *out) {
    if (n_tokens < 0 || n_experts < 0) return -1;
    if (n_tokens == 0) return 0;
    if (!P.started && cpu_moe_init_ex(1, CPU_MOE_NO_PIN)) return -1;
    const int n_asg = n_experts ? tok_off[n_experts] : 0;
    if (batch_reserve(n_tokens, n_asg > 0 ? n_asg : 1, n_experts > 0 ? n_experts : 1)) return -1;
    int nl = 0;
    for (int e = 0; e < n_experts; e++) {
        const int m = tok_off[e + 1] - tok_off[e];
        if (m < 0) return -1;
        if (m > 0) B.elist[nl++] = e;
    }
    for (int a = 0; a < n_asg; a++)
        if (tok_ids[a] < 0 || tok_ids[a] >= n_tokens) return -1;
    B.gu = (const uint8_t *const *)gate_up_ptrs;
    B.dn = (const uint8_t *const *)down_ptrs;
    B.off = tok_off; B.tok = tok_ids; B.tw = tok_w;
    B.x = x; B.out = out;
    B.n_tok = n_tokens; B.n_live = nl;
    atomic_store(&B.next1, 0);
    atomic_store(&B.next2, 0);
    pool_run(bat_job);
    return 0;
}
