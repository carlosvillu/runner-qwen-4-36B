/*
 * quants.c — scalar reference quantizers / dequantizers (see quants.h).
 *
 * Compile with -ffp-contract=off.  Every floating point expression below is
 * written in the exact order of the reference algorithm: do not "simplify"
 * (a*b*c is (a*b)*c, sums are strictly sequential, etc.) or the output stops
 * being bit-identical.
 */
#include "quants.h"

#include <math.h>
#include <string.h>

#define RQ_MIN(a, b) ((a) < (b) ? (a) : (b))
#define RQ_MAX(a, b) ((a) > (b) ? (a) : (b))

/* threshold under which a group is treated as all-zero */
#define GROUP_EPS 1e-15f

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* ============================================================ fp16 / bf16 */

float rq_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t r;
    if (e == 0x1f) {                    /* inf / NaN: keep payload            */
        r = sign | 0x7f800000u | (m << 13);
    } else if (e != 0) {                /* normal                             */
        r = sign | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0) {                /* +-0                                */
        r = sign;
    } else {                            /* subnormal: m * 2^-24, exact        */
        int sh = 0;
        while (!(m & 0x400u)) { m <<= 1; sh++; }
        m &= 0x3ffu;
        r = sign | ((uint32_t)(113 - sh) << 23) | (m << 13);
    }
    return u2f(r);
}

uint16_t rq_fp32_to_fp16(float f) {
    uint32_t x = f2u(f);
    uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    uint32_t ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return sign | 0x7e00u;      /* NaN                   */
    if (ax >= 0x477ff000u) return sign | 0x7c00u;     /* >= 65520 -> inf       */
    if (ax >= 0x38800000u) {                          /* normal fp16 result    */
        uint32_t r = ax - 0x38000000u;                /* rebias 127 -> 15      */
        r += 0xfffu + ((r >> 13) & 1u);               /* RNE on 13 dropped bits*/
        return sign | (uint16_t)(r >> 13);
    }
    /* subnormal (or zero) fp16 result: round(value / 2^-24) */
    uint32_t e = ax >> 23;
    if (e < 102) return sign;                         /* < 2^-25 -> 0          */
    uint32_t m = (ax & 0x7fffffu) | 0x800000u;
    uint32_t sh = 126u - e;                           /* 14..24                */
    uint32_t q = m >> sh;
    uint32_t rem = m & ((1u << sh) - 1u);
    uint32_t half = 1u << (sh - 1);
    if (rem > half || (rem == half && (q & 1u))) q++;
    return sign | (uint16_t)q;                         /* q may reach 0x400: ok */
}

void rq_fp16_to_fp32_row(const uint16_t *x, float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = rq_fp16_to_fp32(x[i]);
}
void rq_fp32_to_fp16_row(const float *x, uint16_t *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] = rq_fp32_to_fp16(x[i]);
}
int64_t rq_bf16_to_fp32_row(const uint16_t *x, float *y, int64_t n) {
    int64_t bad = 0;
    uint32_t *yu = (uint32_t *)y;
    for (int64_t i = 0; i < n; i++) {
        uint32_t h = x[i];
        bad += ((h & 0x7f80u) == 0x7f80u);
        yu[i] = h << 16;
    }
    return bad;
}

/* ================================================================ helpers */

/* round to nearest via the 1.5*2^23 magic constant (valid for |v| < 2^22) */
static inline int nearest_int(float v) {
    float t = v + 12582912.f;
    int32_t i; memcpy(&i, &t, 4);
    return (i & 0x007fffff) - 0x00400000;
}

/* symmetric quantizer used by Q6_K: L[i] in [0, 2*nmax-1], weights x^2
 * (rmse_type 1 of the reference, no importance weights)                   */
static float make_qx_quants_w2(int n, int nmax, const float *x, int8_t *L) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < GROUP_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -nmax / max;
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = RQ_MAX(-nmax, RQ_MIN(nmax - 1, l));
        L[i] = (int8_t)(l + nmax);
        float w = x[i] * x[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l = RQ_MAX(-nmax, RQ_MIN(nmax - 1, l));
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = nearest_int(iscale * x[i]);
                L[i] = (int8_t)(nmax + RQ_MAX(-nmax, RQ_MIN(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

/* asymmetric (scale + min) weighted quantizer with a grid search over the
 * inverse scale; L[i] in [0, nmax]; returns scale, *the_min = -min (>= 0)   */
static float make_qkx_quants(int n, int nmax, const float *x, const float *weights,
                             uint8_t *L, float *the_min, uint8_t *Laux,
                             float rmin, float rdelta, int nstep) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t)RQ_MAX(0, RQ_MIN(nmax, l));
        float diff = scale * L[i] + min - x[i];
        diff = diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - min));
            l = RQ_MAX(0, RQ_MIN(nmax, l));
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = diff * diff;
                float w = weights[i];
                cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

/* 6-bit scale/min packing of Q4_K / Q5_K (12 bytes for 8 pairs) */
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

static inline void put_scale_min_k4(int j, uint8_t *s, uint8_t ls, uint8_t lm) {
    if (j < 4) {
        s[j] = ls;
        s[j + 4] = lm;
    } else {
        s[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
        s[j - 4] |= (uint8_t)((ls >> 4) << 6);
        s[j - 0] |= (uint8_t)((lm >> 4) << 6);
    }
}

/* ===================================================================== Q8_0 */

void rq_quantize_row_q8_0(const float *x, block_q8_0 *y, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            const float v = x[i * QK8_0 + j];
            amax = RQ_MAX(amax, fabsf(v));
        }
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        y[i].d = rq_fp32_to_fp16(d);
        for (int j = 0; j < QK8_0; ++j) {
            const float x0 = x[i * QK8_0 + j] * id;
            y[i].qs[j] = (int8_t)roundf(x0);
        }
    }
}

void rq_dequantize_row_q8_0(const block_q8_0 *x, float *y, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = rq_fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) y[i * QK8_0 + j] = x[i].qs[j] * d;
    }
}

/* ============================================================ Q4_K / Q5_K */

/* shared first half of Q4_K / Q5_K: per-sub-block (scale, min) search, scale
 * packing, final requantization of L[] with the packed scales             */
static void qk_scale_min_block(const float *x, int nmax, float rmin, float rdelta, int nstep,
                               uint16_t *pd, uint16_t *pdmin, uint8_t *scales_out,
                               uint8_t *L) {
    uint8_t Laux[32];
    float weights[32];
    float mins[QK_K / 32];
    float scales[QK_K / 32];

    float max_scale = 0;
    float max_min = 0;
    for (int j = 0; j < QK_K / 32; ++j) {
        float sum_x2 = 0;
        for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
        float av_x = sqrtf(sum_x2 / 32);
        for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32 * j + l]);
        scales[j] = make_qkx_quants(32, nmax, x + 32 * j, weights, L + 32 * j, &mins[j], Laux,
                                    rmin, rdelta, nstep);
        float scale = scales[j];
        if (scale > max_scale) max_scale = scale;
        float min = mins[j];
        if (min > max_min) max_min = min;
    }

    float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    float inv_min   = max_min   > 0 ? 63.f / max_min   : 0.f;
    for (int j = 0; j < QK_K / 32; ++j) {
        uint8_t ls = (uint8_t)nearest_int(inv_scale * scales[j]);
        uint8_t lm = (uint8_t)nearest_int(inv_min * mins[j]);
        ls = RQ_MIN(63, ls);
        lm = RQ_MIN(63, lm);
        put_scale_min_k4(j, scales_out, ls, lm);
    }
    *pd = rq_fp32_to_fp16(max_scale / 63.f);
    *pdmin = rq_fp32_to_fp16(max_min / 63.f);

    uint8_t sc, m;
    for (int j = 0; j < QK_K / 32; ++j) {
        get_scale_min_k4(j, scales_out, &sc, &m);
        const float d = rq_fp16_to_fp32(*pd) * sc;
        if (!d) continue;
        const float dm = rq_fp16_to_fp32(*pdmin) * m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = nearest_int((x[32 * j + ii] + dm) / d);
            l = RQ_MAX(0, RQ_MIN(nmax, l));
            L[32 * j + ii] = (uint8_t)l;
        }
    }
}

void rq_quantize_row_q4_K(const float *x, block_q4_K *y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint8_t L[QK_K];
    for (int64_t i = 0; i < nb; i++) {
        qk_scale_min_block(x, 15, -1.f, 0.1f, 20, &y[i].d, &y[i].dmin, y[i].scales, L);
        uint8_t *q = y[i].qs;
        for (int j = 0; j < QK_K; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
            q += 32;
        }
        x += QK_K;
    }
}

void rq_dequantize_row_q4_K(const block_q4_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;
        const float d   = rq_fp16_to_fp32(x[i].d);
        const float min = rq_fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

void rq_quantize_row_q5_K(const float *x, block_q5_K *y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint8_t L[QK_K];
    for (int64_t i = 0; i < nb; i++) {
        qk_scale_min_block(x, 31, -0.5f, 0.1f, 15, &y[i].d, &y[i].dmin, y[i].scales, L);
        uint8_t *qh = y[i].qh;
        uint8_t *ql = y[i].qs;
        memset(qh, 0, QK_K / 8);
        uint8_t m1 = 1, m2 = 2;
        for (int n = 0; n < QK_K; n += 64) {
            for (int j = 0; j < 32; ++j) {
                int l1 = L[n + j];
                if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
                int l2 = L[n + j + 32];
                if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
                ql[j] = (uint8_t)(l1 | (l2 << 4));
            }
            m1 <<= 2; m2 <<= 2;
            ql += 32;
        }
        x += QK_K;
    }
}

void rq_dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float d   = rq_fp16_to_fp32(x[i].d);
        const float min = rq_fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc; const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc; const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
    }
}

/* ===================================================================== Q6_K */

void rq_quantize_row_q6_K(const float *x, block_q6_K *y, int64_t k) {
    const int64_t nb = k / QK_K;
    int8_t L[QK_K];
    float scales[QK_K / 16];

    for (int64_t i = 0; i < nb; i++) {
        float max_scale = 0;
        float max_abs_scale = 0;
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            const float scale = make_qx_quants_w2(16, 32, x + 16 * ib, L + 16 * ib);
            scales[ib] = scale;
            const float abs_scale = fabsf(scale);
            if (abs_scale > max_abs_scale) {
                max_abs_scale = abs_scale;
                max_scale = scale;
            }
        }
        if (max_abs_scale < GROUP_EPS) {
            memset(&y[i], 0, sizeof(block_q6_K));
            y[i].d = rq_fp32_to_fp16(0.f);
            x += QK_K;
            continue;
        }

        float iscale = -128.f / max_scale;
        y[i].d = rq_fp32_to_fp16(1 / iscale);
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            y[i].scales[ib] = (int8_t)RQ_MIN(127, nearest_int(iscale * scales[ib]));
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            float d = rq_fp16_to_fp32(y[i].d) * y[i].scales[j];
            if (!d) continue;
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int(x[16 * j + ii] / d);
                l = RQ_MAX(-32, RQ_MIN(31, l));
                L[16 * j + ii] = (int8_t)(l + 32);
            }
        }

        uint8_t *ql = y[i].ql;
        uint8_t *qh = y[i].qh;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = L[j + l + 0] & 0xF;
                const uint8_t q2 = L[j + l + 32] & 0xF;
                const uint8_t q3 = L[j + l + 64] & 0xF;
                const uint8_t q4 = L[j + l + 96] & 0xF;
                ql[l + 0] = (uint8_t)(q1 | (q3 << 4));
                ql[l + 32] = (uint8_t)(q2 | (q4 << 4));
                qh[l] = (uint8_t)((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) |
                                  ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
            }
            ql += 64;
            qh += 32;
        }
        x += QK_K;
    }
}

void rq_dequantize_row_q6_K(const block_q6_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = rq_fp16_to_fp32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t *sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/* ================================================================== generic */

const char *rq_type_name(uint32_t t) {
    switch (t) {
    case RQ_F32: return "F32";
    case RQ_F16: return "F16";
    case RQ_BF16: return "BF16";
    case RQ_Q8_0: return "Q8_0";
    case RQ_Q4_K: return "Q4_K";
    case RQ_Q5_K: return "Q5_K";
    case RQ_Q6_K: return "Q6_K";
    case RQ_I64: return "I64";
    default: return "?";
    }
}

size_t rq_row_size(uint32_t t, int64_t n) {
    uint64_t be = rq_type_block_elems(t), bb = rq_type_block_bytes(t);
    if (bb == 0 || n < 0 || (uint64_t)n % be) return 0;
    return (size_t)((uint64_t)n / be * bb);
}

int rq_quantize_row(uint32_t t, const float *x, void *y, int64_t k) {
    if (rq_row_size(t, k) == 0 && k != 0) return -1;
    switch (t) {
    case RQ_Q8_0: rq_quantize_row_q8_0(x, (block_q8_0 *)y, k); return 0;
    case RQ_Q4_K: rq_quantize_row_q4_K(x, (block_q4_K *)y, k); return 0;
    case RQ_Q5_K: rq_quantize_row_q5_K(x, (block_q5_K *)y, k); return 0;
    case RQ_Q6_K: rq_quantize_row_q6_K(x, (block_q6_K *)y, k); return 0;
    case RQ_F32: memcpy(y, x, (size_t)k * 4); return 0;
    case RQ_F16: rq_fp32_to_fp16_row(x, (uint16_t *)y, k); return 0;
    case RQ_BF16: /* truncation-free only for bf16-representable input */ {
        uint16_t *o = (uint16_t *)y;
        for (int64_t i = 0; i < k; i++) {
            uint32_t u = f2u(x[i]);
            if ((u & 0x7fffffffu) > 0x7f800000u) { o[i] = (uint16_t)((u >> 16) | 0x40u); continue; }
            u += 0x7fffu + ((u >> 16) & 1u);
            o[i] = (uint16_t)(u >> 16);
        }
        return 0;
    }
    default: return -1;
    }
}

int rq_dequantize_row(uint32_t t, const void *x, float *y, int64_t k) {
    if (rq_row_size(t, k) == 0 && k != 0) return -1;
    switch (t) {
    case RQ_Q8_0: rq_dequantize_row_q8_0((const block_q8_0 *)x, y, k); return 0;
    case RQ_Q4_K: rq_dequantize_row_q4_K((const block_q4_K *)x, y, k); return 0;
    case RQ_Q5_K: rq_dequantize_row_q5_K((const block_q5_K *)x, y, k); return 0;
    case RQ_Q6_K: rq_dequantize_row_q6_K((const block_q6_K *)x, y, k); return 0;
    case RQ_F32: memcpy(y, x, (size_t)k * 4); return 0;
    case RQ_F16: rq_fp16_to_fp32_row((const uint16_t *)x, y, k); return 0;
    case RQ_BF16: {
        const uint16_t *h = (const uint16_t *)x;
        for (int64_t i = 0; i < k; i++) y[i] = rq_bf16_to_fp32(h[i]);
        return 0;
    }
    default: return -1;
    }
}
