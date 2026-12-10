/*
 * test_quants.c — self-contained checks of src/quants.c (no ggml):
 *   - fp16/bf16 conversion spot checks + fp16 round trip of all halves
 *   - quantize -> dequantize of random and adversarial rows for every type,
 *     with per-type error bounds relative to the row / block magnitude
 *   - exact properties: zero rows give zero output, constant rows are
 *     reproduced (nearly) exactly, outputs are deterministic, no NaN/inf
 * Bit-exactness against the reference implementation is checked by
 * tests/test_quants.py.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "quants.h"

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

/* xorshift + Box-Muller */
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand(void) {
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return ((rs >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static float nrand(void) {
    return (float)(sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand()));
}

static float to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    memcpy(&f, &u, 4); return f;
}

#define N 4096
enum { NCASES = 24 };

static const char *gen(int c, float *x) {
    int i;
    switch (c) {
    case 0: for (i = 0; i < N; i++) x[i] = 0; return "zeros";
    case 1: for (i = 0; i < N; i++) x[i] = 0.75f; return "const+";
    case 2: for (i = 0; i < N; i++) x[i] = -0.0123f; return "const-";
    case 3: for (i = 0; i < N; i++) x[i] = 0.02f * nrand(); return "normal0.02";
    case 4: for (i = 0; i < N; i++) x[i] = nrand(); return "normal1";
    case 5: for (i = 0; i < N; i++) x[i] = 1e-4f * nrand(); return "normal1e-4";
    case 6: for (i = 0; i < N; i++) x[i] = (float)((nrand() < 0 ? -1 : 1) * exp(-30 + 40 * urand())); return "huge-dyn-range";
    case 7: for (i = 0; i < N; i++) x[i] = 1e-39f * nrand(); return "denormal";
    case 8: for (i = 0; i < N; i++) x[i] = 1e-20f * nrand(); return "tiny";
    case 9: for (i = 0; i < N; i++) x[i] = 0.01f * nrand(); x[1234] = 40.f; return "single-outlier";
    case 10: for (i = 0; i < N; i++) x[i] = -fabsf(0.05f * nrand()); return "negative-only";
    case 11: for (i = 0; i < N; i++) x[i] = fabsf(0.05f * nrand()); return "positive-only";
    case 12: for (i = 0; i < N; i++) x[i] = (float)urand(); return "uniform01";
    case 13: for (i = 0; i < N; i++) x[i] = (i & 1) ? 1.f : -1.f; return "alternating";
    case 14: for (i = 0; i < N; i++) x[i] = -1.f + 2.f * i / (N - 1); return "ramp";
    case 15: for (i = 0; i < N; i++) x[i] = ((i / 32) % 3 == 0) ? 0.f : 0.02f * nrand(); return "zero-subblocks";
    case 16: for (i = 0; i < N; i++) x[i] = (urand() < 0.02) ? nrand() : 0.f; return "sparse";
    case 17: for (i = 0; i < N; i++) x[i] = (float)((int)(urand() * 32) - 16) + 0.5f; return "half-integers";
    case 18: for (i = 0; i < N; i++) x[i] = 0.02f * nrand() / (float)sqrt(urand()); return "heavy-tail";
    case 19: for (i = 0; i < N; i++) x[i] = 1e-3f * nrand(); x[5] = -3e4f; return "big-outlier";
    case 20: for (i = 0; i < N; i++) x[i] = to_bf16(0.03f * nrand()); return "bf16-normal";
    case 21: for (i = 0; i < N; i++) x[i] = ((i / 16) & 1) ? 0.f : 0.02f * nrand(); return "zero-16blocks";
    case 22: for (i = 0; i < N; i++) x[i] = (float)(0.5 * urand() - 1.0); return "uniform-neg";
    default: for (i = 0; i < N; i++) x[i] = 3e-6f * nrand(); return "fp16-subnormal-scales";
    }
}

/* allowed |err| per element, relative to the block's max |x| */
static double tol_rel(uint32_t t) {
    switch (t) {
    case RQ_Q8_0: return 0.5 / 127 + 2e-3;        /* half a step + fp16 scale  */
    case RQ_Q6_K: return 1.0 / 32 + 0.02;         /* step ~ amax/32 per 16     */
    case RQ_Q5_K: return 1.0 / 16 + 0.04;
    case RQ_Q4_K: return 1.0 / 8 + 0.06;
    default: return 0;
    }
}

static void test_type(uint32_t t) {
    static float x[N], y[N], y2[N];
    static uint8_t q[N * 2], q2[N * 2];
    const size_t rb = rq_row_size(t, N);
    const int be = (int)rq_type_block_elems(t);
    double worst_normal = 0;
    for (int c = 0; c < NCASES; c++) {
        const char *lab = gen(c, x);
        memset(q, 0xAA, sizeof q); memset(q2, 0x55, sizeof q2);
        CHECK(rq_quantize_row(t, x, q, N) == 0, "quantize %s", lab);
        rq_quantize_row(t, x, q2, N);
        CHECK(memcmp(q, q2, rb) == 0, "%s %s: non deterministic", rq_type_name(t), lab);
        CHECK(rq_dequantize_row(t, q, y, N) == 0, "dequantize");
        int bad = 0;
        double maxviol = 0;
        for (int b = 0; b < N; b += be) {
            /* K-quants work on 256-superblocks; tolerance is relative to the
             * superblock amax (sub-block scales are 6/8-bit relative to it) */
            float amax = 0;
            for (int i = b; i < b + be; i++) amax = fmaxf(amax, fabsf(x[i]));
            for (int i = b; i < b + be; i++) {
                if (!isfinite(y[i])) { bad++; continue; }
                double e = fabs((double)y[i] - x[i]);
                double lim = tol_rel(t) * amax + 1e-37;
                /* the fp16 block scales flush very small blocks; allow the
                 * absolute error of an fp16-subnormal scale grid */
                if (amax < 1e-3f) lim += (t == RQ_Q8_0 ? 128 : 64 * 63) * 6.0e-8;
                if (e > lim) { bad++; if (e / lim > maxviol) maxviol = e / lim; }
            }
        }
        CHECK(bad == 0, "%s %-22s: %d elements out of tolerance (worst %.2fx)", rq_type_name(t), lab, bad, maxviol);
        if (c == 0) for (int i = 0; i < N; i++) CHECK(y[i] == 0.f, "zeros -> %g", y[i]);
        if (c == 1 || c == 2) {
            double e = 0; for (int i = 0; i < N; i++) e = fmax(e, fabs(y[i] - x[i]) / fabs(x[i]));
            CHECK(e < (t == RQ_Q8_0 ? 1e-3 : 2e-2), "%s %s const rel err %g", rq_type_name(t), lab, e);
        }
        if (c == 3 || c == 4 || c == 20) {
            double se = 0, sx = 0;
            for (int i = 0; i < N; i++) { se += (y[i] - x[i]) * (y[i] - x[i]); sx += x[i] * x[i]; }
            double r = sqrt(se / sx); if (r > worst_normal) worst_normal = r;
        }
        /* dequant(quant(dequant(quant(x)))) is stable-ish: requantizing the
         * reconstruction must not blow up */
        rq_quantize_row(t, y, q2, N);
        rq_dequantize_row(t, q2, y2, N);
        for (int i = 0; i < N; i++) CHECK(isfinite(y2[i]), "requant non finite");
    }
    double lim = t == RQ_Q8_0 ? 0.006 : t == RQ_Q6_K ? 0.02 : t == RQ_Q5_K ? 0.04 : 0.08;
    CHECK(worst_normal < lim, "%s gaussian rel RMSE %.4f >= %.4f", rq_type_name(t), worst_normal, lim);
    printf("  %-5s %d adversarial cases ok, gaussian rel. RMSE %.4f\n", rq_type_name(t), NCASES, worst_normal);
}

static void test_fp16(void) {
    struct { float f; uint16_t h; } cases[] = {
        {0.f, 0x0000}, {-0.f, 0x8000}, {1.f, 0x3c00}, {-2.f, 0xc000}, {65504.f, 0x7bff},
        {65519.99f, 0x7bff}, {65520.f, 0x7c00}, {1e9f, 0x7c00}, {INFINITY, 0x7c00}, {-INFINITY, 0xfc00},
        {6.103515625e-05f, 0x0400}, {5.960464477539063e-08f, 0x0001}, {2.98023223876953125e-08f, 0x0000},
        {2.98023224e-08f * 1.0000001f, 0x0001}, {1.0009765625f, 0x3c01}, {1.00048828125f, 0x3c00},
        {1.00146484375f, 0x3c02}, {0.333333333f, 0x3555},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        uint16_t h = rq_fp32_to_fp16(cases[i].f);
        CHECK(h == cases[i].h, "fp32_to_fp16(%.10g) = %04x, want %04x", cases[i].f, h, cases[i].h);
    }
    CHECK((rq_fp32_to_fp16(NAN) & 0x7fff) == 0x7e00, "NaN");
    for (uint32_t h = 0; h < 65536; h++) {
        float f = rq_fp16_to_fp32((uint16_t)h);
        if (isnan(f)) { CHECK(((h >> 10) & 31) == 31 && (h & 0x3ff), "nan %04x", h); continue; }
        CHECK(rq_fp32_to_fp16(f) == h, "fp16 round trip %04x", h);
    }
    uint16_t b[3] = {0x3f80, 0x7f80, 0xffc0}; float o[3];
    CHECK(rq_bf16_to_fp32_row(b, o, 3) == 2 && o[0] == 1.f, "bf16");
    printf("  fp16/bf16 conversions ok\n");
}

int main(void) {
    printf("test_quants (self checks)\n");
    test_fp16();
    CHECK(rq_row_size(RQ_Q4_K, 2048) == 8 * 144, "row size q4k");
    CHECK(rq_row_size(RQ_Q5_K, 512) == 2 * 176, "row size q5k");
    CHECK(rq_row_size(RQ_Q6_K, 2048) == 8 * 210, "row size q6k");
    CHECK(rq_row_size(RQ_Q8_0, 128) == 4 * 34, "row size q8");
    CHECK(rq_row_size(RQ_Q4_K, 100) == 0, "row size bad");
    CHECK(rq_quantize_row(RQ_Q4_K, NULL, NULL, 100) == -1, "bad len");
    test_type(RQ_Q8_0);
    test_type(RQ_Q4_K);
    test_type(RQ_Q5_K);
    test_type(RQ_Q6_K);
    if (g_fail) { printf("test_quants: %d FAILURES\n", g_fail); return 1; }
    printf("test_quants: ALL OK\n");
    return 0;
}
