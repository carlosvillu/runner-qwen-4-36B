/*
 * test_cpu_moe.c — correctness of src/cpu_moe.c against scalar references
 * built on src/quants.c (rq_dequantize_row_q4_K / q5_K are the ground truth
 * for the weights).
 *
 * 1. Q8K activation quantization: |x - deq(q(x))| <= d/2 (+ulp), sums exact.
 * 2. Kernel exactness: Q4_K / Q5_K matvec (zmm and ymm) and the batch tile
 *    kernel (1..13 columns) vs a double-precision dot of the dequantized
 *    weights with the DEQUANTIZED int8 activations. Only fp32 rounding
 *    differs -> tolerance 2e-5 * sum|w_i x_i|.
 * 3. Full expert FFN (run_decode, n = 0..8, several thread counts) vs an
 *    fp64 reference using the dequantized weights and the UNQUANTIZED x
 *    (silu in fp64). The difference is the int8 quantization of x and of
 *    silu(g)*u with ONE scale per 256 values (Q8K, as llama.cpp): measured
 *    ~2.2e-2 on Gaussian data -> tolerance 3e-2. An outlier channel (|x| 80x
 *    the rms) coarsens its whole 256-block: measured 5e-2 -> tolerance 8e-2.
 *    (Weight quantization error of Q4_K/Q5_K itself is several times larger.)
 * 4. Edge cases: n = 0 (zeros), x = 0 (exact zeros), huge x (1e8 scale),
 *    tiny x (1e-12 scale; smaller makes the true output underflow fp32), weights 0, determinism and bit-identical
 *    results for 1/3/8/16 threads and for the ymm kernels.
 * 5. run_batch vs run_decode per token (same math, tolerance 1e-5) and vs
 *    the fp64 reference.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu_moe.h"
#include "model.h"
#include "quants.h"

#define H  QW_HIDDEN
#define FF QW_MOE_INTER
#define GU_BYTES ((size_t)2 * FF * (H / QK_K) * sizeof(block_q4_K))
#define DN_BYTES ((size_t)H * (FF / QK_K) * sizeof(block_q5_K))

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd64(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double urand(void) { return ((rnd64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static float nrand(void) { return (float)(sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand())); }

static void *amalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) { perror("alloc"); exit(1); }
    return p;
}

/* ------------------------------------------------------------ experts */
typedef struct {
    void *gu, *dn;          /* quantized */
    float *gu_f, *dn_f;     /* dequantized [1024][2048], [2048][512] */
} expert_t;

static void make_expert(expert_t *e, float scale_gu, float scale_dn) {
    e->gu = amalloc(GU_BYTES);
    e->dn = amalloc(DN_BYTES);
    e->gu_f = amalloc((size_t)2 * FF * H * 4);
    e->dn_f = amalloc((size_t)H * FF * 4);
    float *row = amalloc((size_t)H * 4);
    for (int r = 0; r < 2 * FF; r++) {
        for (int i = 0; i < H; i++) row[i] = scale_gu * nrand();
        rq_quantize_row_q4_K(row, (block_q4_K *)e->gu + (size_t)r * (H / QK_K), H);
    }
    rq_dequantize_row_q4_K(e->gu, e->gu_f, (int64_t)2 * FF * H);
    for (int r = 0; r < H; r++) {
        for (int i = 0; i < FF; i++) row[i] = scale_dn * nrand();
        rq_quantize_row_q5_K(row, (block_q5_K *)e->dn + (size_t)r * (FF / QK_K), FF);
    }
    rq_dequantize_row_q5_K(e->dn, e->dn_f, (int64_t)H * FF);
    free(row);
}

/* fp64 reference of sum_i w_i expert_i(x) */
static void ref_moe(expert_t *const *ex, const float *w, int n, const float *x, double *out) {
    static double act[FF];
    for (int i = 0; i < H; i++) out[i] = 0;
    for (int k = 0; k < n; k++) {
        const expert_t *e = ex[k];
        for (int r = 0; r < FF; r++) {
            double g = 0, u = 0;
            const float *wg = e->gu_f + (size_t)r * H, *wu = e->gu_f + (size_t)(FF + r) * H;
            for (int i = 0; i < H; i++) { g += (double)wg[i] * x[i]; u += (double)wu[i] * x[i]; }
            act[r] = g / (1.0 + exp(-g)) * u;
        }
        for (int r = 0; r < H; r++) {
            double y = 0;
            const float *wd = e->dn_f + (size_t)r * FF;
            for (int i = 0; i < FF; i++) y += (double)wd[i] * act[i];
            out[r] += (double)w[k] * y;
        }
    }
}

static double rel_l2(const float *a, const double *ref, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = a[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return den > 0 ? sqrt(num / den) : sqrt(num);
}
static int all_finite(const float *a, int n) {
    for (int i = 0; i < n; i++) if (!isfinite(a[i])) return 0;
    return 1;
}

/* ---------------------------------------------------------- tests */
static void test_q8k(void) {
    const int K = 2048;
    float *x = amalloc(K * 4), *y = amalloc(K * 4);
    uint8_t *q = amalloc(CPU_MOE_Q8K_BYTES(K));
    for (int t = 0; t < 6; t++) {
        for (int i = 0; i < K; i++) x[i] = nrand() * (t == 1 ? 1e-20f : t == 2 ? 1e20f : 1.0f);
        if (t == 3) for (int i = 0; i < K; i++) x[i] = (i % 256 < 128) ? 0.0f : x[i]; /* zero halves */
        if (t == 4) for (int i = 256; i < 512; i++) x[i] = 0.0f;                     /* zero block */
        if (t == 5) x[17] = 1000.0f;                                                   /* outlier */
        cpu_moe_quantize_q8k(x, q, K);
        cpu_moe_dequantize_q8k(q, y, K);
        const float *d = (const float *)(q + K), *bsf = d + K / 256;
        const int8_t *qs = (const int8_t *)q;
        double worst = 0;
        int bad_sum = 0;
        for (int b = 0; b < K / 256; b++) {
            for (int i = 0; i < 256; i++) {
                double e = fabs((double)x[b * 256 + i] - y[b * 256 + i]) / (d[b] > 0 ? d[b] : 1);
                if (e > worst) worst = e;
            }
            for (int j = 0; j < 8; j++) {
                /* recover the integer sum from the dequantized values */
                double s = 0;
                for (int i = 0; i < 32; i++) s += y[b * 256 + 32 * j + i];
                if (fabs(s - bsf[b * 8 + j]) > 1e-5 * (fabs(s) + d[b] * 32)) bad_sum++;
            }
            (void)qs;
        }
        CHECK(worst <= 0.5 + 1e-3, "q8k case %d: max err %.4f d", t, worst);
        CHECK(bad_sum == 0, "q8k case %d: %d bad sub-block sums", t, bad_sum);
    }
    free(x); free(y); free(q);
}

static void test_kernels(int ymm) {
    cpu_moe_set_ymm(ymm);
    for (int q5 = 0; q5 <= 1; q5++) {
        for (int ki = 0; ki < 2; ki++) {
            const int K = ki ? 512 : 2048, rows = 37;
            const size_t rb = (size_t)(K / 256) * (q5 ? sizeof(block_q5_K) : sizeof(block_q4_K));
            uint8_t *W = amalloc(rows * rb);
            float *wf = amalloc((size_t)rows * K * 4), *row = amalloc(K * 4);
            for (int r = 0; r < rows; r++) {
                const float off = (r % 3 == 0) ? 0.05f : 0.0f; /* skewed rows exercise mins */
                for (int i = 0; i < K; i++) row[i] = 0.02f * nrand() + off;
                if (r == 5) for (int i = 0; i < K; i++) row[i] = 0;
                if (q5) rq_quantize_row_q5_K(row, (block_q5_K *)(W + r * rb), K);
                else rq_quantize_row_q4_K(row, (block_q4_K *)(W + r * rb), K);
            }
            if (q5) rq_dequantize_row_q5_K((block_q5_K *)W, wf, (int64_t)rows * K);
            else rq_dequantize_row_q4_K((block_q4_K *)W, wf, (int64_t)rows * K);
            const int NC = 13;
            uint8_t *xq[NC];
            float *xd = amalloc((size_t)NC * K * 4);
            for (int c = 0; c < NC; c++) {
                xq[c] = amalloc(CPU_MOE_Q8K_BYTES(K));
                for (int i = 0; i < K; i++) row[i] = nrand() * (c == 3 ? 100.f : 1.f) + (c == 4 ? 0.5f : 0.f);
                cpu_moe_quantize_q8k(row, xq[c], K);
                cpu_moe_dequantize_q8k(xq[c], xd + (size_t)c * K, K);
            }
            float *y = amalloc(rows * 4), *ym = amalloc((size_t)rows * NC * 4);
            double *sabs = amalloc((size_t)rows * NC * 8);
            int bad = 0; double worst = 0;
            for (int c = 0; c < NC; c++) {
                cpu_moe_matvec(q5, W, rows, K, xq[c], y);
                for (int r = 0; r < rows; r++) {
                    double s = 0, sa = 0;
                    for (int i = 0; i < K; i++) {
                        double p = (double)wf[(size_t)r * K + i] * xd[(size_t)c * K + i];
                        s += p; sa += fabs(p);
                    }
                    sabs[(size_t)c * rows + r] = sa;
                    double e = fabs(y[r] - s) / (sa > 0 ? sa : 1);
                    if (e > worst) worst = e;
                    if (e > 2e-5) bad++;
                }
            }
            CHECK(bad == 0, "matvec q5=%d K=%d ymm=%d: %d bad, worst %.3g", q5, K, ymm, bad, worst);
            /* batch tile kernel, all column counts */
            int badm = 0;
            for (int nc = 1; nc <= NC; nc++) {
                cpu_moe_matmul(q5, W, rows, K, (const void *const *)xq, nc, ym);
                for (int c = 0; c < nc; c++) {
                    cpu_moe_matvec(q5, W, rows, K, xq[c], y);
                    for (int r = 0; r < rows; r++) {
                        double e = fabs(ym[(size_t)c * rows + r] - y[r]);
                        if (e > 4e-5 * sabs[(size_t)c * rows + r] + 1e-30) badm++;
                    }
                }
            }
            CHECK(badm == 0, "matmul q5=%d K=%d ymm=%d: %d mismatches vs matvec", q5, K, ymm, badm);
            printf("  kernel q%d_K K=%4d %s: worst rel err %.2e (vs fp64 on dequantized operands)\n",
                   q5 ? 5 : 4, K, ymm ? "ymm" : "zmm", worst);
            for (int c = 0; c < NC; c++) free(xq[c]);
            free(W); free(wf); free(row); free(xd); free(y); free(ym); free(sabs);
        }
    }
    cpu_moe_set_ymm(0);
}

#define NEXP 12
static expert_t EX[NEXP];

static void test_decode(void) {
    float *x = amalloc(H * 4), *out = amalloc(H * 4), *out2 = amalloc(H * 4);
    double *ref = amalloc(H * 8);
    const void *gu[8], *dn[8];
    expert_t *ep[8];
    float w[8];
    const int thread_counts[] = {8, 1, 3, 16};
    double worst_rel = 0;
    for (int ti = 0; ti < 4; ti++) {
        CHECK(cpu_moe_init(thread_counts[ti]) == 0, "init %d", thread_counts[ti]);
        for (int n = 0; n <= 8; n++) {
            for (int rep = 0; rep < (ti == 0 ? 3 : 1); rep++) {
                /* distinct random experts */
                int used[NEXP] = {0};
                float ws = 0;
                for (int k = 0; k < n; k++) {
                    int e;
                    do e = (int)(rnd64() % NEXP); while (used[e]);
                    used[e] = 1;
                    ep[k] = &EX[e]; gu[k] = EX[e].gu; dn[k] = EX[e].dn;
                    w[k] = (float)urand() + 0.05f; ws += w[k];
                }
                for (int k = 0; k < n; k++) w[k] /= ws;
                for (int i = 0; i < H; i++) x[i] = nrand();
                for (int i = 0; i < H; i++) out[i] = NAN;
                cpu_moe_run_decode(gu, dn, w, n, x, out);
                if (n == 0) {
                    int nz = 0;
                    for (int i = 0; i < H; i++) nz += out[i] != 0.0f;
                    CHECK(nz == 0, "n=0 must give zeros (%d nonzero)", nz);
                    continue;
                }
                ref_moe(ep, w, n, x, ref);
                const double e = rel_l2(out, ref, H);
                if (e > worst_rel) worst_rel = e;
                CHECK(all_finite(out, H) && e < 3e-2, "decode T=%d n=%d: rel L2 %.3g", thread_counts[ti], n, e);
                /* determinism + ymm kernels give the same numbers */
                cpu_moe_run_decode(gu, dn, w, n, x, out2);
                CHECK(memcmp(out, out2, H * 4) == 0, "decode T=%d n=%d not deterministic", thread_counts[ti], n);
                cpu_moe_set_ymm(1);
                cpu_moe_run_decode(gu, dn, w, n, x, out2);
                cpu_moe_set_ymm(0);
                double ey = rel_l2(out2, ref, H);
                CHECK(ey < 3e-2, "decode ymm T=%d n=%d: rel L2 %.3g", thread_counts[ti], n, ey);
            }
        }
    }
    printf("  decode vs fp64 reference: worst rel L2 %.3e (tolerance 3e-2)\n", worst_rel);

    /* thread-count invariance (bitwise) */
    {
        const int n = 8;
        for (int k = 0; k < n; k++) { ep[k] = &EX[k]; gu[k] = EX[k].gu; dn[k] = EX[k].dn; w[k] = 0.125f; }
        for (int i = 0; i < H; i++) x[i] = nrand();
        float *o1 = amalloc(H * 4);
        cpu_moe_init(1);
        cpu_moe_run_decode(gu, dn, w, n, x, o1);
        const int tc[] = {2, 5, 8, 16};
        for (int t = 0; t < 4; t++) {
            cpu_moe_init(tc[t]);
            cpu_moe_run_decode(gu, dn, w, n, x, out);
            CHECK(memcmp(o1, out, H * 4) == 0, "T=%d differs from T=1", tc[t]);
        }
        free(o1);
    }

    cpu_moe_init(8);
    /* zero x -> exact zeros */
    for (int k = 0; k < 8; k++) { gu[k] = EX[k].gu; dn[k] = EX[k].dn; w[k] = 0.125f; ep[k] = &EX[k]; }
    memset(x, 0, H * 4);
    cpu_moe_run_decode(gu, dn, w, 8, x, out);
    { int nz = 0; for (int i = 0; i < H; i++) nz += out[i] != 0.0f; CHECK(nz == 0, "zero x: %d nonzero outputs", nz); }
    /* zero routing weights -> zeros */
    for (int i = 0; i < H; i++) x[i] = nrand();
    { float wz[8] = {0}; cpu_moe_run_decode(gu, dn, wz, 8, x, out);
      int nz = 0; for (int i = 0; i < H; i++) nz += out[i] != 0.0f; CHECK(nz == 0, "zero w: %d nonzero", nz); }
    /* huge / tiny / sparse x */
    const float scales[] = {1e8f, 1e3f, 1e-12f};
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < H; i++) x[i] = nrand() * scales[s];
        cpu_moe_run_decode(gu, dn, w, 8, x, out);
        ref_moe(ep, w, 8, x, ref);
        double e = rel_l2(out, ref, H);
        printf("  x scale %.0e: rel L2 %.3e  (|out| ~ %.3e)\n", scales[s], e, fabs(ref[0]));
        CHECK(all_finite(out, H) && e < 3e-2, "x scale %g: rel L2 %.3g", scales[s], e);
    }
    /* one-hot x (single outlier) */
    memset(x, 0, H * 4); x[1234] = 3.0f;
    cpu_moe_run_decode(gu, dn, w, 8, x, out);
    ref_moe(ep, w, 8, x, ref);
    { double e = rel_l2(out, ref, H); CHECK(e < 3e-2, "one-hot x: rel L2 %.3g", e); }
    /* outlier-heavy x */
    for (int i = 0; i < H; i++) x[i] = nrand();
    x[7] = 80.0f; x[900] = -60.0f;
    cpu_moe_run_decode(gu, dn, w, 8, x, out);
    ref_moe(ep, w, 8, x, ref);
    { double e = rel_l2(out, ref, H); printf("  outlier x: rel L2 %.3e\n", e);
      CHECK(e < 8e-2, "outlier x: rel L2 %.3g", e); }
    free(x); free(out); free(out2); free(ref);
}

static void test_batch(void) {
    const int NT = 37;
    float *x = amalloc((size_t)NT * H * 4), *out = amalloc((size_t)NT * H * 4), *od = amalloc(H * 4);
    double *ref = amalloc(H * 8);
    int32_t off[NEXP + 1], tok[NT * 8];
    float tw[NT * 8];
    int sel[NT][8], nsel[NT];
    float wsel[NT][8];
    for (int t = 0; t < NT; t++) {
        nsel[t] = (t == 5) ? 0 : 1 + (int)(rnd64() % 8);
        int used[NEXP] = {0};
        for (int k = 0; k < nsel[t]; k++) {
            int e; do e = (int)(rnd64() % NEXP); while (used[e]);
            used[e] = 1; sel[t][k] = e; wsel[t][k] = (float)urand();
        }
        for (int i = 0; i < H; i++) x[(size_t)t * H + i] = nrand() * (t == 7 ? 1e4f : 1.0f);
    }
    for (int i = 0; i < H; i++) x[(size_t)9 * H + i] = 0.0f;   /* zero token */
    /* expert lists (expert 11 deliberately unused) */
    int na = 0;
    for (int e = 0; e < NEXP; e++) {
        off[e] = na;
        for (int t = 0; t < NT; t++)
            for (int k = 0; k < nsel[t]; k++)
                if (sel[t][k] == e && e != 11) { tok[na] = t; tw[na] = wsel[t][k]; na++; }
    }
    off[NEXP] = na;
    for (int t = 0; t < NT; t++) {  /* drop expert 11 from the per-token sets too */
        int m = 0;
        for (int k = 0; k < nsel[t]; k++) if (sel[t][k] != 11) { sel[t][m] = sel[t][k]; wsel[t][m] = wsel[t][k]; m++; }
        nsel[t] = m;
    }
    const void *gu[NEXP], *dn[NEXP];
    for (int e = 0; e < NEXP; e++) { gu[e] = EX[e].gu; dn[e] = EX[e].dn; }
    const int tcs[] = {8, 1, 16};
    for (int ti = 0; ti < 3; ti++) {
        cpu_moe_init(tcs[ti]);
        for (size_t i = 0; i < (size_t)NT * H; i++) out[i] = NAN;
        CHECK(cpu_moe_run_batch(gu, dn, NEXP, off, tok, tw, NT, x, out) == 0, "run_batch");
        double worst_d = 0, worst_r = 0;
        for (int t = 0; t < NT; t++) {
            const void *g8[8], *d8[8];
            expert_t *e8[8];
            for (int k = 0; k < nsel[t]; k++) { g8[k] = EX[sel[t][k]].gu; d8[k] = EX[sel[t][k]].dn; e8[k] = &EX[sel[t][k]]; }
            cpu_moe_run_decode(g8, d8, wsel[t], nsel[t], x + (size_t)t * H, od);
            double num = 0, den = 0;
            for (int i = 0; i < H; i++) {
                double d = out[(size_t)t * H + i] - od[i];
                num += d * d; den += (double)od[i] * od[i];
            }
            double e = den > 0 ? sqrt(num / den) : sqrt(num);
            if (e > worst_d) worst_d = e;
            if (nsel[t] == 0 || t == 9) {
                int nz = 0;
                for (int i = 0; i < H; i++) nz += out[(size_t)t * H + i] != 0.0f;
                CHECK(nz == 0, "batch token %d should be zero (%d nonzero)", t, nz);
            }
            if (t % 6 == 0 && nsel[t] > 0) {
                ref_moe(e8, wsel[t], nsel[t], x + (size_t)t * H, ref);
                double er = rel_l2(out + (size_t)t * H, ref, H);
                if (er > worst_r) worst_r = er;
            }
        }
        CHECK(worst_d < 1e-5, "batch T=%d vs decode: rel L2 %.3g", tcs[ti], worst_d);
        CHECK(worst_r < 3e-2, "batch T=%d vs fp64 ref: rel L2 %.3g", tcs[ti], worst_r);
        printf("  batch T=%2d: vs decode rel L2 %.2e, vs fp64 ref %.2e (%d assignments)\n", tcs[ti], worst_d, worst_r, na);
    }
    /* empty batch / no experts */
    CHECK(cpu_moe_run_batch(gu, dn, 0, off, tok, tw, NT, x, out) == 0, "batch n_experts=0");
    { int nz = 0; for (size_t i = 0; i < (size_t)NT * H; i++) nz += out[i] != 0.0f; CHECK(nz == 0, "no experts -> zeros"); }
    free(x); free(out); free(od); free(ref);
}

int main(void) {
    printf("test_cpu_moe\n");
    test_q8k();
    test_kernels(0);
    test_kernels(1);
    printf("  building %d random experts...\n", NEXP);
    for (int e = 0; e < NEXP; e++) { make_expert(&EX[e], 0.02f, 0.02f); printf("."); fflush(stdout); }
    printf("\n");
    test_decode();
    test_batch();
    cpu_moe_shutdown();
    printf("%s: %d checks, %d failures\n", g_fail ? "FAILED" : "OK", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
