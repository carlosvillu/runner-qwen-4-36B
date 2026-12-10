/*
 * test_gemm.c — correctness of the int8 tensor-core GEMM (src/gpu/gemm.cu).
 *
 * For every target shape and T in {1, 5, 6, 15, 16, 17, 100, 512}:
 *   - y_gemm = rq_gemm_q8_0(...)  vs an exact host reference: per 32-block
 *     integer dot, scaled by fp16(dw) * dx in fp64 and summed in fp64
 *     (= the fp64 dot of the dequantized operands).  Error metric: |y - ref|
 *     / sum_c |w_c x_c| (per output element), tolerance 1e-5.
 *   - y_gemm vs the existing dp4a path (rq_gemv_batched with the GEMM
 *     dispatch disabled), same metric.
 *   - the dispatching rq_gemv_batched (default threshold) is bit-identical to
 *     y_gemm when T >= threshold.
 *   - ldy > rows: the padding between token rows is left untouched.
 *   - every forced tile configuration (0, 1, 2) x split-K factor (1, 2, 3,
 *     auto) vs the same reference ("cfg/split" column: worst error).
 * Multi-matrix launches: the attention / DeltaNet projection sets with their
 * runner strides and a mixed Q8_0 + F32 set (dispatch split), vs the
 * reference and the dp4a path.
 * Host memory < 400 MB, device memory < 150 MB.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda_runtime_api.h>

#include "rq_format.h"
#include "gpu/gemv.cuh"
#include "gpu/gemm.cuh"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); \
    exit(2); } } while (0)

/* cudaMalloc that waits (up to 10 min) when the shared GPU is out of memory */
static void *dmalloc(size_t n) {
    void *p = NULL;
    for (int i = 0; i < 120; i++) {
        cudaError_t e = cudaMalloc(&p, n);
        if (e == cudaSuccess) return p;
        if (e != cudaErrorMemoryAllocation) { fprintf(stderr, "cudaMalloc: %s\n", cudaGetErrorString(e)); exit(2); }
        cudaGetLastError();
        fprintf(stderr, "cudaMalloc(%zu) out of memory, waiting...\n", n);
        sleep(5);
    }
    fprintf(stderr, "cudaMalloc(%zu): gave up\n", n); exit(2);
}

static uint64_t g_rs = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd64(void) { g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs; }
static inline double urand(void) { return ((rnd64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static inline float nrand(void) { return (float)(sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand())); }

static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) { float f = (float)m * (1.0f / 16777216.0f); return s ? -f : f; }
    if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static uint16_t f2h(float f) {   /* normal range only, round to nearest even */
    uint32_t u; memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 255) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    uint32_t r = (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    uint32_t h = ((uint32_t)e << 10) + r;
    return (uint16_t)(s | h);
}

/* random Q8_0 matrix: full int8 range (incl. -128), scales (0.5..1.5)*2e-3 */
static void gen_q8_0(block_q8_0 *b, size_t nblk) {
    for (size_t i = 0; i < nblk; i++) {
        b[i].d = f2h((float)(0.5 + urand()) * 2e-3f);
        for (int k = 0; k < 32; k += 8) { uint64_t r = rnd64(); memcpy(b[i].qs + k, &r, 8); }
    }
}

/* exact reference for output (r, t): returns ref, *sabs = sum |w x| */
static double ref_dot(const block_q8_0 *wrow, const uint8_t *xv, int cols, double *sabs) {
    const int8_t *xs = (const int8_t *)xv;
    const float *ds = (const float *)(xv + cols);
    double acc = 0.0, sa = 0.0;
    for (int b = 0; b < cols / 32; b++) {
        int is = 0, ia = 0;
        for (int k = 0; k < 32; k++) {
            const int p = (int)wrow[b].qs[k] * (int)xs[32 * b + k];
            is += p; ia += p < 0 ? -p : p;
        }
        const double sc = (double)h2f(wrow[b].d) * (double)ds[2 * b];
        acc += sc * is;
        sa += fabs(sc) * ia;
    }
    *sabs = sa;
    return acc;
}

typedef struct { double max_ref, max_dp4a; long n_bad; } errs;

/* reference + sum|w x| for all outputs, [T][rows] */
static void compute_ref(const block_q8_0 *W, int rows, int cols, int T, const uint8_t *xq_h, double *ref, double *sab) {
    const size_t qb = rq_q8_bytes(cols), rbk = (size_t)cols / 32;
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++)
            ref[(size_t)t * rows + r] = ref_dot(W + (size_t)r * rbk, xq_h + (size_t)t * qb, cols, &sab[(size_t)t * rows + r]);
}
/* max |y - ref| / sum|w x| over the T x rows outputs of y (stride ldy) */
static double err_ref(const double *ref, const double *sab, const float *y, int rows, int T, int ldy, long *nbad) {
    double m = 0;
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            const double den = sab[(size_t)t * rows + r] > 0 ? sab[(size_t)t * rows + r] : 1e-30;
            const double e = fabs((double)y[(size_t)t * ldy + r] - ref[(size_t)t * rows + r]) / den;
            if (!(e <= 1e-5)) (*nbad)++;
            if (e > m || e != e) m = e;
        }
    return m;
}

/* compare one output matrix y (T x rows, stride ldy) */
static void check_out(const char *what, const block_q8_0 *W, int rows, int cols, int T, const uint8_t *xq_h,
                      const float *y, const float *y_dp, int ldy, errs *e) {
    const size_t qb = rq_q8_bytes(cols);
    const size_t rbk = (size_t)cols / 32;
    for (int t = 0; t < T; t++)
        for (int r = 0; r < rows; r++) {
            double sa;
            const double ref = ref_dot(W + (size_t)r * rbk, xq_h + (size_t)t * qb, cols, &sa);
            const double den = sa > 0 ? sa : 1e-30;
            const float v = y[(size_t)t * ldy + r];
            const double er = fabs((double)v - ref) / den;
            const double ed = y_dp ? fabs((double)v - (double)y_dp[(size_t)t * ldy + r]) / den : 0.0;
            if (!(er <= 1e-5) || !(ed <= 1e-5)) {
                if (e->n_bad < 10)
                    fprintf(stderr, "  BAD %s r=%d t=%d y=%.9g ref=%.9g dp4a=%.9g sabs=%.3g\n", what, r, t, v, ref,
                            y_dp ? y_dp[(size_t)t * ldy + r] : 0.0, sa);
                e->n_bad++;
            }
            if (er > e->max_ref || er != er) e->max_ref = er;
            if (ed > e->max_dp4a || ed != ed) e->max_dp4a = ed;
        }
}

static int check_pad(const float *y, int rows, int ldy, int T) {
    for (int t = 0; t < T; t++)
        for (int r = rows; r < ldy; r++) {
            uint32_t u; memcpy(&u, &y[(size_t)t * ldy + r], 4);
            if (u != 0xffffffffu) return 0;
        }
    return 1;
}

/* random activations for T tokens -> device q8 vectors (+ host copy) */
static void make_x(int cols, int T, float *x_d, void *xq_d, uint8_t *xq_h) {
    float *x = (float *)malloc(sizeof(float) * (size_t)T * cols);
    for (int t = 0; t < T; t++) {
        const float sc = (t % 7 == 3) ? 30.0f : (t % 5 == 1 ? 0.01f : 1.0f);
        for (int c = 0; c < cols; c++) {
            float v = nrand() * sc;
            if ((rnd64() & 255) == 0) v *= 40.0f;     /* outliers */
            if (t == 2 && T > 8) v = 0.0f;           /* an all-zero token (d = 0) */
            x[(size_t)t * cols + c] = v;
        }
    }
    CK(cudaMemcpy(x_d, x, sizeof(float) * (size_t)T * cols, cudaMemcpyHostToDevice));
    if (rq_quantize_q8(x_d, cols, cols, T, xq_d, 0)) { fprintf(stderr, "quantize failed\n"); exit(2); }
    CK(cudaMemcpy(xq_h, xq_d, rq_q8_bytes(cols) * T, cudaMemcpyDeviceToHost));
    free(x);
}

#define MAXT 512

int main(void) {
    CK(cudaSetDevice(0));
    if (rq_gemv_init()) { fprintf(stderr, "rq_gemv_init failed\n"); return 2; }
    const int thr = rq_gemv_get_gemm_min_t();
    printf("GEMM dispatch threshold (rq_gemv_batched): T >= %d\n", thr);

    static const int shapes[][2] = {{8192, 2048}, {4096, 2048}, {512, 2048}, {640, 2048}, {32, 2048},
                                    {2048, 4096}, {256, 8192}, {8192, 256}, {2048, 512}, {48, 1024}, {1, 256}};
    static const int Ts[] = {1, 5, 6, 15, 16, 17, 100, 512};
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0])), nT = (int)(sizeof(Ts) / sizeof(Ts[0]));

    const int maxcols = 8192;
    float *x_d = (float *)dmalloc(sizeof(float) * (size_t)MAXT * maxcols);
    void *xq_d = dmalloc(rq_q8_bytes(maxcols) * MAXT);
    uint8_t *xq_h = (uint8_t *)malloc(rq_q8_bytes(maxcols) * MAXT);
    const size_t ymax = (size_t)MAXT * (8192 + 8);
    float *y_d = (float *)dmalloc(sizeof(float) * ymax);
    float *y_h = (float *)malloc(sizeof(float) * ymax), *ydp_h = (float *)malloc(sizeof(float) * ymax);
    float *ydis_h = (float *)malloc(sizeof(float) * ymax);
    int fails = 0;
    double worst_ref = 0, worst_dp = 0, worst_var = 0;
    double *ref = (double *)malloc(sizeof(double) * (size_t)MAXT * 8192);
    double *sab = (double *)malloc(sizeof(double) * (size_t)MAXT * 8192);

    printf("%-12s %4s %5s  %-12s %-12s %-12s %s\n", "shape", "T", "ldy", "err_vs_ref", "err_vs_dp4a",
           "cfg/split", "dispatch");
    for (int si = 0; si < nshapes; si++) {
        const int rows = shapes[si][0], cols = shapes[si][1];
        const size_t nblk = (size_t)rows * cols / 32;
        block_q8_0 *W = (block_q8_0 *)malloc(nblk * sizeof(block_q8_0));
        gen_q8_0(W, nblk);
        void *W_d = dmalloc(nblk * sizeof(block_q8_0));
        CK(cudaMemcpy(W_d, W, nblk * sizeof(block_q8_0), cudaMemcpyHostToDevice));
        for (int ti = 0; ti < nT; ti++) {
            const int T = Ts[ti];
            const int ldy = rows + ((T & 1) ? 5 : 0);
            make_x(cols, T, x_d, xq_d, xq_h);
            const size_t ybytes = sizeof(float) * (size_t)T * ldy;
            /* GEMM: automatic configuration */
            CK(cudaMemset(y_d, 0xff, ybytes));
            if (rq_gemm_q8_0(W_d, rows, cols, T, xq_d, y_d, ldy, 0)) { fprintf(stderr, "gemm launch failed\n"); return 2; }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y_h, y_d, ybytes, cudaMemcpyDeviceToHost));
            int pad_ok = check_pad(y_h, rows, ldy, T);
            compute_ref(W, rows, cols, T, xq_h, ref, sab);
            /* every forced tile configuration x split-K factor (incl. uneven splits) */
            double var_max = 0;
            long var_bad = 0;
            static const int vsplit[] = {1, 2, 3, 0};
            for (int cfg = 0; cfg < 3; cfg++)
                for (int vs = 0; vs < 4; vs++) {
                    rq_gemm_force_cfg(cfg); rq_gemm_force_split(vsplit[vs]);
                    CK(cudaMemset(y_d, 0xff, ybytes));
                    const int rc = rq_gemm_q8_0(W_d, rows, cols, T, xq_d, y_d, ldy, 0);
                    rq_gemm_force_cfg(-1); rq_gemm_force_split(0);
                    if (rc) { fprintf(stderr, "gemm launch failed (cfg %d split %d)\n", cfg, vsplit[vs]); return 2; }
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(ydis_h, y_d, ybytes, cudaMemcpyDeviceToHost));
                    if (!check_pad(ydis_h, rows, ldy, T)) pad_ok = 0;
                    const double e = err_ref(ref, sab, ydis_h, rows, T, ldy, &var_bad);
                    if (e > var_max || e != e) var_max = e;
                }
            /* dp4a reference path */
            rq_gemv_set_gemm_min_t(1 << 30);
            CK(cudaMemset(y_d, 0, ybytes));
            if (rq_gemv_batched(RQ_Q8_0, W_d, rows, cols, T, NULL, cols, xq_d, y_d, ldy, 0)) {
                fprintf(stderr, "dp4a launch failed\n"); return 2; }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(ydp_h, y_d, ybytes, cudaMemcpyDeviceToHost));
            /* dispatching path (default threshold): bit-identical to the GEMM (auto) or to dp4a */
            rq_gemv_set_gemm_min_t(thr);
            CK(cudaMemset(y_d, 0, ybytes));
            if (rq_gemv_batched(RQ_Q8_0, W_d, rows, cols, T, NULL, cols, xq_d, y_d, ldy, 0)) {
                fprintf(stderr, "dispatch launch failed\n"); return 2; }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(ydis_h, y_d, ybytes, cudaMemcpyDeviceToHost));
            const int uses_gemm = T >= thr && cols % 256 == 0;
            int dis_ok = 1;
            for (int t = 0; t < T; t++)
                for (int r = 0; r < rows; r++) {
                    const size_t i = (size_t)t * ldy + r;
                    if (memcmp(&ydis_h[i], uses_gemm ? &y_h[i] : &ydp_h[i], 4) != 0) dis_ok = 0;
                }
            errs e = {0, 0, 0};
            e.max_ref = err_ref(ref, sab, y_h, rows, T, ldy, &e.n_bad);
            for (int t = 0; t < T; t++)
                for (int r = 0; r < rows; r++) {
                    const double den = sab[(size_t)t * rows + r] > 0 ? sab[(size_t)t * rows + r] : 1e-30;
                    const double ed = fabs((double)y_h[(size_t)t * ldy + r] - (double)ydp_h[(size_t)t * ldy + r]) / den;
                    if (!(ed <= 1e-5)) e.n_bad++;
                    if (ed > e.max_dp4a || ed != ed) e.max_dp4a = ed;
                }
            if (var_max > worst_var) worst_var = var_max;
            const int ok = e.n_bad == 0 && var_bad == 0 && pad_ok && dis_ok;
            if (!ok) fails++;
            if (e.max_ref > worst_ref) worst_ref = e.max_ref;
            if (e.max_dp4a > worst_dp) worst_dp = e.max_dp4a;
            printf("%5dx%-6d %4d %5d  %-12.3e %-12.3e %-12.3e %s%s%s\n", rows, cols, T, ldy, e.max_ref, e.max_dp4a,
                   var_max, uses_gemm ? "gemm" : "dp4a", dis_ok ? "=" : "!=MISMATCH", pad_ok ? "" : "  PAD CLOBBERED");
        }
        cudaFree(W_d);
        free(W);
    }

    /* ------------------------------------------------ multi-matrix launches */
    {
        const int cols = 2048;
        struct { const char *name; int n; int rows[4]; int type[4]; int ld; } sets[] = {
            {"attn q/k/v/iqk", 4, {8192, 512, 512, 640}, {RQ_Q8_0, RQ_Q8_0, RQ_Q8_0, RQ_Q8_0}, 9856},
            {"dn qkv/z/a/b", 4, {8192, 4096, 32, 32}, {RQ_Q8_0, RQ_Q8_0, RQ_Q8_0, RQ_Q8_0}, 12352},
            {"shared g/u + F32", 3, {512, 512, 1, 0}, {RQ_Q8_0, RQ_Q8_0, RQ_F32, 0}, 1024},
        };
        const int mT[] = {17, 100, 512};
        for (int k = 0; k < 3; k++) {
            const int n = sets[k].n, ld = sets[k].ld;
            block_q8_0 *Wh[4] = {0}; void *Wd[4] = {0}; float *Fh = NULL;
            int off[4], tot = 0;
            for (int d = 0; d < n; d++) {
                off[d] = tot;
                const int rr = sets[k].rows[d];
                if (sets[k].type[d] == RQ_Q8_0) {
                    const size_t nb = (size_t)rr * cols / 32;
                    Wh[d] = (block_q8_0 *)malloc(nb * sizeof(block_q8_0)); gen_q8_0(Wh[d], nb);
                    Wd[d] = dmalloc(nb * sizeof(block_q8_0));
                    CK(cudaMemcpy(Wd[d], Wh[d], nb * sizeof(block_q8_0), cudaMemcpyHostToDevice));
                    tot += rr;
                } else {
                    Fh = (float *)malloc(sizeof(float) * cols);
                    for (int c = 0; c < cols; c++) Fh[c] = nrand() * 0.05f;
                    Wd[d] = dmalloc(sizeof(float) * cols);
                    CK(cudaMemcpy(Wd[d], Fh, sizeof(float) * cols, cudaMemcpyHostToDevice));
                }
            }
            /* outputs: Q8 mats into one strided buffer (stride ld), F32 to its own [T] */
            float *yo_d = (float *)dmalloc(sizeof(float) * (size_t)MAXT * ld);
            float *yf_d = (float *)dmalloc(sizeof(float) * MAXT);
            for (int ti = 0; ti < 3; ti++) {
                const int T = mT[ti];
                make_x(cols, T, x_d, xq_d, xq_h);
                rq_gemv_mat m[4];
                for (int d = 0; d < n; d++) {
                    m[d].W = Wd[d]; m[d].type = sets[k].type[d]; m[d].rows = sets[k].rows[d];
                    if (m[d].type == RQ_Q8_0) { m[d].y = yo_d + off[d]; m[d].ldy = ld; }
                    else { m[d].y = yf_d; m[d].ldy = 1; }
                }
                const size_t yb = sizeof(float) * (size_t)T * ld;
                float *ya = (float *)malloc(yb), *yb_h = (float *)malloc(yb), *yc = (float *)malloc(yb);
                float fa[MAXT], fb[MAXT];
                int rc_direct = 0;
                /* direct GEMM multi (Q8_0 sets only) */
                CK(cudaMemset(yo_d, 0xff, yb));
                if (sets[k].type[n - 1] == RQ_Q8_0) rc_direct = rq_gemm_q8_0_multi(m, n, cols, T, xq_d, 0);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(yc, yo_d, yb, cudaMemcpyDeviceToHost));
                /* dispatch */
                rq_gemv_set_gemm_min_t(thr);
                CK(cudaMemset(yo_d, 0xff, yb)); CK(cudaMemset(yf_d, 0, sizeof(float) * MAXT));
                if (rq_gemv_multi_batched(m, n, cols, T, x_d, cols, xq_d, 0)) { fprintf(stderr, "multi failed\n"); return 2; }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(ya, yo_d, yb, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(fa, yf_d, sizeof(float) * T, cudaMemcpyDeviceToHost));
                /* dp4a */
                rq_gemv_set_gemm_min_t(1 << 30);
                CK(cudaMemset(yo_d, 0xff, yb)); CK(cudaMemset(yf_d, 0, sizeof(float) * MAXT));
                if (rq_gemv_multi_batched(m, n, cols, T, x_d, cols, xq_d, 0)) { fprintf(stderr, "multi failed\n"); return 2; }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(yb_h, yo_d, yb, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(fb, yf_d, sizeof(float) * T, cudaMemcpyDeviceToHost));
                rq_gemv_set_gemm_min_t(thr);
                errs e = {0, 0, 0};
                int same = 1, pad_ok = 1;
                for (int d = 0; d < n; d++) {
                    if (sets[k].type[d] != RQ_Q8_0) {
                        for (int t = 0; t < T; t++) if (memcmp(&fa[t], &fb[t], 4)) same = 0;   /* F32 row: same dp4a kernel */
                        continue;
                    }
                    char nm[64]; snprintf(nm, sizeof nm, "%s[%d] T=%d", sets[k].name, d, T);
                    check_out(nm, Wh[d], sets[k].rows[d], cols, T, xq_h, ya + off[d], yb_h + off[d], ld, &e);
                }
                if (sets[k].type[n - 1] == RQ_Q8_0) {
                    if (rc_direct) same = 0;
                    if (T >= thr && memcmp(ya, yc, yb)) same = 0;
                }
                /* untouched columns [tot, ld) must stay 0xff */
                for (int t = 0; t < T; t++)
                    for (int c = tot; c < ld; c++) { uint32_t u; memcpy(&u, &ya[(size_t)t * ld + c], 4); if (u != 0xffffffffu) pad_ok = 0; }
                const int ok = e.n_bad == 0 && same && pad_ok;
                if (!ok) fails++;
                if (e.max_ref > worst_ref) worst_ref = e.max_ref;
                if (e.max_dp4a > worst_dp) worst_dp = e.max_dp4a;
                printf("multi %-18s T=%-3d err_vs_ref %.3e  err_vs_dp4a %.3e  %s%s\n", sets[k].name, T, e.max_ref,
                       e.max_dp4a, same ? "consistent" : "INCONSISTENT", pad_ok ? "" : " PAD CLOBBERED");
                free(ya); free(yb_h); free(yc);
            }
            for (int d = 0; d < n; d++) { cudaFree(Wd[d]); free(Wh[d]); }
            free(Fh); cudaFree(yo_d); cudaFree(yf_d);
        }
    }

    /* CUDA graph capture + determinism: split-K (256x8192, T=128) and plain
     * (2048x512, T=300) launches; graph replays must equal eager bitwise.  */
    {
        static const int gs[2][3] = {{256, 8192, 128}, {2048, 512, 300}};
        int ok = 1;
        for (int k = 0; k < 2; k++) {
            const int rows = gs[k][0], cols = gs[k][1], T = gs[k][2];
            const size_t nb = (size_t)rows * cols / 32, yb = sizeof(float) * (size_t)T * rows;
            block_q8_0 *W = (block_q8_0 *)malloc(nb * sizeof(block_q8_0));
            gen_q8_0(W, nb);
            void *W_d = dmalloc(nb * sizeof(block_q8_0));
            CK(cudaMemcpy(W_d, W, nb * sizeof(block_q8_0), cudaMemcpyHostToDevice));
            make_x(cols, T, x_d, xq_d, xq_h);
            float *e1 = (float *)malloc(yb), *e2 = (float *)malloc(yb), *g1 = (float *)malloc(yb);
            if (rq_gemm_q8_0(W_d, rows, cols, T, xq_d, y_d, rows, 0)) { fprintf(stderr, "launch failed\n"); return 2; }
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(e1, y_d, yb, cudaMemcpyDeviceToHost));
            CK(cudaMemset(y_d, 0, yb));
            if (rq_gemm_q8_0(W_d, rows, cols, T, xq_d, y_d, rows, 0)) { fprintf(stderr, "launch failed\n"); return 2; }
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(e2, y_d, yb, cudaMemcpyDeviceToHost));
            cudaStream_t st; CK(cudaStreamCreate(&st));
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const int rc = rq_gemv_batched(RQ_Q8_0, W_d, rows, cols, T, NULL, cols, xq_d, y_d, rows, st);
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            for (int rep = 0; rep < 3; rep++) {
                CK(cudaMemsetAsync(y_d, 0, yb, st));
                CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(g1, y_d, yb, cudaMemcpyDeviceToHost));
                if (memcmp(g1, e1, yb)) ok = 0;
            }
            if (rc || memcmp(e1, e2, yb)) ok = 0;
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
            cudaFree(W_d); free(W); free(e1); free(e2); free(g1);
        }
        printf("graph capture + determinism (split-K and plain): %s\n", ok ? "ok" : "FAIL");
        if (!ok) fails++;
    }

    /* argument checks */
    {
        int bad = 0;
        bad |= rq_gemm_q8_0(x_d, 64, 2048 + 64, 16, xq_d, y_d, 0, 0) != -1;   /* cols % 256 */
        bad |= rq_gemm_q8_0((char *)x_d + 8, 64, 2048, 16, xq_d, y_d, 0, 0) != -1;   /* misaligned W */
        bad |= rq_gemm_q8_0(x_d, 64, 2048, 0, xq_d, y_d, 0, 0) != -1;   /* T = 0 */
        rq_gemv_mat mm = {x_d, y_d, RQ_Q4_K, 64, 64};
        bad |= rq_gemm_q8_0_multi(&mm, 1, 2048, 16, xq_d, 0) != -1;    /* wrong type */
        printf("argument checks: %s\n", bad ? "FAIL" : "ok");
        if (bad) fails++;
    }

    printf("worst err vs fp64 ref: %.3e (auto)  %.3e (all cfg x split-K variants)   worst err vs dp4a: %.3e\n"
           "(tolerance 1e-5, relative to sum|w x| per output)\n", worst_ref, worst_var, worst_dp);
    printf("%s (%d failing cases)\n", fails ? "FAILED" : "ALL PASSED", fails);
    cudaFree(x_d); cudaFree(xq_d); cudaFree(y_d);
    free(xq_h); free(y_h); free(ydp_h); free(ydis_h); free(ref); free(sab);
    return fails ? 1 : 0;
}
