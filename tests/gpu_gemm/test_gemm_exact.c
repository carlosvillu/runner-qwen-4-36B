/*
 * test_gemm_exact.c — adversarial, bit-exact test of rq_gemm_q8_0 (src/gpu/gemm.cu).
 * The host emulates the kernel fp32 order exactly (per split: acc = fmaf((float)c*dw,
 * dx, acc) over the Q8_0 blocks, partials summed in split order), so every forced
 * configuration x split-K factor must match BITWISE.  Odd rows (1..1000), cols 256/768/2304,
 * T 1..300, extreme fp16 scales (65504, subnormals, 0, negative), all -128 blocks in W and x,
 * ldy padding, 8-matrix launches, argument / 32-bit-offset guards.  Exact-size
 * allocations: also meant to run under compute-sanitizer (arg "small" = reduced grid).
 * Must be compiled with -ffp-contract=off.  Host < 150 MB, device < 50 MB.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime_api.h>
#include "rq_format.h"
#include "gpu/gemv.cuh"
#include "gpu/gemm.cuh"

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(2);} } while (0)

static uint64_t rs = 0x1234567887654321ull;
static uint64_t r64(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) { float f = (float)m * (1.0f / 16777216.0f); return s ? -f : f; }
    uint32_t u = (e == 31) ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    float f; memcpy(&f, &u, 4); return f;
}
static uint16_t rand_h(void) {
    uint64_t k = r64() % 16;
    if (k == 0) return 0x7bff;                    /* 65504 */
    if (k == 1) return 0x0001;                    /* smallest subnormal */
    if (k == 2) return (uint16_t)(r64() & 0x03ff); /* subnormal */
    if (k == 3) return 0x8000 | 0x3c00;           /* -1 */
    if (k == 4) return 0;                          /* zero scale */
    uint16_t e = (uint16_t)(1 + r64() % 22), m = (uint16_t)(r64() & 1023);  /* up to 2^7 */
    return (uint16_t)(((r64() & 1) << 15) | (e << 10) | m);
}

static void gen_W(uint8_t *W, int rows, int cols) {
    size_t nb = (size_t)rows * cols / 32;
    for (size_t i = 0; i < nb; i++) {
        uint8_t *b = W + 34 * i;
        uint16_t h = rand_h(); memcpy(b, &h, 2);
        for (int k = 0; k < 32; k++) b[2 + k] = (uint8_t)r64();
        if (i % 13 == 0) for (int k = 0; k < 32; k++) b[2 + k] = 0x80;   /* all -128 */
    }
}
static void gen_x(uint8_t *xq, int cols, int T) {
    size_t qb = rq_q8_bytes(cols);
    for (int t = 0; t < T; t++) {
        int8_t *q = (int8_t *)(xq + t * qb);
        float *ds = (float *)(xq + t * qb + cols);
        for (int c = 0; c < cols; c++) q[c] = (int8_t)r64();
        for (int b = 0; b < cols / 32; b++) {
            if (b % 11 == 0) for (int k = 0; k < 32; k++) q[32 * b + k] = -128;
            int s = 0; for (int k = 0; k < 32; k++) s += q[32 * b + k];
            float d = (float)((double)(r64() % 100000) / 1000.0 - 50.0) * (b % 7 == 0 ? 1e-6f : 1.0f);
            if (b % 17 == 5) d = 0.0f;
            ds[2 * b] = d; ds[2 * b + 1] = d * (float)s;
        }
    }
}
/* exact emulation of the kernel's fp32 order with `sp` splits */
static float emu(const uint8_t *Wr, const uint8_t *xv, int cols, int sp) {
    const int8_t *q = (const int8_t *)xv; const float *ds = (const float *)(xv + cols);
    const int nst = cols / 128;
    float acc = 0;
    for (int k = 0; k < sp; k++) {
        int sb = (int)((long)nst * k / sp), se = (int)((long)nst * (k + 1) / sp);
        float part = 0;
        for (int b = 4 * sb; b < 4 * se; b++) {
            const uint8_t *blk = Wr + 34 * b;
            uint16_t h; memcpy(&h, blk, 2);
            int c = 0; for (int j = 0; j < 32; j++) c += (int)(int8_t)blk[2 + j] * (int)q[32 * b + j];
            float tmp = (float)c * h2f(h);
            part = fmaf(tmp, ds[2 * b], part);
        }
        acc = k ? acc + part : part;
    }
    return acc;
}

static int fails = 0; static long checks = 0;

static void run_single(int rows, int cols, int T, int ldy_extra) {
    const size_t wb = (size_t)rows * cols / 32 * 34, qb = rq_q8_bytes(cols);
    const int ldy = rows + ldy_extra;
    uint8_t *W = malloc(wb), *xq = malloc(qb * T);
    gen_W(W, rows, cols); gen_x(xq, cols, T);
    void *Wd, *xd; float *yd;
    CK(cudaMalloc(&Wd, wb)); CK(cudaMalloc(&xd, qb * T));
    const size_t yb = sizeof(float) * ((size_t)(T - 1) * ldy + rows);   /* exact: last row has no pad */
    CK(cudaMalloc((void **)&yd, yb));
    CK(cudaMemcpy(Wd, W, wb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(xd, xq, qb * T, cudaMemcpyHostToDevice));
    float *y = malloc(yb);
    float *ref[4] = {0};
    static const int sps[] = {1, 2, 3, 5};
    const int nst = cols / 128;
    for (int si = 0; si < 4; si++) {
        int sp = sps[si] > nst ? nst : sps[si];
        ref[si] = malloc(sizeof(float) * (size_t)T * rows);
        for (int t = 0; t < T; t++)
            for (int r = 0; r < rows; r++) ref[si][(size_t)t * rows + r] = emu(W + (size_t)r * cols / 32 * 34, xq + t * qb, cols, sp);
    }
    for (int cfg = -1; cfg < 3; cfg++)
        for (int si = 0; si < 4; si++) {
            if (cfg < 0 && si) break;
            rq_gemm_force_cfg(cfg); rq_gemm_force_split(cfg < 0 ? 0 : sps[si]);
            CK(cudaMemset(yd, 0xff, yb));
            int rc = rq_gemm_q8_0(Wd, rows, cols, T, xd, yd, ldy, 0);
            rq_gemm_force_cfg(-1); rq_gemm_force_split(0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y, yd, yb, cudaMemcpyDeviceToHost));
            long bad = 0, padbad = 0;
            for (int t = 0; t < T; t++) {
                for (int r = 0; r < rows; r++) {
                    float g = y[(size_t)t * ldy + r], e = ref[si][(size_t)t * rows + r];
                    if (cfg >= 0) { if (memcmp(&g, &e, 4)) bad++; }
                    else if (memcmp(&g, &e, 4)) {   /* auto: must equal the emulation for some power-of-2 split */
                        int okk = 0;
                        for (int sp2 = 2; sp2 <= 8 && !okk; sp2 *= 2) {
                            float e2 = emu(W + (size_t)r * cols / 32 * 34, xq + t * qb, cols, sp2 > nst ? nst : sp2);
                            okk = !memcmp(&g, &e2, 4);
                        }
                        if (!okk) bad++;
                    }
                }
                if (t < T - 1) for (int r = rows; r < ldy; r++) { uint32_t u; memcpy(&u, &y[(size_t)t * ldy + r], 4); if (u != 0xffffffffu) padbad++; }
            }
            checks++;
            if (rc || bad || padbad) {
                fails++;
                printf("FAIL rows=%d cols=%d T=%d ldy=%d cfg=%d split=%d rc=%d bad=%ld padbad=%ld\n", rows, cols, T, ldy, cfg,
                       sps[si], rc, bad, padbad);
            }
        }
    for (int si = 0; si < 4; si++) free(ref[si]);
    free(W); free(xq); free(y); cudaFree(Wd); cudaFree(xd); cudaFree(yd);
}

static void run_multi(int n, const int *rows, int cols, int T, int split) {
    const size_t qb = rq_q8_bytes(cols);
    uint8_t *W[8]; void *Wd[8]; rq_gemv_mat m[8];
    int tot = 0, off[8];
    for (int d = 0; d < n; d++) { off[d] = tot; tot += rows[d] + (d & 1); }
    const int ld = tot + 3;
    uint8_t *xq = malloc(qb * T); gen_x(xq, cols, T);
    void *xd; float *yd; CK(cudaMalloc(&xd, qb * T)); CK(cudaMemcpy(xd, xq, qb * T, cudaMemcpyHostToDevice));
    const size_t yb = sizeof(float) * (size_t)T * ld;
    CK(cudaMalloc((void **)&yd, yb)); CK(cudaMemset(yd, 0xff, yb));
    for (int d = 0; d < n; d++) {
        size_t wb = (size_t)rows[d] * cols / 32 * 34;
        W[d] = malloc(wb); gen_W(W[d], rows[d], cols);
        CK(cudaMalloc(&Wd[d], wb)); CK(cudaMemcpy(Wd[d], W[d], wb, cudaMemcpyHostToDevice));
        m[d].W = Wd[d]; m[d].y = yd + off[d]; m[d].type = RQ_Q8_0; m[d].rows = rows[d]; m[d].ldy = ld;
    }
    rq_gemm_force_split(split);
    int rc = rq_gemm_q8_0_multi(m, n, cols, T, xd, 0);
    rq_gemm_force_split(0);
    CK(cudaDeviceSynchronize());
    float *y = malloc(yb); CK(cudaMemcpy(y, yd, yb, cudaMemcpyDeviceToHost));
    long bad = 0, padbad = 0;
    int nst = cols / 128, sp = split > nst ? nst : split;
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < n; d++) {
            for (int r = 0; r < rows[d]; r++) {
                float e = emu(W[d] + (size_t)r * cols / 32 * 34, xq + t * qb, cols, sp > 0 ? sp : 1);
                float g = y[(size_t)t * ld + off[d] + r];
                if (memcmp(&g, &e, 4) != 0) {
                    int okk = 0;
                    for (int sp2 = 2; sp == 0 && sp2 <= 8 && !okk; sp2 *= 2) {
                        float e2 = emu(W[d] + (size_t)r * cols / 32 * 34, xq + t * qb, cols, sp2 > nst ? nst : sp2);
                        okk = !memcmp(&g, &e2, 4);
                    }
                    if (!okk) bad++;
                }
            }
            if (d & 1) { uint32_t u; memcpy(&u, &y[(size_t)t * ld + off[d] + rows[d]], 4); if (u != 0xffffffffu) padbad++; }
        }
        for (int c = tot; c < ld; c++) { uint32_t u; memcpy(&u, &y[(size_t)t * ld + c], 4); if (u != 0xffffffffu) padbad++; }
    }
    checks++;
    if (rc || bad || padbad) { fails++; printf("FAIL multi n=%d cols=%d T=%d split=%d rc=%d bad=%ld padbad=%ld\n", n, cols, T, split, rc, bad, padbad); }
    for (int d = 0; d < n; d++) { free(W[d]); cudaFree(Wd[d]); }
    free(xq); free(y); cudaFree(xd); cudaFree(yd);
}

int main(int argc, char **argv) {
    const int small = argc > 1 && !strcmp(argv[1], "small");
    if (rq_gemv_init()) { fprintf(stderr, "init failed\n"); return 2; }
    static const int R[] = {1, 7, 9, 17, 65, 129, 200, 1000};
    static const int C[] = {256, 768, 2304};
    static const int TT[] = {1, 6, 9, 33, 65, 129, 300};
    const int nR = small ? 4 : 8, nC = small ? 2 : 3, nT = small ? 4 : 7;
    for (int a = 0; a < nR; a++)
        for (int b = 0; b < nC; b++)
            for (int c = 0; c < nT; c++) run_single(small ? R[a * 2 + 1] : R[a], C[b], TT[c], (c & 1) ? 3 : 0);
    static const int mr[8] = {1, 9, 64, 65, 200, 17, 127, 300};
    static const int mT[] = {7, 64, 129};
    for (int k = 0; k < 3; k++) for (int sp = 0; sp < 4; sp++) run_multi(8, mr, small ? 768 : 2304, mT[k], sp);
    /* invalid args: NULL y / W, n_mats 0 / 9, unaligned xq */
    {
        int bad = 0; void *p; CK(cudaMalloc(&p, 1 << 20));
        rq_gemv_mat m = {p, NULL, RQ_Q8_0, 16, 16};
        bad |= rq_gemm_q8_0_multi(&m, 1, 256, 8, p, 0) != -1;
        m.y = (float *)p; m.W = NULL; bad |= rq_gemm_q8_0_multi(&m, 1, 256, 8, p, 0) != -1;
        m.W = p; bad |= rq_gemm_q8_0_multi(&m, 0, 256, 8, p, 0) != -1;
        bad |= rq_gemm_q8_0(p, 2000000, 2048, 8, p, (float *)p, 0, 0) != -1;   /* > 4 GB weights: 32-bit offsets */
        bad |= rq_gemm_q8_0(p, 16, 8192, 500000, p, (float *)p, 0, 0) != -1;   /* > 4 GB activations */
        bad |= rq_gemm_q8_0_multi(&m, 1, 256, 8, (char *)p + 4, 0) != -1;
        /* dispatch with a NULL Q8_0 expert: must be rejected, nothing launched */
        rq_gemv_mat mm[2] = {{p, (float *)p, RQ_Q8_0, 16, 16}, {NULL, (float *)p, RQ_Q8_0, 16, 16}};
        bad |= rq_gemv_multi_batched(mm, 2, 256, 16, NULL, 256, p, 0) != -1;
        checks++; if (bad) { fails++; printf("FAIL invalid-arg checks\n"); }
        CK(cudaDeviceSynchronize()); cudaFree(p);
    }
    printf("%ld checks, %d failures\n", checks, fails);
    return fails != 0;
}
