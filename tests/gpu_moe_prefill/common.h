/* common.h — helpers shared by tests/gpu_moe_prefill/{test,bench}_moe_prefill.c */
#ifndef GPU_MOE_PREFILL_COMMON_H
#define GPU_MOE_PREFILL_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime_api.h>

#include "quants.h"
#include "gpu/gemv.cuh"
#include "gpu/moe_prefill.cuh"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); \
    exit(2); } } while (0)

#define GU_BYTES ((size_t)1024 * 1152)   /* Q4_K [1024, 2048] */
#define DN_BYTES ((size_t)2048 * 352)    /* Q5_K [2048, 512]  */
#define XQ_BYTES ((size_t)2560)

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
static inline float bf16_round(float f) {
    uint32_t u; memcpy(&u, &f, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; memcpy(&f, &u, 4); return f;
}
static inline double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ------------------------------------------------------------ experts
 * A small pool of experts quantized with the reference quantizers
 * (src/quants.c) from Gaussian weights; expert e of the device bank is pool
 * entry e % POOL with its rows rotated by a per-expert amount and every
 * super-block scale d multiplied by a per-expert factor, so all experts are
 * distinct (a routing / grouping mistake cannot go unnoticed).            */
#define POOL 5
typedef struct {
    uint8_t *gu[POOL], *dn[POOL];   /* host pool */
    uint8_t *dgu, *ddn;             /* device bank: n experts back to back */
    int n;
} bank_t;

static void quantize_pool(bank_t *b) {
    float *row = malloc(sizeof(float) * 2048);
    for (int p = 0; p < POOL; p++) {
        b->gu[p] = malloc(GU_BYTES); b->dn[p] = malloc(DN_BYTES);
        for (int r = 0; r < 1024; r++) {
            const float sc = 0.02f * (float)(0.5 + urand());
            for (int c = 0; c < 2048; c++) row[c] = sc * nrand();
            rq_quantize_row_q4_K(row, (block_q4_K *)(b->gu[p] + 1152 * (size_t)r), 2048);
        }
        for (int r = 0; r < 2048; r++) {
            const float sc = 0.04f * (float)(0.5 + urand());
            for (int c = 0; c < 512; c++) row[c] = sc * nrand();
            rq_quantize_row_q5_K(row, (block_q5_K *)(b->dn[p] + 352 * (size_t)r), 512);
        }
    }
    free(row);
}

static void scale_d(uint8_t *blk, float f) {   /* d is the first fp16 of Q4_K / Q5_K blocks */
    uint16_t d; memcpy(&d, blk, 2);
    d = rq_fp32_to_fp16(rq_fp16_to_fp32(d) * f);
    memcpy(blk, &d, 2);
}

static void bank_init(bank_t *b, int n) {
    b->n = n;
    quantize_pool(b);
    b->dgu = dmalloc(GU_BYTES * n); b->ddn = dmalloc(DN_BYTES * n);
    uint8_t *gu = malloc(GU_BYTES), *dn = malloc(DN_BYTES);
    for (int e = 0; e < n; e++) {
        const int p = e % POOL, rot = (e * 37) % 1024;
        const float f = 1.0f + 0.003f * (float)(e % 61);
        for (int r = 0; r < 1024; r++) memcpy(gu + 1152 * (size_t)r, b->gu[p] + 1152 * (size_t)((r + rot) % 1024), 1152);
        for (int r = 0; r < 2048; r++) memcpy(dn + 352 * (size_t)r, b->dn[p] + 352 * (size_t)((r + 2 * rot) % 2048), 352);
        for (size_t k = 0; k < GU_BYTES; k += 144) scale_d(gu + k, f);
        for (size_t k = 0; k < DN_BYTES; k += 176) scale_d(dn + k, f);
        CK(cudaMemcpy(b->dgu + GU_BYTES * e, gu, GU_BYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b->ddn + DN_BYTES * e, dn, DN_BYTES, cudaMemcpyHostToDevice));
    }
    free(gu); free(dn);
}
static void bank_free(bank_t *b) {
    for (int p = 0; p < POOL; p++) { free(b->gu[p]); free(b->dn[p]); }
    cudaFree(b->dgu); cudaFree(b->ddn);
}

/* host table for n_layers x n_exp; entries (layer, e) -> bank expert
 * e % bank size, NULL where null_mask[e]; the other layers are all NULL so a
 * wrong layer offset is caught.                                            */
static rq_expert_ptrs *make_table(const bank_t *b, int n_layers, int n_exp, int layer, const uint8_t *null_mask) {
    rq_expert_ptrs *t = calloc((size_t)n_layers * n_exp, sizeof(rq_expert_ptrs));
    for (int e = 0; e < n_exp; e++) {
        if (null_mask && null_mask[e]) continue;
        t[(size_t)layer * n_exp + e].gate_up = b->dgu + GU_BYTES * (e % b->n);
        t[(size_t)layer * n_exp + e].down = b->ddn + DN_BYTES * (e % b->n);
    }
    return t;
}

/* routing: mode 0 = uniform (8 distinct experts per token),
 *          mode 1 = skewed (expert `hot` in every token at a random slot,
 *                   the other 7 from a small set of 12 experts).
 * weights: positive, normalized, bf16-rounded (like rq_router).          */
static void make_routing(int T, int n_exp, int mode, int hot, int *ids, float *w) {
    for (int t = 0; t < T; t++) {
        int *id = ids + 8 * t;
        const int hs = (int)(rnd64() % 8);
        for (int k = 0; k < 8; k++) {
            int e, dup;
            do {
                if (mode == 1 && k == hs) e = hot;
                else if (mode == 1) e = (hot + 1 + (int)(rnd64() % (n_exp < 13 ? n_exp - 1 : 12))) % n_exp;
                else e = (int)(rnd64() % (uint64_t)n_exp);
                dup = 0;
                for (int j = 0; j < k; j++) dup |= id[j] == e;
                if (mode == 1 && k != hs && e == hot) dup = 1;
            } while (dup);
            id[k] = e;
        }
        double s = 0; float p[8];
        for (int k = 0; k < 8; k++) { p[k] = (float)(0.05 + urand()); s += p[k]; }
        for (int k = 0; k < 8; k++) w[8 * t + k] = bf16_round((float)(p[k] / s));
    }
}

#endif
