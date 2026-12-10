/* common.h — helpers shared by tests/gpu_gemv/test_gemv.c and bench_gemv.c */
#ifndef GPU_GEMV_TEST_COMMON_H
#define GPU_GEMV_TEST_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime_api.h>

#include "quants.h"
#include "gpu/gemv.cuh"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); \
    exit(2); } } while (0)

static uint64_t g_rs = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd64(void) {
    g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17; return g_rs;
}
static inline double urand(void) { return ((rnd64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static inline float nrand(void) {
    return (float)(sqrt(-2.0 * log(urand())) * cos(6.283185307179586 * urand()));
}
static inline uint16_t f2bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u));
    return (uint16_t)(u >> 16);
}
static inline float bf16_round(float f) { uint32_t u = (uint32_t)f2bf(f) << 16; float r; memcpy(&r, &u, 4); return r; }

static const char *tname(int t) { return rq_type_name((uint32_t)t); }

/* Fast random matrix generation directly in block form (random bytes with
 * sane fp16 scales): every bit pattern of quants / packed scales is valid.  */
static void gen_rows(int type, void *dst, int64_t rows, int cols) {
    const size_t rb = rq_row_size((uint32_t)type, cols);
    uint8_t *p = (uint8_t *)dst;
    const size_t total = rb * (size_t)rows;
    if (type == RQ_BF16) {
        uint16_t *w = (uint16_t *)dst;
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = f2bf(nrand() * 0.05f);
        return;
    }
    if (type == RQ_F32) {
        float *w = (float *)dst;
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = nrand() * 0.05f;
        return;
    }
    for (size_t i = 0; i + 8 <= total; i += 8) { uint64_t r = rnd64(); memcpy(p + i, &r, 8); }
    for (size_t i = total & ~(size_t)7; i < total; i++) p[i] = (uint8_t)rnd64();
    const int64_t nblk = (int64_t)(total / rq_type_block_bytes((uint32_t)type));
    for (int64_t b = 0; b < nblk; b++) {
        switch (type) {
        case RQ_Q8_0: { block_q8_0 *q = (block_q8_0 *)p + b; q->d = rq_fp32_to_fp16((float)(0.5 + urand()) * 2e-3f);
            for (int k = 0; k < 32; k++) if (q->qs[k] == -128) q->qs[k] = -127; } break;
        case RQ_Q4_K: { block_q4_K *q = (block_q4_K *)p + b; q->d = rq_fp32_to_fp16((float)(0.5 + urand()) * 2e-4f);
            q->dmin = rq_fp32_to_fp16((float)(0.5 + urand()) * 2e-4f); } break;
        case RQ_Q5_K: { block_q5_K *q = (block_q5_K *)p + b; q->d = rq_fp32_to_fp16((float)(0.5 + urand()) * 1e-4f);
            q->dmin = rq_fp32_to_fp16((float)(0.5 + urand()) * 2e-4f); } break;
        case RQ_Q6_K: { block_q6_K *q = (block_q6_K *)p + b; q->d = rq_fp32_to_fp16((float)(0.5 + urand()) * 1e-4f); } break;
        }
    }
}

static inline double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

#endif
