/* bench_cpu_moe.c — decode latency of cpu_moe_run_decode (cold experts, from a pool larger than L3)
 * usage: bench_cpu_moe [threads...]   (default 8) */
#define _GNU_SOURCE
#include "cpu_moe.h"
#include "model.h"
#include "rq_format.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GU_BYTES ((size_t)2 * QW_MOE_INTER * (QW_HIDDEN / QK_K) * sizeof(block_q4_K))
#define DN_BYTES ((size_t)QW_HIDDEN * (QW_MOE_INTER / QK_K) * sizeof(block_q5_K))
#define POOL 200

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    int nthr = argc > 1 ? atoi(argv[1]) : 8;
    if (cpu_moe_init(nthr)) { fprintf(stderr, "init failed\n"); return 1; }
    size_t eb = GU_BYTES + DN_BYTES;
    uint8_t *pool = aligned_alloc(2 << 20, ((eb * POOL) + (2 << 20) - 1) & ~(size_t)((2 << 20) - 1));
    /* valid-ish blocks: random bytes, but fp16 scales set to small values to avoid inf/nan */
    srand(1);
    for (size_t i = 0; i < eb * POOL; i++) pool[i] = (uint8_t)rand();
    for (int e = 0; e < POOL; e++) {
        block_q4_K *g = (block_q4_K *)(pool + e * eb);
        for (size_t b = 0; b < GU_BYTES / sizeof(block_q4_K); b++) { g[b].d = 0x1400; g[b].dmin = 0x1400; }
        block_q5_K *d = (block_q5_K *)(pool + e * eb + GU_BYTES);
        for (size_t b = 0; b < DN_BYTES / sizeof(block_q5_K); b++) { d[b].d = 0x1400; d[b].dmin = 0x1400; }
    }
    float x[QW_HIDDEN], out[QW_HIDDEN], w[8];
    for (int i = 0; i < QW_HIDDEN; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int k = 0; k < 8; k++) w[k] = 0.125f;
    printf("threads %d, expert %.2f MB, pool %d experts (%.0f MB)\n", nthr, eb / 1e6, POOL, eb * POOL / 1e6);
    for (int n = 1; n <= 8; n++) {
        const void *gu[8], *dn[8];
        double best = 1e9, sum = 0; int reps = 400, e0 = 0;
        for (int r = 0; r < reps; r++) {
            for (int k = 0; k < n; k++) { int e = (e0 + k * 37) % POOL; gu[k] = pool + e * eb; dn[k] = pool + e * eb + GU_BYTES; }
            e0 = (e0 + 61) % POOL;
            double a = now();
            cpu_moe_run_decode(gu, dn, w, n, x, out);
            double t = now() - a;
            if (r >= 10) { sum += t; if (t < best) best = t; }
        }
        double avg = sum / (reps - 10);
        printf("  n=%d experts: avg %7.1f us  best %7.1f us  -> %5.1f GB/s\n", n, avg * 1e6, best * 1e6, n * eb / avg / 1e9);
    }
    /* T=2 (speculative verify): n distinct experts, the first `sh` shared by both tokens -> run_batch */
    float x2[2 * QW_HIDDEN], o2[2 * QW_HIDDEN];
    for (int i = 0; i < 2 * QW_HIDDEN; i++) x2[i] = (float)rand() / RAND_MAX - 0.5f;
    cpu_moe_reserve_batch(512, 4096);
    for (int n = 1; n <= 8; n++) {
        const void *gu[16], *dn[16]; int32_t off[17], tid[16]; float tw[16];
        double sum = 0, sumd = 0; int reps = 400, e0 = 0;
        for (int r = 0; r < reps; r++) {
            int na = 0;
            for (int k = 0; k < n; k++) {
                int e = (e0 + k * 37) % POOL; gu[k] = pool + e * eb; dn[k] = pool + e * eb + GU_BYTES;
                off[k] = na; tid[na] = k & 1; tw[na++] = 0.125f;
                if (k == 0) { tid[na] = 1; tw[na++] = 0.125f; }     /* expert 0 used by both tokens */
            }
            off[n] = na;
            e0 = (e0 + 61) % POOL;
            double a = now();
            cpu_moe_run_batch(gu, dn, n, off, tid, tw, 2, x2, o2);
            double t = now() - a;
            /* same work as two run_decode calls (token 0: even k + 0; token 1: odd k + 0) */
            const void *g0[8], *d0[8], *g1[8], *d1[8]; int n0 = 0, n1 = 0;
            for (int k = 0; k < n; k++) {
                int e = (e0 + 3 * POOL - 61 + k * 37) % POOL;
                if (k == 0 || !(k & 1)) { g0[n0] = pool + e * eb; d0[n0++] = pool + e * eb + GU_BYTES; }
                if (k == 0 || (k & 1)) { g1[n1] = pool + e * eb; d1[n1++] = pool + e * eb + GU_BYTES; }
            }
            double c = now();
            cpu_moe_run_decode(g0, d0, w, n0, x2, o2);
            cpu_moe_run_decode(g1, d1, w, n1, x2 + QW_HIDDEN, o2 + QW_HIDDEN);
            double td = now() - c;
            if (r >= 10) { sum += t; sumd += td; }
        }
        printf("  T=2, %d distinct experts: run_batch %7.1f us   2x run_decode %7.1f us (2nd pass warm)\n", n,
               sum / (reps - 10) * 1e6, sumd / (reps - 10) * 1e6);
    }
    return 0;
}
