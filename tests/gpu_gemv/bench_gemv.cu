/*
 * bench_gemv.cu — throughput of the decode matvec kernels (src/gpu/gemv.cu).
 *
 * Every measurement: weights replicated in rotating buffers totalling >= 256 MB
 * (8x the 32 MB L2) so each launch streams its weights from DRAM; NLAUNCH
 * launches captured in one CUDA graph (how the runner will use them), the graph
 * replayed REPS times, timed with cudaEvents; the best of 3 rounds is reported
 * (the GPU may be shared).  GB/s = weight bytes / time per launch.
 *
 * usage: bench_gpu_gemv [filter]   (filter: substring of the section name)
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rq_format.h"
#include "gpu/gemv.cuh"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); \
    exit(2); } } while (0)

#define ROT_BYTES ((size_t)256 << 20)
#define NLAUNCH 64
#define REPS 5

static const char *tn(int t) {
    switch (t) { case RQ_Q8_0: return "Q8_0"; case RQ_Q4_K: return "Q4_K"; case RQ_Q5_K: return "Q5_K";
    case RQ_Q6_K: return "Q6_K"; case RQ_Q6_P: return "Q6_P"; case RQ_BF16: return "BF16"; case RQ_F32: return "F32"; default: return "?"; }
}
static size_t rowb(int t, int cols) {
    switch (t) { case RQ_Q8_0: return cols / 32 * 34; case RQ_Q4_K: return cols / 256 * 144;
    case RQ_Q5_K: return cols / 256 * 176; case RQ_Q6_K: return cols / 256 * 210; case RQ_Q6_P: return cols / 64 * 52;
    case RQ_BF16: return cols * 2; default: return cols * 4; }
}

/* pseudo-random bytes; fp16 scale fields are not fixed up (speed does not
 * depend on the values) except that halves are kept finite-ish by masking  */
__global__ void fill_kernel(uint32_t *p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed;
        x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
        p[i] = x & 0x3bff3bffu;   /* every 16-bit half is a finite fp16 / bf16 < 1 */
    }
}
static void *dalloc_fill(size_t bytes, uint32_t seed) {
    void *p; CK(cudaMalloc(&p, bytes));
    fill_kernel<<<1024, 256>>>((uint32_t *)p, bytes / 4, seed);
    CK(cudaGetLastError());
    return p;
}

/* read-only bandwidth baseline */
__global__ void read_kernel(const int4 *p, size_t n, int *out) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = __ldcs(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) *out = 1;
}

typedef void (*launch_fn)(void *ctx, int i, cudaStream_t s);

/* capture NLAUNCH calls into a graph, return best ms per call */
static double time_graph(launch_fn f, void *ctx, int nl) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nl; i++) f(ctx, i, s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    double best = 1e30;
    for (int round = 0; round < 3; round++) {
        CK(cudaEventRecord(a, s));
        for (int r = 0; r < REPS; r++) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        const double per = ms / (REPS * nl);
        if (per < best) best = per;
    }
    CK(cudaGetLastError());
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); cudaStreamDestroy(s);
    return best;
}

/* ------------------------------------------------------------ contexts */
typedef struct {
    int type, rows, cols, T, nbuf;
    void **W; float *x, *y; void *xq;
    rq_gemv_mat *mats; int nm; void ***Wm;   /* multi */
} gctx;

static void l_gemv(void *c, int i, cudaStream_t s) {
    gctx *g = (gctx *)c;
    void *W = g->W[i % g->nbuf];
    if (g->T == 1) rq_gemv(g->type, W, g->rows, g->cols, g->x, g->xq, g->y, s);
    else rq_gemv_batched(g->type, W, g->rows, g->cols, g->T, g->x, g->cols, g->xq, g->y, g->rows, s);
}
static void l_multi(void *c, int i, cudaStream_t s) {
    gctx *g = (gctx *)c;
    rq_gemv_mat m[RQ_GEMV_MAX_MATS];
    for (int d = 0; d < g->nm; d++) { m[d] = g->mats[d]; m[d].W = g->Wm[d][i % g->nbuf]; }
    if (g->T == 1) rq_gemv_multi(m, g->nm, g->cols, g->x, g->xq, s);
    else rq_gemv_multi_batched(m, g->nm, g->cols, g->T, g->x, g->cols, g->xq, s);
}
static void l_separate(void *c, int i, cudaStream_t s) {
    gctx *g = (gctx *)c;
    for (int d = 0; d < g->nm; d++)
        rq_gemv(g->mats[d].type, g->Wm[d][i % g->nbuf], g->mats[d].rows, g->cols, g->x, g->xq, g->mats[d].y, s);
}

static float *g_x; static void *g_xq; static float *g_y;   /* shared activation / output buffers */

static double bench_gemv(int type, int rows, int cols, int T, int print) {
    const size_t bytes = rowb(type, cols) * rows;
    gctx g; memset(&g, 0, sizeof(g));
    g.type = type; g.rows = rows; g.cols = cols; g.T = T;
    g.nbuf = (int)((ROT_BYTES + bytes - 1) / bytes); if (g.nbuf > 4096) g.nbuf = 4096;
    g.W = (void **)malloc(sizeof(void *) * g.nbuf);
    for (int b = 0; b < g.nbuf; b++) g.W[b] = dalloc_fill(bytes, 77 + b);
    g.x = g_x; g.xq = g_xq; g.y = g_y;
    rq_quantize_q8(g_x, cols, cols, T, g_xq, 0);
    CK(cudaDeviceSynchronize());
    const int nl = bytes > ((size_t)64 << 20) ? 8 : NLAUNCH;
    const double ms = time_graph(l_gemv, &g, nl);
    const double gbs = bytes / (ms * 1e-3) / 1e9;
    if (print) {
        if (T == 1) printf("  %-5s %6d x %-5d %9.2f MB  %8.2f us  %6.1f GB/s\n", tn(type), rows, cols, bytes / 1e6, ms * 1e3, gbs);
        else printf("  %-5s %6d x %-5d T=%-2d %8.2f us  %6.1f GB/s(weights)  %6.2f us/token\n", tn(type), rows, cols, T,
                    ms * 1e3, gbs, ms * 1e3 / T);
    }
    for (int b = 0; b < g.nbuf; b++) cudaFree(g.W[b]);
    free(g.W);
    return gbs;
}

static void bench_multi(const char *name, int cols, int T, const int *types, const int *rows, int n) {
    gctx g; memset(&g, 0, sizeof(g));
    size_t bytes = 0;
    for (int d = 0; d < n; d++) bytes += rowb(types[d], cols) * rows[d];
    g.cols = cols; g.T = T; g.nm = n; g.x = g_x; g.xq = g_xq;
    g.nbuf = (int)((ROT_BYTES + bytes - 1) / bytes);
    g.mats = (rq_gemv_mat *)calloc(n, sizeof(rq_gemv_mat));
    g.Wm = (void ***)malloc(sizeof(void **) * n);
    size_t off = 0;
    for (int d = 0; d < n; d++) {
        g.Wm[d] = (void **)malloc(sizeof(void *) * g.nbuf);
        for (int b = 0; b < g.nbuf; b++) g.Wm[d][b] = dalloc_fill(rowb(types[d], cols) * rows[d], 1000 + 31 * b + d);
        g.mats[d].type = types[d]; g.mats[d].rows = rows[d]; g.mats[d].y = g_y + off; g.mats[d].ldy = 0;
        off += (size_t)rows[d] * T;
    }
    rq_quantize_q8(g_x, cols, cols, T, g_xq, 0);
    CK(cudaDeviceSynchronize());
    const double ms_f = time_graph(l_multi, &g, NLAUNCH);
    printf("  %-34s %7.2f MB  fused: %7.2f us %6.1f GB/s", name, bytes / 1e6, ms_f * 1e3, bytes / (ms_f * 1e-3) / 1e9);
    if (T == 1) {
        const double ms_s = time_graph(l_separate, &g, NLAUNCH);
        printf("  | %d separate launches: %7.2f us %6.1f GB/s", n, ms_s * 1e3, bytes / (ms_s * 1e-3) / 1e9);
    }
    printf("\n");
    for (int d = 0; d < n; d++) { for (int b = 0; b < g.nbuf; b++) cudaFree(g.Wm[d][b]); free(g.Wm[d]); }
    free(g.Wm); free(g.mats);
}

/* ------------------------------------------------------------ MoE / router */
typedef struct {
    rq_expert_ptrs *tab; int n_layers, n_exp; int *ids; float *w; int nsets; float *out; void *ws;
} mctx;
static void l_moe(void *c, int i, cudaStream_t s) {
    mctx *m = (mctx *)c;
    const int set = i % m->nsets;
    rq_moe_decode(m->tab, set % m->n_layers, m->n_exp, m->ids + 8 * set, m->w + 8 * set, g_xq, m->out, 0, m->ws, s);
}
typedef struct { void **W; int n; float *lg; unsigned *cnt; int *ids; float *w; } rctx;
static void l_router(void *c, int i, cudaStream_t s) {
    rctx *r = (rctx *)c;
    rq_router(r->W[i % r->n], 256, 2048, g_x, r->lg, r->cnt, r->ids, r->w, s);
}
static void l_topk(void *c, int i, cudaStream_t s) {
    rctx *r = (rctx *)c; rq_router_topk(r->lg, 1, 256, r->ids, r->w, s);
}
static void l_rgemv(void *c, int i, cudaStream_t s) {
    rctx *r = (rctx *)c; rq_gemv(RQ_BF16, r->W[i % r->n], 256, 2048, g_x, NULL, r->lg, s);
}
__global__ void randf_kernel(float *p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
        p[i] = ((x & 0xffffff) / 8388608.0f - 1.0f);
    }
}
typedef struct { void *W, *W2; float *x, *o1, *o2, *g1, *g2; int T; } rpf_ctx;
static void l_rpf_old(void *c, int i, cudaStream_t s) {
    rpf_ctx *r = (rpf_ctx *)c;
    rq_gemv_mat rm[2] = {{r->W, r->o1, RQ_BF16, 256, 256}, {r->W2, r->g1, RQ_BF16, 1, 1}};
    rq_gemv_multi_batched(rm, 2, 2048, r->T, r->x, 2048, NULL, s);
}
static void l_rpf_new(void *c, int i, cudaStream_t s) {
    rpf_ctx *r = (rpf_ctx *)c;
    rq_router_bf16_gemm(r->W, r->W2, 256, r->T, r->x, 2048, r->o2, 256, r->g2, s);
}
static int g_rt = 1;   /* tokens for the router variants */
static void l_rold(void *c, int i, cudaStream_t s) {   /* runner path before rq_router_bf16: multi GEMV router + gate */
    rctx *r = (rctx *)c;
    rq_gemv_mat rm[2] = {{r->W[i % r->n], r->lg, RQ_BF16, 256, 256}, {r->W[(i + 1) % r->n], r->lg + 1024, RQ_BF16, 1, 1}};
    if (g_rt == 1) rq_gemv_multi(rm, 2, 2048, g_x, NULL, s);
    else rq_gemv_multi_batched(rm, 2, 2048, g_rt, g_x, 2048, NULL, s);
}
static void l_rnew(void *c, int i, cudaStream_t s) {
    rctx *r = (rctx *)c;
    rq_router_bf16(r->W[i % r->n], r->W[(i + 1) % r->n], 256, g_rt, g_x, 2048, r->lg, 256, r->lg + 1024, s);
}
static void l_quant(void *c, int i, cudaStream_t s) { (void)c; (void)i; rq_quantize_q8(g_x, 2048, 2048, 1, g_xq, s); }
typedef struct { const int4 *p; size_t n; int *o; } bctx;
static void l_read(void *c, int i, cudaStream_t s) {
    bctx *b = (bctx *)c; read_kernel<<<34 * 16, 256, 0, s>>>(b->p, b->n, b->o);
}

static int want(const char *filter, const char *name) { return !filter || strstr(name, filter); }

int main(int argc, char **argv) {
    const char *filter = argc > 1 ? argv[1] : NULL;
    CK(cudaSetDevice(0));
    if (rq_gemv_init()) { fprintf(stderr, "init failed\n"); return 2; }
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s, %d SMs, L2 %d MB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize >> 20);
    CK(cudaMalloc((void **)&g_x, 4 * 8192 * 32));
    CK(cudaMalloc(&g_xq, rq_q8_bytes(8192) * 32));
    CK(cudaMalloc((void **)&g_y, 4 * (size_t)248320 * 32));
    fill_kernel<<<64, 256>>>((uint32_t *)g_x, 8192 * 32, 5);   /* finite floats */

    if (want(filter, "read")) {
        printf("== read-only bandwidth baseline (int4 __ldcs streaming, 512 MB)\n");
        bctx b; b.n = ((size_t)512 << 20) / 16;
        b.p = (const int4 *)dalloc_fill((size_t)512 << 20, 9);
        CK(cudaMalloc((void **)&b.o, 4));
        const double ms = time_graph(l_read, &b, 4);
        printf("  %.1f GB/s\n", ((size_t)512 << 20) / (ms * 1e-3) / 1e9);
        cudaFree((void *)b.p); cudaFree(b.o);
    }
    const int shapes[][2] = {{12320, 2048}, {8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048}, {640, 2048},
                             {512, 2048},   {256, 8192},  {8192, 256},  {2048, 512},  {32, 2048},   {1024, 2048}, {256, 2048}};
    const int nsh = sizeof(shapes) / sizeof(shapes[0]);
    if (want(filter, "decode")) {
        printf("== decode GEMV (T=1), graph-launched, weights from DRAM\n");
        const int types[] = {RQ_Q8_0, RQ_Q4_K, RQ_Q5_K, RQ_Q6_K, RQ_BF16, RQ_F32};
        for (int t = 0; t < 6; t++)
            for (int s = 0; s < nsh; s++) bench_gemv(types[t], shapes[s][0], shapes[s][1], 1, 1);
    }
    if (want(filter, "lm_head")) {
        printf("== lm_head Q6_K 248320 x 2048\n");
        bench_gemv(RQ_Q6_K, 248320, 2048, 1, 1);
    }
    if (want(filter, "quantize")) {
        const double ms = time_graph(l_quant, NULL, NLAUNCH);
        printf("== quantize 2048 -> q8: %.2f us per launch (in a graph)\n", ms * 1e3);
    }
    if (want(filter, "multi")) {
        printf("== fused multi-matrix (same input), cols=2048\n");
        { const int t[] = {RQ_Q8_0, RQ_Q8_0, RQ_Q8_0, RQ_Q8_0}; const int r[] = {8192, 512, 512, 640};
          bench_multi("attn-like 8192+512+512+640 Q8_0", 2048, 1, t, r, 4); }
        { const int t[] = {RQ_Q8_0, RQ_Q8_0, RQ_BF16, RQ_BF16}; const int r[] = {512, 512, 256, 1};
          bench_multi("shared gate/up + router + sh_gate", 2048, 1, t, r, 4); }
        { const int t[] = {RQ_Q8_0, RQ_F32, RQ_Q8_0}; const int r[] = {256, 4, 32};
          bench_multi("HC-like 256+4(F32)+32 Q8_0", 2048, 1, t, r, 3); }
        { const int t[] = {RQ_Q8_0, RQ_Q8_0, RQ_Q8_0, RQ_Q8_0}; const int r[] = {8192, 512, 512, 640};
          bench_multi("attn-like, T=8", 2048, 8, t, r, 4); }
    }
    if (want(filter, "batched")) {
        printf("== batched GEMV (prefill)\n");
        const int Ts[] = {1, 2, 3, 4, 8, 16};
        const int bt[][3] = {{RQ_Q8_0, 12320, 2048}, {RQ_Q8_0, 2048, 2048}, {RQ_Q8_0, 2048, 512}, {RQ_Q4_K, 2048, 2048},
                             {RQ_Q5_K, 2048, 512},   {RQ_Q6_K, 8192, 2048}, {RQ_BF16, 256, 2048}};
        for (int i = 0; i < 7; i++)
            for (int k = 0; k < 6; k++) bench_gemv(bt[i][0], bt[i][1], bt[i][2], Ts[k], 1);
    }
    if (want(filter, "verify")) {
        printf("== layer shapes at T=1 and T=3 (speculative verify)\n");
        const int vs[][3] = {{RQ_Q8_0, 12352, 2048}, {RQ_Q8_0, 9856, 2048}, {RQ_Q8_0, 2048, 4096}, {RQ_Q8_0, 256, 8192},
                             {RQ_Q8_0, 8192, 256},   {RQ_Q8_0, 1024, 2048}, {RQ_Q8_0, 2048, 512},  {RQ_BF16, 257, 2048}};
        for (int i = 0; i < 8; i++) { bench_gemv(vs[i][0], vs[i][1], vs[i][2], 1, 1); bench_gemv(vs[i][0], vs[i][1], vs[i][2], 3, 1); }
    }
    if (want(filter, "q6p")) {
        printf("== dense layer shapes, Q8_0 vs Q6_P, T=1 and T=3\n");
        const int vs[][2] = {{12352, 2048}, {9856, 2048}, {2048, 4096}, {256, 8192}, {8192, 256}, {1024, 2048}, {2048, 512}};
        for (int i = 0; i < 7; i++)
            for (int ty : {RQ_Q8_0, RQ_Q6_P}) { bench_gemv(ty, vs[i][0], vs[i][1], 1, 1); bench_gemv(ty, vs[i][0], vs[i][1], 3, 1); }
    }
    if (want(filter, "router")) {
        rctx r; r.n = 40; r.W = (void **)malloc(sizeof(void *) * r.n);
        for (int i = 0; i < r.n; i++) r.W[i] = dalloc_fill((size_t)256 * 2048 * 2, 300 + i);
        CK(cudaMalloc((void **)&r.lg, 4 * 2048)); CK(cudaMalloc((void **)&r.cnt, 4)); CK(cudaMemset(r.cnt, 0, 4));
        CK(cudaMalloc((void **)&r.ids, 32)); CK(cudaMalloc((void **)&r.w, 32));
        const double ms = time_graph(l_router, &r, NLAUNCH);
        printf("== router BF16 256x2048 + softmax/top-8 (gemv + top-k kernels): %.2f us  (%.1f GB/s on 1 MB)\n", ms * 1e3,
               (256.0 * 2048 * 2) / (ms * 1e-3) / 1e9);
        const double ms_t = time_graph(l_topk, &r, NLAUNCH);
        const double ms_g = time_graph(l_rgemv, &r, NLAUNCH);
        printf("   (separately: BF16 gemv %.2f us, rq_router_topk T=1 %.2f us)\n", ms_g * 1e3, ms_t * 1e3);
        for (int t : {1, 2, 3}) {
            g_rt = t;
            const double mo = time_graph(l_rold, &r, NLAUNCH), mn = time_graph(l_rnew, &r, NLAUNCH);
            printf("   router+gate 257x2048 T=%d: multi-GEMV %.2f us, rq_router_bf16 %.2f us\n", t, mo * 1e3, mn * 1e3);
        }
        for (int i = 0; i < r.n; i++) cudaFree(r.W[i]);
        cudaFree(r.lg); cudaFree(r.cnt); cudaFree(r.ids); cudaFree(r.w); free(r.W);
    }
    if (want(filter, "routerpf")) {
        rpf_ctx r;
        r.W = dalloc_fill((size_t)256 * 2048 * 2, 901); r.W2 = dalloc_fill((size_t)2048 * 2, 902);
        CK(cudaMalloc((void **)&r.x, 4 * 512 * 2048)); randf_kernel<<<256, 256>>>(r.x, 512 * 2048, 7);
        CK(cudaMalloc((void **)&r.o1, 4 * 512 * 256)); CK(cudaMalloc((void **)&r.o2, 4 * 512 * 256));
        CK(cudaMalloc((void **)&r.g1, 4 * 512)); CK(cudaMalloc((void **)&r.g2, 4 * 512));
        printf("== prefill router 257x2048 BF16: multi-GEMV batched vs tiled GEMM\n");
        for (int t : {5, 37, 256, 512}) {
            r.T = t;
            l_rpf_old(&r, 0, 0); l_rpf_new(&r, 0, 0); CK(cudaDeviceSynchronize());
            float *h1 = (float *)malloc(4 * t * 256), *h2 = (float *)malloc(4 * t * 256), a1[512], a2[512];
            CK(cudaMemcpy(h1, r.o1, 4 * t * 256, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2, r.o2, 4 * t * 256, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(a1, r.g1, 4 * t, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a2, r.g2, 4 * t, cudaMemcpyDeviceToHost));
            double md = 0, mx = 0;
            for (int i = 0; i < t * 256; i++) { md = fmax(md, fabs(h1[i] - h2[i])); mx = fmax(mx, fabs(h1[i])); }
            for (int i = 0; i < t; i++) { md = fmax(md, fabs(a1[i] - a2[i])); mx = fmax(mx, fabs(a1[i])); }
            free(h1); free(h2);
            const double mo = time_graph(l_rpf_old, &r, 20), mn = time_graph(l_rpf_new, &r, 20);
            printf("   T=%3d: old %8.2f us, gemm %7.2f us   max|diff| %.3g (max|y| %.3g)%s\n", t, mo * 1e3, mn * 1e3, md, mx,
                   md <= 1e-4 * mx ? "" : "  MISMATCH");
        }
        cudaFree(r.W); cudaFree(r.W2); cudaFree(r.x); cudaFree(r.o1); cudaFree(r.o2); cudaFree(r.g1); cudaFree(r.g2);
    }
    if (want(filter, "moe")) {
        /* 2 layers x 256 experts (~970 MB), 64 random top-8 sets */
        mctx m; m.n_layers = 2; m.n_exp = 256; m.nsets = 64;
        const size_t gu = (size_t)1024 * 1152, dn = (size_t)2048 * 352;
        const int nE = m.n_layers * m.n_exp;
        uint8_t *pool = (uint8_t *)dalloc_fill((gu + dn) * nE, 4242);
        rq_expert_ptrs *tab = (rq_expert_ptrs *)malloc(sizeof(rq_expert_ptrs) * nE);
        for (int e = 0; e < nE; e++) { tab[e].gate_up = pool + (gu + dn) * e; tab[e].down = pool + (gu + dn) * e + gu; }
        CK(cudaMalloc((void **)&m.tab, sizeof(rq_expert_ptrs) * nE));
        CK(cudaMemcpy(m.tab, tab, sizeof(rq_expert_ptrs) * nE, cudaMemcpyHostToDevice));
        int *ids = (int *)malloc(32 * m.nsets); float *w = (float *)malloc(32 * m.nsets);
        uint32_t st = 12345;
        for (int s = 0; s < m.nsets; s++)
            for (int k = 0; k < 8; k++) {
                int e, dup;
                do { st = st * 1664525u + 1013904223u; e = (st >> 8) % 256; dup = 0;
                     for (int j = 0; j < k; j++) dup |= ids[8 * s + j] == e; } while (dup);
                ids[8 * s + k] = e; w[8 * s + k] = 0.125f;
            }
        CK(cudaMalloc((void **)&m.ids, 32 * m.nsets)); CK(cudaMalloc((void **)&m.w, 32 * m.nsets));
        CK(cudaMemcpy(m.ids, ids, 32 * m.nsets, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.w, w, 32 * m.nsets, cudaMemcpyHostToDevice));
        CK(cudaMalloc((void **)&m.out, 4 * 2048)); CK(cudaMalloc(&m.ws, rq_moe_ws_bytes()));
        rq_quantize_q8(g_x, 2048, 2048, 1, g_xq, 0);
        CK(cudaDeviceSynchronize());
        const double ms = time_graph(l_moe, &m, NLAUNCH);
        const double bytes = 8.0 * (gu + dn);
        printf("== MoE decode, 8 GPU experts (Q4_K gate_up + Q5_K down, 2 kernels): %.2f us  (%.1f GB/s on %.1f MB)\n",
               ms * 1e3, bytes / (ms * 1e-3) / 1e9, bytes / 1e6);
        /* half of the experts on the CPU (NULL) */
        for (int e = 0; e < nE; e += 2) { tab[e].gate_up = NULL; tab[e].down = NULL; }
        CK(cudaMemcpy(m.tab, tab, sizeof(rq_expert_ptrs) * nE, cudaMemcpyHostToDevice));
        const double ms2 = time_graph(l_moe, &m, NLAUNCH);
        printf("   (with ~half of the selected experts CPU-resident / skipped: %.2f us)\n", ms2 * 1e3);
        cudaFree(pool); cudaFree(m.tab); cudaFree(m.ids); cudaFree(m.w); cudaFree(m.out); cudaFree(m.ws);
        free(tab); free(ids); free(w);
    }
    return 0;
}
