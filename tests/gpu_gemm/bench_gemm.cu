/*
 * bench_gemm.cu — int8 tensor-core GEMM (src/gpu/gemm.cu) vs the dp4a batched
 * GEMV path (rq_gemv_batched with the GEMM dispatch disabled).
 *
 * Every measurement: weights replicated in rotating buffers totalling >= 128 MB
 * (4x the 32 MB L2) so each launch streams its weights from DRAM; NLAUNCH
 * launches captured in one CUDA graph, replayed REPS times, timed with
 * cudaEvents; the best of ROUNDS rounds is reported (the GPU is shared).
 *   GB/s(eq)  = weight bytes / time      (as if the weights were read once)
 *   TOPS      = 2 * rows * cols * T / time
 *   x dp4a    = time(dp4a batched) / time(GEMM)
 *   dec-eq    = time / time(T=1 decode GEMV): the batch costs as much as
 *               this many single-token decode matvecs
 *
 * usage: bench_gpu_gemm [mode]   mode: table (default) | tune | thr
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "rq_format.h"
#include "gpu/gemv.cuh"
#include "gpu/gemm.cuh"

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #call); \
    exit(2); } } while (0)

#define ROT_BYTES ((size_t)128 << 20)
static int REPS = 4;
#define ROUNDS 5
#define MAXT 512

static void *dmalloc(size_t n) {   /* waits (<= 10 min) if the shared GPU is full */
    void *p = NULL;
    for (int i = 0; i < 120; i++) {
        cudaError_t e = cudaMalloc(&p, n);
        if (e == cudaSuccess) return p;
        if (e != cudaErrorMemoryAllocation) { fprintf(stderr, "cudaMalloc: %s\n", cudaGetErrorString(e)); exit(2); }
        cudaGetLastError();
        fprintf(stderr, "cudaMalloc(%zu) out of memory, waiting...\n", n);
        sleep(5);
    }
    fprintf(stderr, "gave up\n"); exit(2);
}

__global__ void fill_q8_0(uint8_t *p, size_t nblk, uint32_t seed) {
    for (size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x; b < nblk; b += (size_t)gridDim.x * blockDim.x) {
        uint8_t *q = p + 34 * b;
        uint32_t x = (uint32_t)b * 2654435761u ^ seed;
        q[0] = 0x00; q[1] = 0x14;   /* fp16 ~1e-3 */
        for (int k = 0; k < 32; k++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; q[2 + k] = (uint8_t)x; }
    }
}
__global__ void fill_f(float *x, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        x[i] = __sinf((float)i * 0.37f) * 2.0f;
}

struct Ctx {
    int mode;                 /* 0 gemm, 1 dp4a batched, 2 decode gemv, 3 multi gemm, 4 multi dp4a */
    int cols, T, nbuf, nm;
    int rows[4], ld;
    void **W[4];
    void *xq; float *x, *y;
};

static void do_launch(Ctx *c, int i, cudaStream_t s) {
    const int b = i % c->nbuf;
    if (c->mode <= 2) {
        const int rows = c->rows[0];
        if (c->mode == 0) rq_gemm_q8_0(c->W[0][b], rows, c->cols, c->T, c->xq, c->y, rows, s);
        else if (c->mode == 1) rq_gemv_batched(RQ_Q8_0, c->W[0][b], rows, c->cols, c->T, c->x, c->cols, c->xq, c->y, rows, s);
        else rq_gemv(RQ_Q8_0, c->W[0][b], rows, c->cols, c->x, c->xq, c->y, s);
        return;
    }
    rq_gemv_mat m[4];
    int off = 0;
    for (int d = 0; d < c->nm; d++) {
        m[d].W = c->W[d][b]; m[d].type = RQ_Q8_0; m[d].rows = c->rows[d]; m[d].y = c->y + off; m[d].ldy = c->ld;
        off += c->rows[d];
    }
    if (c->mode == 3) rq_gemm_q8_0_multi(m, c->nm, c->cols, c->T, c->xq, s);
    else rq_gemv_multi_batched(m, c->nm, c->cols, c->T, c->x, c->cols, c->xq, s);
}

static double time_graph(Ctx *c, int nl) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nl; i++) do_launch(c, i, s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    double best = 1e30;
    for (int r = 0; r < ROUNDS; r++) {
        CK(cudaEventRecord(a, s));
        for (int k = 0; k < REPS; k++) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        const double per = ms / (REPS * nl);
        if (per < best) best = per;
    }
    CK(cudaGetLastError());
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b); cudaStreamDestroy(s);
    return best;   /* ms per launch */
}

static void *g_xq; static float *g_x, *g_y;

static void setup(Ctx *c, int nm, const int *rows, int cols) {
    memset(c, 0, sizeof(*c));
    c->nm = nm; c->cols = cols; c->ld = 0;
    size_t bytes = 0;
    for (int d = 0; d < nm; d++) { c->rows[d] = rows[d]; c->ld += rows[d]; bytes += (size_t)rows[d] * cols / 32 * 34; }
    c->nbuf = (int)((ROT_BYTES + bytes - 1) / bytes);
    if (c->nbuf > 512) c->nbuf = 512;
    for (int d = 0; d < nm; d++) {
        const size_t nb = (size_t)rows[d] * cols / 32;
        c->W[d] = (void **)malloc(sizeof(void *) * c->nbuf);
        for (int b = 0; b < c->nbuf; b++) {
            c->W[d][b] = dmalloc(nb * 34);
            fill_q8_0<<<256, 256>>>((uint8_t *)c->W[d][b], nb, 1234u + 77u * b + d);
        }
    }
    CK(cudaGetLastError());
    c->x = g_x; c->xq = g_xq; c->y = g_y;
    CK(cudaDeviceSynchronize());
}
static void teardown(Ctx *c) {
    for (int d = 0; d < c->nm; d++) { for (int b = 0; b < c->nbuf; b++) cudaFree(c->W[d][b]); free(c->W[d]); }
}
static double wbytes(const Ctx *c) {
    double b = 0; for (int d = 0; d < c->nm; d++) b += (double)c->rows[d] * c->cols / 32 * 34; return b;
}
static double macs(const Ctx *c, int T) {
    double m = 0; for (int d = 0; d < c->nm; d++) m += (double)c->rows[d] * c->cols; return m * T;
}
static double run(Ctx *c, int mode, int T) {
    c->mode = mode; c->T = T;
    CK(rq_quantize_q8(c->x, c->cols, c->cols, T, c->xq, 0) == 0 ? cudaSuccess : cudaErrorInvalidValue);
    CK(cudaDeviceSynchronize());
    const double wb = wbytes(c);
    const int nl = wb > 32e6 ? 8 : (wb > 4e6 ? 32 : 64);
    if (mode == 1 || mode == 4) rq_gemv_set_gemm_min_t(1 << 30);
    const double ms = time_graph(c, nl);
    rq_gemv_set_gemm_min_t(RQ_GEMM_MIN_T_DEFAULT);
    return ms;
}

static const int SH[][2] = {{8192, 2048}, {4096, 2048}, {512, 2048}, {640, 2048}, {32, 2048},
                            {2048, 4096}, {256, 8192}, {8192, 256}, {2048, 512}};
static const int NSH = 9;

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "table";
    CK(cudaSetDevice(0));
    { const char *e = getenv("BENCH_REPS"); if (e && atoi(e) > 0) REPS = atoi(e); }
    if (rq_gemv_init()) { fprintf(stderr, "init failed\n"); return 2; }
    g_x = (float *)dmalloc(sizeof(float) * (size_t)MAXT * 8192);
    g_xq = dmalloc(rq_q8_bytes(8192) * MAXT);
    g_y = (float *)dmalloc(sizeof(float) * (size_t)MAXT * 12352);
    fill_f<<<256, 256>>>(g_x, (size_t)MAXT * 8192);
    CK(cudaDeviceSynchronize());

    if (!strcmp(mode, "one") && argc >= 5) {
        /* one shape: bench_gpu_gemm one rows cols T  (cfg / split from env) */
        const int sh[2] = {atoi(argv[2]), atoi(argv[3])}, T = atoi(argv[4]);
        Ctx c; setup(&c, 1, sh, sh[1]);
        const double tg = run(&c, 0, T);
        printf("%dx%d T=%d: %.2f us  %.1f TOPS\n", sh[0], sh[1], T, tg * 1e3, 2 * macs(&c, T) / (tg * 1e-3) / 1e12);
        teardown(&c);
        return 0;
    }
    if (!strcmp(mode, "quick")) {
        /* a few shapes at T = 512 / 128 / 32 with the automatic configuration */
        static const int q[][2] = {{8192, 2048}, {2048, 4096}, {256, 8192}, {512, 2048}, {8192, 256}};
        for (int si = 0; si < 5; si++) {
            Ctx c; setup(&c, 1, q[si], q[si][1]);
            const double t512 = run(&c, 0, 512), t128 = run(&c, 0, 128), t32 = run(&c, 0, 32);
            printf("%5dx%-5d T=512 %8.1f us %6.1f TOPS   T=128 %7.1f us   T=32 %7.1f us\n", q[si][0], q[si][1],
                   t512 * 1e3, 2 * macs(&c, 512) / (t512 * 1e-3) / 1e12, t128 * 1e3, t32 * 1e3);
            teardown(&c);
        }
        return 0;
    }
    if (!strcmp(mode, "tune")) {
        /* every tile configuration for every shape and T */
        static const int Ts[] = {16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512};
        printf("%-11s", "shape \\ T");
        for (int i = 0; i < 11; i++) printf(" %10d", Ts[i]);
        printf("     (us per launch, cfg0 / cfg1 / cfg2)\n");
        for (int si = 0; si < NSH; si++) {
            Ctx c; setup(&c, 1, SH[si], SH[si][1]);
            for (int cfg = 0; cfg < 3; cfg++) {
                rq_gemm_force_cfg(cfg);
                printf("%5dx%-5d", SH[si][0], SH[si][1]);
                for (int i = 0; i < 11; i++) printf(" %10.2f", run(&c, 0, Ts[i]) * 1e3);
                printf("   cfg%d\n", cfg);
            }
            rq_gemm_force_cfg(-1);
            teardown(&c);
        }
        return 0;
    }
    if (!strcmp(mode, "thr")) {
        /* dp4a vs GEMM (auto cfg) at small T: picks the dispatch threshold */
        static const int Ts[] = {2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32};
        printf("%-11s", "shape \\ T");
        for (int i = 0; i < 11; i++) printf(" %13d", Ts[i]);
        printf("    (us dp4a / us gemm)\n");
        for (int si = 0; si < NSH; si++) {
            Ctx c; setup(&c, 1, SH[si], SH[si][1]);
            printf("%5dx%-5d", SH[si][0], SH[si][1]);
            for (int i = 0; i < 11; i++) printf(" %6.1f/%6.1f", run(&c, 1, Ts[i]) * 1e3, run(&c, 0, Ts[i]) * 1e3);
            printf("\n");
            teardown(&c);
        }
        return 0;
    }

    /* table at T = 512 (+ dp4a comparison), then the speedup vs T */
    printf("T = 512   (best of %d rounds, weights streamed from DRAM)\n", ROUNDS);
    printf("%-11s %9s %9s %8s %7s %9s %8s %8s %8s\n", "shape", "MB", "gemm us", "GB/s eq", "TOPS", "dp4a us",
           "dp4aTOPS", "x dp4a", "dec-eq");
    for (int si = 0; si < NSH; si++) {
        Ctx c; setup(&c, 1, SH[si], SH[si][1]);
        const double tg = run(&c, 0, 512), td = run(&c, 1, 512), t1 = run(&c, 2, 1);
        printf("%5dx%-5d %9.2f %9.1f %8.0f %7.1f %9.1f %8.1f %8.2f %8.1f\n", SH[si][0], SH[si][1], wbytes(&c) / 1e6,
               tg * 1e3, wbytes(&c) / (tg * 1e-3) / 1e9, 2 * macs(&c, 512) / (tg * 1e-3) / 1e12, td * 1e3,
               2 * macs(&c, 512) / (td * 1e-3) / 1e12, td / tg, tg / t1);
        teardown(&c);
    }
    {
        static const int ma[4] = {8192, 512, 512, 640}, mdn[4] = {8192, 4096, 32, 32};
        const int *sets[2] = {ma, mdn};
        const char *nm[2] = {"multi attn q/k/v/iqk", "multi dn qkv/z/a/b"};
        for (int k = 0; k < 2; k++) {
            Ctx c; setup(&c, 4, sets[k], 2048);
            const double tg = run(&c, 3, 512), td = run(&c, 4, 512);
            printf("%-21s %6.1f MB  gemm %8.1f us  %6.0f GB/s eq  %5.1f TOPS   dp4a %8.1f us  x%.2f\n", nm[k],
                   wbytes(&c) / 1e6, tg * 1e3, wbytes(&c) / (tg * 1e-3) / 1e9, 2 * macs(&c, 512) / (tg * 1e-3) / 1e12,
                   td * 1e3, td / tg);
            teardown(&c);
        }
    }
    printf("\nspeedup vs dp4a batched (time dp4a / time gemm) by T\n%-11s", "shape \\ T");
    static const int Ts[] = {16, 32, 64, 128, 256, 512};
    for (int i = 0; i < 6; i++) printf(" %7d", Ts[i]);
    printf("\n");
    for (int si = 0; si < NSH; si++) {
        Ctx c; setup(&c, 1, SH[si], SH[si][1]);
        printf("%5dx%-5d", SH[si][0], SH[si][1]);
        for (int i = 0; i < 6; i++) printf(" %7.2f", run(&c, 1, Ts[i]) / run(&c, 0, Ts[i]));
        printf("\n");
        teardown(&c);
    }
    return 0;
}
