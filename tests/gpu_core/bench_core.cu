/*
 * bench_core.cu — latency / throughput of the core kernels on this GPU.
 * Decode kernels: 200 launches captured in one CUDA graph, time per launch
 * (what one kernel costs inside the per-token graph).  Prefill: events
 * around single launches (median of 5).
 * Build/run: make -f mk/gpu_core.mk bench-gpu-core
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <functional>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "gpu/core.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define OK(x) do { if ((x) != 0) { fprintf(stderr, "%s:%d launcher failed: %s\n", __FILE__, __LINE__, \
    cudaGetErrorString(cudaGetLastError())); exit(1); } } while (0)

static cudaStream_t st;
static unsigned rng = 12345;
static float frand() { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) / 16777216.0f) * 2.0f - 1.0f; }

static float *dfill(size_t n, float scale = 1.0f, float offset = 0.0f) {
    std::vector<float> h(n);
    for (auto &x : h) x = offset + scale * frand();
    float *d; CK(cudaMalloc(&d, n * 4)); CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
    return d;
}
static uint16_t *dfill16(size_t n, float scale = 1.0f) {
    std::vector<__half> h(n);
    for (auto &x : h) x = __float2half(scale * frand());
    uint16_t *d; CK(cudaMalloc(&d, n * 2)); CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
    return d;
}
static void *dzero(size_t n) { void *d; CK(cudaMalloc(&d, n)); CK(cudaMemset(d, 0, n)); return d; }

/* per-launch time inside a CUDA graph of `n` launches (us) */
static double graph_us(const std::function<void()> &f, int n = 200) {
    f(); CK(cudaStreamSynchronize(st));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < n; i++) f();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> ts;
    for (int r = 0; r < 5; r++) {
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    return ts[2] * 1000.0 / n;
}
/* median time of a (possibly multi-kernel) call, ms */
static double event_ms(const std::function<void()> &f, int reps = 5) {
    f(); CK(cudaStreamSynchronize(st));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> ts;
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(a, st)); f(); CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[reps / 2];
}

int main(int argc, char **argv) {
    CK(cudaStreamCreate(&st));
    OK(qw_core_init());
    const int MAXT = 8192;

    /* ---------------------------------------------------------- buffers */
    float *h = dfill((size_t)MAXT * 8192, 2.0f), *o = dfill((size_t)MAXT * 2048), *winj = dfill(MAXT * 4, 0.5f, 1.0f);
    float *hcw = dfill(8192, 0.1f), *Winj = dfill(4 * 8192, 0.01f);
    float *nx = (float *)dzero((size_t)MAXT * 8192 * 4), *bpart = (float *)dzero(MAXT * 16 * 4);
    void *nxq = dzero(qw_q8_bytes(8192) * MAXT);
    float *dd = dfill((size_t)MAXT * 256), *aa = (float *)dzero((size_t)MAXT * 256 * 4);
    void *aq = dzero(qw_q8_bytes(256) * MAXT);
    float *u = dfill((size_t)MAXT * 8192, 3.0f), *mix = (float *)dzero((size_t)MAXT * 2048 * 4);
    void *mixq = dzero(qw_q8_bytes(2048) * MAXT);
    int32_t *dpos; CK(cudaMalloc(&dpos, 4));
    auto setpos = [&](int p) { CK(cudaMemcpy(dpos, &p, 4, cudaMemcpyHostToDevice)); };

    printf("== decode (T=1), per launch inside a CUDA graph ==\n");
    /* embedding */
    {
        void *table = dzero((size_t)1000 * 64 * 34);
        int32_t *ids = (int32_t *)dzero(MAXT * 4);
        printf("  %-44s %8.2f us\n", "embed Q8_0 row -> h (x4)", graph_us([&] { OK(qw_embed_q8_0(table, ids, 1, h, st)); }));
    }
    printf("  %-44s %8.2f us\n", "hc_norm (inject + GRMS + inj dots + q8)",
           graph_us([&] { OK(qw_hc_norm(1, h, o, winj, hcw, Winj, nx, nxq, bpart, st)); }));
    printf("  %-44s %8.2f us\n", "hc_norm (GRMS only)",
           graph_us([&] { OK(qw_hc_norm(1, h, nullptr, nullptr, hcw, nullptr, nx, nullptr, nullptr, st)); }));
    printf("  %-44s %8.2f us\n", "hc_post_down silu(d/4) + q8",
           graph_us([&] { OK(qw_hc_post_down(1, dd, aa, aq, st)); }));
    printf("  %-44s %8.2f us\n", "hc_mix (sigmoid mix + winj + q8)",
           graph_us([&] { OK(qw_hc_mix(1, u, nx, bpart, 4, mix, mixq, winj, st)); }));

    /* DeltaNet decode */
    qw_dn_weights dw = {dfill(8192 * 4, 0.5f), dfill(32, 1.0f, 1.0f), dfill(32, 0.5f), dfill(128, 0.1f, 1.0f)};
    qw_dn_state ds = {(float *)dzero(8192 * 16), (float *)dzero(32 * 128 * 128 * 4)};
    const int LDD = 8192 + 4096 + 64;
    float *dnin = dfill((size_t)MAXT * LDD);
    float *dnout = (float *)dzero((size_t)MAXT * 4096 * 4);
    void *dnq = dzero(qw_q8_bytes(4096) * MAXT);
    printf("  %-44s %8.2f us\n", "deltanet decode (conv..recurrence..gnorm+q8)",
           graph_us([&] { OK(qw_dn_decode(dw, ds, dnin, dnin + 8192, dnin + 12288, dnin + 12320, dnout, dnq, st)); }));

    /* QSA decode */
    const int MAXC = 32768 + 64;
    qw_qsa_weights qw = {dfill(256, 0.1f), dfill(256, 0.1f), dfill(128, 0.1f), dfill(128, 0.1f)};
    qw_qsa_state qs = {dfill16((size_t)2 * MAXC * 256), dfill16((size_t)2 * MAXC * 256), dfill16((size_t)MAXC / 4 * 128),
                       (float *)dzero(4 * 128 * 4), MAXC};
    const int LDQ = 9856;
    float *qin = dfill((size_t)MAXT * LDQ);
    float *og = (float *)dzero((size_t)MAXT * 4096 * 4);
    void *ogq = dzero(qw_q8_bytes(4096) * MAXT);
    void *qws = dzero(qw_qsa_decode_ws_bytes(MAXC));
    for (int N : {512, 2048, 2051, 8192, 32768}) {
        setpos(N - 1);
        char name[64];
        snprintf(name, sizeof name, "qsa decode N=%d (%s)", N, (N / 4) > 512 ? "sparse" : "dense");
        printf("  %-44s %8.2f us\n", name, graph_us([&] {
                   OK(qw_qsa_decode(qw, qs, dpos, qin, qin + 8192, qin + 8704, qin + 9216, og, ogq, qws, st));
               }));
    }

    /* PLE decode */
    qw_ple_weights pw = {dfill(8192, 0.1f), dfill(8192, 0.1f), dfill(8192, 0.1f), dfill(8192 * 4, 0.5f)};
    float *ring = (float *)dzero(9 * 8192 * 4);
    float *key = dfill((size_t)MAXT * 8192), *val = dfill((size_t)MAXT * 2048);
    setpos(100);
    printf("  %-44s %8.2f us\n", "ple decode (+fused inject)",
           graph_us([&] { OK(qw_ple_decode(pw, ring, dpos, key, val, h, o, winj, st)); }));
    {
        void *rows = dzero((size_t)MAXT * 64 * 34);
        printf("  %-44s %8.2f us\n", "ple dequant 16 Q8_0 rows (+q8)",
               graph_us([&] { OK(qw_ple_dequant(1, rows, key, nxq, st)); }));
    }
    /* sampling */
    {
        const int V = 248320;
        float *lg = dfill(V, 10.0f);
        void *tws = dzero(qw_topk_ws_bytes(V));
        float *tv = (float *)dzero(64 * 4);
        int32_t *ti = (int32_t *)dzero(64 * 4);
        printf("  %-44s %8.2f us\n", "top-64 of 248320", graph_us([&] { OK(qw_topk(lg, V, 64, tv, ti, tws, st)); }, 50));
        printf("  %-44s %8.2f us\n", "top-20 of 248320", graph_us([&] { OK(qw_topk(lg, V, 20, tv, ti, tws, st)); }, 50));
        printf("  %-44s %8.2f us\n", "argmax of 248320", graph_us([&] { OK(qw_argmax(lg, V, ti, tws, st)); }));
    }

    printf("\n== prefill ==\n");
    void *dws = dzero(qw_dn_prefill_ws_bytes(MAXT));
    for (int T : {1024, 4096}) {
        for (int sp : {1, 2, 4}) {
            qw_dn_set_split(sp);
            CK(cudaMemset(ds.S, 0, 32 * 128 * 128 * 4));
            const double ms = event_ms([&] {
                OK(qw_dn_prefill(dw, ds, T, dnin, dnin + 8192, dnin + 12288, dnin + 12320, LDD, dnout, dnq, dws, st));
            });
            printf("  deltanet prefill T=%-5d scan SPLIT=%d       %8.3f ms  (%7.0f tok/s, %.3f ms/1k tok)\n", T, sp, ms,
                   T / ms * 1e3, ms / T * 1e3);
        }
    }
    qw_dn_set_split(4);
    for (int T : {2048, 4096, 8192}) {
        const size_t wsz = qw_qsa_prefill_ws_bytes(0, T) + ((size_t)256 << 20);
        void *pws = dzero(wsz);
        const double ms = event_ms([&] {
            OK(qw_qsa_prefill(qw, qs, 0, T, qin, qin + 8192, qin + 8704, qin + 9216, LDQ, og, ogq, pws, wsz, st));
        }, 3);
        /* FLOPs of the attention part: dense causal rows p < 2051, <= 2051 keys otherwise */
        double keys = 0;
        for (int p = 0; p < T; p++) keys += p < 2051 ? p + 1 : 2048 + (p + 1) % 4;
        const double gf = keys * 16 * 256 * 4 / 1e9;
        printf("  qsa prefill P=0 T=%-5d (all kernels)        %8.3f ms  (attention %.1f GFLOP useful -> %.1f TFLOPS)\n",
               T, ms, gf, gf / ms);
        CK(cudaFree(pws));
    }
    {
        const int P = 28672, T = 4096;   /* chunk at long context: every row sparse */
        const size_t wsz = qw_qsa_prefill_ws_bytes(P, T) + ((size_t)256 << 20);
        void *pws = dzero(wsz);
        const double ms = event_ms([&] {
            OK(qw_qsa_prefill(qw, qs, P, T, qin, qin + 8192, qin + 8704, qin + 9216, LDQ, og, ogq, pws, wsz, st));
        }, 3);
        printf("  qsa prefill P=%d T=%d (sparse rows)     %8.3f ms\n", P, T, ms);
        CK(cudaFree(pws));
    }
    {
        void *pws = dzero(qw_ple_prefill_ws_bytes(MAXT));
        for (int T : {1024, 4096}) {
            const double ms = event_ms([&] { OK(qw_ple_prefill(pw, ring, 0, T, key, val, h, o, winj, pws, st)); });
            printf("  ple prefill T=%-5d                          %8.3f ms\n", T, ms);
        }
    }
    for (int T : {1024, 4096}) {
        const double ms = event_ms([&] {
            OK(qw_hc_norm(T, h, o, winj, hcw, Winj, nx, nxq, bpart, st));
            OK(qw_hc_post_down(T, dd, aa, aq, st));
            OK(qw_hc_mix(T, u, nx, bpart, 4, mix, mixq, winj, st));
        });
        printf("  hc norm+post_down+mix T=%-5d                %8.3f ms\n", T, ms);
    }
    CK(cudaDeviceSynchronize());
    return 0;
}
