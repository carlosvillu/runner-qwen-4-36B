/*
 * bench_moe_prefill.c — rq_moe_prefill vs the current prefill MoE path
 * (rq_moe_decode once per token), 256 experts per layer, a given fraction of
 * them GPU resident (the rest NULL = CPU).  Reports best / median of several
 * runs (the GPU may be shared: best-of is the meaningful number) and the
 * effective weight bandwidth: bytes of the distinct GPU-resident experts the
 * batch touches (each must be read at least once) / time.
 * Usage: bench_moe_prefill [reps [case]]   (case 0..6: run only that one)
 * Device memory ~0.6 GB.
 */
#include "common.h"

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void bench(const bank_t *b, int T, int mode, double null_frac, int reps, int decode_reps) {
    const int n_exp = 256, layer = 0;
    uint8_t mask[256];
    int n_null = 0;
    for (int e = 0; e < n_exp; e++) { mask[e] = urand() < null_frac; n_null += mask[e]; }
    int hot = 0;
    while (mask[hot] && hot < n_exp - 1) hot++;
    rq_expert_ptrs *tab = make_table(b, 1, n_exp, layer, mask);
    int *ids = malloc(sizeof(int) * 8 * T); float *w = malloc(sizeof(float) * 8 * T);
    make_routing(T, n_exp, mode, hot, ids, w);
    int used[256] = {0}, n_used = 0, gpu_asg = 0;
    for (int i = 0; i < 8 * T; i++) if (!mask[ids[i]]) { gpu_asg++; if (!used[ids[i]]++) n_used++; }
    const double bytes = (double)n_used * (double)(GU_BYTES + DN_BYTES);
    int n_items = 0;                          /* work items of 16 tokens */
    for (int e = 0; e < n_exp; e++) n_items += (used[e] + 15) / 16;

    rq_expert_ptrs *dtab = dmalloc(sizeof(rq_expert_ptrs) * n_exp);
    int *dids = dmalloc(sizeof(int) * 8 * T); float *dw = dmalloc(sizeof(float) * 8 * T);
    float *dx = dmalloc(sizeof(float) * 2048 * T);
    void *dq = dmalloc(XQ_BYTES * T);
    float *dout = dmalloc(sizeof(float) * 2048 * T);
    void *ws = dmalloc(rq_moe_prefill_ws_bytes(T)), *wsd = dmalloc(rq_moe_ws_bytes());
    CK(cudaMemcpy(dtab, tab, sizeof(rq_expert_ptrs) * n_exp, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dids, ids, sizeof(int) * 8 * T, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w, sizeof(float) * 8 * T, cudaMemcpyHostToDevice));
    float *x = malloc(sizeof(float) * 2048 * T);
    for (size_t i = 0; i < (size_t)2048 * T; i++) x[i] = nrand();
    CK(cudaMemcpy(dx, x, sizeof(float) * 2048 * T, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    rq_quantize_q8(dx, 2048, 2048, T, dq, st);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    /* grouped prefill, captured in a graph (as the runner would use it) */
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    rq_moe_prefill(dtab, layer, n_exp, T, dids, dw, dq, dout, ws, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ge, st));
    double *tp = malloc(sizeof(double) * reps), *te = malloc(sizeof(double) * reps);
    for (int r = 0; r < reps; r++) {
        float ms;
        CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); tp[r] = ms;
        CK(cudaEventRecord(e0, st));
        rq_moe_prefill(dtab, layer, n_exp, T, dids, dw, dq, dout, ws, st);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); te[r] = ms;
    }
    qsort(tp, reps, sizeof(double), cmpd); qsort(te, reps, sizeof(double), cmpd);
    /* per-token decode loop (current runner path) */
    double td = 1e30;
    for (int r = 0; r < decode_reps; r++) {
        float ms;
        CK(cudaEventRecord(e0, st));
        for (int t = 0; t < T; t++)
            rq_moe_decode(dtab, layer, n_exp, dids + 8 * t, dw + 8 * t, (const uint8_t *)dq + XQ_BYTES * t,
                          dout + (size_t)2048 * t, 0, wsd, st);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < td) td = ms;
    }
    CK(cudaGetLastError());
    printf("T=%-4d %-8s resident=%3d/256 gpu_asg=%5d experts_used=%3d items=%4d (%.0f MB) | prefill graph best %.3f ms "
           "(median %.3f) eager best %.3f ms -> %.0f GB/s eff | decode loop best %.2f ms (%.1fx) | DRAM floor %.3f ms\n",
           T, mode ? "skewed" : "uniform", 256 - n_null, gpu_asg, n_used, n_items, bytes / 1e6, tp[0], tp[reps / 2], te[0],
           bytes / (tp[0] * 1e-3) / 1e9, td, td / tp[0], bytes / 288e9 * 1e3);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
    cudaFree(dtab); cudaFree(dids); cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dout); cudaFree(ws); cudaFree(wsd);
    free(tab); free(ids); free(w); free(x); free(tp); free(te);
}

int main(int argc, char **argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 20;
    if (rq_gemv_init()) { printf("rq_gemv_init failed\n"); return 2; }
    bank_t b;
    bank_init(&b, 256);
    const int only = argc > 2 ? atoi(argv[2]) : -1;
    static const struct { int T, mode; double null_frac; } cs[] = {
        {512, 0, 0.3}, {512, 0, 0.0}, {512, 1, 0.3}, {128, 0, 0.3}, {32, 0, 0.3}, {8, 0, 0.3}, {1, 0, 0.3}};
    const int n_cases = (int)(sizeof cs / sizeof cs[0]);
    for (int i = 0; i < n_cases; i++) {
        if (only >= 0 && i != only) { make_routing(1, 256, 0, 0, (int[8]){0}, (float[8]){0}); continue; }
        bench(&b, cs[i].T, cs[i].mode, cs[i].null_frac, reps, only >= 0 ? 1 : 3);
    }
    bank_free(&b);
    return 0;
}
