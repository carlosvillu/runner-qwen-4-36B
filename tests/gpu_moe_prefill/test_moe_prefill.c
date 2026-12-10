/*
 * test_moe_prefill.c — rq_moe_prefill (src/gpu/moe_prefill.cu) vs the decode
 * path rq_moe_decode (src/gpu/gemv.cu) called token by token (accumulate=0).
 *
 * Experts: Q4_K gate_up / Q5_K down quantized with src/quants.c (see
 * common.h), 256 distinct experts, 2-layer table (layer 1 tested; layer 0
 * is all NULL so a wrong layer offset shows up).  Cases: T in {1, 7, 64,
 * 512} x {uniform routing all GPU, uniform with 30% CPU (NULL) experts,
 * skewed routing (one expert in every token, the rest on 12 experts), all-
 * NULL table}; CUDA-graph capture (T = 512, 300); n_experts 1024 / 100 / 8.
 * Every case also checks run-to-run bitwise determinism.
 * Metric per token: rel L2 = |out - ref| / |ref|; pass: max over tokens
 * <= 1e-5 (all-NULL: out must be exactly 0).  Also reports the fraction of
 * bit-identical outputs (expected: all of them, the arithmetic is the same).
 * Device memory ~0.6 GB, host memory < 100 MB.
 */
#include "common.h"

static int g_fail = 0;

typedef struct {
    double max_tok_rel, all_rel, max_abs;
    long exact, total;
} cmp_t;

static cmp_t compare(const float *a, const float *ref, int T) {
    cmp_t c = {0, 0, 0, 0, 0};
    double ne = 0, nr = 0;
    for (int t = 0; t < T; t++) {
        double e2 = 0, r2 = 0;
        for (int i = 0; i < 2048; i++) {
            const double x = a[(size_t)t * 2048 + i], r = ref[(size_t)t * 2048 + i];
            const double d = x - r;
            e2 += d * d; r2 += r * r;
            if (fabs(d) > c.max_abs || isnan(d)) c.max_abs = isnan(d) ? INFINITY : fabs(d);
            if (memcmp(&a[(size_t)t * 2048 + i], &ref[(size_t)t * 2048 + i], 4) == 0) c.exact++;
            c.total++;
        }
        ne += e2; nr += r2;
        const double rel = r2 > 0 ? sqrt(e2 / r2) : (e2 > 0 ? INFINITY : 0);
        if (rel > c.max_tok_rel || isnan(rel)) c.max_tok_rel = isnan(rel) ? INFINITY : rel;
    }
    c.all_rel = nr > 0 ? sqrt(ne / nr) : (ne > 0 ? INFINITY : 0);
    return c;
}

/* adversarial options (all 0 = plain case) */
typedef struct {
    int half_null;   /* 1: masked experts have only gate_up NULL, 2: only down NULL, 3: alternate */
    int dup;         /* 1: slots drawn with repetition from 3 experts, 2: all 8 slots = expert `hot` */
    int wmode;       /* 1: weights of mixed sign, some exactly 0, some > 1 */
    int ofs;         /* byte offset (multiple of 16) of xq and out inside their allocations */
    int ws_T;        /* > T: workspace sized for ws_T tokens (runner: sized for the max chunk) */
} adv_t;
static const adv_t ADV0 = {0, 0, 0, 0, 0};

/* mode: 0 uniform, 1 skewed; null_frac: fraction of NULL experts (1.0 = all) */
static void run_case_x(const bank_t *b, int n_exp, int T, int mode, double null_frac, int use_graph, const char *name,
                       adv_t av) {
    const int n_layers = 2, layer = 1;
    uint8_t mask[1024];
    int n_null = 0;
    for (int e = 0; e < n_exp; e++) { mask[e] = urand() < null_frac; n_null += mask[e]; }
    int hot = 0;
    while (mask[hot] && hot < n_exp - 1) hot++;           /* a resident hot expert (if any) */
    rq_expert_ptrs *tab = make_table(b, n_layers, n_exp, layer, NULL);
    for (int e = 0; e < n_exp; e++) {                     /* NULL entries per the mask / half_null mode */
        if (!mask[e]) continue;
        rq_expert_ptrs *pe = &tab[(size_t)layer * n_exp + e];
        const int hm = av.half_null == 3 ? 1 + (e & 1) : av.half_null;
        if (hm == 0 || hm == 1) pe->gate_up = NULL;
        if (hm == 0 || hm == 2) pe->down = NULL;
    }
    int *ids = malloc(sizeof(int) * 8 * T); float *w = malloc(sizeof(float) * 8 * T);
    make_routing(T, n_exp, mode, hot, ids, w);
    if (av.dup) {
        const int e3[3] = {hot, (hot + 1) % n_exp, (hot + 2) % n_exp};
        for (int i = 0; i < 8 * T; i++) ids[i] = av.dup == 2 ? hot : e3[rnd64() % 3];
    }
    if (av.wmode)
        for (int i = 0; i < 8 * T; i++) {
            const int r = (int)(rnd64() % 4);
            w[i] = r == 0 ? 0.0f : r == 1 ? -w[i] : r == 2 ? 3.5f * w[i] : w[i];
        }
    float *x = malloc(sizeof(float) * 2048 * T);
    for (size_t i = 0; i < (size_t)2048 * T; i++) x[i] = nrand() * (1.0f + (float)((i / 2048) % 5));

    rq_expert_ptrs *dtab = dmalloc(sizeof(rq_expert_ptrs) * n_layers * n_exp);
    int *dids = dmalloc(sizeof(int) * 8 * T); float *dw = dmalloc(sizeof(float) * 8 * T);
    float *dx = dmalloc(sizeof(float) * 2048 * T);
    void *dq0 = dmalloc(XQ_BYTES * T + av.ofs);
    float *dout0 = dmalloc(sizeof(float) * 2048 * T + av.ofs), *dref = dmalloc(sizeof(float) * 2048 * T);
    void *dq = (uint8_t *)dq0 + av.ofs;
    float *dout = (float *)((uint8_t *)dout0 + av.ofs);
    const int wsT = av.ws_T > T ? av.ws_T : T;
    void *ws = dmalloc(rq_moe_prefill_ws_bytes(wsT)), *wsd = dmalloc(rq_moe_ws_bytes());
    CK(cudaMemcpy(dtab, tab, sizeof(rq_expert_ptrs) * n_layers * n_exp, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dids, ids, sizeof(int) * 8 * T, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, w, sizeof(float) * 8 * T, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x, sizeof(float) * 2048 * T, cudaMemcpyHostToDevice));
    CK(cudaMemset(dout, 0xff, sizeof(float) * 2048 * T));       /* NaN garbage */
    if (!getenv("MPF_TEST_NO_WS_FILL"))   /* unset: lets compute-sanitizer initcheck see uninitialized reads */
        CK(cudaMemset(ws, 0xff, rq_moe_prefill_ws_bytes(wsT)));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    if (rq_quantize_q8(dx, 2048, 2048, T, dq, st)) { printf("quantize failed\n"); exit(2); }
    for (int t = 0; t < T; t++)
        if (rq_moe_decode(dtab, layer, n_exp, dids + 8 * t, dw + 8 * t, (const uint8_t *)dq + XQ_BYTES * t,
                          dref + (size_t)2048 * t, 0, wsd, st)) { printf("decode launch failed\n"); exit(2); }
    if (use_graph) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const int rc = rq_moe_prefill(dtab, layer, n_exp, T, dids, dw, dq, dout, ws, st);
        CK(cudaStreamEndCapture(st, &g));
        if (rc) { printf("prefill launch failed\n"); exit(2); }
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    } else {
        if (rq_moe_prefill(dtab, layer, n_exp, T, dids, dw, dq, dout, ws, st)) { printf("prefill launch failed\n"); exit(2); }
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    float *out = malloc(sizeof(float) * 2048 * T), *ref = malloc(sizeof(float) * 2048 * T);
    CK(cudaMemcpy(out, dout, sizeof(float) * 2048 * T, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref, dref, sizeof(float) * 2048 * T, cudaMemcpyDeviceToHost));

    /* determinism: a second (eager) run must be bit-identical */
    CK(cudaMemset(dout, 0xff, sizeof(float) * 2048 * T));
    if (rq_moe_prefill(dtab, layer, n_exp, T, dids, dw, dq, dout, ws, st)) exit(2);
    CK(cudaStreamSynchronize(st));
    float *out2 = malloc(sizeof(float) * 2048 * T);
    CK(cudaMemcpy(out2, dout, sizeof(float) * 2048 * T, cudaMemcpyDeviceToHost));
    const int det = memcmp(out, out2, sizeof(float) * 2048 * T) == 0;

    const cmp_t c = compare(out, ref, T);
    int ok;
    if (null_frac >= 1.0 && av.half_null == 0) {
        ok = c.max_abs == 0.0;
        for (size_t i = 0; i < (size_t)2048 * T; i++) ok &= out[i] == 0.0f;
    } else {
        ok = c.max_tok_rel <= 1e-5;
    }
    ok &= det;
    /* tokens per resident expert */
    int cnt[1024] = {0}, mx = 0, used = 0, gpu_asg = 0;
    for (int i = 0; i < 8 * T; i++) if (!mask[ids[i]]) { cnt[ids[i]]++; gpu_asg++; }
    if (av.half_null || av.dup || av.wmode || av.ofs || av.ws_T)
        printf("  [adv half_null=%d dup=%d wmode=%d ofs=%d ws_T=%d]\n", av.half_null, av.dup, av.wmode, av.ofs, av.ws_T);
    for (int e = 0; e < n_exp; e++) { if (cnt[e] > mx) mx = cnt[e]; used += cnt[e] > 0; }
    printf("  %-22s T=%-4d null=%4d/%-4d gpu_asg=%5d experts_used=%3d max_tok/exp=%4d graph=%d | "
           "max_tok_relL2=%.3e all_relL2=%.3e max_abs=%.3e bit_exact=%.4f%% det=%d  %s\n",
           name, T, n_null, n_exp, gpu_asg, used, mx, use_graph, c.max_tok_rel, c.all_rel, c.max_abs,
           100.0 * (double)c.exact / (double)c.total, det, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    cudaStreamDestroy(st);
    cudaFree(dtab); cudaFree(dids); cudaFree(dw); cudaFree(dx); cudaFree(dq0); cudaFree(dout0); cudaFree(dref);
    cudaFree(ws); cudaFree(wsd);
    free(tab); free(ids); free(w); free(x); free(out); free(ref); free(out2);
}

static void run_case(const bank_t *b, int n_exp, int T, int mode, double null_frac, int use_graph, const char *name) {
    run_case_x(b, n_exp, T, mode, null_frac, use_graph, name, ADV0);
}

int main(int argc, char **argv) {
    /* --no-big: skip the T = 8191 cases; --quick: a small case set for compute-sanitizer */
    const int big = !(argc > 1 && strcmp(argv[1], "--no-big") == 0);
    const int quick = argc > 1 && strcmp(argv[1], "--quick") == 0;
    if (rq_gemv_init()) { printf("rq_gemv_init failed\n"); return 2; }
    bank_t b;
    const double t0 = now_s();
    bank_init(&b, 256);
    printf("bank: 256 experts (%.1f MB on device) built in %.1f s\n", (GU_BYTES + DN_BYTES) * 256 / 1e6, now_s() - t0);
    /* argument checks */
    {
        int fail = 0;
        fail |= rq_moe_prefill(NULL, 0, 256, 1, (int *)8, (float *)8, (void *)16, (float *)16, (void *)256, 0) != -1;
        fail |= rq_moe_prefill((rq_expert_ptrs *)16, 0, 256, 0, (int *)8, (float *)8, (void *)16, (float *)16, (void *)256, 0) != -1;
        fail |= rq_moe_prefill((rq_expert_ptrs *)16, 0, 2048, 4, (int *)8, (float *)8, (void *)16, (float *)16, (void *)256, 0) != -1;
        fail |= rq_moe_prefill((rq_expert_ptrs *)16, 0, 256, 4, (int *)8, (float *)8, (void *)17, (float *)16, (void *)256, 0) != -1;
        printf("  argument checks %s\n", fail ? "FAIL" : "ok");
        g_fail += fail;
    }
    if (quick) {
        adv_t a = ADV0;
        run_case(&b, 256, 1, 0, 0.3, 0, "uniform/30%-null");
        run_case(&b, 256, 7, 0, 0.0, 0, "uniform/all-gpu");
        run_case(&b, 256, 64, 0, 0.3, 0, "uniform/30%-null");
        run_case(&b, 256, 40, 1, 0.3, 1, "skewed/30%-null");
        run_case(&b, 256, 9, 0, 1.0, 0, "uniform/all-null");
        a.half_null = 3; run_case_x(&b, 256, 33, 1, 0.5, 0, "half-null alt", a);
        a = ADV0; a.dup = 1; run_case_x(&b, 256, 20, 0, 0.0, 0, "dup ids (3 experts)", a);
        a = ADV0; a.ofs = 16; a.ws_T = 64; run_case_x(&b, 256, 17, 0, 0.3, 1, "ofs16 + ws(64)", a);
        run_case(&b, 1024, 33, 0, 0.3, 0, "uniform/30%-null");
        run_case(&b, 8, 20, 0, 0.0, 0, "uniform/all-gpu");
        bank_free(&b);
        printf(g_fail ? "FAILED: %d\n" : "ALL OK\n", g_fail);
        return g_fail ? 1 : 0;
    }
    const int Ts[4] = {1, 7, 64, 512};
    for (int i = 0; i < 4; i++) run_case(&b, 256, Ts[i], 0, 0.0, 0, "uniform/all-gpu");
    for (int i = 0; i < 4; i++) run_case(&b, 256, Ts[i], 0, 0.3, 0, "uniform/30%-null");
    for (int i = 0; i < 4; i++) run_case(&b, 256, Ts[i], 1, 0.3, 0, "skewed/30%-null");
    for (int i = 0; i < 4; i++) run_case(&b, 256, Ts[i], 0, 1.0, 0, "uniform/all-null");
    run_case(&b, 256, 512, 0, 0.3, 1, "uniform/30%-null");
    run_case(&b, 256, 300, 1, 0.5, 1, "skewed/50%-null");
    /* expert-count edge cases (table entries e -> bank expert e % 256) */
    run_case(&b, 1024, 512, 0, 0.3, 0, "uniform/30%-null");
    run_case(&b, 1024, 33, 1, 0.3, 0, "skewed/30%-null");
    run_case(&b, 8, 64, 0, 0.0, 0, "uniform/all-gpu");
    run_case(&b, 8, 512, 0, 0.25, 0, "uniform/~25%-null");
    run_case(&b, 100, 129, 1, 0.3, 1, "skewed/30%-null");
    /* adversarial cases */
    {
        adv_t a = ADV0;
        a.half_null = 1; run_case_x(&b, 256, 512, 0, 0.4, 0, "half-null gate_up", a);
        a.half_null = 2; run_case_x(&b, 256, 512, 0, 0.4, 0, "half-null down", a);
        a.half_null = 3; run_case_x(&b, 256, 77, 1, 0.5, 1, "half-null alt", a);
        a.half_null = 3; run_case_x(&b, 256, 64, 0, 1.0, 0, "half-null all", a);
        a = ADV0; a.dup = 1; run_case_x(&b, 256, 200, 0, 0.0, 0, "dup ids (3 experts)", a);
        a = ADV0; a.dup = 2; run_case_x(&b, 256, 37, 0, 0.0, 0, "dup ids (all = hot)", a);
        a = ADV0; a.wmode = 1; run_case_x(&b, 256, 512, 0, 0.3, 0, "signed/zero weights", a);
        a = ADV0; a.ofs = 16; a.ws_T = 512; run_case_x(&b, 256, 255, 0, 0.3, 1, "ofs16 + ws(512)", a);
        a = ADV0; a.ofs = 48; run_case_x(&b, 256, 17, 1, 0.3, 0, "ofs48", a);
        for (int T = 2; T <= 18; T++) run_case(&b, 256, T, 1, 0.3, 0, "skewed small T");
        run_case(&b, 16, 1000, 0, 0.0, 0, "16 exp T=1000");
        run_case(&b, 1000, 1023, 0, 0.3, 0, "1000 exp T=1023");
    }
    bank_free(&b);
    if (big) {
        /* T at the API limit (u16 histogram headroom, grid sizes): small bank to stay < 1.5 GB VRAM */
        bank_t bs;
        bank_init(&bs, 16);
        adv_t a = ADV0;
        run_case(&bs, 256, RQ_MOE_PREFILL_MAX_T, 1, 0.3, 0, "maxT skewed");
        run_case(&bs, 8, RQ_MOE_PREFILL_MAX_T, 0, 0.0, 0, "maxT 8 experts");
        a.dup = 2; run_case_x(&bs, 64, RQ_MOE_PREFILL_MAX_T, 0, 0.0, 0, "maxT all = hot", a);
        bank_free(&bs);
    }
    printf(g_fail ? "FAILED: %d\n" : "ALL OK\n", g_fail);
    return g_fail ? 1 : 0;
}
