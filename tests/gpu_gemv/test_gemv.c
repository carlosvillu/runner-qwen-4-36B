/*
 * test_gemv.c — correctness of src/gpu/gemv.cu against a CPU fp64 reference
 * built on the scalar dequantizers of src/quants.c.
 *
 *  - quantize kernel: bit-exact vs the CPU formula
 *  - every (type, shape) of the model, decode (T=1) and batched (T=2..32)
 *    error metric: max_r |y_gpu - y_ref| / sum_c |w_rc x_c|   ("rel")
 *    tight check against the dequantized q8 activation actually used, loose
 *    check against the original fp32 activation (activation quant error)
 *  - fused multi-matrix launch (mixed types), decode + batched
 *  - router (softmax / top-8 / renorm / ties) and router_topk
 *  - MoE decode (2 kernels) incl. CPU-resident (NULL) experts, accumulate
 *  - CUDA graph capture of the whole sequence, bitwise equal to eager
 *
 * usage: test_gpu_gemv [--quick]
 */
#include "common.h"

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

static int is_q(int t) { return t == RQ_Q8_0 || t == RQ_Q4_K || t == RQ_Q5_K || t == RQ_Q6_K; }

/* CPU twin of the GPU activation quantizer */
static void cpu_q8(const float *x, int n, int8_t *qs, float *ds) {
    for (int b = 0; b < n / 32; b++) {
        float a = 0.f;
        for (int k = 0; k < 32; k++) a = fmaxf(a, fabsf(x[32 * b + k]));
        const float d = a / 127.0f;
        int sum = 0;
        for (int k = 0; k < 32; k++) {
            const int q = a > 0.f ? (int)rintf(x[32 * b + k] / d) : 0;
            qs[32 * b + k] = (int8_t)q;
            sum += q;
        }
        ds[2 * b] = d;
        ds[2 * b + 1] = d * (float)sum;
    }
}
/* dequantized view of a q8 vector */
static void q8_deq(const uint8_t *v, int n, float *x) {
    const int8_t *qs = (const int8_t *)v;
    const float *ds = (const float *)(v + n);
    for (int i = 0; i < n; i++) x[i] = ds[2 * (i / 32)] * (float)qs[i];
}

/* y[t][r] = sum_c W[r][c] x[t][c] in fp64; nrm[t][r] = sum |W x| */
static void ref_gemv(int type, const void *W, int64_t rows, int cols, int T, const float *x,
                     double *y, double *nrm) {
    const size_t rb = rq_row_size((uint32_t)type, cols);
    float *w = malloc(sizeof(float) * cols);
    for (int64_t r = 0; r < rows; r++) {
        rq_dequantize_row((uint32_t)type, (const uint8_t *)W + rb * r, w, cols);
        for (int t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * cols;
            double s = 0, a = 0;
            for (int c = 0; c < cols; c++) { const double p = (double)w[c] * xt[c]; s += p; a += fabs(p); }
            y[(size_t)t * rows + r] = s;
            nrm[(size_t)t * rows + r] = a;
        }
    }
    free(w);
}

typedef struct {
    double rel;       /* vs reference on the exact activation used by the GPU */
    double rel_x;     /* vs reference on the original fp32 activation         */
} errs;

static errs compare(const float *y, const double *ref, const double *nrm, const double *refx,
                    const double *nrmx, size_t n) {
    errs e = {0, 0};
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)y[i] - ref[i]) / (nrm[i] + 1e-30);
        const double dx = fabs((double)y[i] - refx[i]) / (nrmx[i] + 1e-30);
        if (!(d <= e.rel)) e.rel = isnan(d) ? INFINITY : d;
        if (!(dx <= e.rel_x)) e.rel_x = isnan(dx) ? INFINITY : dx;
    }
    return e;
}

/* tolerances (relative to sum |w x|) */
#define TOL_EXACT 3e-6     /* fp32 accumulation noise                        */
#define TOL_ACTQ  2e-2     /* int8 activation quantization                   */

/* ------------------------------------------------------------ gemv tests */
static void test_shape(int type, int rows, int cols, const int *Ts, int nT) {
    const size_t rb = rq_row_size((uint32_t)type, cols);
    const size_t wbytes = rb * rows;
    void *hW = malloc(wbytes);
    gen_rows(type, hW, rows, cols);
    int Tmax = 1;
    for (int i = 0; i < nT; i++) if (Ts[i] > Tmax) Tmax = Ts[i];
    float *hx = malloc(sizeof(float) * cols * Tmax);
    for (int i = 0; i < cols * Tmax; i++) hx[i] = nrand() * (i % 97 == 0 ? 8.f : 1.f);
    const size_t qb = rq_q8_bytes(cols);
    uint8_t *hq = malloc(qb * Tmax), *cq = malloc(qb);
    float *xr = malloc(sizeof(float) * cols * Tmax);
    float *hy = malloc(sizeof(float) * rows * Tmax);
    double *ref = malloc(sizeof(double) * rows * Tmax), *nrm = malloc(sizeof(double) * rows * Tmax);
    double *refx = malloc(sizeof(double) * rows * Tmax), *nrmx = malloc(sizeof(double) * rows * Tmax);

    void *dW; float *dx, *dy; void *dq;
    CK(cudaMalloc(&dW, wbytes));
    CK(cudaMalloc((void **)&dx, sizeof(float) * cols * Tmax));
    CK(cudaMalloc(&dq, qb * Tmax));
    CK(cudaMalloc((void **)&dy, sizeof(float) * rows * Tmax));
    CK(cudaMemcpy(dW, hW, wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx, sizeof(float) * cols * Tmax, cudaMemcpyHostToDevice));
    CHECK(rq_quantize_q8(dx, cols, cols, Tmax, dq, 0) == 0, "quantize launch");
    CK(cudaMemcpy(hq, dq, qb * Tmax, cudaMemcpyDeviceToHost));
    for (int t = 0; t < Tmax; t++) {
        cpu_q8(hx + (size_t)t * cols, cols, (int8_t *)cq, (float *)(cq + cols));
        CHECK(memcmp(cq, hq + qb * t, qb) == 0, "quantize_q8 mismatch n=%d t=%d", cols, t);
        if (is_q(type)) q8_deq(hq + qb * t, cols, xr + (size_t)t * cols);
        else memcpy(xr + (size_t)t * cols, hx + (size_t)t * cols, sizeof(float) * cols);
    }
    ref_gemv(type, hW, rows, cols, Tmax, xr, ref, nrm);
    if (is_q(type)) ref_gemv(type, hW, rows, cols, Tmax, hx, refx, nrmx);
    else { memcpy(refx, ref, sizeof(double) * rows * Tmax); memcpy(nrmx, nrm, sizeof(double) * rows * Tmax); }

    for (int i = 0; i < nT; i++) {
        const int T = Ts[i];
        CK(cudaMemset(dy, 0xff, sizeof(float) * rows * Tmax));
        int rc = T == 1 ? rq_gemv(type, dW, rows, cols, dx, dq, dy, 0)
                        : rq_gemv_batched(type, dW, rows, cols, T, dx, cols, dq, dy, rows, 0);
        CHECK(rc == 0, "launch rc");
        CK(cudaGetLastError());
        CK(cudaMemcpy(hy, dy, sizeof(float) * rows * T, cudaMemcpyDeviceToHost));
        /* reference for the first T tokens: ref[t*rows + r] layout */
        errs e = compare(hy, ref, nrm, refx, nrmx, (size_t)rows * T);
        const int ok = e.rel <= TOL_EXACT && e.rel_x <= TOL_ACTQ;
        printf("  %-5s %6d x %-5d T=%-2d  rel=%.2e  rel_vs_fp32x=%.2e  %s\n", tname(type), rows, cols, T,
               e.rel, e.rel_x, ok ? "ok" : "FAIL");
        if (!ok) g_fail++;
    }
    cudaFree(dW); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    free(hW); free(hx); free(hq); free(cq); free(xr); free(hy); free(ref); free(nrm); free(refx); free(nrmx);
}

/* real quantizer output (not random bytes) for a few rows */
static void test_real_quant(int type, int rows, int cols) {
    const size_t rb = rq_row_size((uint32_t)type, cols);
    float *wf = malloc(sizeof(float) * rows * cols);
    for (int i = 0; i < rows * cols; i++) wf[i] = nrand() * 0.02f * (i % 61 == 0 ? 6.f : 1.f);
    uint8_t *hW = malloc(rb * rows);
    for (int r = 0; r < rows; r++) rq_quantize_row((uint32_t)type, wf + (size_t)r * cols, hW + rb * r, cols);
    float *hx = malloc(sizeof(float) * cols);
    for (int i = 0; i < cols; i++) hx[i] = nrand();
    const size_t qb = rq_q8_bytes(cols);
    uint8_t *hq = malloc(qb);
    float *xr = malloc(sizeof(float) * cols), *hy = malloc(sizeof(float) * rows);
    double *ref = malloc(sizeof(double) * rows), *nrm = malloc(sizeof(double) * rows);
    double *reff = malloc(sizeof(double) * rows), *nrmf = malloc(sizeof(double) * rows);
    void *dW, *dq; float *dx, *dy;
    CK(cudaMalloc(&dW, rb * rows)); CK(cudaMalloc(&dq, qb));
    CK(cudaMalloc((void **)&dx, 4 * cols)); CK(cudaMalloc((void **)&dy, 4 * rows));
    CK(cudaMemcpy(dW, hW, rb * rows, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx, 4 * cols, cudaMemcpyHostToDevice));
    rq_quantize_q8(dx, cols, cols, 1, dq, 0);
    rq_gemv(type, dW, rows, cols, dx, dq, dy, 0);
    CK(cudaMemcpy(hq, dq, qb, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy, dy, 4 * rows, cudaMemcpyDeviceToHost));
    if (is_q(type)) q8_deq(hq, cols, xr); else memcpy(xr, hx, 4 * cols);
    ref_gemv(type, hW, rows, cols, 1, xr, ref, nrm);
    /* vs the unquantized fp32 weights and activations: total quantization error */
    for (int r = 0; r < rows; r++) {
        double s = 0, a = 0;
        for (int c = 0; c < cols; c++) { double p = (double)wf[(size_t)r * cols + c] * hx[c]; s += p; a += fabs(p); }
        reff[r] = s; nrmf[r] = a;
    }
    errs e = compare(hy, ref, nrm, reff, nrmf, rows);
    const int ok = e.rel <= TOL_EXACT && e.rel_x <= 3e-2;
    printf("  %-5s %6d x %-5d real-quantized rows: rel=%.2e  rel_vs_fp32(W,x)=%.2e  %s\n", tname(type), rows,
           cols, e.rel, e.rel_x, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    cudaFree(dW); cudaFree(dq); cudaFree(dx); cudaFree(dy);
    free(wf); free(hW); free(hx); free(hq); free(xr); free(hy); free(ref); free(nrm); free(reff); free(nrmf);
}

/* ------------------------------------------------------------ fused multi */
static void test_multi(int cols, int T, const int *types, const int *rowsv, int n) {
    void *hW[RQ_GEMV_MAX_MATS], *dW[RQ_GEMV_MAX_MATS];
    float *dy[RQ_GEMV_MAX_MATS];
    rq_gemv_mat m[RQ_GEMV_MAX_MATS];
    float *hx = malloc(4 * cols * T);
    for (int i = 0; i < cols * T; i++) hx[i] = nrand();
    const size_t qb = rq_q8_bytes(cols);
    uint8_t *hq = malloc(qb * T);
    float *dx; void *dq;
    CK(cudaMalloc((void **)&dx, 4 * cols * T)); CK(cudaMalloc(&dq, qb * T));
    CK(cudaMemcpy(dx, hx, 4 * cols * T, cudaMemcpyHostToDevice));
    rq_quantize_q8(dx, cols, cols, T, dq, 0);
    CK(cudaMemcpy(hq, dq, qb * T, cudaMemcpyDeviceToHost));
    float *xq = malloc(4 * cols * T);
    for (int t = 0; t < T; t++) q8_deq(hq + qb * t, cols, xq + (size_t)t * cols);
    for (int d = 0; d < n; d++) {
        const size_t wb = rq_row_size((uint32_t)types[d], cols) * rowsv[d];
        hW[d] = malloc(wb);
        gen_rows(types[d], hW[d], rowsv[d], cols);
        CK(cudaMalloc(&dW[d], wb));
        CK(cudaMemcpy(dW[d], hW[d], wb, cudaMemcpyHostToDevice));
        const int ldy = rowsv[d] + 3 * (d & 1);       /* exercise ldy != rows */
        CK(cudaMalloc((void **)&dy[d], 4 * (size_t)ldy * T));
        CK(cudaMemset(dy[d], 0xff, 4 * (size_t)ldy * T));
        m[d].W = dW[d]; m[d].y = dy[d]; m[d].type = types[d]; m[d].rows = rowsv[d]; m[d].ldy = ldy;
    }
    int rc = T == 1 ? rq_gemv_multi(m, n, cols, dx, dq, 0) : rq_gemv_multi_batched(m, n, cols, T, dx, cols, dq, 0);
    CHECK(rc == 0, "multi launch");
    CK(cudaDeviceSynchronize());
    double worst = 0;
    for (int d = 0; d < n; d++) {
        const int rows = rowsv[d], ldy = m[d].ldy;
        double *ref = malloc(8 * (size_t)rows * T), *nrm = malloc(8 * (size_t)rows * T);
        ref_gemv(types[d], hW[d], rows, cols, T, is_q(types[d]) ? xq : hx, ref, nrm);
        float *hy = malloc(4 * (size_t)ldy * T);
        CK(cudaMemcpy(hy, dy[d], 4 * (size_t)ldy * T, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; t++)
            for (int r = 0; r < rows; r++) {
                double e = fabs(hy[(size_t)t * ldy + r] - ref[(size_t)t * rows + r]) / (nrm[(size_t)t * rows + r] + 1e-30);
                if (!(e <= worst)) worst = isnan(e) ? INFINITY : e;
            }
        free(ref); free(nrm); free(hy);
        cudaFree(dW[d]); cudaFree(dy[d]); free(hW[d]);
    }
    const int ok = worst <= TOL_EXACT;
    printf("  multi cols=%d T=%-2d n=%d [", cols, T, n);
    for (int d = 0; d < n; d++) printf("%s%s:%d", d ? " " : "", tname(types[d]), rowsv[d]);
    printf("]  rel=%.2e  %s\n", worst, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    cudaFree(dx); cudaFree(dq); free(hx); free(hq); free(xq);
}

/* ------------------------------------------------------------ router */
/* reference top-8 from given (fp32) logits, exactly the documented recipe */
static void ref_topk(const float *logits, int n, int *ids, float *w) {
    float *p = malloc(4 * n);
    float m = -INFINITY;
    for (int i = 0; i < n; i++) { p[i] = bf16_round(logits[i]); m = fmaxf(m, p[i]); }
    double s = 0;
    for (int i = 0; i < n; i++) { p[i] = expf(p[i] - m); s += p[i]; }
    for (int i = 0; i < n; i++) p[i] = (float)(p[i] / s);
    float sel[8];
    for (int k = 0; k < 8; k++) {
        int bi = -1;
        for (int i = 0; i < n; i++) if (p[i] >= 0 && (bi < 0 || p[i] > p[bi])) bi = i;
        ids[k] = bi; sel[k] = p[bi]; p[bi] = -1.f;
    }
    float ss = 0;
    for (int k = 0; k < 8; k++) ss += sel[k];
    for (int k = 0; k < 8; k++) w[k] = bf16_round(sel[k] / ss);
    free(p);
}

static void test_router(int n_exp, int with_ties) {
    const int cols = 2048;
    uint16_t *hW = malloc(2 * (size_t)n_exp * cols);
    float *hx = malloc(4 * cols);
    for (int i = 0; i < cols; i++) hx[i] = nrand();
    for (size_t i = 0; i < (size_t)n_exp * cols; i++) hW[i] = f2bf(nrand() * 0.03f);
    if (with_ties) {
        /* experts 2 and 5 clearly on top; 10 identical rows (n-10 .. n-1) next:
         * 6 of the 10 tied experts must be chosen, the lowest indices.       */
        for (int c = 0; c < cols; c++) {
            const float s = hx[c] > 0 ? 1.f : -1.f;
            hW[(size_t)2 * cols + c] = f2bf(0.06f * s);
            hW[(size_t)5 * cols + c] = f2bf(0.055f * s);
            for (int r = n_exp - 10; r < n_exp; r++) hW[(size_t)r * cols + c] = f2bf(0.04f * s);
        }
    }
    void *dW; float *dx, *dl, *dw; int *di; unsigned *dc;
    CK(cudaMalloc(&dW, 2 * (size_t)n_exp * cols)); CK(cudaMalloc((void **)&dx, 4 * cols));
    CK(cudaMalloc((void **)&dl, 4 * n_exp)); CK(cudaMalloc((void **)&dw, 32)); CK(cudaMalloc((void **)&di, 32));
    CK(cudaMalloc((void **)&dc, 4)); CK(cudaMemset(dc, 0, 4));
    CK(cudaMemcpy(dW, hW, 2 * (size_t)n_exp * cols, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx, 4 * cols, cudaMemcpyHostToDevice));
    int ok = 1;
    for (int rep = 0; rep < 3; rep++) {   /* also checks the counter reset */
        CHECK(rq_router(dW, n_exp, cols, dx, dl, dc, di, dw, 0) == 0, "router launch");
        CK(cudaDeviceSynchronize());
        float hl[1024], hw[8], rw[8]; int hi[8], ri[8];
        unsigned hc;
        CK(cudaMemcpy(hl, dl, 4 * n_exp, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hw, dw, 32, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi, di, 32, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, dc, 4, cudaMemcpyDeviceToHost));
        /* logits vs fp64 */
        float wr[2048];
        double lerr = 0;
        for (int e = 0; e < n_exp; e++) {
            rq_bf16_to_fp32_row(hW + (size_t)e * cols, wr, cols);
            double s = 0, a = 0;
            for (int c = 0; c < cols; c++) { s += (double)wr[c] * hx[c]; a += fabs((double)wr[c] * hx[c]); }
            lerr = fmax(lerr, fabs(hl[e] - s) / a);
        }
        ref_topk(hl, n_exp, ri, rw);
        int same = memcmp(hi, ri, 32) == 0;
        double werr = 0, wsum = 0;
        for (int k = 0; k < 8; k++) { werr = fmax(werr, fabs(hw[k] - rw[k]) / rw[k]); wsum += hw[k]; }
        /* 1 bf16 ulp allowed (fp32 sum order of the softmax denominators) */
        const int pass = same && werr <= 1.0 / 128 && lerr < 1e-6 && hc == 0;
        if (rep == 0 || !pass) {
            printf("  router n=%d%s logits_rel=%.1e ids=[", n_exp, with_ties ? " (ties)" : "", lerr);
            for (int k = 0; k < 8; k++) printf("%d%s", hi[k], k < 7 ? "," : "");
            printf("] wsum=%.5f w_err=%.1e  %s\n", wsum, werr, pass ? "ok" : "FAIL");
        }
        if (with_ties) {
            const int want[8] = {2, 5, n_exp - 10, n_exp - 9, n_exp - 8, n_exp - 7, n_exp - 6, n_exp - 5};
            CHECK(memcmp(hi, want, 32) == 0, "tie-break: lowest indices must win");
        }
        ok &= pass;
    }
    if (!ok) g_fail++;
    /* top-k only kernel on T rows of CPU logits (with exact ties) */
    const int T = 5;
    float *L = malloc(4 * (size_t)T * n_exp);
    for (int i = 0; i < T * n_exp; i++) L[i] = bf16_round(nrand() * 2.f);
    for (int t = 0; t < T; t++) for (int k = 0; k < 10; k++) L[(size_t)t * n_exp + (3 * k + t) % n_exp] = 9.0f; /* 10 ties, 8 picked */
    float *dL, *dW8; int *dI8;
    CK(cudaMalloc((void **)&dL, 4 * (size_t)T * n_exp)); CK(cudaMalloc((void **)&dW8, 32 * T));
    CK(cudaMalloc((void **)&dI8, 32 * T));
    CK(cudaMemcpy(dL, L, 4 * (size_t)T * n_exp, cudaMemcpyHostToDevice));
    CHECK(rq_router_topk(dL, T, n_exp, dI8, dW8, 0) == 0, "topk launch");
    int gi[8 * 5]; float gw[8 * 5];
    CK(cudaMemcpy(gi, dI8, 32 * T, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gw, dW8, 32 * T, cudaMemcpyDeviceToHost));
    int tk_ok = 1;
    for (int t = 0; t < T; t++) {
        int ri[8]; float rw[8];
        ref_topk(L + (size_t)t * n_exp, n_exp, ri, rw);
        if (memcmp(ri, gi + 8 * t, 32)) tk_ok = 0;
        for (int k = 0; k < 8; k++) if (fabs(rw[k] - gw[8 * t + k]) > rw[k] / 128) tk_ok = 0;
    }
    printf("  router_topk n=%d T=%d (with ties)  %s\n", n_exp, T, tk_ok ? "ok" : "FAIL");
    if (!tk_ok) g_fail++;
    cudaFree(dL); cudaFree(dW8); cudaFree(dI8); free(L);
    cudaFree(dW); cudaFree(dx); cudaFree(dl); cudaFree(dw); cudaFree(di); cudaFree(dc);
    free(hW); free(hx);
}

/* top-k corner cases: all-equal rows (slow path), mid-size n, coarse ties */
static void test_topk_extra(void) {
    const int ns[] = {8, 9, 31, 33, 100, 224, 256, 300, 1024};
    int ok = 1;
    for (int ni = 0; ni < 9; ni++) {
        const int n = ns[ni], T = 6;
        float *L = malloc(4 * (size_t)T * n);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < n; i++) {
                float v;
                switch (t) {
                case 0: v = 1.0f; break;                                   /* all equal          */
                case 1: v = (float)(i % 3);  break;                        /* 3 levels, many ties */
                case 2: v = (float)((i * 7) % 5) * 0.5f; break;
                case 3: v = -(float)i; break;                              /* strictly decreasing */
                case 4: v = (float)i * 0.01f; break;                       /* increasing          */
                default: v = bf16_round(nrand() * 3.f); break;
                }
                L[(size_t)t * n + i] = v;
            }
        float *dL, *dW; int *dI;
        CK(cudaMalloc((void **)&dL, 4 * (size_t)T * n)); CK(cudaMalloc((void **)&dW, 32 * T));
        CK(cudaMalloc((void **)&dI, 32 * T));
        CK(cudaMemcpy(dL, L, 4 * (size_t)T * n, cudaMemcpyHostToDevice));
        CHECK(rq_router_topk(dL, T, n, dI, dW, 0) == 0, "topk launch");
        int gi[48]; float gw[48];
        CK(cudaMemcpy(gi, dI, 32 * T, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gw, dW, 32 * T, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; t++) {
            int ri[8]; float rw[8];
            ref_topk(L + (size_t)t * n, n, ri, rw);
            int bad = memcmp(ri, gi + 8 * t, 32) != 0;
            for (int k = 0; k < 8; k++) if (fabs(rw[k] - gw[8 * t + k]) > rw[k] / 128) bad = 1;
            if (bad) {
                ok = 0;
                printf("  topk n=%d row %d mismatch: gpu", n, t);
                for (int k = 0; k < 8; k++) printf(" %d", gi[8 * t + k]);
                printf(" ref");
                for (int k = 0; k < 8; k++) printf(" %d", ri[k]);
                printf("\n");
            }
        }
        cudaFree(dL); cudaFree(dW); cudaFree(dI); free(L);
    }
    printf("  router_topk corner cases (n in 8..1024, all-equal / 3-level ties / monotone / random)  %s\n",
           ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

/* ------------------------------------------------------------ MoE */
#define GU_BYTES ((size_t)1024 * 8 * 144)
#define DN_BYTES ((size_t)2048 * 2 * 176)

static void test_moe(int n_layers, int n_exp, int layer, int n_null, int accumulate, int use_graph) {
    const int H = 2048, I = 512;
    /* experts: host copies; device pool; table */
    const int nE = n_layers * n_exp;
    uint8_t *hgu = malloc(GU_BYTES * nE), *hdn = malloc(DN_BYTES * nE);
    for (int e = 0; e < nE; e++) {
        gen_rows(RQ_Q4_K, hgu + GU_BYTES * e, 1024, H);
        gen_rows(RQ_Q5_K, hdn + DN_BYTES * e, 2048, I);
    }
    uint8_t *dgu, *ddn;
    CK(cudaMalloc((void **)&dgu, GU_BYTES * nE)); CK(cudaMalloc((void **)&ddn, DN_BYTES * nE));
    CK(cudaMemcpy(dgu, hgu, GU_BYTES * nE, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddn, hdn, DN_BYTES * nE, cudaMemcpyHostToDevice));
    /* routing */
    int ids[8]; float w[8];
    for (int k = 0; k < 8; k++) {
        int e, dup;
        do { e = (int)(rnd64() % n_exp); dup = 0; for (int j = 0; j < k; j++) dup |= ids[j] == e; } while (dup);
        ids[k] = e; w[k] = bf16_round((float)(0.05 + urand() * 0.2));
    }
    rq_expert_ptrs *tab = calloc(nE, sizeof(rq_expert_ptrs));
    for (int e = 0; e < nE; e++) { tab[e].gate_up = dgu + GU_BYTES * e; tab[e].down = ddn + DN_BYTES * e; }
    int is_null[8] = {0};
    for (int k = 0; k < n_null; k++) {          /* experts "on the CPU" */
        const int s = (3 * k + 1) % 8;
        is_null[s] = 1;
        tab[layer * n_exp + ids[s]].gate_up = NULL; tab[layer * n_exp + ids[s]].down = NULL;
    }
    rq_expert_ptrs *dtab; int *dids; float *dw, *dx, *dout; void *dq, *ws;
    CK(cudaMalloc((void **)&dtab, sizeof(rq_expert_ptrs) * nE));
    CK(cudaMemcpy(dtab, tab, sizeof(rq_expert_ptrs) * nE, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void **)&dids, 32)); CK(cudaMalloc((void **)&dw, 32));
    CK(cudaMemcpy(dids, ids, 32, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, w, 32, cudaMemcpyHostToDevice));
    float *hx = malloc(4 * H), *hout0 = malloc(4 * H), *hout = malloc(4 * H);
    for (int i = 0; i < H; i++) { hx[i] = nrand(); hout0[i] = nrand(); }
    CK(cudaMalloc((void **)&dx, 4 * H)); CK(cudaMalloc((void **)&dout, 4 * H));
    CK(cudaMalloc(&dq, rq_q8_bytes(H))); CK(cudaMalloc(&ws, rq_moe_ws_bytes()));
    CK(cudaMemcpy(dx, hx, 4 * H, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dout, hout0, 4 * H, cudaMemcpyHostToDevice));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    if (use_graph) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        rq_quantize_q8(dx, H, H, 1, dq, st);
        rq_moe_decode(dtab, layer, n_exp, dids, dw, dq, dout, accumulate, ws, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    } else {
        CHECK(rq_quantize_q8(dx, H, H, 1, dq, st) == 0, "q");
        CHECK(rq_moe_decode(dtab, layer, n_exp, dids, dw, dq, dout, accumulate, ws, st) == 0, "moe launch");
        CK(cudaStreamSynchronize(st));
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(hout, dout, 4 * H, cudaMemcpyDeviceToHost));
    uint8_t hq[2560], hws[8 * 640];
    CK(cudaMemcpy(hq, dq, rq_q8_bytes(H), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hws, ws, rq_moe_ws_bytes(), cudaMemcpyDeviceToHost));
    float xr[2048];
    q8_deq(hq, H, xr);
    /* reference: (a) h from CPU in fp64 vs GPU's fp32 h (before its q8);
     *            (b) down applied to the GPU's quantized h (tight)         */
    double *ref = calloc(H, sizeof(double)), *nrm = calloc(H, sizeof(double));
    double herr = 0;
    float wrow[2048];
    for (int s = 0; s < 8; s++) {
        if (is_null[s]) continue;
        const uint8_t *gu = hgu + GU_BYTES * ((size_t)layer * n_exp + ids[s]);
        const uint8_t *dn = hdn + DN_BYTES * ((size_t)layer * n_exp + ids[s]);
        float hcpu[512], hg[512];
        for (int r = 0; r < I; r++) {
            double g = 0, u = 0;
            rq_dequantize_row_q4_K((const block_q4_K *)(gu + 1152 * r), wrow, H);
            for (int c = 0; c < H; c++) g += (double)wrow[c] * xr[c];
            rq_dequantize_row_q4_K((const block_q4_K *)(gu + 1152 * (r + I)), wrow, H);
            for (int c = 0; c < H; c++) u += (double)wrow[c] * xr[c];
            hcpu[r] = (float)(g / (1.0 + exp(-g)) * u);
        }
        q8_deq(hws + 640 * s, I, hg);
        double amax = 0;
        for (int r = 0; r < I; r++) amax = fmax(amax, fabs(hcpu[r]));
        for (int r = 0; r < I; r++) herr = fmax(herr, fabs(hg[r] - hcpu[r]) / amax);
        for (int r = 0; r < H; r++) {
            rq_dequantize_row_q5_K((const block_q5_K *)(dn + 352 * r), wrow, I);
            double y = 0, a = 0;
            for (int c = 0; c < I; c++) { y += (double)wrow[c] * hg[c]; a += fabs((double)wrow[c] * hg[c]); }
            ref[r] += w[s] * y;
            nrm[r] += fabs(w[s]) * a;
        }
    }
    double err = 0;
    for (int r = 0; r < H; r++) {
        const double base = accumulate ? hout0[r] : 0.0;
        err = fmax(err, fabs(hout[r] - base - ref[r]) / (nrm[r] + 1e-30));
    }
    /* h is checked against the fp64 h of the same q8 x: only the int8
     * quantization of h (<= 0.5/127 of the block max) separates them        */
    const int ok = err <= TOL_EXACT * 3 && herr <= 0.6 / 127;
    printf("  moe layer=%d/%d n_exp=%d cpu_experts=%d accumulate=%d graph=%d  h_err=%.2e  out_rel=%.2e  %s\n",
           layer, n_layers, n_exp, n_null, accumulate, use_graph, herr, err, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
    cudaStreamDestroy(st);
    cudaFree(dgu); cudaFree(ddn); cudaFree(dtab); cudaFree(dids); cudaFree(dw); cudaFree(dx); cudaFree(dout);
    cudaFree(dq); cudaFree(ws);
    free(hgu); free(hdn); free(tab); free(hx); free(hout0); free(hout); free(ref); free(nrm);
}

/* ------------------------------------------------------------ graph */
/* capture quantize + gemv + multi + batched into one graph, replay twice,
 * compare bitwise with eager execution                                      */
static void test_graph(void) {
    const int cols = 2048, T = 6;
    const int rows[3] = {12320, 640, 256};
    const int types[3] = {RQ_Q8_0, RQ_Q6_K, RQ_BF16};
    void *dW[3]; float *dy[3], *dy2[3], *dyb, *dyb2, *dx; void *dq;
    float *hx = malloc(4 * cols * T);
    for (int i = 0; i < cols * T; i++) hx[i] = nrand();
    CK(cudaMalloc((void **)&dx, 4 * cols * T)); CK(cudaMalloc(&dq, rq_q8_bytes(cols) * T));
    CK(cudaMemcpy(dx, hx, 4 * cols * T, cudaMemcpyHostToDevice));
    rq_gemv_mat m[3], m2[3];
    for (int d = 0; d < 3; d++) {
        const size_t wb = rq_row_size((uint32_t)types[d], cols) * rows[d];
        void *h = malloc(wb); gen_rows(types[d], h, rows[d], cols);
        CK(cudaMalloc(&dW[d], wb)); CK(cudaMemcpy(dW[d], h, wb, cudaMemcpyHostToDevice)); free(h);
        CK(cudaMalloc((void **)&dy[d], 4 * rows[d])); CK(cudaMalloc((void **)&dy2[d], 4 * rows[d]));
        m[d] = (rq_gemv_mat){dW[d], dy[d], types[d], rows[d], 0};
        m2[d] = (rq_gemv_mat){dW[d], dy2[d], types[d], rows[d], 0};
    }
    CK(cudaMalloc((void **)&dyb, 4 * 640 * T)); CK(cudaMalloc((void **)&dyb2, 4 * 640 * T));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    /* eager */
    rq_quantize_q8(dx, cols, cols, T, dq, st);
    rq_gemv_multi(m, 3, cols, dx, dq, st);
    rq_gemv_batched(RQ_Q6_K, dW[1], 640, cols, T, dx, cols, dq, dyb, 640, st);
    CK(cudaStreamSynchronize(st));
    /* graph */
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    rq_quantize_q8(dx, cols, cols, T, dq, st);
    rq_gemv_multi(m2, 3, cols, dx, dq, st);
    rq_gemv_batched(RQ_Q6_K, dW[1], 640, cols, T, dx, cols, dq, dyb2, 640, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st)); CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    int same = 1;
    for (int d = 0; d < 3; d++) {
        float *a = malloc(4 * rows[d]), *b = malloc(4 * rows[d]);
        CK(cudaMemcpy(a, dy[d], 4 * rows[d], cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b, dy2[d], 4 * rows[d], cudaMemcpyDeviceToHost));
        same &= memcmp(a, b, 4 * rows[d]) == 0;
        free(a); free(b);
    }
    {
        float *a = malloc(4 * 640 * T), *b = malloc(4 * 640 * T);
        CK(cudaMemcpy(a, dyb, 4 * 640 * T, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b, dyb2, 4 * 640 * T, cudaMemcpyDeviceToHost));
        same &= memcmp(a, b, 4 * 640 * T) == 0;
        free(a); free(b);
    }
    printf("  graph capture (quantize + multi + batched), replay == eager bitwise: %s\n", same ? "ok" : "FAIL");
    if (!same) g_fail++;
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaStreamDestroy(st);
    for (int d = 0; d < 3; d++) { cudaFree(dW[d]); cudaFree(dy[d]); cudaFree(dy2[d]); }
    cudaFree(dyb); cudaFree(dyb2); cudaFree(dx); cudaFree(dq); free(hx);
}

int main(int argc, char **argv) {
    const int quick = argc > 1 && !strcmp(argv[1], "--quick");
    CK(cudaSetDevice(0));
    if (rq_gemv_init()) { printf("init failed\n"); return 2; }
    const int shapes[][2] = {{12320, 2048}, {8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048}, {640, 2048},
                             {512, 2048},   {256, 8192},  {8192, 256},  {2048, 512},  {32, 2048},   {1024, 2048}};
    const int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    const int types[] = {RQ_Q8_0, RQ_Q4_K, RQ_Q5_K, RQ_Q6_K, RQ_BF16, RQ_F32};
    const int T1[] = {1};
    const int Tb[] = {1, 2, 3, 5, 8, 13, 32};
    double t0 = now_s();

    printf("== decode GEMV, all types x shapes (T=1)\n");
    for (int ti = 0; ti < 6; ti++)
        for (int s = 0; s < nshapes; s++)
            test_shape(types[ti], shapes[s][0], shapes[s][1], T1, 1);
    printf("== lm_head Q6_K 248320 x 2048\n");
    test_shape(RQ_Q6_K, quick ? 24832 : 248320, 2048, T1, 1);

    printf("== real quantizer output\n");
    for (int ti = 0; ti < 6; ti++) { test_real_quant(types[ti], 64, 2048); test_real_quant(types[ti], 48, 512); }

    printf("== batched GEMV (prefill), T in {1,2,3,5,8,13,32}\n");
    const int bshapes[][2] = {{2048, 2048}, {640, 2048}, {2048, 512}, {256, 8192}, {8192, 256}, {2048, 4096}};
    for (int ti = 0; ti < 6; ti++)
        for (int s = 0; s < (quick ? 2 : 6); s++)
            test_shape(types[ti], bshapes[s][0], bshapes[s][1], Tb, 7);

    printf("== fused multi-matrix\n");
    {
        const int t6[] = {RQ_Q8_0, RQ_Q6_K, RQ_BF16, RQ_F32, RQ_Q4_K, RQ_Q5_K, RQ_Q8_0, RQ_Q8_0};
        const int r6[] = {12320, 640, 256, 32, 512, 2048, 1, 7};
        test_multi(2048, 1, t6, r6, 8);
        test_multi(2048, 7, t6, r6, 8);
        const int tq[] = {RQ_Q8_0, RQ_Q8_0, RQ_Q8_0};
        const int rq[] = {4096, 512, 2048};
        test_multi(2048, 1, tq, rq, 3);
        test_multi(2048, 16, tq, rq, 3);
        const int t2[] = {RQ_Q8_0, RQ_F32};
        const int r2[] = {2048, 4};
        test_multi(512, 1, t2, r2, 2);
        test_multi(512, 32, t2, r2, 2);
    }

    printf("== router\n");
    test_router(256, 0);
    test_router(256, 1);
    test_router(16, 0);
    test_router(16, 1);
    test_topk_extra();

    printf("== MoE decode\n");
    test_moe(2, 16, 1, 0, 0, 0);
    test_moe(2, 16, 0, 3, 1, 0);
    test_moe(1, 32, 0, 8, 1, 0);
    test_moe(3, 12, 2, 1, 0, 1);

    printf("== CUDA graph\n");
    test_graph();

    printf("\n%s (%d failures)  [%.1f s]\n", g_fail ? "SOME TESTS FAILED" : "ALL TESTS PASSED", g_fail,
           now_s() - t0);
    return g_fail ? 1 : 0;
}
