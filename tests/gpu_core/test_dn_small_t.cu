// test_dn_small_t.cu: qw_dn_prefill(T) for small T (1..6) == T sequential qw_dn_decode calls
// (outputs and final state), with a non-trivial initial state (mid-sequence).
#include "gpu/core.cuh"
#include "model.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define LD (8192 + 4096 + 32 + 32)
static float frand() { return (float)rand() / RAND_MAX * 2.f - 1.f; }
static double maxrel(const std::vector<float> &a, const std::vector<float> &b) {
    double m = 0, s = 0; for (size_t i = 0; i < a.size(); i++) { m = fmax(m, fabs(a[i] - b[i])); s = fmax(s, fabs(a[i])); }
    return m / (s + 1e-30);
}
int main() {
    if (qw_core_init()) { printf("init failed\n"); return 1; }
    const int NS = 32 * 128 * 128, NC = 8192 * 4, TM = 6;
    std::vector<float> hw(8192 * 4 + 32 + 32 + 128), hin((size_t)TM * LD), hS(NS), hc(NC);
    for (auto &x : hw) x = frand() * 0.5f;
    for (auto &x : hin) x = frand();
    for (auto &x : hS) x = frand() * 0.1f;
    for (auto &x : hc) x = frand();
    float *dw, *din, *S1, *c1, *S2, *c2, *o1, *o2; void *ws;
    cudaMalloc(&dw, hw.size() * 4); cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&din, hin.size() * 4); cudaMemcpy(din, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&S1, NS * 4); cudaMalloc(&S2, NS * 4); cudaMalloc(&c1, NC * 4); cudaMalloc(&c2, NC * 4);
    cudaMalloc(&o1, (size_t)TM * 4096 * 4); cudaMalloc(&o2, (size_t)TM * 4096 * 4); cudaMalloc(&ws, qw_dn_prefill_ws_bytes(TM));
    qw_dn_weights w = {dw, dw + 32768, dw + 32768 + 32, dw + 32768 + 64};
    int fails = 0;
    for (int T = 1; T <= TM; T++) {
        cudaMemcpy(S1, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c1, hc.data(), NC * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(S2, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c2, hc.data(), NC * 4, cudaMemcpyHostToDevice);
        qw_dn_state a = {c1, S1}, b = {c2, S2};
        if (qw_dn_prefill(w, a, T, din, din + 8192, din + 12288, din + 12320, LD, o1, NULL, ws, 0)) return 1;
        for (int t = 0; t < T; t++) {
            const float *r = din + (size_t)t * LD;
            if (qw_dn_decode(w, b, r, r + 8192, r + 12288, r + 12320, o2 + (size_t)t * 4096, NULL, 0)) return 1;
        }
        cudaDeviceSynchronize();
        std::vector<float> x((size_t)T * 4096), y((size_t)T * 4096), s1(NS), s2(NS), u(NC), v(NC);
        cudaMemcpy(x.data(), o1, x.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), o2, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), S1, NS * 4, cudaMemcpyDeviceToHost); cudaMemcpy(s2.data(), S2, NS * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(u.data(), c1, NC * 4, cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), c2, NC * 4, cudaMemcpyDeviceToHost);
        double eo = maxrel(y, x), es = maxrel(s2, s1), ec = maxrel(v, u);
        int bad = eo > 1e-3 || es > 1e-3 || ec > 1e-6;
        printf("T=%d: out %.2e  S %.2e  conv %.2e %s\n", T, eo, es, ec, bad ? "FAIL" : "ok");
        fails += bad;
    }
    printf(fails ? "FAILED\n" : "OK\n");
    return fails != 0;
}
