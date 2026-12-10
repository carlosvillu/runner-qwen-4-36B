// test_dn_snap.cu: qw_dn_prefill_snap(T, t_mid) snapshot == state after qw_dn_prefill on the first t_mid+1 tokens
#include "gpu/core.cuh"
#include "model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define LD (8192 + 4096 + 32 + 32)
static float frand() { return (float)rand() / RAND_MAX * 2.f - 1.f; }
int main() {
    if (qw_core_init()) { printf("init failed\n"); return 1; }
    const int NS = 32 * 128 * 128, NC = 8192 * 4, T = 5;
    std::vector<float> hw(8192 * 4 + 32 + 32 + 128), hin((size_t)T * LD), hS(NS), hc(NC);
    for (auto &x : hw) x = frand() * 0.5f;
    for (auto &x : hin) x = frand();
    for (auto &x : hS) x = frand() * 0.1f;
    for (auto &x : hc) x = frand();
    float *dw, *din, *S1, *c1, *S2, *c2, *Sm, *cm, *out; void *ws;
    cudaMalloc(&dw, hw.size() * 4); cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&din, hin.size() * 4); cudaMemcpy(din, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice);
    for (float **p : {&S1, &S2, &Sm}) cudaMalloc(p, NS * 4);
    for (float **p : {&c1, &c2, &cm}) cudaMalloc(p, NC * 4);
    cudaMalloc(&out, (size_t)T * 4096 * 4); cudaMalloc(&ws, qw_dn_prefill_ws_bytes(T));
    qw_dn_weights w = {dw, dw + 32768, dw + 32768 + 32, dw + 32768 + 64};
    int fails = 0;
    for (int tm = 0; tm < T - 1; tm++) {
        cudaMemcpy(S1, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c1, hc.data(), NC * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(S2, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c2, hc.data(), NC * 4, cudaMemcpyHostToDevice);
        qw_dn_state a = {c1, S1}, b = {c2, S2};
        if (qw_dn_prefill(w, a, tm + 1, din, din + 8192, din + 12288, din + 12320, LD, out, NULL, ws, 0)) return 1;
        if (qw_dn_prefill_snap(w, b, T, din, din + 8192, din + 12288, din + 12320, LD, out, NULL, ws, Sm, cm, tm, 0)) return 1;
        cudaDeviceSynchronize();
        std::vector<float> x(NS), y(NS), u(NC), v(NC);
        cudaMemcpy(x.data(), S1, NS * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), Sm, NS * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(u.data(), c1, NC * 4, cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), cm, NC * 4, cudaMemcpyDeviceToHost);
        int ds = memcmp(x.data(), y.data(), NS * 4) != 0, dc = memcmp(u.data(), v.data(), NC * 4) != 0;
        printf("t_mid=%d: S %s, conv %s\n", tm, ds ? "DIFF" : "bit-identical", dc ? "DIFF" : "bit-identical");
        fails += ds + dc;
    }
    /* two snapshots in one call (snap2): (t, t2) pairs vs the single-snapshot results */
    float *Sm2, *cm2; cudaMalloc(&Sm2, NS * 4); cudaMalloc(&cm2, NC * 4);
    for (int tm = 0; tm < T - 1; tm++)
        for (int tm2 = 0; tm2 < T; tm2++) {
            if (tm2 == tm) continue;
            cudaMemcpy(S1, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c1, hc.data(), NC * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(S2, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c2, hc.data(), NC * 4, cudaMemcpyHostToDevice);
            qw_dn_state a = {c1, S1}, b = {c2, S2};
            std::vector<float> r1(NS), r2(NS), q1(NC), q2(NC), x(NS), y(NS), u(NC), v(NC);
            if (qw_dn_prefill_snap(w, a, T, din, din + 8192, din + 12288, din + 12320, LD, out, NULL, ws, Sm, cm, tm, 0)) return 1;
            cudaDeviceSynchronize();
            cudaMemcpy(r1.data(), Sm, NS * 4, cudaMemcpyDeviceToHost); cudaMemcpy(q1.data(), cm, NC * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(S1, hS.data(), NS * 4, cudaMemcpyHostToDevice); cudaMemcpy(c1, hc.data(), NC * 4, cudaMemcpyHostToDevice);
            if (qw_dn_prefill_snap(w, a, T, din, din + 8192, din + 12288, din + 12320, LD, out, NULL, ws, Sm, cm, tm2, 0)) return 1;
            cudaDeviceSynchronize();
            cudaMemcpy(r2.data(), Sm, NS * 4, cudaMemcpyDeviceToHost); cudaMemcpy(q2.data(), cm, NC * 4, cudaMemcpyDeviceToHost);
            if (qw_dn_prefill_snap2(w, b, T, din, din + 8192, din + 12288, din + 12320, LD, out, NULL, ws, Sm, cm, tm,
                                    Sm2, cm2, tm2, 0)) return 1;
            cudaDeviceSynchronize();
            cudaMemcpy(x.data(), Sm, NS * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), Sm2, NS * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(u.data(), cm, NC * 4, cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), cm2, NC * 4, cudaMemcpyDeviceToHost);
            int d = memcmp(x.data(), r1.data(), NS * 4) || memcmp(y.data(), r2.data(), NS * 4) ||
                    memcmp(u.data(), q1.data(), NC * 4) || memcmp(v.data(), q2.data(), NC * 4);
            printf("snap2 (%d,%d): %s\n", tm, tm2, d ? "DIFF" : "bit-identical");
            fails += d;
        }
    printf(fails ? "FAILED\n" : "OK\n");
    return fails != 0;
}
