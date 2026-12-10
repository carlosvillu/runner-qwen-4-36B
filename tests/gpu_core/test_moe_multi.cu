// test_moe_multi.cu: rq_moe_decode_multi (T<=4 tokens, each distinct expert read once) must be
// bit-identical to rq_moe_decode called per token; includes overlapping experts and CPU-resident
// (NULL) experts. Also times both on cold-ish weights.
#include "gpu/gemv.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#define E 64
#define GU (1179648)
#define DN (720896)
static void fill(std::vector<uint8_t> &b, size_t blk) {
    for (auto &x : b) x = (uint8_t)rand();
    for (size_t o = 0; o < b.size(); o += blk) { uint16_t h = 0x1400 + (rand() & 0xff); memcpy(&b[o], &h, 2); memcpy(&b[o + 2], &h, 2); }
}
int main() {
    if (rq_gemv_init()) return 1;
    srand(7);
    std::vector<uint8_t> g((size_t)GU * E), d((size_t)DN * E);
    fill(g, 144); fill(d, 176);
    uint8_t *dg, *dd; cudaMalloc(&dg, g.size()); cudaMalloc(&dd, d.size());
    cudaMemcpy(dg, g.data(), g.size(), cudaMemcpyHostToDevice); cudaMemcpy(dd, d.data(), d.size(), cudaMemcpyHostToDevice);
    std::vector<rq_expert_ptrs> tab(E);
    for (int e = 0; e < E; e++) {
        const bool cpu = e % 5 == 3;
        tab[e].gate_up = cpu ? NULL : dg + (size_t)e * GU;
        tab[e].down = cpu ? NULL : dd + (size_t)e * DN;
    }
    rq_expert_ptrs *dt; cudaMalloc(&dt, sizeof(rq_expert_ptrs) * E);
    cudaMemcpy(dt, tab.data(), sizeof(rq_expert_ptrs) * E, cudaMemcpyHostToDevice);
    const int TM = 4;
    std::vector<float> x((size_t)TM * 2048);
    for (auto &v : x) v = (float)rand() / RAND_MAX * 2 - 1;
    float *dx, *o1, *o2, *dw; int *di; void *xq, *ws1, *ws2;
    cudaMalloc(&dx, x.size() * 4); cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&xq, rq_q8_bytes(2048) * TM); rq_quantize_q8(dx, 2048, 2048, TM, xq, 0);
    cudaMalloc(&o1, (size_t)TM * 2048 * 4); cudaMalloc(&o2, (size_t)TM * 2048 * 4);
    cudaMalloc(&di, TM * 8 * 4); cudaMalloc(&dw, TM * 8 * 4);
    cudaMalloc(&ws1, rq_moe_ws_bytes()); cudaMalloc(&ws2, rq_moe_multi_ws_bytes(TM));
    int fails = 0;
    for (int trial = 0; trial < 200; trial++) {
        const int T = 1 + trial % TM;
        std::vector<int> ids(T * 8); std::vector<float> w(T * 8);
        for (int t = 0; t < T; t++) {
            for (int k = 0; k < 8; k++) {
                int e;
                for (;;) {
                    e = (t > 0 && rand() % 3 == 0) ? ids[(t - 1) * 8 + rand() % 8] : rand() % E;   /* overlap */
                    bool dup = false; for (int q = 0; q < k; q++) dup |= ids[t * 8 + q] == e;
                    if (!dup) break;
                }
                ids[t * 8 + k] = e; w[t * 8 + k] = (float)rand() / RAND_MAX;
            }
        }
        cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        for (int t = 0; t < T; t++)
            rq_moe_decode(dt, 0, E, di + 8 * t, dw + 8 * t, (const uint8_t *)xq + t * rq_q8_bytes(2048), o1 + (size_t)t * 2048,
                          0, ws1, 0);
        if (rq_moe_decode_multi(dt, 0, E, T, di, dw, xq, o2, ws2, 0)) { printf("launch failed\n"); return 1; }
        cudaError_t err = cudaDeviceSynchronize();
        if (err) { printf("CUDA error %s\n", cudaGetErrorString(err)); return 1; }
        std::vector<float> a((size_t)T * 2048), b((size_t)T * 2048);
        cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost);
        if (memcmp(a.data(), b.data(), a.size() * 4)) { fails++; if (fails < 5) printf("trial %d (T=%d): DIFF\n", trial, T); }
    }
    printf("%d/200 trials differ\n", fails);
    /* timing: T=3 with ~20 distinct experts */
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int mode = 0; mode < 2; mode++) {
        float best = 1e9;
        for (int rep = 0; rep < 50; rep++) {
            std::vector<int> ids(24);
            for (int i = 0; i < 24; i++) ids[i] = (rep * 24 + i * 3 + (i % 8 < 2 ? 0 : i / 8)) % E;
            for (int t = 0; t < 3; t++) for (int k = 0; k < 8; k++) ids[t * 8 + k] = ((rep * 7 + k * 5 + (k < 3 ? 0 : t * 11)) % E);
            cudaMemcpy(di, ids.data(), 96, cudaMemcpyHostToDevice);
            cudaEventRecord(e0);
            if (mode == 0) for (int t = 0; t < 3; t++)
                rq_moe_decode(dt, 0, E, di + 8 * t, dw + 8 * t, (const uint8_t *)xq + t * rq_q8_bytes(2048), o1 + (size_t)t * 2048, 0, ws1, 0);
            else rq_moe_decode_multi(dt, 0, E, 3, di, dw, xq, o2, ws2, 0);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); if (ms < best) best = ms;
        }
        printf("%s T=3 (3 shared experts): best %.1f us\n", mode ? "multi   " : "per-row ", best * 1e3);
    }
    printf(fails ? "FAILED\n" : "OK\n");
    return fails != 0;
}
