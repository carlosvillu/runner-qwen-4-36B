/* test_q6p.cu — RQ_Q6_P GEMV / batched / expanded-GEMM vs an fp64 CPU reference, and speed vs Q8_0.
 * build: nvcc -O3 -arch=sm_89 -std=c++17 -Isrc tests/gpu_gemv/test_q6p.cu src/gpu/gemv.cu src/gpu/gemm.cu -o build/test_q6p */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "rq_format.h"
#include "gpu/gemv.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static uint32_t rs = 12345;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float h2f_(uint16_t h) { return __half2float(*(__half *)&h); }
static uint16_t f2h_(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }

/* random Q6_P matrix + its dequantized values */
static void make_q6p(int rows, int cols, std::vector<uint8_t> &W, std::vector<double> &Wf) {
    const int nb = cols / 64;
    W.resize((size_t)rows * nb * 52);
    Wf.resize((size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            block_q6_p *B = (block_q6_p *)&W[((size_t)r * nb + b) * 52];
            uint8_t u[64];
            for (int k = 0; k < 64; k++) u[k] = rnd() & 63;
            for (int h = 0; h < 2; h++) B->d[h] = f2h_(0.001f + 0.01f * (rnd() & 1023) / 1024.f);
            for (int k = 0; k < 32; k++) B->ql[k] = (u[k] & 15) | ((u[k + 32] & 15) << 4);
            for (int k = 0; k < 16; k++)
                B->qh[k] = (u[k] >> 4) | ((u[k + 16] >> 4) << 2) | ((u[k + 32] >> 4) << 4) | ((u[k + 48] >> 4) << 6);
            for (int k = 0; k < 64; k++) Wf[(size_t)r * cols + 64 * b + k] = (double)h2f_(B->d[k / 32]) * ((int)u[k] - 32);
        }
}
/* q8 activation in the runner layout: cols int8 then cols/32 float2 (d, d*sum) */
static void make_act(int cols, int T, std::vector<uint8_t> &xq, std::vector<double> &xf) {
    const size_t qb = rq_q8_bytes(cols);
    xq.assign(qb * T, 0);
    xf.resize((size_t)T * cols);
    for (int t = 0; t < T; t++) {
        int8_t *q = (int8_t *)&xq[qb * t];
        float2 *ds = (float2 *)(q + cols);
        for (int b = 0; b < cols / 32; b++) {
            const float d = 0.01f + 0.02f * (rnd() & 255) / 256.f;
            int sum = 0;
            for (int k = 0; k < 32; k++) { int v = (int)(rnd() % 255) - 127; q[32 * b + k] = (int8_t)v; sum += v; xf[(size_t)t * cols + 32 * b + k] = (double)d * v; }
            ds[b] = make_float2(d, d * sum);
        }
    }
}

int main() {
    rq_gemv_init();
    const int shapes[][2] = {{12352, 2048}, {2048, 4096}, {256, 8192}, {8192, 256}, {1024, 2048}, {2048, 512}, {32, 2048}};
    void *ws; const size_t wsb = 64 << 20; CK(cudaMalloc(&ws, wsb));
    rq_gemv_set_q6_ws(ws, wsb);
    int fails = 0;
    cudaStream_t st; CK(cudaStreamCreate(&st));
    for (auto &sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        std::vector<uint8_t> W, xq; std::vector<double> Wf, xf;
        make_q6p(rows, cols, W, Wf);
        const int Ts[] = {1, 3, 8, 64};
        make_act(cols, 64, xq, xf);
        uint8_t *dW, *dx; float *dy;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dx, xq.size())); CK(cudaMalloc(&dy, (size_t)rows * 64 * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        for (int T : Ts) {
            CK(cudaMemset(dy, 0xff, (size_t)rows * T * 4));
            int rc = T == 1 ? rq_gemv(RQ_Q6_P, dW, rows, cols, NULL, dx, dy, st)
                            : rq_gemv_batched(RQ_Q6_P, dW, rows, cols, T, NULL, cols, dx, dy, rows, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> y((size_t)rows * T);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            double maxrel = 0;
            for (int t = 0; t < T; t++)
                for (int r = 0; r < rows; r++) {
                    double ref = 0, nrm = 0;
                    for (int k = 0; k < cols; k++) { double v = Wf[(size_t)r * cols + k] * xf[(size_t)t * cols + k]; ref += v; nrm += fabs(v); }
                    const double e = fabs(y[(size_t)t * rows + r] - ref) / (nrm + 1e-30);
                    if (!(e <= maxrel)) maxrel = e != e ? 1e9 : (e > maxrel ? e : maxrel);
                }
            const int bad = rc || !(maxrel < 1e-5);
            fails += bad;
            printf("%5dx%-5d T=%-2d rc=%d max err/|.|1 = %.2e %s\n", rows, cols, T, rc, maxrel, bad ? "FAIL" : "ok");
        }
        /* speed: T=1 Q6_P vs Q8_0 of the same shape (random bytes, valid fp16 scales) */
        {
            const size_t q8b = (size_t)rows * cols / 32 * 34;
            uint8_t *dW8; CK(cudaMalloc(&dW8, q8b));
            std::vector<uint8_t> w8(q8b);
            for (size_t i = 0; i < q8b; i++) w8[i] = rnd();
            for (size_t b = 0; b < q8b / 34; b++) { uint16_t h = f2h_(0.01f); memcpy(&w8[34 * b], &h, 2); }
            CK(cudaMemcpy(dW8, w8.data(), q8b, cudaMemcpyHostToDevice));
            cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
            for (int ty = 0; ty < 2; ty++)
                for (int T : {1, 3}) {
                    const int type = ty ? RQ_Q8_0 : RQ_Q6_P; const void *w = ty ? (const void *)dW8 : (const void *)dW;
                    const int it = 200;
                    for (int i = 0; i < 10; i++) rq_gemv_batched(type, w, rows, cols, T, NULL, cols, dx, dy, rows, st);
                    cudaEventRecord(a, st);
                    for (int i = 0; i < it; i++)
                        if (T == 1) rq_gemv(type, w, rows, cols, NULL, dx, dy, st);
                        else rq_gemv_batched(type, w, rows, cols, T, NULL, cols, dx, dy, rows, st);
                    cudaEventRecord(b, st); cudaEventSynchronize(b);
                    float ms; cudaEventElapsedTime(&ms, a, b);
                    const double us = ms * 1e3 / it, bytes = ty ? q8b : W.size();
                    printf("   %s T=%d: %7.2f us  %6.1f GB/s\n", ty ? "Q8_0" : "Q6_P", T, us, bytes / us / 1e3);
                }
            cudaFree(dW8);
        }
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }
    printf(fails ? "FAILED %d\n" : "ALL OK\n", fails);
    return fails != 0;
}
