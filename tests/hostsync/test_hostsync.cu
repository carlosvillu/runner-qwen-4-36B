// Round-trip test of the GPU<->CPU MoE handshake inside a CUDA graph.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#include <chrono>
#include "../../src/gpu/hostsync.cuh"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while (0)
__global__ void k_router(int32_t *ids, float *w, float *x, int layer, int step) {
    int i = threadIdx.x;
    if (i < 8) { ids[i] = (layer * 7 + step * 3 + i * 31) % 16; w[i] = 0.125f * (i + 1); }
    for (int j = i; j < 2048; j += blockDim.x) x[j] = (float)(layer + 1) * 0.001f * j + step;
}
__global__ void k_zero(float *y) { for (int j = threadIdx.x; j < 2048; j += blockDim.x) y[j] = 0; }
__global__ void k_acc(float *y, float *tot) { for (int j = threadIdx.x; j < 2048; j += blockDim.x) tot[j] += y[j]; }
int main() {
    const int L = 40, E = 16;
    qw_moe_shared_t *h_sh, *d_sh;
    CK(cudaHostAlloc(&h_sh, sizeof(qw_moe_shared_t), cudaHostAllocMapped));
    memset(h_sh, 0, sizeof *h_sh);
    CK(cudaHostGetDevicePointer((void **)&d_sh, h_sh, 0));
    uint8_t res[L * E]; for (int i = 0; i < L * E; i++) res[i] = (i % 3) != 0;  // 1/3 on CPU
    uint8_t *d_res; int32_t *d_ids; float *d_w, *d_x, *d_y, *d_tot; uint32_t *d_seq;
    CK(cudaMalloc(&d_res, L * E)); CK(cudaMemcpy(d_res, res, L * E, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids, 32)); CK(cudaMalloc(&d_w, 32)); CK(cudaMalloc(&d_x, 8192)); CK(cudaMalloc(&d_y, 8192));
    CK(cudaMalloc(&d_tot, 8192)); CK(cudaMalloc(&d_seq, 4)); CK(cudaMemset(d_seq, 0, 4)); CK(cudaMemset(d_tot, 0, 8192));
    int *d_step; CK(cudaMalloc(&d_step, 4));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // CPU server
    std::atomic<int> stop{0}; long served = 0; double expect_sum = 0;
    std::thread srv([&] {
        uint32_t last = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t s = h_sh->req_seq;
            if (s == last) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            float acc = 0; for (int k = 0; k < h_sh->n[0]; k++) acc += h_sh->w[0][k] * (h_sh->ids[0][k] + 1);
            for (int j = 0; j < 2048; j++) h_sh->out[0][j] = acc * h_sh->x[0][j];
            std::atomic_thread_fence(std::memory_order_release);
            h_sh->resp_seq = s; last = s; served++;
        }
    });
    const int STEPS = 200;
    cudaGraph_t g; cudaGraphExec_t ge;
    // graph for one "token" of 40 layers; step value is baked per capture -> use step=0 in graph
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < L; l++) {
        k_router<<<1, 256, 0, st>>>(d_ids, d_w, d_x, l, 0);
        qw_moe_post(d_ids, d_w, d_x, d_res, l, E, d_sh, d_seq, st);
        k_zero<<<1, 256, 0, st>>>(d_y);
        qw_moe_wait_add(d_y, d_sh, d_seq, st);
        k_acc<<<1, 256, 0, st>>>(d_y, d_tot);
    }
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));  // warmup
    CK(cudaMemset(d_tot, 0, 8192));
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < STEPS; s++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    auto t1 = std::chrono::high_resolution_clock::now();
    stop = 1; srv.join();
    // expected
    float tot[2048]; CK(cudaMemcpy(tot, d_tot, 8192, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    for (int j = 0; j < 2048; j += 97) {
        double e = 0;
        for (int l = 0; l < L; l++) {
            double acc = 0;
            for (int k = 0; k < 8; k++) { int id = (l * 7 + k * 31) % 16; if (!res[l * E + id]) acc += 0.125 * (k + 1) * (id + 1); }
            e += acc * ((l + 1) * 0.001 * j);
        }
        e *= STEPS;
        double r = fabs(tot[j] - e) / (fabs(e) + 1e-3); if (r > maxerr) maxerr = r;
    }
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    printf("hostsync: %d tokens x %d layers, served %ld requests, %.1f us/token, %.2f us/layer, max rel err %.2e\n",
           STEPS, L, served, us / STEPS, us / STEPS / L, maxerr);
    return maxerr > 1e-4;
}
