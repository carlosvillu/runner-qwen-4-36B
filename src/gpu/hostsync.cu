#include "hostsync.cuh"
#include <stddef.h>

static_assert(offsetof(qw_moe_shared_t, x) % 16 == 0, "x alignment");

/* One block of 256 threads: thread 0 decides the expert lists, all threads
 * copy the x rows that have CPU work to the mapped host block, then publish. */
__global__ void k_moe_post(const int32_t *__restrict__ topk_ids, const float *__restrict__ topk_w,
                           const float *__restrict__ x, int T, const uint8_t *__restrict__ gpu_resident,
                           int layer, int n_exp, qw_moe_shared_t *sh, uint32_t *dev_seq) {
    __shared__ int s_n[QW_MOE_SYNC_TMAX], s_tot;
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int t = 0; t < T; t++) {
            int n = 0;
            for (int k = 0; k < QW_MOE_TOPK; k++) {
                int e = topk_ids[t * QW_MOE_TOPK + k];
                if (!gpu_resident[(size_t)layer * n_exp + e]) {
                    sh->ids[t][n] = e;
                    sh->w[t][n] = topk_w[t * QW_MOE_TOPK + k];
                    n++;
                }
            }
            sh->n[t] = n; s_n[t] = n; tot += n;
        }
        sh->T = T;
        sh->ntot = tot;
        sh->layer = layer;
        s_tot = tot;
    }
    __syncthreads();
    for (int t = 0; t < T; t++)
        if (s_n[t]) {
            const float4 *src = (const float4 *)(x + (size_t)t * QW_HIDDEN);
            float4 *dst = (float4 *)sh->x[t];
            for (int i = threadIdx.x; i < QW_HIDDEN / 4; i += blockDim.x) dst[i] = src[i];
        }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = *dev_seq + 1;
        *dev_seq = s;
        __threadfence_system();
        if (s_tot) sh->req_seq = s;    /* only wake the CPU when there is work */
    }
}

__global__ void k_moe_wait_add(float *__restrict__ y, int T, qw_moe_shared_t *sh, const uint32_t *dev_seq) {
    __shared__ int s_n[QW_MOE_SYNC_TMAX], s_tot;
    if (threadIdx.x == 0) {
        volatile qw_moe_shared_t *v = (volatile qw_moe_shared_t *)sh;
        s_tot = v->ntot;
        for (int t = 0; t < T; t++) s_n[t] = v->n[t];
        if (s_tot) {
            uint32_t s = *dev_seq;
            while (sh->resp_seq != s) { __nanosleep(200); }
        }
    }
    __syncthreads();
    if (!s_tot) return;
    __threadfence_system();
    for (int t = 0; t < T; t++) {
        if (!s_n[t]) continue;
        const volatile float *out = sh->out[t];
        float *yt = y + (size_t)t * QW_HIDDEN;
        for (int i = threadIdx.x; i < QW_HIDDEN; i += blockDim.x) yt[i] += out[i];
    }
}

extern "C" void qw_moe_post_T(const int32_t *topk_ids, const float *topk_w, const float *x, int T,
                              const uint8_t *gpu_resident, int layer, int n_exp,
                              qw_moe_shared_t *sh, uint32_t *dev_seq, cudaStream_t st) {
    k_moe_post<<<1, 256, 0, st>>>(topk_ids, topk_w, x, T, gpu_resident, layer, n_exp, sh, dev_seq);
}
extern "C" void qw_moe_wait_add_T(float *y, int T, qw_moe_shared_t *sh, const uint32_t *dev_seq, cudaStream_t st) {
    k_moe_wait_add<<<1, 512, 0, st>>>(y, T, sh, dev_seq);
}
extern "C" void qw_moe_post(const int32_t *topk_ids, const float *topk_w, const float *x,
                            const uint8_t *gpu_resident, int layer, int n_exp,
                            qw_moe_shared_t *sh, uint32_t *dev_seq, cudaStream_t st) {
    qw_moe_post_T(topk_ids, topk_w, x, 1, gpu_resident, layer, n_exp, sh, dev_seq, st);
}
extern "C" void qw_moe_wait_add(float *y, qw_moe_shared_t *sh, const uint32_t *dev_seq, cudaStream_t st) {
    qw_moe_wait_add_T(y, 1, sh, dev_seq, st);
}

/* PLE rows handshake: the host gathers the rows of this step from the mmap'd table AFTER launching the
 * graph and then publishes *flag = ++host counter.  This one-block kernel (placed right before the PLE
 * layer) bumps the device counter, waits for the flag, and copies the rows to device memory, so the
 * table reads (page-cache misses go to NVMe) overlap the GPU work of the layers before it. */
__global__ void k_ple_wait_copy(const volatile uint32_t *flag, uint32_t *dev_seq, const uint32_t *src,
                                uint32_t *__restrict__ dst, int nwords) {
    if (threadIdx.x == 0) {
        const uint32_t v = *dev_seq + 1;
        *dev_seq = v;
        while (*flag != v) __nanosleep(100);
    }
    __syncthreads();
    __threadfence_system();
    const volatile uint32_t *vs = src;
    for (int i = threadIdx.x; i < nwords; i += blockDim.x) dst[i] = vs[i];
}
extern "C" void qw_ple_wait_copy(const uint32_t *flag_dev, uint32_t *dev_seq, const void *src_dev, void *dst,
                                 int nbytes, cudaStream_t st) {
    k_ple_wait_copy<<<1, 256, 0, st>>>(flag_dev, dev_seq, (const uint32_t *)src_dev, (uint32_t *)dst, nbytes / 4);
}
