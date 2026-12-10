/*
 * hostsync.cuh — zero-copy GPU<->CPU handshake used to run CPU-resident MoE
 * experts in the middle of a captured CUDA graph without any stream sync.
 *
 * Shared block lives in pinned, mapped host memory (cudaHostAllocMapped).
 * Per MoE layer of a decode step:
 *   GPU  qw_moe_post   : picks the selected experts that are NOT resident on
 *                        the GPU (dev table `gpu_resident[layer*n_exp + e]`),
 *                        writes {layer, n, ids, weights, x[2048]} into the
 *                        shared block, fences (system scope), then publishes
 *                        req_seq = ++(*dev_seq).
 *   CPU  (host thread) : spins on req_seq, computes sum_k w_k*expert_k(x)
 *                        into out[2048], then publishes resp_seq = req_seq.
 *   GPU  qw_moe_wait_add: spins until resp_seq == *dev_seq, then
 *                        y[i] += out[i]   (skipped when n == 0, no wait).
 * dev_seq lives in device memory so a replayed graph keeps counting.
 */
#ifndef QW_HOSTSYNC_CUH
#define QW_HOSTSYNC_CUH
#include <stdint.h>
#include <cuda_runtime.h>
#include "../model.h"

#define QW_MOE_SYNC_TMAX 3            /* tokens per request (speculative verify) */
typedef struct {
    volatile uint32_t req_seq;      /* written by GPU                         */
    uint32_t pad0[15];              /* own cache line                         */
    volatile uint32_t resp_seq;     /* written by CPU                         */
    uint32_t pad1[15];
    int32_t  layer;
    int32_t  T;                     /* tokens in this request (1..TMAX)       */
    int32_t  n[QW_MOE_SYNC_TMAX];   /* CPU experts per token                  */
    int32_t  ids[QW_MOE_SYNC_TMAX][QW_MOE_TOPK];
    float    w[QW_MOE_SYNC_TMAX][QW_MOE_TOPK];
    int32_t  ntot;                  /* sum of n[]                             */
    int32_t  pad2[3];               /* x 16-byte aligned                      */
    float    x[QW_MOE_SYNC_TMAX][QW_HIDDEN] __attribute__((aligned(16)));   /* MoE inputs, fp32 */
    float    out[QW_MOE_SYNC_TMAX][QW_HIDDEN];  /* CPU results                */
} qw_moe_shared_t;

#ifdef __cplusplus
extern "C" {
#endif
/* topk_ids/topk_w: device [8]; x: device [2048]; gpu_resident: device u8
 * [n_layers*n_exp]; sh: DEVICE pointer of the mapped shared block. */
void qw_moe_post(const int32_t *topk_ids, const float *topk_w, const float *x,
                 const uint8_t *gpu_resident, int layer, int n_exp,
                 qw_moe_shared_t *sh, uint32_t *dev_seq, cudaStream_t st);
/* y: device [2048] accumulated in place */
void qw_moe_wait_add(float *y, qw_moe_shared_t *sh, const uint32_t *dev_seq, cudaStream_t st);
/* T-token variants (T <= QW_MOE_SYNC_TMAX): topk ids/w [T][8], x/y [T][2048] */
void qw_moe_post_T(const int32_t *topk_ids, const float *topk_w, const float *x, int T,
                   const uint8_t *gpu_resident, int layer, int n_exp,
                   qw_moe_shared_t *sh, uint32_t *dev_seq, cudaStream_t st);
void qw_moe_wait_add_T(float *y, int T, qw_moe_shared_t *sh, const uint32_t *dev_seq, cudaStream_t st);
/* waits for *flag (mapped host u32) == ++*dev_seq, then copies nbytes (multiple of 4) of mapped src to dst */
void qw_ple_wait_copy(const uint32_t *flag_dev, uint32_t *dev_seq, const void *src_dev, void *dst, int nbytes,
                      cudaStream_t st);
#ifdef __cplusplus
}
#endif
#endif
