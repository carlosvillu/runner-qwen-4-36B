/*
 * gemm.cuh — int8 tensor-core GEMM for the dense prefill projections
 * (sm_89, RTX 4060 Ti), C-callable.
 *
 *   y[t*ldy + r] = sum_c W[r][c] * x_t[c]     r < rows, t < T
 *
 * W: Q8_0 [rows, cols] in the RQ layout (src/rq_format.h), x_t: q8 vector t of
 * xq (layout and stride rq_q8_bytes(cols) as in gemv.cuh).  Same math as the
 * dp4a path of rq_gemv_batched: exact int32 dot per 32-block, then the block
 * scales applied in fp32 and summed in fp32 (only the summation order and the
 * order of the two scale multiplies differ -> fp32 rounding level).
 *
 * Requirements: cols % 256 == 0, W 16-byte aligned, xq 16-byte aligned,
 * T >= 1, rows >= 1 (any rows / T: tails are guarded).
 * Launchers are asynchronous, allocation-free, sync-free and their launch
 * parameters depend only on the shapes: CUDA-graph capturable (call
 * rq_gemm_init() once before the first capture; rq_gemv_init() does it).
 * Results are deterministic (bitwise reproducible run to run).
 * Small launches (less than one wave of CTAs) use split-K with a static
 * device workspace: do not run two GEMM launches concurrently on different
 * streams.
 * Return value: 0 on success, -1 on bad arguments (nothing launched).
 */
#ifndef RQ_GPU_GEMM_CUH
#define RQ_GPU_GEMM_CUH

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#include "gemv.cuh"   /* rq_gemv_mat, RQ_GEMV_MAX_MATS, rq_q8_bytes */

#ifdef __cplusplus
extern "C" {
#endif

/* one-time setup (dynamic smem opt-in). Idempotent. Returns 0 / -1. */
int rq_gemm_init(void);

int rq_gemm_q8_0(const void *W, int rows, int cols, int T, const void *xq,
                 float *y, int ldy, cudaStream_t s);

/* Several Q8_0 matrices sharing the same input (one launch).  mats[d].type
 * must be RQ_Q8_0; mats[d].ldy == 0 means rows.  n_mats <= RQ_GEMV_MAX_MATS. */
int rq_gemm_q8_0_multi(const rq_gemv_mat *mats, int n_mats, int cols, int T,
                       const void *xq, cudaStream_t s);

/* bench / test knobs: force the tile configuration 0 (64x32), 1 (128x64),
 * 2 (128x128) (-1 = automatic, default; env RQ_GEMM_CFG) and the split-K
 * factor (0 = automatic, default; env RQ_GEMM_SPLIT) of every launch.      */
void rq_gemm_force_cfg(int cfg);
void rq_gemm_force_split(int splits);

/* rq_gemv_batched / rq_gemv_multi_batched route their RQ_Q8_0 matrices to
 * the GEMM when T >= this threshold (and cols % 256 == 0).  Default
 * RQ_GEMM_MIN_T_DEFAULT, env RQ_GEMM_MIN_T read by rq_gemv_init(); set a huge
 * value to force the dp4a path (tests).  Defined in gemv.cu.               */
#define RQ_GEMM_MIN_T_DEFAULT 6    /* bench_gpu_gemm "thr": GEMM >= dp4a from T = 6 */
/* largest weight matrix (rows * row bytes) and activation block (T * q8
 * stride) in bytes: the kernel keeps 32-bit source offsets.  Larger
 * operands are rejected (-1) by the GEMM and stay on dp4a in the dispatch. */
#define RQ_GEMM_MAX_OFFSET ((size_t)0xFFFFFF00u)
void rq_gemv_set_gemm_min_t(int t);
int  rq_gemv_get_gemm_min_t(void);

#ifdef __cplusplus
}
#endif

#endif /* RQ_GPU_GEMM_CUH */
