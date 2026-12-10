/*
 * moe_prefill.cuh — grouped routed-MoE for prefill (sm_89, RTX 4060 Ti),
 * C-callable.
 *
 * For T tokens with routing ids/w [T][8] (from rq_router_topk) and the q8
 * vectors of their inputs (T vectors of 2048, stride rq_q8_bytes(2048)):
 *
 *   out[t] = sum_{k=0..7, fixed order} w[t][k] * y_{ids[t][k]}(x_t)
 *   y_e(x) = W_down (silu(gate x) * (up x))
 *
 * with exactly the semantics (and, by construction, the same fp32 results)
 * of calling rq_moe_decode(table, layer, n_experts, ids + 8t, w + 8t,
 * xq_t, out + 2048t, 0, ...) for every token t: experts whose table entry
 * has gate_up == NULL or down == NULL (CPU resident) contribute 0.  The
 * gate/up dot products, silu*up and its q8 quantization reproduce the decode
 * kernels' arithmetic and summation order exactly; the down projection and the
 * slot sum too (same per-item fp32 expression, same reduction trees).
 *
 * Instead of re-reading 8 experts per token, the (token, slot) assignments
 * are grouped by expert on the GPU and every GPU-resident expert's weights are
 * read once per 16 assigned tokens (int8 tensor-core mma on the unpacked
 * Q4_K / Q5_K nibbles).
 *
 * Four kernel launches, launch parameters depend only on (T, n_experts);
 * asynchronous, allocation-free, sync-free: CUDA-graph capturable.  No float
 * atomics: deterministic.  No init call needed (all shared memory <= 48 KB).
 * The workspace contents are undefined after the call (its big per-slot
 * buffer is discarded from L2 without write-back once consumed).
 *
 * Measured (RTX 4060 Ti, 256 experts, ~70% resident, uniform routing):
 * T=512 1.29 ms vs 21.5 ms for the per-token rq_moe_decode loop (~253 GB/s
 * effective on the distinct experts touched); T=32 0.75 vs 1.33 ms; T=8 0.29
 * vs 0.32 ms; T=1 0.044 vs 0.02 ms -> use rq_moe_decode for T < ~8.
 *
 *   table:  device rq_expert_ptrs [n_layers * n_experts] (see gemv.cuh)
 *   ids, w: device int / float [T][8]
 *   xq:     T q8 vectors of 2048 elements, 16-byte aligned
 *   out:    device float [T][2048] (overwritten, accumulate = 0 semantics)
 *   ws:     device scratch of at least rq_moe_prefill_ws_bytes(T) bytes
 *           (256-byte aligned, e.g. straight from cudaMalloc)
 * Limits: 1 <= T <= 8191, 8 <= n_experts <= 1024.
 * Return value: 0 on success, -1 on bad arguments (nothing launched).
 */
#ifndef RQ_GPU_MOE_PREFILL_CUH
#define RQ_GPU_MOE_PREFILL_CUH

#include <stddef.h>
#include <cuda_runtime_api.h>

#include "gemv.cuh"   /* rq_expert_ptrs, RQ_MOE_* */

#ifdef __cplusplus
extern "C" {
#endif

#define RQ_MOE_PREFILL_MAX_T       8191
#define RQ_MOE_PREFILL_MAX_EXPERTS 1024

size_t rq_moe_prefill_ws_bytes(int T_max);

int rq_moe_prefill(const rq_expert_ptrs *table, int layer, int n_experts, int T,
                   const int *ids, const float *w, const void *xq, float *out,
                   void *ws, cudaStream_t s);

#ifdef __cplusplus
}
#endif

#endif /* RQ_GPU_MOE_PREFILL_CUH */
