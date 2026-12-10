/* misc.cuh — small glue kernels of the runner (shared expert / MoE combine). */
#ifndef QW_GPU_MISC_CUH
#define QW_GPU_MISC_CUH
#include <stdint.h>
#include <cuda_runtime_api.h>
#ifdef __cplusplus
extern "C" {
#endif
/* h[t][i] = silu(g[t*ld+i]) * u[t*ld+i], i < n; optional q8 output (gemv format) */
int qw_silu_mul(int T, int n, const float *g, const float *u, int ld, float *h, void *h_q8, cudaStream_t s);
/* o[t][i] = moe[t][i] + sigmoid(sg[t]) * sh[t][i], i < 2048 */
int qw_moe_combine(int T, const float *moe, const float *sg, const float *sh, float *o, cudaStream_t s);
/* y[i] += x[i], i < n */
int qw_add(int n, float *y, const float *x, cudaStream_t s);
/* y[t][perm[i]] = x[t][i], i < n, t < T (lm_head rows stored in draft order) */
int qw_unpermute(int n, int T, const float *x, const int32_t *perm, float *y, cudaStream_t s);
/* ids[i] = perm[ids[i]], i < n <= 32 */
int qw_map_ids(int n, int32_t *ids, const int32_t *perm, cudaStream_t s);
#ifdef __cplusplus
}
#endif
#endif
