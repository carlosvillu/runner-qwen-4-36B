#include "misc.cuh"
#include "gemv.cuh"

/* one warp per 32 outputs: computes h and (optionally) its q8 block */
__global__ void k_silu_mul(int n, const float *__restrict__ g, const float *__restrict__ u, int ld,
                           float *__restrict__ h, void *h_q8) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   /* n is a multiple of 32: whole warps exit together */
    float gv = g[(size_t)t * ld + i], uv = u[(size_t)t * ld + i];
    float v = gv / (1.0f + expf(-gv)) * uv;
    h[(size_t)t * n + i] = v;
    if (h_q8) {
        int8_t *qs = (int8_t *)h_q8 + (size_t)t * ((size_t)n + (size_t)n / 4);
        float2 *ds = (float2 *)(qs + n);
        rq_q8_quantize_warp32(v, qs + (i & ~31), ds + (i >> 5));
    }
}

__global__ void k_moe_combine(const float *__restrict__ moe, const float *__restrict__ sg,
                              const float *__restrict__ sh, float *__restrict__ o) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float gate = 1.0f / (1.0f + expf(-sg[t]));
    const size_t k = (size_t)t * 2048 + i;
    o[k] = moe[k] + gate * sh[k];
}

__global__ void k_add(int n, float *y, const float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

extern "C" int qw_silu_mul(int T, int n, const float *g, const float *u, int ld, float *h, void *h_q8,
                           cudaStream_t s) {
    if (n % 32) return -1;
    dim3 grid((n + 255) / 256, T);
    k_silu_mul<<<grid, 256, 0, s>>>(n, g, u, ld, h, h_q8);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int qw_moe_combine(int T, const float *moe, const float *sg, const float *sh, float *o,
                              cudaStream_t s) {
    dim3 grid(2048 / 256, T);
    k_moe_combine<<<grid, 256, 0, s>>>(moe, sg, sh, o);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int qw_add(int n, float *y, const float *x, cudaStream_t s) {
    k_add<<<(n + 255) / 256, 256, 0, s>>>(n, y, x);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* lm_head rows stored in draft order (perm[i] = token of row i): logits back to token order */
__global__ void k_unpermute(int n, int T, const float *__restrict__ x, const int32_t *__restrict__ perm,
                            float *__restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = perm[i];
    for (int t = 0; t < T; t++) y[(size_t)t * n + p] = x[(size_t)t * n + i];
}
extern "C" int qw_unpermute(int n, int T, const float *x, const int32_t *perm, float *y, cudaStream_t s) {
    k_unpermute<<<(n + 255) / 256, 256, 0, s>>>(n, T, x, perm, y);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}
__global__ void k_map_ids(int n, int32_t *ids, const int32_t *perm) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = perm[ids[i]];
}
extern "C" int qw_map_ids(int n, int32_t *ids, const int32_t *perm, cudaStream_t s) {
    k_map_ids<<<1, 32, 0, s>>>(n, ids, perm);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}
