/* core_qsa.cuh — internal interface between core_qsa.cu and core_fa.cu */
#ifndef QW_GPU_CORE_QSA_CUH
#define QW_GPU_CORE_QSA_CUH
#include "core.cuh"

/* q8 KV: 16 int8 (one uint4) * fp16 scale -> 16 fp16 (two uint4) */
static __device__ __forceinline__ void kv8_dq16(uint4 q, uint16_t sc, uint4 &lo, uint4 &hi) {
    const float s = __half2float(__ushort_as_half(sc));
    const int8_t *b = reinterpret_cast<const int8_t *>(&q);
    __half2 h[8];
#pragma unroll
    for (int j = 0; j < 8; j++) h[j] = __floats2half2_rn((float)b[2 * j] * s, (float)b[2 * j + 1] * s);
    lo = *reinterpret_cast<const uint4 *>(&h[0]);
    hi = *reinterpret_cast<const uint4 *>(&h[4]);
}
#define QSA_KCH 32      /* keys per flash-decoding split                     */
#define QSA_NSPLIT 65   /* ceil(2051 / 32): decode never sees more keys      */

struct QsaArgs {
    qw_qsa_weights w;
    qw_qsa_state st;
    const float *qg, *k, *v, *iqk;
    int ld;
    float *q32;        /* decode: q [16][256] fp32  */
    uint16_t *q16;     /* prefill: q [T][16][256] fp16 */
    float *qi;         /* [T][4][128] */
};

/* tensor-core causal attention for prefill rows t = 0..T-1 (pos P+t) over the
 * fp16 cache; rows with nc > 512 use the group bitmask mask[t][W].  Writes
 * og[t][4096] = softmax(qK^T/16) V * sigmoid(gate).                         */
int qw_fa_prefill_launch(qw_qsa_state st, int P, int T, const uint16_t *q16, const unsigned *mask, int W,
                         const float *qg, int ld, float *og, cudaStream_t s);
#endif
