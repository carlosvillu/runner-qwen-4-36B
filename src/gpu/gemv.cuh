/*
 * gemv.cuh — CUDA decode matvec kernels (sm_89, RTX 4060 Ti), C-callable.
 *
 * Weights are in the RQ layout (src/rq_format.h): row-major [rows, cols],
 * rows back to back, blocks along cols.  Supported weight types:
 *   RQ_Q8_0, RQ_Q4_K, RQ_Q5_K, RQ_Q6_K   x  int8 activations (dp4a, fp32 accumulate)
 *   RQ_BF16, RQ_F32                      x  fp32 activations (fp32 FMA)
 *
 * Requirements: cols % 64 == 0 (cols % 256 == 0 for K-quants), weight base
 * pointers 16-byte aligned (any cudaMalloc pointer / RQ_ALIGN offset is),
 * activation / output pointers 16-byte aligned.
 *
 * ---------------------------------------------------------------- Q8 vectors
 * A "q8 vector" of n elements (n % 32 == 0) is the quantized activation:
 *     int8_t qs[n];                   bytes [0, n)
 *     float2 ds[n / 32];              bytes [n, n + n/4)   (d, d * sum(qs_block))
 * x[i] ~= d[i/32] * qs[i].  This is q8_1-style, but d and the scaled sum are
 * kept in fp32 (not fp16): free here and it removes the fp16 rounding of the
 * scale and of the sum used by the K-quant min term.
 * T vectors are stored back to back: vector t starts at t * rq_q8_bytes(n).
 *
 * All launchers are asynchronous, use only the given stream, never allocate,
 * never synchronize, and use launch parameters that depend only on the shape:
 * they are CUDA-graph capturable.  Call rq_gemv_init() once (before any graph
 * capture) to raise the dynamic shared-memory limits.
 * Return value: 0 on success, -1 on bad arguments (nothing launched).
 */
#ifndef RQ_GPU_GEMV_CUH
#define RQ_GPU_GEMV_CUH

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RQ_GEMV_MAX_MATS 8    /* matrices per fused launch                 */
#define RQ_GEMV_MAX_T    32   /* tokens per batched launch (any T works,
                                 > 32 is just not tuned)                    */
#define RQ_MOE_TOPK      8
#define RQ_MOE_HIDDEN    2048
#define RQ_MOE_INTER     512

/* bytes of one q8 vector of n elements (= n + n/4) */
static inline size_t rq_q8_bytes(int n) { return (size_t)n + (size_t)n / 4; }

/* one-time setup (dynamic smem opt-in). Idempotent. Returns 0 / -1. */
int rq_gemv_init(void);
/* router logits, cols = 2048, T <= 4: out[t*ldo + r] = W[r] . x[t] (r < rows) and, with W2 (one more BF16
 * row), out2[t] = W2 . x[t] */
/* T <= 3 hyper-connection tail (rows: d [T][256], nx [T][8192], mix [T][2048]): q8(silu(d/4)) -> W_up (Q6_P rows permuted to 4j+s) -> mix = sum_s sigmoid(u)*nx / 4
 * (+ q8 of mix, + winj = 2*sigmoid(sum bpart / 4)); replaces hc_post_down + up GEMV + hc_mix */
int rq_hc_up_mix(int T, const void *W_perm, const float *d, const float *nx, const float *bpart, int npart,
                 float *mix, void *mix_q8, float *winj, cudaStream_t s);
/* prefill router (any T): tiled GEMM, same outputs as rq_router_bf16 */
int rq_router_bf16_gemm(const void *W, const void *W2, int rows, int T, const float *x, int ldx, float *out, int ldo,
                        float *out2, cudaStream_t s);
int rq_router_bf16(const void *W, const void *W2, int rows, int T, const float *x, int ldx, float *out, int ldo,
                   float *out2, cudaStream_t s);
/* Q6_P matrices in batched calls with T >= RQ_Q6_GEMM_MIN_T (default 24) are expanded (exactly) to Q8_0
 * in this workspace and run on the tensor-core GEMM; without a large enough workspace they use the dp4a
 * GEMV.  One workspace: batched Q6_P calls at large T must not run concurrently on two streams. */
void rq_gemv_set_q6_ws(void *ws, size_t bytes);
size_t rq_q6p_expanded_bytes(int rows, int cols);

/* x[T][ldx] fp32 -> T q8 vectors of n elements at xq (stride rq_q8_bytes(n)). */
int rq_quantize_q8(const float *x, int ldx, int n, int T, void *xq, cudaStream_t s);

/* y[rows] = W x.  x: fp32 [cols] (BF16/F32 weights) or q8 vector (others);
 * pass both if you have them, the unused one may be NULL.                 */
int rq_gemv(int type, const void *W, int rows, int cols,
            const float *x, const void *xq, float *y, cudaStream_t s);

/* Batched (prefill, T small): y[t*ldy + r] = sum_c W[r][c] x_t[c]
 * x_t = x + t*ldx (fp32) or q8 vector t of xq. Weights are read once.    */
int rq_gemv_batched(int type, const void *W, int rows, int cols, int T,
                    const float *x, int ldx, const void *xq,
                    float *y, int ldy, cudaStream_t s);

/* Fused launch: several matrices that share the input vector(s).        */
typedef struct {
    const void *W;     /* weights, type `type`, [rows, cols]                 */
    float      *y;     /* output; token t at y + t*ldy                       */
    int         type;  /* enum rq_type                                        */
    int         rows;
    int         ldy;   /* only used by the batched variant (0 -> rows)       */
} rq_gemv_mat;

int rq_gemv_multi(const rq_gemv_mat *mats, int n_mats, int cols,
                  const float *x, const void *xq, cudaStream_t s);
int rq_gemv_multi_batched(const rq_gemv_mat *mats, int n_mats, int cols, int T,
                          const float *x, int ldx, const void *xq, cudaStream_t s);

/* ---------------------------------------------------------------- router
 * logits = Wg x (BF16 [n_experts, cols], fp32 x, fp32 accumulate)
 * l = bf16(logits); p = softmax_fp32(l); top-8 by (p desc, index asc);
 * w = bf16(p_sel / sum_sel p)  (norm_topk_prob = true; the bf16 rounding
 * matches the reference, the returned floats are exact bf16 values).
 * ids/w are written sorted by descending p (ties: lower index first, as
 * CUDA torch.topk; CPU torch.topk differs on ties, see docs/spec/04-moe.md).
 * Two kernels (BF16 GEMV, then a 1-CTA softmax/top-8).
 *   logits_ws: device float[n_experts] scratch (left holding the fp32
 *              logits, before the bf16 rounding).
 *   counter:   unused (may be NULL); kept for API stability.
 * n_experts in [8, 1024].                                                  */
int rq_router(const void *Wg, int n_experts, int cols, const float *x,
              float *logits_ws, unsigned *counter, int *ids, float *w,
              cudaStream_t s);
/* top-k only, for T tokens of logits [T][n_experts] (prefill: use
 * rq_gemv_batched(RQ_BF16, ...) for the logits).  ids/w: [T][8].          */
int rq_router_topk(const float *logits, int T, int n_experts,
                   int *ids, float *w, cudaStream_t s);

/* ---------------------------------------------------------------- MoE decode
 * table: device array [n_layers * n_experts]; entry (layer, e) has the device
 * pointers of the expert's gate_up (Q4_K [1024, 2048], rows 0..511 = gate,
 * 512..1023 = up) and down (Q5_K [2048, 512]); gate_up == NULL means the
 * expert is not on the GPU (it is skipped here, its slot contributes 0).
 * ids/w: device int[8] / float[8] (from rq_router).  xq: q8 vector of x
 * (2048).  Computes, for every GPU-resident selected expert s,
 *   y_s = W_down (silu(gate x) * (up x)),  and
 *   out = sum_{s=0..7, fixed order} w_s * y_s   (accumulate=0: out = ...,
 *                                                accumulate=1: out += ...)
 * Deterministic (no atomics).  Two kernels.  ws: device scratch of
 * rq_moe_ws_bytes() bytes.                                                 */
typedef struct {
    const void *gate_up;
    const void *down;
} rq_expert_ptrs;

size_t rq_moe_ws_bytes(void);
int rq_moe_decode(const rq_expert_ptrs *table, int layer, int n_experts,
                  const int *ids, const float *w, const void *xq,
                  float *out, int accumulate, void *ws, cudaStream_t s);
/* T <= 4 tokens at once (ids/w [T][8], xq T q8 vectors, out [T][2048] overwritten): bit-identical
 * to rq_moe_decode per token, each distinct expert read once.  ws: rq_moe_multi_ws_bytes(T). */
size_t rq_moe_multi_ws_bytes(int T);
int rq_moe_decode_multi(const rq_expert_ptrs *table, int layer, int n_experts, int T, const int *ids,
                        const float *w, const void *xq, float *out, void *ws, cudaStream_t s);

#ifdef __cplusplus
}
#endif

/* ------------------------------------------------ device helper (CUDA only)
 * Quantize one block of 32 values held one per lane of a full warp:
 * writes qs[lane] and, from lane 0, ds = (d, d*sum(q)).  For kernels that
 * want to emit q8 vectors directly (e.g. a norm kernel).                   */
#ifdef __CUDACC__
static __device__ __forceinline__ void rq_q8_quantize_warp32(float v, int8_t *qs, float2 *ds) {
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a / 127.0f;
    const int q = a > 0.0f ? __float2int_rn(v / d) : 0;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    qs[threadIdx.x & 31] = (int8_t)q;
    if ((threadIdx.x & 31) == 0) *ds = make_float2(d, d * (float)sum);
}
#endif

#endif /* RQ_GPU_GEMV_CUH */
