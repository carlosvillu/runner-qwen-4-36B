/*
 * core.cuh — CUDA core kernels of the Qwen4-35B-A3B forward pass: every piece
 * of device work that is NOT a matrix-vector product (those live in gemv.cuh).
 * C-callable (extern "C"), sm_89, CUDA runtime only.
 *
 * Conventions
 *  - All activations are fp32, row-major [T][n] (T tokens).  The residual
 *    stream h is fp32 [T][8192] = 4 streams x 2048 (stream s = cols 2048s..).
 *  - KV cache and indexer keys are fp16 (stored as uint16_t here so the
 *    header is plain C).  DeltaNet / PLE states are fp32.
 *  - Small weights (norms, conv kernels, A_log, dt_bias, block_inject) are
 *    the F32 tensors of the RQ file, used as stored:
 *      hc_norm/q_norm/k_norm/indexer norms/PLE norms: RMSNorm with (1 + w)
 *      linear_attn.norm: gated RMSNorm with w (NOT 1 + w)
 *      conv1d.weight [C,1,4] -> float[C][4]
 *  - "q8 vector" outputs (xq / *_q8 arguments) use the gemv.cuh activation
 *    format (int8 qs[n] then float2 ds[n/32]; vector t at t*qw_q8_bytes(n)),
 *    so a kernel that produces a GEMV input can emit it directly.  Every
 *    q8 output pointer may be NULL.
 *  - Decode launchers read the position P (= tokens already processed =
 *    position of the token being decoded) from device memory (d_pos), so a
 *    single captured CUDA graph serves every decode step; advance it with
 *    qw_pos_advance() at the end of the step.  Prefill launchers take P and
 *    T on the host (they size their grids with them).
 *  - All launchers are asynchronous, stream-ordered, never allocate, never
 *    synchronize: CUDA-graph capturable.  Scratch memory is passed in (ws)
 *    and sized by the matching *_ws_bytes() function.  Return 0 on success,
 *    -1 on bad arguments or launch error.
 *  - Call qw_core_init() once before any capture (raises smem limits).
 *
 * Typical decode layer (h fp32 [8192]):
 *   qw_hc_norm(h, o_prev, winj_prev, hc_w, Winj, nx, nx_q8, bpart)  inject+GRMS
 *   rq_gemv(Q8_0 Wdown, nx_q8) -> d[256]
 *   qw_hc_post_down(d -> a, a_q8)                                    silu(d/4)
 *   rq_gemv(Q8_0 Wup, a_q8) -> u[8192]
 *   qw_hc_mix(u, nx, bpart -> mix, mix_q8, winj)                    mean_s sig(u)*Nx
 *   block GEMVs(mix) -> qw_dn_decode / qw_qsa_decode -> o, o_q8 -> GEMV out
 *   (the next qw_hc_norm injects o with winj)
 */
#ifndef QW_GPU_CORE_CUH
#define QW_GPU_CORE_CUH

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline size_t qw_q8_bytes(int n) { return (size_t)n + (size_t)n / 4; }

int qw_core_init(void);

/* *d_pos += T  (one thread; call at the end of each forward) */
int qw_pos_advance(int32_t *d_pos, int T, cudaStream_t s);

/* ======================================================== embedding
 * h[t][2048s + j] = dequant(table[ids[t]])[j] for s = 0..3 (tile).
 * table: Q8_0 [vocab][2048] (64 blocks of 34 B per row); may be a mapped
 * host pointer.  d_ids: device int32[T].                                   */
int qw_embed_q8_0(const void *table, const int32_t *d_ids, int T, float *h, cudaStream_t s);

/* ======================================================== hyper-connections
 * qw_hc_norm: optional inject, then grouped RMSNorm (1+w) and optional
 * block_inject partial dots.  Per token t:
 *   if o:    h[t][2048s+j] += winj[t][s] * o[t][j]        (h updated in place)
 *   nx[t][c] = h[t][c] * rsqrt(mean_{stream(c)} h^2 + 1e-6) * (1 + hc_w[c])
 *   if Winj: b_part[t][s][k] = sum_{c in stream s} nx[t][c] * Winj[k][c]
 *            (Winj = block_inject_weight F32 [4][8192]; b = sum_s b_part)
 * nx_q8: optional q8 vectors of nx (n = 8192).                            */
int qw_hc_norm(int T, float *h, const float *o, const float *winj,
               const float *hc_w, const float *Winj,
               float *nx, void *nx_q8, float *b_part, cudaStream_t s);
/* a[t][r] = silu(d[t][r] / 4), r < 256;  a_q8 optional (n = 256).  a may
 * alias d.                                                                 */
int qw_hc_post_down(int T, const float *d, float *a, void *a_q8, cudaStream_t s);
/* mix[t][j] = (sum_s sigmoid(u[t][2048s+j]) * nx[t][2048s+j]) / 4
 * if winj:  b[k] = sum_{i<n_part} b_part[t][i][k];  winj[t][k] = 2*sigmoid(b[k]/4)
 * (n_part = 4 with qw_hc_norm partials; 1 if b came from a GEMV [T][4]).   */
int qw_hc_mix(int T, const float *u, const float *nx, const float *b_part, int n_part,
              float *mix, void *mix_q8, float *winj, cudaStream_t s);
/* same with u rows permuted to (position, stream) order: u[t][4j+s] (see rq_hc_up_mix) */
int qw_hc_norm_r(int T, float *h, const float *o, const float *winj, const float *hc_w,
                 const float *Winj, void *nx_q8, float *rs, float *b_part, cudaStream_t s);
int qw_hc_mix_r(int T, int perm, const float *u, const float *h, const float *hc_w, const float *rs,
                const float *b_part, int n_part, float *mix, void *mix_q8, float *winj, cudaStream_t s);
int qw_hc_mix_perm(int T, const float *u, const float *nx, const float *b_part, int n_part,
                   float *mix, void *mix_q8, float *winj, cudaStream_t s);
/* h[t][2048s+j] += winj[t][s] * o[t][j]  (stand-alone inject) */
int qw_hc_inject(int T, float *h, const float *o, const float *winj, cudaStream_t s);

/* ======================================================== Gated DeltaNet
 * Inputs are the GEMV outputs of in_proj_qkv [8192], in_proj_z [4096],
 * in_proj_a [32], in_proj_b [32]; for prefill, row t of each is at
 * ptr + t*ld (one ld for all four, e.g. a fused [qkv|z|a|b] GEMV output).
 * State (zero it at sequence start):
 *   conv: fp32 [8192][4], raw pre-conv qkv of positions P-4..P-1 (col 3 newest)
 *   S:    fp32 [32][128 dk][128 dv]
 * Output: out[t][4096] = gated RMSNorm(o; w) * sigmoid(z)  (input of out_proj). */
typedef struct {
    const float *conv_w;   /* [8192][4] */
    const float *A_log;    /* [32] */
    const float *dt_bias;  /* [32] */
    const float *norm_w;   /* [128] */
} qw_dn_weights;
typedef struct {
    float *conv;           /* [8192][4] */
    float *S;              /* [32][128][128] */
} qw_dn_state;

int qw_dn_decode(qw_dn_weights w, qw_dn_state st,
                 const float *qkv, const float *z, const float *a, const float *b,
                 float *out, void *out_q8, cudaStream_t s);
size_t qw_dn_prefill_ws_bytes(int T);
int qw_dn_prefill(qw_dn_weights w, qw_dn_state st, int T,
                  const float *qkv, const float *z, const float *a, const float *b, int ld,
                  float *out, void *out_q8, void *ws, cudaStream_t s);
/* Same as qw_dn_prefill, and also writes the state after tokens 0..t_mid
 * (S_mid [32][128][128], conv_mid [8192][4]) for speculative rollback.
 * Restore with cudaMemcpyAsync(st.S <- S_mid, st.conv <- conv_mid).       */
int qw_dn_prefill_snap(qw_dn_weights w, qw_dn_state st, int T,
                       const float *qkv, const float *z, const float *a, const float *b, int ld,
                       float *out, void *out_q8, void *ws, float *S_mid, float *conv_mid, int t_mid,
                       cudaStream_t s);
/* Two snapshots (after tokens t_mid and t_mid2, distinct; either pair may be NULL). */
int qw_dn_prefill_snap2(qw_dn_weights w, qw_dn_state st, int T,
                        const float *qkv, const float *z, const float *a, const float *b, int ld,
                        float *out, void *out_q8, void *ws, float *S_mid, float *conv_mid, int t_mid,
                        float *S_mid2, float *conv_mid2, int t_mid2, cudaStream_t s);
/* tuning/benchmark hook: dk split of the prefill scan (1, 2 or 4; default 4) */
void qw_dn_set_split(int split);

/* ======================================================== QSA attention
 * Inputs (GEMV outputs; prefill rows at ptr + t*ld):
 *   qg  [8192] q_proj (per head h: [256 query | 256 gate] at 512h)
 *   k   [512]  k_proj, v [512] v_proj, iqk [640] index_qk_proj
 * State per layer (no need to zero; only written entries are read):
 *   k, v : fp16 [2][max_ctx][256]   (k post-norm post-RoPE, v raw)
 *   ik   : fp16 [max_ctx/4][128]    pooled indexer keys of complete groups
 *   tail : fp32 [4][128]            raw indexer keys, slot p%4
 * Output: og[t][4096] = attention(q) * sigmoid(gate)   (input of o_proj).
 * Selection: dense causal while nc = (p+1)/4 <= 512, else top-512 groups by
 * sum_e relu(qi_e . ik_g)/sqrt(128) (ties -> lower group) + tail 4nc..p.    */
typedef struct {
    const float *q_norm, *k_norm;     /* [256] */
    const float *iq_norm, *ik_norm;   /* [128] indexer q_layernorm / k_layernorm */
} qw_qsa_weights;
typedef struct {
    uint16_t *k, *v, *ik;
    float *tail;
    int max_ctx;                      /* multiple of 4 */
    /* int8 KV (q8, blocks of 32 along the head dim): when ks != NULL, k and v hold int8 [2][max_ctx][256]
     * and ks / vs the fp16 block scales [2][max_ctx][8]. NULL: fp16 KV. */
    uint16_t *ks, *vs;
    /* RoPE positions (images use 3D M-RoPE positions, text after an image is shifted):
     *  rdelta: device int32[1], rope position = slot - *rdelta for text rows and decode (NULL = 0).
     *  rpos3:  prefill only, NULL = text: device int32 [rows][3] (t, h, w) positions of the slots
     *          rpos_p0 .. P+T-1, rpos_p0 = P & ~3 (row P0 gives the pooled key of a group started before P). */
    const int32_t *rdelta;
    const int32_t *rpos3;
    int rpos_p0;
} qw_qsa_state;

size_t qw_qsa_decode_ws_bytes(int max_ctx);
int qw_qsa_decode(qw_qsa_weights w, qw_qsa_state st, const int32_t *d_pos,
                  const float *qg, const float *k, const float *v, const float *iqk,
                  float *og, void *og_q8, void *ws, cudaStream_t s);
/* minimum prefill workspace; more workspace = fewer score passes when the
 * sparse regime is reached (scores need rows*ceil((P+T)/4)*4 bytes).       */
size_t qw_qsa_prefill_ws_bytes(int P, int T);
int qw_qsa_prefill(qw_qsa_weights w, qw_qsa_state st, int P, int T,
                   const float *qg, const float *k, const float *v, const float *iqk, int ld,
                   float *og, void *og_q8, void *ws, size_t ws_bytes, cudaStream_t s);

/* ======================================================== PLE (layer 1)
 * rows_q8: Q8_0 table rows [T][16][128] (16 rows of 4 blocks per token, as
 * gathered by the host; may be mapped host memory).  E[t][2048] fp32.      */
int qw_ple_dequant(int T, const void *rows_q8, float *E, void *E_q8, cudaStream_t s);
/* key[t][8192] = E@key_proj^T, value[t][2048] = E@value_proj^T (GEMVs).
 * Optional inject of the previous block first (o_prev/winj_prev, as in
 * qw_hc_norm), then  h += gv + silu(conv(gvn))  (spec 05 §5-6).
 * ring: fp32 [9][8192]: gvn of position q is stored in slot q % 9; zero it
 * at sequence start.                                                        */
typedef struct {
    const float *norm_key, *norm_query, *norm_conv;   /* [8192] */
    const float *conv_w;                              /* [8192][4] */
} qw_ple_weights;
int qw_ple_decode(qw_ple_weights w, float *ring, const int32_t *d_pos,
                  const float *key, const float *value, float *h,
                  const float *o_prev, const float *winj_prev, cudaStream_t s);
size_t qw_ple_prefill_ws_bytes(int T);
int qw_ple_prefill(qw_ple_weights w, float *ring, int P, int T,
                   const float *key, const float *value, float *h,
                   const float *o_prev, const float *winj_prev, void *ws, cudaStream_t s);

/* ======================================================== sampling helpers
 * Top-K (K <= 64) of logits[n]: vals/ids sorted by value desc, ties -> lower
 * index.  argmax: lowest index of the maximum.                             */
size_t qw_topk_ws_bytes(int n);
int qw_topk(const float *logits, int n, int K, float *vals, int32_t *ids, void *ws, cudaStream_t s);
int qw_argmax(const float *logits, int n, int32_t *id, void *ws, cudaStream_t s);
/* argmax and its softmax probability (prob = 1 / sum_i exp(x_i - max)); ws as qw_topk */
int qw_argmax_prob(const float *logits, int n, int32_t *id, float *prob, void *ws, cudaStream_t s);

#ifdef __cplusplus
}
#endif
#endif /* QW_GPU_CORE_CUH */
