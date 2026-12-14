/*
 * vision.cuh — kernels of the Qwen4 vision tower (ViT, 27 blocks of width 1152, 16 heads of 72,
 * 2D axial RoPE, 2x2 patch merger -> 2048).  bf16 weights and activations into tensor-core GEMMs
 * (mma.sync m16n8k16, fp32 accumulate); residual stream fp32.  C-callable, sm_89.
 * Patches are in spatial-merge-block order (4 consecutive patches = one 2x2 merge block), as the
 * Qwen2-VL image processor emits them.
 */
#ifndef QW_GPU_VISION_CUH
#define QW_GPU_VISION_CUH
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>
#ifdef __cplusplus
extern "C" {
#endif

#define QW_VIS_D 1152
#define QW_VIS_HEADS 16
#define QW_VIS_HD 72
#define QW_VIS_FF 4304
#define QW_VIS_OUT 2048
#define QW_VIS_PATCH_IN 768     /* 3 x 16 x 16 (the two identical temporal frames are folded) */

enum { QW_VIS_EPI_F32 = 0, QW_VIS_EPI_BF16 = 1, QW_VIS_EPI_RESID = 2 };
enum { QW_VIS_ACT_NONE = 0, QW_VIS_ACT_GELU_TANH = 1, QW_VIS_ACT_GELU_ERF = 2 };

/* C[M][N] = act(A[M][K] . W[N][K]^T + bias[N]) (bf16 A, W, bias; fp32 accumulate).
 * epi F32: out_f32 = v;  BF16: out_bf16 = v;  RESID: out_f32 += v.  K % 8 == 0, N % 2 == 0. */
int qw_vis_gemm(int M, int N, int K, const uint16_t *A, const uint16_t *W, const uint16_t *bias,
                int act, int epi, float *out_f32, uint16_t *out_bf16, cudaStream_t s);
/* y[n][:] = bf16(LayerNorm(x[n][:]) * w + b), D = 1152, eps 1e-6 */
int qw_vis_layernorm(int N, const float *x, const uint16_t *w, const uint16_t *b, uint16_t *y, cudaStream_t s);
/* patch embedding (fp32): x[n][o] = bias[o] + sum_i px[n][i] * Wf[o][i], i < 768.
 * px: fp32 [N][768] = the t = 0 half (c, py, px) of a processor patch row; Wf: fp32 [1152][768] (t folded) */
int qw_vis_patch_embed(int N, const float *px, const float *Wf, const float *bias, float *x, cudaStream_t s);
/* x[n][c] += sum_k w[n][k] * pe[idx[n][k]][c], k < 4 (bilinear resampled learned position table, bf16) */
int qw_vis_pos_add(int N, const int32_t *idx, const float *w, const uint16_t *pe, float *x, cudaStream_t s);
/* in-place 2D RoPE on q and k, bf16 [N][16][72]; pos: int32 [N][2] (h, w) */
int qw_vis_rope(int N, uint16_t *q, uint16_t *k, const int32_t *pos, cudaStream_t s);
/* full (non-causal) attention of one image: out[n][h*72 + d]; q, k, v bf16 [N][16][72] */
int qw_vis_attention(int N, const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *out, cudaStream_t s);
/* LLM input: h[rows[i]][2048 s + j] = emb[i][j], s < 4 (image token rows; emb may be mapped host memory) */
int qw_vis_embed_rows(int n, const int32_t *rows, const float *emb, float *h, cudaStream_t s);

#ifdef __cplusplus
}
#endif
#endif
