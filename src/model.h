/*
 * model.h — Qwen4-35B-A3B (text) constants. Everything that is a per-head /
 * per-row dimension is a compile-time constant so kernels can be fully
 * specialised. A few counts (layers, experts, vocab, PLE table rows) are
 * read from the RQ file at load time so that a tiny random-weight test model
 * with the same per-head geometry can be run against the PyTorch reference.
 */
#ifndef QW_MODEL_H
#define QW_MODEL_H

/* residual / hyper-connections */
#define QW_HIDDEN        2048
#define QW_HC            4                       /* hyper-connection branches */
#define QW_HC_HIDDEN     (QW_HC * QW_HIDDEN)     /* 8192 residual width       */
#define QW_HC_RANK       256
#define QW_RMS_EPS       1e-6f

/* Gated DeltaNet (linear_attention) */
#define QW_LA_QK_HEADS   16
#define QW_LA_V_HEADS    32
#define QW_LA_HEAD_DIM   128
#define QW_LA_KEY_DIM    (QW_LA_QK_HEADS * QW_LA_HEAD_DIM)   /* 2048 */
#define QW_LA_VAL_DIM    (QW_LA_V_HEADS * QW_LA_HEAD_DIM)    /* 4096 */
#define QW_LA_CONV_DIM   (2 * QW_LA_KEY_DIM + QW_LA_VAL_DIM) /* 8192 */
#define QW_LA_CONV_K     4

/* Qwen Sparse Attention (full_attention) */
#define QW_ATT_Q_HEADS   16
#define QW_ATT_KV_HEADS  2
#define QW_ATT_HEAD_DIM  256
#define QW_ROPE_DIM      64                      /* partial_rotary 0.25       */
#define QW_ROPE_THETA    10000000.0
#define QW_IDX_Q_HEADS   4
#define QW_IDX_HEAD_DIM  128
#define QW_IDX_RATIO     4                       /* tokens per compressed key */
#define QW_IDX_BUDGET    2048                    /* tokens                    */

/* MoE */
#define QW_MOE_TOPK      8
#define QW_MOE_INTER     512
#define QW_SHARED_INTER  512

/* PLE (n-gram embedding), single PLE layer */
#define QW_NGRAM         3
#define QW_NGRAM_HEADS   16                      /* (ngram-1) * heads_per_ngram */
#define QW_NGRAM_HEAD_DIM 128
#define QW_PLE_DIM       2048
#define QW_PLE_CONV_K    4
#define QW_PLE_CONV_DIL  3

/* special tokens */
#define QW_EOS_ID        248044

#endif
