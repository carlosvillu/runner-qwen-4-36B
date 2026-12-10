/*
 * rq_format.h — on-disk format of the Qwen4-35B-A3B runner ("RQ" files).
 *
 * Two files are produced by tools/convert:
 *   models/qwen4-core.rq  : every text-model tensor except the PLE n-gram table
 *   models/qwen4-ple.rq   : the 128 PLE n-gram embedding shards (Q8_0), in
 *                           natural numeric order: table entry i is
 *                           "...ngram_embedding.shard_<i>.weight"
 *
 * Layout of an RQ file:
 *   [rq_header_t]                       at offset 0
 *   [rq_tensor_t x n_tensors]           at offset sizeof(rq_header_t)
 *   tensor data, each tensor starting at a multiple of RQ_ALIGN.
 * All integers are little endian. Shapes are given HF/PyTorch style:
 * shape[0] is the outermost (slowest) dim, shape[ndim-1] the innermost
 * (contiguous, reduction dim of a Linear weight [out, in]).
 * Quantized types are quantized along the innermost dim in blocks; a row of
 * `in` elements occupies (in / BLOCK_ELEMS) * BLOCK_BYTES bytes and rows are
 * stored back to back (expert tensors [E, out, in] = E*out rows).
 *
 * Block layouts are bit-compatible with the classic ggml K-quant layouts
 * (a well understood, kernel-friendly design); all code here is our own.
 */
#ifndef RQ_FORMAT_H
#define RQ_FORMAT_H

#include <stdint.h>

#define RQ_MAGIC   0x52345751u /* "QW4R" */
#define RQ_VERSION 1u
#define RQ_ALIGN   4096u
#define RQ_NAME_MAX 120   /* 120+4+4+32+8+8 = 176-byte entries */

enum rq_type {
    RQ_F32  = 0,
    RQ_F16  = 1,
    RQ_BF16 = 2,
    RQ_Q8_0 = 8,
    RQ_Q4_K = 12,
    RQ_Q5_K = 13,
    RQ_Q6_K = 14,
    RQ_I64  = 27,
    RQ_Q6_P = 40,   /* runner-specific: 6-bit symmetric, 2 x 32-weight blocks per 64 (block_q6_p) */
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint32_t reserved0;
    uint64_t data_start;   /* offset of first tensor data (aligned)         */
    uint64_t file_size;    /* total size, for sanity checks                  */
    uint8_t  pad[96];
} rq_header_t;             /* 128 bytes */

typedef struct {
    char     name[RQ_NAME_MAX];   /* HF tensor name, NUL terminated          */
    uint32_t type;                /* enum rq_type                            */
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t offset;              /* absolute file offset of the data        */
    uint64_t nbytes;
} rq_tensor_t;                    /* 176 bytes */

/* ------------------------------------------------------------------ blocks */
#define QK8_0 32
typedef struct {
    uint16_t d;            /* fp16 scale                                     */
    int8_t   qs[QK8_0];    /* x = d * q                                      */
} block_q8_0;              /* 34 bytes, 8.5 bpw */

#define QK_K 256
#define K_SCALE_SIZE 12

/* Q4_K: 8 sub-blocks of 32, 6-bit scale+min per sub-block.
 * x = d*sc[j]*q - dmin*m[j],  q in [0,15]                                    */
typedef struct {
    uint16_t d;                    /* fp16 super-scale for scales            */
    uint16_t dmin;                 /* fp16 super-scale for mins              */
    uint8_t  scales[K_SCALE_SIZE]; /* 8 x (6-bit scale, 6-bit min) packed    */
    uint8_t  qs[QK_K / 2];         /* 4-bit quants                           */
} block_q4_K;                      /* 144 bytes, 4.5 bpw */

/* Q5_K: as Q4_K plus one high bit per weight, q in [0,31]                   */
typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];         /* high bits                              */
    uint8_t  qs[QK_K / 2];         /* low 4 bits                             */
} block_q5_K;                      /* 176 bytes, 5.5 bpw */

/* Q6_K: 16 sub-blocks of 16, int8 scales. x = d*sc[j]*(q-32), q in [0,63]   */
typedef struct {
    uint8_t  ql[QK_K / 2];         /* low 4 bits                             */
    uint8_t  qh[QK_K / 4];         /* high 2 bits                            */
    int8_t   scales[QK_K / 16];
    uint16_t d;
} block_q6_K;                      /* 210 bytes, 6.5625 bpw */

/* 64 weights in two 32-blocks: w[k] = d[k/32] * (q[k] - 32), q 6-bit unsigned.
 * ql[k]   (k < 32): low nibble = low 4 bits of q[k], high nibble = low 4 bits of q[k+32]
 * qh[k]   (k < 16): bits 2j..2j+1 = high 2 bits of q[k + 16j], j = 0..3
 * 52 bytes, 6.5 bpw, 4-byte aligned. (Dense projections; requantized from Q8_0 by tools/requant6.) */
#define QK6_P 64
typedef struct {
    uint16_t d[2];         /* fp16 scales of the two 32-blocks               */
    uint8_t  ql[32];
    uint8_t  qh[16];
} block_q6_p;

#ifdef __cplusplus
#define RQ_STATIC_ASSERT static_assert
#else
#define RQ_STATIC_ASSERT _Static_assert
#endif
RQ_STATIC_ASSERT(sizeof(rq_header_t) == 128, "header size");
RQ_STATIC_ASSERT(sizeof(rq_tensor_t) == 176, "tensor entry size");
RQ_STATIC_ASSERT(sizeof(block_q8_0) == 34, "q8_0 size");
RQ_STATIC_ASSERT(sizeof(block_q4_K) == 144, "q4_K size");
RQ_STATIC_ASSERT(sizeof(block_q5_K) == 176, "q5_K size");
RQ_STATIC_ASSERT(sizeof(block_q6_K) == 210, "q6_K size");
RQ_STATIC_ASSERT(sizeof(block_q6_p) == 52, "q6_p size");

static inline uint64_t rq_type_block_elems(uint32_t t) {
    switch (t) {
    case RQ_Q8_0: return QK8_0;
    case RQ_Q4_K: case RQ_Q5_K: case RQ_Q6_K: return QK_K;
    case RQ_Q6_P: return QK6_P;
    default: return 1;
    }
}
static inline uint64_t rq_type_block_bytes(uint32_t t) {
    switch (t) {
    case RQ_F32: return 4;
    case RQ_F16: case RQ_BF16: return 2;
    case RQ_I64: return 8;
    case RQ_Q8_0: return sizeof(block_q8_0);
    case RQ_Q4_K: return sizeof(block_q4_K);
    case RQ_Q5_K: return sizeof(block_q5_K);
    case RQ_Q6_K: return sizeof(block_q6_K);
    case RQ_Q6_P: return sizeof(block_q6_p);
    default: return 0;
    }
}

/*
 * Quantization policy (decided for THIS machine: 16 GiB VRAM / 32 GB RAM /
 * NVMe; see docs/QUANT.md for the reasoning):
 *   *.mlp.experts.gate_up_proj          -> Q4_K   (routed experts, 21.5B)
 *   *.mlp.experts.down_proj             -> Q5_K   (routed experts, 10.7B)
 *   lm_head.weight                      -> Q6_K
 *   *.embed_tokens.weight               -> Q8_0   (host RAM, row lookup)
 *   *.ngram_embedding.shard_*           -> Q8_0   (PLE file, mmap/NVMe)
 *   *.mlp.gate.weight (router)          -> BF16   (exact; routing sensitive)
 *   other 2-D weights, inner%32==0,
 *     numel >= 65536                    -> Q8_0   (attention, DeltaNet, HC,
 *                                                  shared expert, PLE projs)
 *   (the Q8_0 dense projections are then requantized by tools/requant6 to Q6_P in
 *    models/qwen4-dense6.rq, loaded in their place: decode is DRAM bound and 6-bit
 *    dense weights measured at the noise level, KL decode 3.5e-5 vs 1.5e-5)
 *   int64 buffers                       -> I64
 *   everything else (norms, conv, A_log, dt_bias, small mats) -> F32
 *   model.visual.*                      -> skipped (text-only runner)
 */

#endif /* RQ_FORMAT_H */
