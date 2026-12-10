/* ple_host.h — host side of the PLE hashed n-gram embedding (spec 05).
 * Computes the 16 table rows of every token (bit-exact hash), keeps the
 * 2-token n-gram context (state S7), prefetches and gathers the Q8_0 rows
 * from the mmap'ed PLE file. The device part (projections, gates, conv)
 * lives in src/gpu/core.cu. */
#ifndef PLE_HOST_H
#define PLE_HOST_H
#include <stdint.h>
#include "rq_file.h"
#include "model.h"

#define PLE_MAX_SHARDS 1024
#define PLE_ROW_BYTES  (QW_NGRAM_HEAD_DIM / QK8_0 * sizeof(block_q8_0)) /* 136 */

typedef struct {
    uint64_t mult[QW_NGRAM];             /* layer_multipliers                */
    uint64_t size[QW_NGRAM_HEADS];       /* per-head prime modulus           */
    uint64_t off[QW_NGRAM_HEADS];        /* per-head row offset              */
    uint64_t rows_per_shard;
    uint32_t n_shards;
    const uint8_t *shard[PLE_MAX_SHARDS];/* base of each shard (Q8_0 rows)   */
    int64_t  ctx[2];                     /* S7: [t-2, t-1] raw ids           */
} ple_host_t;

/* layer: decoder layer index holding the PLE (1 for the real model).
 * Returns 0 on success. */
int  ple_host_init(ple_host_t *p, const rq_file_t *core, const rq_file_t *ple, int layer);
void ple_host_reset(ple_host_t *p);
/* Computes rows for T tokens (rows[t*16 + h]) and advances the context. */
void ple_host_rows(ple_host_t *p, const int32_t *toks, int T, uint64_t *rows);
/* Asynchronous readahead of the pages holding these rows (MADV_WILLNEED). */
/* rows of the next token `tok` without advancing the context */
void ple_host_rows_peek(const ple_host_t *p, int32_t tok, uint64_t *rows);
void ple_host_prefetch(const ple_host_t *p, const uint64_t *rows, int n);
/* Copies n Q8_0 rows (PLE_ROW_BYTES each) into dst, in order. */
void ple_host_gather(const ple_host_t *p, const uint64_t *rows, int n, uint8_t *dst);
/* Same as gather but dequantizes to fp32 (n*128 floats) — tests/reference. */
void ple_host_gather_f32(const ple_host_t *p, const uint64_t *rows, int n, float *dst);

#endif
