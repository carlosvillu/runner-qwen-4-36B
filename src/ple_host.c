#define _GNU_SOURCE
#include "ple_host.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; u = s | (e << 23) | (m << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

int ple_host_init(ple_host_t *p, const rq_file_t *core, const rq_file_t *ple, int layer) {
    memset(p, 0, sizeof *p);
    char name[RQ_NAME_MAX];
    const char *pre = "model.language_model.layers";
    snprintf(name, sizeof name, "%s.%d.ple.ple_embedding.layer_multipliers", pre, layer);
    const rq_tensor_t *tm = rq_need(core, name, RQ_I64);
    snprintf(name, sizeof name, "%s.%d.ple.ple_embedding.ngram_heads_vocab_sizes", pre, layer);
    const rq_tensor_t *ts = rq_need(core, name, RQ_I64);
    snprintf(name, sizeof name, "%s.%d.ple.ple_embedding.ngram_heads_offsets", pre, layer);
    const rq_tensor_t *to = rq_need(core, name, RQ_I64);
    if (tm->shape[0] != QW_NGRAM || ts->shape[0] != QW_NGRAM_HEADS || to->shape[0] != QW_NGRAM_HEADS) {
        fprintf(stderr, "ple: unexpected buffer shapes\n"); return -1;
    }
    memcpy(p->mult, rq_data(core, tm), sizeof p->mult);
    memcpy(p->size, rq_data(core, ts), sizeof p->size);
    memcpy(p->off, rq_data(core, to), sizeof p->off);
    for (uint32_t i = 0; i < PLE_MAX_SHARDS; i++) {
        snprintf(name, sizeof name, "%s.%d.ple.ple_embedding.ngram_embedding.shard_%u.weight", pre, layer, i);
        const rq_tensor_t *t = rq_find(ple, name);
        if (!t) break;
        if (t->type != RQ_Q8_0 || t->ndim != 2 || t->shape[1] != QW_NGRAM_HEAD_DIM) {
            fprintf(stderr, "ple: bad shard %u\n", i); return -1;
        }
        if (i == 0) p->rows_per_shard = t->shape[0];
        else if (t->shape[0] != p->rows_per_shard) { fprintf(stderr, "ple: uneven shards\n"); return -1; }
        p->shard[i] = rq_data(ple, t);
        p->n_shards = i + 1;
    }
    if (!p->n_shards) { fprintf(stderr, "ple: no shards\n"); return -1; }
    uint64_t need = p->off[QW_NGRAM_HEADS - 1] + p->size[QW_NGRAM_HEADS - 1];
    if (need > p->rows_per_shard * p->n_shards) { fprintf(stderr, "ple: table too small\n"); return -1; }
    /* random access pattern: no readahead beyond what we ask for */
    for (uint32_t i = 0; i < p->n_shards; i++) {
        uintptr_t a = (uintptr_t)p->shard[i] & ~(uintptr_t)4095;
        size_t len = (uintptr_t)p->shard[i] + p->rows_per_shard * PLE_ROW_BYTES - a;
        madvise((void *)a, len, MADV_RANDOM);
    }
    ple_host_reset(p);
    return 0;
}

void ple_host_reset(ple_host_t *p) { p->ctx[0] = p->ctx[1] = QW_EOS_ID; }

void ple_host_rows(ple_host_t *p, const int32_t *toks, int T, uint64_t *rows) {
    for (int t = 0; t < T; t++) {
        uint64_t a = (uint64_t)p->ctx[1], b = (uint64_t)p->ctx[0];
        uint64_t s0 = (uint64_t)toks[t], s1 = a, s2 = (a == QW_EOS_ID) ? (uint64_t)QW_EOS_ID : b;
        uint64_t bi = (s0 * p->mult[0]) ^ (s1 * p->mult[1]);
        uint64_t tri = bi ^ (s2 * p->mult[2]);
        for (int h = 0; h < QW_NGRAM_HEADS; h++) {
            uint64_t key = h < QW_NGRAM_HEADS / 2 ? bi : tri;
            rows[(size_t)t * QW_NGRAM_HEADS + h] = key % p->size[h] + p->off[h];
        }
        p->ctx[0] = p->ctx[1];
        p->ctx[1] = toks[t];
    }
}

void ple_host_rows_peek(const ple_host_t *p, int32_t tok, uint64_t *rows) {
    const uint64_t a = (uint64_t)p->ctx[1], b = (uint64_t)p->ctx[0];
    const uint64_t s0 = (uint64_t)tok, s1 = a, s2 = (a == QW_EOS_ID) ? (uint64_t)QW_EOS_ID : b;
    const uint64_t bi = (s0 * p->mult[0]) ^ (s1 * p->mult[1]), tri = bi ^ (s2 * p->mult[2]);
    for (int h = 0; h < QW_NGRAM_HEADS; h++) rows[h] = (h < QW_NGRAM_HEADS / 2 ? bi : tri) % p->size[h] + p->off[h];
}

static inline const uint8_t *row_ptr(const ple_host_t *p, uint64_t r) {
    return p->shard[r / p->rows_per_shard] + (r % p->rows_per_shard) * PLE_ROW_BYTES;
}

void ple_host_prefetch(const ple_host_t *p, const uint64_t *rows, int n) {
    for (int i = 0; i < n; i++) {
        uintptr_t a = (uintptr_t)row_ptr(p, rows[i]);
        uintptr_t pg = a & ~(uintptr_t)4095, end = a + PLE_ROW_BYTES;
        madvise((void *)pg, end - pg, MADV_WILLNEED);
    }
}

void ple_host_gather(const ple_host_t *p, const uint64_t *rows, int n, uint8_t *dst) {
    for (int i = 0; i < n; i++) memcpy(dst + (size_t)i * PLE_ROW_BYTES, row_ptr(p, rows[i]), PLE_ROW_BYTES);
}

void ple_host_gather_f32(const ple_host_t *p, const uint64_t *rows, int n, float *dst) {
    for (int i = 0; i < n; i++) {
        const block_q8_0 *b = (const block_q8_0 *)row_ptr(p, rows[i]);
        for (int k = 0; k < QW_NGRAM_HEAD_DIM / QK8_0; k++) {
            float d = fp16_to_f32(b[k].d);
            for (int j = 0; j < QK8_0; j++) dst[(size_t)i * QW_NGRAM_HEAD_DIM + k * QK8_0 + j] = d * b[k].qs[j];
        }
    }
}
