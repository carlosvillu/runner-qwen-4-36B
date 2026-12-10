/* sample.h — token sampling shared by the CLI and the HTTP server (header-only). */
#ifndef QW4_SAMPLE_H
#define QW4_SAMPLE_H
#include "qw4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef CK
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#endif
/* ------------------------------------------------------------ sampling */
typedef struct { float temp, top_p, min_p; int top_k; uint64_t rng; } sampler;

static inline uint64_t rng_next(uint64_t *s) { /* xorshift64* */
    uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 0x2545F4914F6CDD1DULL;
}

static inline int32_t sample_l(qw_model *m, qw_state *s, sampler *sp, const float *logits) {
    int K = sp->top_k > 0 && sp->top_k <= 64 ? sp->top_k : 64;
    if (sp->temp <= 0.0f) K = 1;
    float val[64]; int32_t id[64];
    if (K == 1) {
        if (qw_argmax(logits, m->vocab, s->cand_id, s->topk_ws, s->st)) exit(1);
        CK(cudaMemcpyAsync(id, s->cand_id, 4, cudaMemcpyDeviceToHost, s->st));
        CK(cudaStreamSynchronize(s->st));
        return id[0];
    }
    if (qw_topk(logits, m->vocab, K, s->cand_val, s->cand_id, s->topk_ws, s->st)) exit(1);
    CK(cudaMemcpyAsync(val, s->cand_val, 4 * K, cudaMemcpyDeviceToHost, s->st));
    CK(cudaMemcpyAsync(id, s->cand_id, 4 * K, cudaMemcpyDeviceToHost, s->st));
    CK(cudaStreamSynchronize(s->st));
    double p[64], sum = 0;
    for (int i = 0; i < K; i++) { p[i] = exp((val[i] - val[0]) / sp->temp); sum += p[i]; }
    int n = K; double cum = 0;
    for (int i = 0; i < K; i++) {      /* top-p (sorted desc) + min-p */
        p[i] /= sum;
        if (sp->min_p > 0 && p[i] < sp->min_p * p[0]) { n = i; break; }
        cum += p[i];
        if (cum >= sp->top_p) { n = i + 1; break; }
    }
    if (n < 1) n = 1;
    double tot = 0; for (int i = 0; i < n; i++) tot += p[i];
    double r = (rng_next(&sp->rng) >> 11) * (1.0 / 9007199254740992.0) * tot;
    for (int i = 0; i < n; i++) { r -= p[i]; if (r <= 0) return id[i]; }
    return id[n - 1];
}

#endif
