/*
 * requant6.c — writes models/qwen4-dense6.rq: every dense Q8_0 projection of
 * qwen4-core.rq requantized to RQ_Q6_P (6-bit symmetric, fp16 scale per 32
 * weights, 6.5 bpw).  Decode reads every dense weight once per token and is
 * DRAM bound; 6-bit dense weights cut those bytes by 24% at the noise level
 * of the fp32 golden (KL decode 3.5e-5 vs 1.5e-5 for Q8_0).  The runner loads
 * these tensors in place of the Q8_0 ones when the file exists.
 *
 * Source values are the Q8_0 dequantized weights (the BF16 checkpoint is not
 * kept on disk; Q8_0 error is ~16x smaller in variance than the 6-bit one).
 * Per 32-block the scale minimises the squared error over a candidate set
 * around amax/31 and amax/32 (both signs of the extreme level).
 *
 * usage: requant6 models/qwen4-core.rq models/qwen4-dense6.rq
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../src/rq_file.h"

static float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, f = h & 1023, u;
    if (e == 0) { float v = ldexpf((float)f, -24); return s ? -v : v; }
    if (e == 31) u = s | 0x7f800000 | (f << 13); else u = s | ((e + 112) << 23) | (f << 13);
    float r; memcpy(&r, &u, 4); return r;
}
/* fp32 -> fp16, round to nearest even, including subnormals (no inf/nan inputs) */
static uint16_t f2h(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000;
    const float a = fabsf(v);
    if (a >= 65504.f) return (uint16_t)(s | 0x7bff);
    if (a < 6.103515625e-05f) {            /* subnormal: multiple of 2^-24 */
        const float q = rintf(a * 16777216.f);
        return (uint16_t)(s | (uint32_t)q);
    }
    const int e = (int)((u >> 23) & 255) - 112;
    const uint32_t f = u & 0x7fffff;
    uint32_t r = ((uint32_t)e << 10) | (f >> 13);
    const uint32_t rem = f & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
    return (uint16_t)(s | r);
}

/* quantize 32 values: returns fp16 scale, q[] in [-32, 31] */
static uint16_t quant32(const float *x, int8_t *q) {
    float am = 0, vm = 0;
    for (int k = 0; k < 32; k++) if (fabsf(x[k]) > am) { am = fabsf(x[k]); vm = x[k]; }
    if (am == 0) { memset(q, 0, 32); return 0; }
    float best = INFINITY; uint16_t bd = 0;
    for (int sg = 0; sg < 2; sg++) {
        /* sg 0: extreme value on level +31 (or -31); sg 1: extreme on level -32 (only for negative vm) */
        const float base = sg ? (vm < 0 ? -vm / 32.f : 0.f) : am / 31.f;
        if (base == 0) continue;
        for (int c = -16; c <= 16; c++) {
            const uint16_t dh = f2h(base * (1.f + 0.0125f * c));
            const float d = h2f(dh);
            if (!(d > 0)) continue;
            float e = 0;
            for (int k = 0; k < 32; k++) {
                int v = (int)lrintf(x[k] / d); v = v < -32 ? -32 : v > 31 ? 31 : v;
                const float t = x[k] - d * v; e += t * t;
            }
            if (e < best) { best = e; bd = dh; }
        }
    }
    const float d = h2f(bd);
    for (int k = 0; k < 32; k++) {
        int v = (int)lrintf(x[k] / d); v = v < -32 ? -32 : v > 31 ? 31 : v;
        q[k] = (int8_t)v;
    }
    return bd;
}

/* two Q8_0 blocks (64 weights) -> one block_q6_p */
static void requant64(const block_q8_0 *in, block_q6_p *out) {
    float x[64]; int8_t q[64];
    for (int b = 0; b < 2; b++) {
        const float d = h2f(in[b].d);
        for (int k = 0; k < 32; k++) x[32 * b + k] = d * in[b].qs[k];
        out->d[b] = quant32(x + 32 * b, q + 32 * b);
    }
    uint8_t u[64];
    for (int k = 0; k < 64; k++) u[k] = (uint8_t)(q[k] + 32);
    for (int k = 0; k < 32; k++) out->ql[k] = (uint8_t)((u[k] & 15) | ((u[k + 32] & 15) << 4));
    for (int k = 0; k < 16; k++)
        out->qh[k] = (uint8_t)((u[k] >> 4) | ((u[k + 16] >> 4) << 2) | ((u[k + 32] >> 4) << 4) | ((u[k + 48] >> 4) << 6));
}

typedef struct { const block_q8_0 *in; block_q6_p *out; size_t n; } job_t;
static void *run(void *a) {
    job_t *j = a;
    for (size_t i = 0; i < j->n; i++) requant64(j->in + 2 * i, j->out + i);
    return NULL;
}

static int selected(const rq_tensor_t *t) {
    if (t->type != RQ_Q8_0 || t->ndim != 2 || t->shape[1] % 64) return 0;
    return !strstr(t->name, "embed_tokens") && !strstr(t->name, "ngram_embedding");
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s core.rq out.rq\n", argv[0]); return 2; }
    rq_file_t f;
    if (rq_open(&f, argv[1])) return 1;
    uint32_t n = 0;
    for (uint32_t i = 0; i < f.n; i++) n += selected(&f.t[i]);
    rq_tensor_t *tab = calloc(n, sizeof *tab);
    uint64_t off = (sizeof(rq_header_t) + (uint64_t)n * sizeof(rq_tensor_t) + RQ_ALIGN - 1) / RQ_ALIGN * RQ_ALIGN;
    const uint64_t data_start = off;
    uint32_t k = 0;
    for (uint32_t i = 0; i < f.n; i++) {
        if (!selected(&f.t[i])) continue;
        tab[k] = f.t[i];
        tab[k].type = RQ_Q6_P;
        tab[k].nbytes = f.t[i].shape[0] * (f.t[i].shape[1] / 64) * sizeof(block_q6_p);
        tab[k].offset = off;
        off = (off + tab[k].nbytes + RQ_ALIGN - 1) / RQ_ALIGN * RQ_ALIGN;
        k++;
    }
    rq_header_t h;
    memset(&h, 0, sizeof h);
    h.magic = RQ_MAGIC; h.version = RQ_VERSION; h.n_tensors = n; h.data_start = data_start; h.file_size = off;
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", argv[2]);
    FILE *o = fopen(tmp, "wb");
    if (!o) { perror(tmp); return 1; }
    fwrite(&h, sizeof h, 1, o);
    fwrite(tab, sizeof *tab, n, o);
    uint64_t in_b = 0, out_b = 0;
    enum { NT = 12 };
    for (uint32_t i = 0; i < n; i++) {
        const rq_tensor_t *src = rq_find(&f, tab[i].name);
        const size_t nb = tab[i].nbytes / sizeof(block_q6_p);
        block_q6_p *buf = malloc(tab[i].nbytes);
        const block_q8_0 *in = rq_data(&f, src);
        pthread_t th[NT]; job_t jb[NT];
        const size_t per = (nb + NT - 1) / NT;
        for (int t = 0; t < NT; t++) {
            const size_t a = (size_t)t * per < nb ? (size_t)t * per : nb, e = a + per < nb ? a + per : nb;
            jb[t] = (job_t){in + 2 * a, buf + a, e - a};
            pthread_create(&th[t], NULL, run, &jb[t]);
        }
        for (int t = 0; t < NT; t++) pthread_join(th[t], NULL);
        if (fseeko(o, (off_t)tab[i].offset, SEEK_SET) || fwrite(buf, 1, tab[i].nbytes, o) != tab[i].nbytes) {
            perror("write"); return 1;
        }
        free(buf);
        in_b += src->nbytes; out_b += tab[i].nbytes;
    }
    /* pad to file_size (extends only: the last tensor may end exactly there) */
    if (fflush(o) || ftruncate(fileno(o), (off_t)off)) { perror("pad"); return 1; }
    if (fclose(o)) { perror("close"); return 1; }
    if (rename(tmp, argv[2])) { perror("rename"); return 1; }
    fprintf(stderr, "requant6: %u tensors, %.3f GB Q8_0 -> %.3f GB Q6_P, file %.3f GB\n", n, in_b / 1e9, out_b / 1e9,
            off / 1e9);
    rq_close(&f);
    return 0;
}
