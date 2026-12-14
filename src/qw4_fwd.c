/*
 * qw4_fwd.c — state allocation, decode (one CUDA graph per token, CPU experts
 * served through the zero-copy handshake while the graph runs) and chunked
 * prefill (batched kernels, MoE split GPU/CPU).
 */
#define _GNU_SOURCE
#include "qw4.h"
#define QW_EXPERT_GU_BYTES ((size_t)2 * QW_MOE_INTER * (QW_HIDDEN / QK_K) * sizeof(block_q4_K))
#define QW_EXPERT_BYTES (QW_EXPERT_GU_BYTES + (size_t)QW_HIDDEN * (QW_MOE_INTER / QK_K) * sizeof(block_q5_K))
#include "gpu/misc.cuh"
#include "gpu/vision.cuh"
#include "vision.h"
#include "cpu_moe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#include <sys/stat.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define KC(x) do { if ((x) != 0) { fprintf(stderr, "kernel launch failed %s:%d: %s (%s)\n", __FILE__, __LINE__, #x, \
    cudaGetErrorString(cudaGetLastError())); exit(1); } } while (0)

int qw_debug_dump = 0;
const char *qw_debug_dir = NULL;
int qw_debug_last = 64;

/* fused projection layouts (floats per token) */
#define DN_LD   (QW_LA_CONV_DIM + QW_LA_VAL_DIM + 2 * QW_LA_V_HEADS)      /* 12352 */
#define QSA_LD  (2 * QW_ATT_Q_HEADS * QW_ATT_HEAD_DIM + 2 * QW_ATT_KV_HEADS * QW_ATT_HEAD_DIM + \
                 (QW_IDX_Q_HEADS + 1) * QW_IDX_HEAD_DIM)                   /* 9856 */
#define PROJ_LD DN_LD
#define SH_LD   (2 * QW_SHARED_INTER)                                     /* 1024 */

static void *dalloc(size_t n) { void *p; CK(cudaMalloc(&p, n ? n : 16)); CK(cudaMemset(p, 0, n ? n : 16)); return p; }
static void *halloc_mapped(size_t n, void **dev) {
    void *p; CK(cudaHostAlloc(&p, n, cudaHostAllocMapped)); memset(p, 0, n);
    CK(cudaHostGetDevicePointer(dev, p, 0)); return p;
}
static size_t q8b(int n) { return rq_q8_bytes(n); }

static float *g_router_logits; static unsigned *g_router_counter;

/* KV cache of one attention layer: fp16 [2][max_ctx][256], or int8 + fp16 scales per 32-block */
static void qsa_alloc_kv(qw_state *s, qw_qsa_state *q) {
    const size_t n = (size_t)QW_ATT_KV_HEADS * s->max_ctx * QW_ATT_HEAD_DIM;
    if (s->kv_q8) {
        q->k = dalloc(n); q->v = dalloc(n);
        q->ks = dalloc(n / 32 * 2); q->vs = dalloc(n / 32 * 2);
    } else {
        q->k = dalloc(n * 2); q->v = dalloc(n * 2);
        q->ks = q->vs = NULL;
    }
}

int qw_state_init(qw_model *m, qw_state *s, const qw_opts *o) {
    memset(s, 0, sizeof *s);
    s->max_ctx = (o->max_ctx + 3) & ~3;
    s->kv_q8 = o->kv_q8;
    CK(cudaStreamCreateWithFlags(&s->st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&s->ev_done, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&s->st2, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&s->ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s->ev_join, cudaEventDisableTiming));

    s->d_pos = dalloc(4);
    s->d_rdelta = dalloc(4); s->rdelta = 0; s->mm_tail_slot = -1;
    for (int l = 0; l < m->n_layers; l++) {
        if (!m->L[l].is_attn) {
            s->dn[l].conv = dalloc(sizeof(float) * QW_LA_CONV_DIM * 4);
            s->dn[l].S = dalloc(sizeof(float) * QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM);
        } else {
            qsa_alloc_kv(s, &s->qsa[l]);
            s->qsa[l].ik = dalloc((size_t)(s->max_ctx / 4) * QW_IDX_HEAD_DIM * 2);
            s->qsa[l].tail = dalloc(sizeof(float) * 4 * QW_IDX_HEAD_DIM);
            s->qsa[l].max_ctx = s->max_ctx;
            s->qsa[l].rdelta = s->d_rdelta;
        }
    }
    s->ple_ring = dalloc(sizeof(float) * 9 * QW_HC_HIDDEN);
    /* decode activations */
    s->h = dalloc(4 * QW_HC_HIDDEN); s->o = dalloc(4 * QW_HIDDEN); s->winj = dalloc(4 * 4);
    s->nx = dalloc(4 * QW_HC_HIDDEN); s->nx_q8 = dalloc(q8b(QW_HC_HIDDEN)); s->bpart = dalloc(4 * 16);
    s->d = dalloc(4 * QW_HC_RANK); s->a_q8 = dalloc(q8b(QW_HC_RANK)); s->u = dalloc(4 * QW_HC_HIDDEN);
    s->mix = dalloc(4 * QW_HIDDEN); s->mix_q8 = dalloc(q8b(QW_HIDDEN));
    s->proj = dalloc(4 * PROJ_LD); s->blk = dalloc(4 * QW_LA_VAL_DIM); s->blk_q8 = dalloc(q8b(QW_LA_VAL_DIM));
    s->moe = dalloc(4 * QW_HIDDEN); s->sh_g = dalloc(4 * SH_LD); s->sh_h = dalloc(4 * QW_SHARED_INTER);
    s->sh_q8 = dalloc(q8b(QW_SHARED_INTER)); s->sh_o = dalloc(4 * QW_HIDDEN); s->sg = dalloc(4 * 4);
    s->topk_ids = dalloc(4 * 8 * m->n_layers); s->topk_w = dalloc(4 * 8 * m->n_layers);
    s->logits = dalloc(4 * (size_t)m->vocab);
    if (m->draft_perm) s->lm_tmp = dalloc(4 * (size_t)QW_MOE_SYNC_TMAX * m->vocab);
    s->E = dalloc(4 * QW_PLE_DIM); s->E_q8 = dalloc(q8b(QW_PLE_DIM)); s->ple_kv = dalloc(4 * (QW_HC_HIDDEN + QW_HIDDEN));
    if (qw_dense_type == RQ_Q6_P && getenv("RQ_Q6_EXPAND")) {   /* old path only: Q6_P -> Q8_0 expansion (the GEMM reads Q6_P directly) */
        const size_t wb = rq_q6p_expanded_bytes(12352 + 256 * 4, QW_HIDDEN);
        s->q6_ws = dalloc(wb);
        rq_gemv_set_q6_ws(s->q6_ws, wb);
    }
    s->ple_prefetch = !getenv("QW_NO_PLE_PREFETCH");
    s->ple_async = !getenv("QW_NO_PLE_ASYNC");
    { void *fp; s->ple_flag = halloc_mapped(64, &fp); s->ple_flag_dev = fp; }
    s->d_ple_seq = dalloc(4);
    s->ple_dbuf = dalloc((size_t)QW_MOE_SYNC_TMAX * QW_NGRAM_HEADS * PLE_ROW_BYTES);
    s->moe_ws = dalloc(rq_moe_multi_ws_bytes(4) > rq_moe_ws_bytes() ? rq_moe_multi_ws_bytes(4) : rq_moe_ws_bytes());
    s->qsa_ws = dalloc(qw_qsa_decode_ws_bytes(s->max_ctx));
    s->topk_ws = dalloc(qw_topk_ws_bytes(m->vocab));
    s->cand_val = dalloc(4 * 64); s->cand_id = dalloc(4 * 64);
    g_router_logits = dalloc(4 * (size_t)m->n_experts * 1024);
    g_router_counter = dalloc(4);
    /* host<->device shared */
    s->pf_max = getenv("QW_PF_MAX") ? atoi(getenv("QW_PF_MAX")) : 1024;   /* 1024: +7-14% prefill on long prompts vs 512 */
    if (s->pf_max < 64 || s->pf_max > 4096) s->pf_max = 1024;
    void *dp;
    s->tok_host = halloc_mapped(4 * (size_t)s->pf_max, &dp); s->d_tok = dp;
    s->ple_rows_host = halloc_mapped((size_t)s->pf_max * QW_NGRAM_HEADS * PLE_ROW_BYTES, &dp); s->ple_rows_dev = dp;
    s->pf_rpos = dalloc(12 * ((size_t)s->pf_max + 4));
    s->mm_emb_host = halloc_mapped(4 * (size_t)s->pf_max * QW_HIDDEN, &dp); s->mm_emb_dev = dp;
    s->mm_rows_host = halloc_mapped(4 * (size_t)s->pf_max, &dp); s->mm_rows_dev = dp;
    s->sh_host = halloc_mapped(sizeof(qw_moe_shared_t), &dp); s->sh_dev = dp;
    s->d_seq = dalloc(4);
    /* prefill scratch */
    int T = s->pf_max;
    s->pf_h = dalloc(4 * (size_t)T * QW_HC_HIDDEN); s->pf_o = dalloc(4 * (size_t)T * QW_HIDDEN);
    s->pf_winj = dalloc(4 * (size_t)T * 4); s->pf_nx = dalloc(4 * (size_t)T * QW_HC_HIDDEN);
    s->pf_nx_q8 = dalloc(q8b(QW_HC_HIDDEN) * T); s->pf_bpart = dalloc(4 * (size_t)T * 16);
    s->pf_d = dalloc(4 * (size_t)T * QW_HC_RANK); s->pf_a_q8 = dalloc(q8b(QW_HC_RANK) * T);
    s->pf_u = dalloc(4 * (size_t)T * QW_HC_HIDDEN); s->pf_mix = dalloc(4 * (size_t)T * QW_HIDDEN);
    s->pf_mix_q8 = dalloc(q8b(QW_HIDDEN) * T); s->pf_proj = dalloc(4 * (size_t)T * PROJ_LD);
    s->pf_blk = dalloc(4 * (size_t)T * QW_LA_VAL_DIM); s->pf_blk_q8 = dalloc(q8b(QW_LA_VAL_DIM) * T);
    s->pf_E = dalloc(4 * (size_t)T * QW_PLE_DIM); s->pf_E_q8 = dalloc(q8b(QW_PLE_DIM) * T);
    s->pf_ple_kv = dalloc(4 * (size_t)T * (QW_HC_HIDDEN + QW_HIDDEN));
    s->pf_topk_ids = dalloc(4 * (size_t)T * 8); s->pf_topk_w = dalloc(4 * (size_t)T * 8);
    s->pf_rlogits = dalloc(4 * (size_t)T * m->n_experts);
    s->pf_moe = dalloc(4 * (size_t)T * QW_HIDDEN); s->pf_sh_h = dalloc(4 * (size_t)T * SH_LD);
    s->pf_sh_q8 = dalloc(q8b(QW_SHARED_INTER) * T); s->pf_sh_o = dalloc(4 * (size_t)T * QW_HIDDEN);
    s->pf_sg = dalloc(4 * (size_t)T);
    size_t ws = qw_dn_prefill_ws_bytes(T);
    size_t w2 = qw_qsa_prefill_ws_bytes(s->max_ctx, T); if (w2 > ws) ws = w2;
    w2 = qw_ple_prefill_ws_bytes(T); if (w2 > ws) ws = w2;
    s->pf_ws = dalloc(ws); s->pf_ws_bytes = ws;
    s->pf_moe_ws = dalloc(rq_moe_prefill_ws_bytes(T));
    s->moe_pf_min_t = getenv("QW_MOE_PF_MIN_T") ? atoi(getenv("QW_MOE_PF_MIN_T")) : 8;
    s->pf_split_min = getenv("QW_PF_SPLIT_MIN") ? atoi(getenv("QW_PF_SPLIT_MIN")) : 64;   /* 0 disables: huge */
    if (s->pf_split_min <= 0) s->pf_split_min = 1 << 30;
    CK(cudaMallocHost((void **)&s->pf_topk_ids_h, 4 * (size_t)T * 8));
    CK(cudaMallocHost((void **)&s->pf_topk_w_h, 4 * (size_t)T * 8));
    CK(cudaMallocHost((void **)&s->pf_mix_h, 4 * (size_t)T * QW_HIDDEN));
    CK(cudaMallocHost((void **)&s->pf_moe_h, 4 * (size_t)T * QW_HIDDEN));
    s->exp_count = calloc((size_t)m->n_moe_layers * m->n_experts, sizeof(uint64_t));
    if (cpu_moe_init(o->cpu_threads > 0 ? o->cpu_threads : 8)) { fprintf(stderr, "cpu_moe_init failed\n"); return -1; }
    cpu_moe_reserve_batch(T, T * 8);
    s->xs_k = getenv("QW_XS_K") ? atoi(getenv("QW_XS_K")) : 24;
    s->xs_min = getenv("QW_XS_MIN") ? atoi(getenv("QW_XS_MIN")) : 24;
    s->xs_tmax = T / 2;
    if (!getenv("QW_NO_XS") && s->xs_k > 0) {
        CK(cudaStreamCreateWithFlags(&s->sx, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) {
            s->xs_buf[i] = dalloc((size_t)s->xs_k * QW_EXPERT_BYTES);
            s->xs_tab_d[i] = dalloc(sizeof(rq_expert_ptrs) * m->n_experts);
            s->xs_tab_h[i] = calloc(m->n_experts, sizeof(rq_expert_ptrs));
            s->xs_out[i] = dalloc(4 * (size_t)s->xs_tmax * QW_HIDDEN);
            s->xs_sel[i] = calloc(m->n_experts, 1);
        }
        /* the main MoE call never runs with more than T/2 rows when streamed experts exist (the parts of a
         * split chunk; xs_launch needs T <= xs_tmax), so it only uses the first ws(T/2) bytes of pf_moe_ws:
         * the streamed experts get the rest instead of their own workspace */
        const size_t off = (rq_moe_prefill_ws_bytes(s->xs_tmax) + 255) & ~(size_t)255;
        if (rq_moe_prefill_ws_bytes(T) >= off + rq_moe_prefill_ws_bytes(s->xs_tmax)) s->xs_ws = (uint8_t *)s->pf_moe_ws + off;
        else s->xs_ws = dalloc(rq_moe_prefill_ws_bytes(s->xs_tmax));
        s->xs_on = 1;
    }
    CK(cudaDeviceSynchronize());
    return 0;
}

void qw_reset(qw_model *m, qw_state *s) {
    CK(cudaStreamSynchronize(s->st));
    CK(cudaMemsetAsync(s->d_pos, 0, 4, s->st));
    for (int l = 0; l < m->n_layers; l++)
        if (!m->L[l].is_attn) {
            CK(cudaMemsetAsync(s->dn[l].conv, 0, sizeof(float) * QW_LA_CONV_DIM * 4, s->st));
            CK(cudaMemsetAsync(s->dn[l].S, 0, sizeof(float) * QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM, s->st));
        } else {
            CK(cudaMemsetAsync(s->qsa[l].tail, 0, sizeof(float) * 4 * QW_IDX_HEAD_DIM, s->st));
        }
    CK(cudaMemsetAsync(s->ple_ring, 0, sizeof(float) * 9 * QW_HC_HIDDEN, s->st));
    CK(cudaMemsetAsync(s->d_rdelta, 0, 4, s->st));
    CK(cudaStreamSynchronize(s->st));
    if (m->ple_layer >= 0) ple_host_reset(&m->ple);
    s->n_past = 0;
    s->rdelta = 0; s->mm_tail_slot = -1;
    if (s->spec) {
        CK(cudaMemsetAsync(s->d_mpos, 0, 4, s->st));
        CK(cudaMemsetAsync(s->mtp_qsa.tail, 0, sizeof(float) * 4 * QW_IDX_HEAD_DIM, s->st));
        CK(cudaStreamSynchronize(s->st));
        s->n_mtp = 0; s->mtp_pending = 0;
    }
}

/* ------------------------------------------------------------ debug dumps */
/* golden-compatible dump: <dir>/<name>@<pos0>x<rows>.bin, rows of w floats (stride ld) */
static void dumpt(const char *name, int pos0, int T, const void *dev, int w, int ld, cudaStream_t st) {
    if (!qw_debug_dump || !qw_debug_dir) return;
    float *h = malloc((size_t)T * w * 4);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy2D(h, (size_t)w * 4, dev, (size_t)ld * 4, (size_t)w * 4, T, cudaMemcpyDefault));
    char p[1024]; snprintf(p, sizeof p, "%s/%s@%dx%d.bin", qw_debug_dir, name, pos0, T);
    FILE *f = fopen(p, "wb"); if (f) { fwrite(h, 4, (size_t)T * w, f); fclose(f); }
    free(h);
}
#define DT(nm, l, dev, w, ld) do { if (qw_debug_dump) { char n_[64]; \
    if ((l) >= 0) snprintf(n_, sizeof n_, "%s.%d", nm, l); else snprintf(n_, sizeof n_, "%s", nm); \
    dumpt(n_, P, T, dev, w, ld, st); } } while (0)

/* ------------------------------------------------------------ HC block */
static int qw_hc_recomp = -1;   /* QW_NO_HCR=1: prefill keeps the fp32 nx round trip */
/* (inject of the pending block output) + GatedResidual -> mix, mix_q8, winj */
static void hc_block(int T, const qw_hc_w *hc, float *h, const float *o_prev, const float *winj_prev,
                     float *nx, void *nx_q8, float *bpart, float *d, void *a_q8, float *u,
                     float *mix, void *mix_q8, float *winj, cudaStream_t st) {
    if (qw_hc_recomp < 0) qw_hc_recomp = !getenv("QW_NO_HCR");
    if (T >= 64 && qw_hc_recomp) {   /* prefill: no fp32 nx round trip (the GEMMs read only nx_q8) */
        float *rs = nx;               /* T*4 floats at the head of the (otherwise unused) nx buffer */
        KC(qw_hc_norm_r(T, h, o_prev, winj_prev, hc->hc_norm, hc->inject, nx_q8, rs, hc->inject ? bpart : NULL, st));
        KC(rq_gemv_batched(qw_dense_type, hc->down, QW_HC_RANK, QW_HC_HIDDEN, T, NULL, QW_HC_HIDDEN, nx_q8, d, QW_HC_RANK, st));
        KC(qw_hc_post_down(T, d, d, a_q8, st));
        KC(rq_gemv_batched(qw_dense_type, hc->up, QW_HC_HIDDEN, QW_HC_RANK, T, d, QW_HC_RANK, a_q8, u, QW_HC_HIDDEN, st));
        KC(qw_hc_mix_r(T, qw_hc_up_perm, u, h, hc->hc_norm, rs, hc->inject ? bpart : NULL, 4, mix, mix_q8,
                       hc->inject ? winj : NULL, st));
        return;
    }
    KC(qw_hc_norm(T, h, o_prev, winj_prev, hc->hc_norm, hc->inject, nx, nx_q8, hc->inject ? bpart : NULL, st));
    if (T <= 3 && qw_hc_up_perm) {   /* post_down + up GEMV + mix in one kernel */
        if (T == 1) KC(rq_gemv(qw_dense_type, hc->down, QW_HC_RANK, QW_HC_HIDDEN, nx, nx_q8, d, st));
        else KC(rq_gemv_batched(qw_dense_type, hc->down, QW_HC_RANK, QW_HC_HIDDEN, T, nx, QW_HC_HIDDEN, nx_q8, d, QW_HC_RANK, st));
        KC(rq_hc_up_mix(T, hc->up, d, nx, hc->inject ? bpart : NULL, 4, mix, mix_q8, hc->inject ? winj : NULL, st));
        return;
    }
    if (T == 1) {
        KC(rq_gemv(qw_dense_type, hc->down, QW_HC_RANK, QW_HC_HIDDEN, nx, nx_q8, d, st));
        KC(qw_hc_post_down(1, d, d, a_q8, st));
        KC(rq_gemv(qw_dense_type, hc->up, QW_HC_HIDDEN, QW_HC_RANK, d, a_q8, u, st));
    } else {
        KC(rq_gemv_batched(qw_dense_type, hc->down, QW_HC_RANK, QW_HC_HIDDEN, T, nx, QW_HC_HIDDEN, nx_q8, d, QW_HC_RANK, st));
        KC(qw_hc_post_down(T, d, d, a_q8, st));
        KC(rq_gemv_batched(qw_dense_type, hc->up, QW_HC_HIDDEN, QW_HC_RANK, T, d, QW_HC_RANK, a_q8, u, QW_HC_HIDDEN, st));
    }
    if (qw_hc_up_perm) KC(qw_hc_mix_perm(T, u, nx, hc->inject ? bpart : NULL, 4, mix, mix_q8, hc->inject ? winj : NULL, st));
    else KC(qw_hc_mix(T, u, nx, hc->inject ? bpart : NULL, 4, mix, mix_q8, hc->inject ? winj : NULL, st));
}

static int getenv_router_old(void) { static int v = -1; if (v < 0) v = getenv("QW_ROUTER_OLD") != NULL; return v; }
/* router logits (+ the shared-expert gate logit in the same BF16 launch when available) and top-8 */
static void router_logits(qw_model *m, qw_layer *L, int T, const float *x, float *logits, float *sg, cudaStream_t st) {
    const int E = m->n_experts;
    if (T <= 4 && !getenv_router_old()) {
        KC(rq_router_bf16(L->router, L->sh_gate_bf16, E, T, x, QW_HIDDEN, logits, E, sg, st));
    } else if (T >= 16 && !getenv_router_old()) {   /* tiled GEMM: 76 us vs 725 us at T = 256 */
        KC(rq_router_bf16_gemm(L->router, L->sh_gate_bf16, E, T, x, QW_HIDDEN, logits, E, sg, st));
    } else if (L->sh_gate_bf16) {
        rq_gemv_mat rm[2] = {{L->router, logits, RQ_BF16, E, E}, {L->sh_gate_bf16, sg, RQ_BF16, 1, 1}};
        if (T == 1) KC(rq_gemv_multi(rm, 2, QW_HIDDEN, x, NULL, st));
        else KC(rq_gemv_multi_batched(rm, 2, QW_HIDDEN, T, x, QW_HIDDEN, NULL, st));
    } else {
        KC(rq_gemv_batched(RQ_BF16, L->router, E, QW_HIDDEN, T, x, QW_HIDDEN, NULL, logits, E, st));
    }
}
static void router_gate(qw_model *m, qw_layer *L, int T, const float *x, float *logits, int32_t *ids, float *w,
                        float *sg, cudaStream_t st) {
    router_logits(m, L, T, x, logits, sg, st);
    KC(rq_router_topk(logits, T, m->n_experts, ids, w, st));
}
/* shared expert gate|up rows (ld SH_LD) (+ the F32 gate when it was not fused into the router) */
static void shared_gate_up(qw_layer *L, int T, const float *x, const void *xq, float *gu, float *sg, cudaStream_t st) {
    rq_gemv_mat sm[3] = {{L->sh_gate, gu, qw_dense_type, QW_SHARED_INTER, SH_LD},
                         {L->sh_up, gu + QW_SHARED_INTER, qw_dense_type, QW_SHARED_INTER, SH_LD},
                         {L->sh_gate_w, sg, RQ_F32, 1, 1}};
    const int n = L->sh_gate_bf16 ? 2 : 3;
    if (T == 1) KC(rq_gemv_multi(sm, n, QW_HIDDEN, x, xq, st));
    else KC(rq_gemv_multi_batched(sm, n, QW_HIDDEN, T, x, QW_HIDDEN, xq, st));
}

/* shared expert on a parallel graph branch (st2), overlapping router + routed MoE; join before combine.
 * Graph capture only (the GEMM split-K workspace is not used at T <= 3). */
static void shared_expert_fork(qw_state *s, qw_layer *L, int T, const float *x, const void *xq, float *gu, float *h,
                               void *hq, float *o, float *sg) {
    static int nofork = -1;
    if (nofork < 0) nofork = getenv("QW_NO_FORK") != NULL;
    cudaStream_t s2 = nofork ? s->st : s->st2;
    CK(cudaEventRecord(s->ev_fork, s->st));
    CK(cudaStreamWaitEvent(s2, s->ev_fork, 0));
    shared_gate_up(L, T, x, xq, gu, sg, s2);
    KC(qw_silu_mul(T, QW_SHARED_INTER, gu, gu + QW_SHARED_INTER, SH_LD, h, hq, s2));
    if (T == 1) KC(rq_gemv(qw_dense_type, L->sh_down, QW_HIDDEN, QW_SHARED_INTER, h, hq, o, s2));
    else KC(rq_gemv_batched(qw_dense_type, L->sh_down, QW_HIDDEN, QW_SHARED_INTER, T, h, QW_SHARED_INTER, hq, o, QW_HIDDEN,
                            s2));
    CK(cudaEventRecord(s->ev_join, s2));
}
static void shared_expert_join(qw_state *s) { CK(cudaStreamWaitEvent(s->st, s->ev_join, 0)); }

#include <time.h>
static double spec_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
double qw_ple_t;   /* host time in PLE row gathers (page faults on the mmap'd table) */
/* gather the n pending PLE rows into the mapped buffer; with ple_async this runs after the graph launch and
 * then releases the graph's wait kernel */
static void ple_publish(qw_model *m, qw_state *s, const uint64_t *rows, int n) {
    const double t0 = spec_now();
    if (s->ple_prefetch) ple_host_prefetch(&m->ple, rows, n);   /* all page reads in flight at once */
    ple_host_gather(&m->ple, rows, n, s->ple_rows_host);
    if (s->ple_async) __atomic_store_n(s->ple_flag, ++s->ple_seq, __ATOMIC_RELEASE);
    qw_ple_t += spec_now() - t0;
}
/* lm_head over T rows -> logits in token order (ld vocab); rows may be stored in draft order */
static void lm_head(qw_model *m, qw_state *s, int T, const float *x, const void *xq, float *out, cudaStream_t st) {
    float *y = m->draft_perm ? s->lm_tmp : out;
    if (T == 1) KC(rq_gemv(RQ_Q6_K, m->lm_head, m->vocab, QW_HIDDEN, x, xq, y, st));
    else KC(rq_gemv_batched(RQ_Q6_K, m->lm_head, m->vocab, QW_HIDDEN, T, x, QW_HIDDEN, xq, y, m->vocab, st));
    if (m->draft_perm) KC(qw_unpermute(m->vocab, T, y, m->draft_perm, out, st));
}

/* ------------------------------------------------------------ decode */
static void enqueue_decode(qw_model *m, qw_state *s) {
    cudaStream_t st = s->st;
    const int E = m->n_experts;
    const int any_cpu = m->n_gpu_experts < m->n_moe_layers * E && !getenv("QW_SKIP_CPU");   /* QW_SKIP_CPU: timing diagnostic only */
    KC(qw_embed_q8_0(m->embed_dev, s->d_tok, 1, s->h, st));
    const float *o_prev = NULL, *winj_prev = NULL;
    for (int l = 0; l < m->n_layers; l++) {
        qw_layer *L = &m->L[l];
        if (L->has_ple) {
            if (s->ple_async) {
                qw_ple_wait_copy(s->ple_flag_dev, s->d_ple_seq, s->ple_rows_dev, s->ple_dbuf,
                                 QW_NGRAM_HEADS * PLE_ROW_BYTES, st);
                KC(qw_ple_dequant(1, s->ple_dbuf, s->E, s->E_q8, st));
            } else KC(qw_ple_dequant(1, s->ple_rows_dev, s->E, s->E_q8, st));
            rq_gemv_mat pm[2] = {{L->ple_key, s->ple_kv, qw_dense_type, QW_HC_HIDDEN, 0},
                                 {L->ple_val, s->ple_kv + QW_HC_HIDDEN, qw_dense_type, QW_HIDDEN, 0}};
            KC(rq_gemv_multi(pm, 2, QW_PLE_DIM, s->E, s->E_q8, st));
            KC(qw_ple_decode(L->ple, s->ple_ring, s->d_pos, s->ple_kv, s->ple_kv + QW_HC_HIDDEN, s->h,
                             o_prev, winj_prev, st));
            o_prev = NULL; winj_prev = NULL;
        }
        hc_block(1, &L->hc_attn, s->h, o_prev, winj_prev, s->nx, s->nx_q8, s->bpart, s->d, s->a_q8, s->u,
                 s->mix, s->mix_q8, s->winj, st);
        float *p = s->proj;
        if (!L->is_attn) {
            rq_gemv_mat mm[4] = {{L->dn_qkv, p, qw_dense_type, QW_LA_CONV_DIM, 0},
                                 {L->dn_z, p + 8192, qw_dense_type, QW_LA_VAL_DIM, 0},
                                 {L->dn_a, p + 12288, qw_dense_type, QW_LA_V_HEADS, 0},
                                 {L->dn_b, p + 12320, qw_dense_type, QW_LA_V_HEADS, 0}};
            KC(rq_gemv_multi(mm, 4, QW_HIDDEN, s->mix, s->mix_q8, st));
            KC(qw_dn_decode(L->dn, s->dn[l], p, p + 8192, p + 12288, p + 12320, s->blk, s->blk_q8, st));
            KC(rq_gemv(qw_dense_type, L->dn_out, QW_HIDDEN, QW_LA_VAL_DIM, s->blk, s->blk_q8, s->o, st));
        } else {
            rq_gemv_mat mm[4] = {{L->q, p, qw_dense_type, 8192, 0}, {L->k, p + 8192, qw_dense_type, 512, 0},
                                 {L->v, p + 8704, qw_dense_type, 512, 0}, {L->iqk, p + 9216, qw_dense_type, 640, 0}};
            KC(rq_gemv_multi(mm, 4, QW_HIDDEN, s->mix, s->mix_q8, st));
            KC(qw_qsa_decode(L->qsa, s->qsa[l], s->d_pos, p, p + 8192, p + 8704, p + 9216, s->blk, s->blk_q8,
                             s->qsa_ws, st));
            KC(rq_gemv(qw_dense_type, L->o, QW_HIDDEN, QW_ATT_Q_HEADS * QW_ATT_HEAD_DIM, s->blk, s->blk_q8, s->o, st));
        }
        hc_block(1, &L->hc_mlp, s->h, s->o, s->winj, s->nx, s->nx_q8, s->bpart, s->d, s->a_q8, s->u,
                 s->mix, s->mix_q8, s->winj, st);
        int32_t *ids = s->topk_ids + 8 * l; float *w = s->topk_w + 8 * l;
        shared_expert_fork(s, L, 1, s->mix, s->mix_q8, s->sh_g, s->sh_h, s->sh_q8, s->sh_o, s->sg);
        router_gate(m, L, 1, s->mix, g_router_logits, ids, w, s->sg, st);
        if (any_cpu) qw_moe_post(ids, w, s->mix, m->gpu_resident_dev, l, E, s->sh_dev, s->d_seq, st);
        KC(rq_moe_decode(m->exp_dev_table, l, E, ids, w, s->mix_q8, s->moe, 0, s->moe_ws, st));
        shared_expert_join(s);
        KC(qw_moe_combine(1, s->moe, s->sg, s->sh_o, s->o, st));
        if (any_cpu) qw_moe_wait_add(s->o, s->sh_dev, s->d_seq, st);
        o_prev = s->o; winj_prev = s->winj;
    }
    hc_block(1, &m->mixer, s->h, o_prev, winj_prev, s->nx, s->nx_q8, s->bpart, s->d, s->a_q8, s->u,
             s->mix, s->mix_q8, NULL, st);
    lm_head(m, s, 1, s->mix, s->mix_q8, s->logits, st);
    KC(qw_pos_advance(s->d_pos, 1, st));
}

/* one handshake request: T (1 or 2) tokens of CPU experts of one layer */
static void serve_request(qw_model *m, qw_moe_shared_t *sh) {
    const int layer = sh->layer, T = sh->T, E = m->n_experts;
    if (T == 1) {
        const void *gu[8], *dn[8];
        const int n = sh->n[0];
        for (int k = 0; k < n; k++) {
            const int i = layer * E + sh->ids[0][k];
            gu[k] = m->exp_host_gu[i]; dn[k] = m->exp_host_dn[i];
        }
        cpu_moe_run_decode(gu, dn, sh->w[0], n, sh->x[0], sh->out[0]);
        return;
    }
    /* T tokens: group by expert so an expert shared by both tokens is read once */
    const void *gu[QW_MOE_SYNC_TMAX * 8], *dn[QW_MOE_SYNC_TMAX * 8];
    int32_t eid[QW_MOE_SYNC_TMAX * 8], off[QW_MOE_SYNC_TMAX * 8 + 1], tid[QW_MOE_SYNC_TMAX * 8];
    float tw[QW_MOE_SYNC_TMAX * 8];
    int ne = 0, na = 0;
    for (int t = 0; t < T; t++)
        for (int k = 0; k < sh->n[t]; k++) {
            int e = sh->ids[t][k], j = 0;
            while (j < ne && eid[j] != e) j++;
            if (j == ne) eid[ne++] = e;
        }
    for (int j = 0; j < ne; j++) {
        off[j] = na;
        for (int t = 0; t < T; t++)
            for (int k = 0; k < sh->n[t]; k++)
                if (sh->ids[t][k] == eid[j]) { tid[na] = t; tw[na] = sh->w[t][k]; na++; }
        gu[j] = m->exp_host_gu[layer * E + eid[j]]; dn[j] = m->exp_host_dn[layer * E + eid[j]];
    }
    off[ne] = na;
    if (cpu_moe_run_batch(gu, dn, ne, off, tid, tw, T, sh->x[0], sh->out[0])) {
        fprintf(stderr, "cpu_moe_run_batch failed\n"); exit(1);
    }
}

static void serve_cpu_experts(qw_model *m, qw_state *s) {
    const int any_cpu = m->n_gpu_experts < m->n_moe_layers * m->n_experts && !getenv("QW_SKIP_CPU");
    if (!any_cpu) { CK(cudaEventSynchronize(s->ev_done)); return; }
    volatile qw_moe_shared_t *sh = s->sh_host;
    unsigned spins = 0;
    for (;;) {
        uint32_t q = sh->req_seq;
        if (q != s->last_seq) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            serve_request(m, (qw_moe_shared_t *)sh);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            sh->resp_seq = q;
            s->last_seq = q;
            spins = 0;
            continue;
        }
        if ((++spins & 63) == 0 && cudaEventQuery(s->ev_done) == cudaSuccess) break;
        _mm_pause();
    }
}

static void profile_counts(qw_model *m, qw_state *s, const int32_t *ids_host, int T, int layer) {
    for (int t = 0; t < T; t++)
        for (int k = 0; k < 8; k++) s->exp_count[(size_t)layer * m->n_experts + ids_host[t * 8 + k]]++;
}

int qw_decode(qw_model *m, qw_state *s, int32_t tok) {
    if (s->n_past >= s->max_ctx) { fprintf(stderr, "context full (%d)\n", s->max_ctx); return -1; }
    /* debug: run eagerly through the (T=1) prefill path, which dumps every layer */
    if (qw_debug_dump) return qw_prefill(m, s, &tok, 1);
    s->tok_host[0] = tok;
    uint64_t rows[QW_NGRAM_HEADS];
    if (m->ple_layer >= 0) {
        ple_host_rows(&m->ple, &tok, 1, rows);
        if (!s->ple_async) ple_publish(m, s, rows, QW_NGRAM_HEADS);
    }
    if (s->graph_ok && s->graph_par != s->dn_bi[0]) { CK(cudaGraphExecDestroy(s->graph)); s->graph_ok = 0; }
    if (!s->graph_ok) {
        s->graph_par = s->dn_bi[0];
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal));
        enqueue_decode(m, s);
        CK(cudaStreamEndCapture(s->st, &g));
        CK(cudaGraphInstantiate(&s->graph, g, 0));
        CK(cudaGraphDestroy(g));
        s->graph_ok = 1;
    }
    CK(cudaGraphLaunch(s->graph, s->st));
    if (m->ple_layer >= 0 && s->ple_async) ple_publish(m, s, rows, QW_NGRAM_HEADS);
    CK(cudaEventRecord(s->ev_done, s->st));
    serve_cpu_experts(m, s);
    CK(cudaGetLastError());
    if (s->profile) {
        int32_t ids[QW_MAX_LAYERS * 8];
        CK(cudaMemcpy(ids, s->topk_ids, 4 * 8 * m->n_layers, cudaMemcpyDeviceToHost));
        for (int l = 0; l < m->n_layers; l++) profile_counts(m, s, ids + 8 * l, 1, l);
    }
    s->n_past++;
    return 0;
}

/* ------------------------------------------------------------ prefill */
static void mtp_input(qw_model *m, qw_state *s, int T, const float *hin, const int32_t *tok_dev);
#include <time.h>
static double pf_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
double qw_pf_t[4]; static double pf_last;   /* host enqueue, GPU wait (sync), CPU experts, CPU expert count */

/* Rows [r0, r0+T) of a prefill chunk.  Buffers that live across phases (residual, pending inject, router
 * result, host copies) are offset by r0 so that two parts can be in flight at once; pure scratch used
 * within one phase is shared (all GPU work is on one stream).                                         */
typedef struct {
    int r0, T, P;
    float *h, *o, *winj, *mix, *moe, *sg, *topk_w;
    void *mix_q8; int32_t *topk_ids;
    int32_t *ids_h; float *w_h, *mix_h, *moe_h;
    const uint8_t *ple_rows;
    const float *o_prev, *winj_prev;
    cudaEvent_t ev;
    int idx, xs_n;                   /* part index; CPU experts streamed to the GPU this layer */
    cudaEvent_t ev_xr, ev_xd;        /* router result ready (sx may start), streamed experts done */
} pf_part;

static cudaEvent_t pf_xs_event(int i) {
    static cudaEvent_t ev[4]; static int init;
    if (!init) { for (int k = 0; k < 4; k++) CK(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming)); init = 1; }
    return ev[i];
}

static void pf_part_init(qw_state *s, pf_part *R, float *h, int r0, int T, int P, cudaEvent_t ev, int idx) {
    const size_t r = (size_t)r0;
    R->r0 = r0; R->T = T; R->P = P; R->ev = ev;
    R->idx = idx; R->xs_n = 0; R->ev_xr = pf_xs_event(2 * idx); R->ev_xd = pf_xs_event(2 * idx + 1);
    R->h = h + r * QW_HC_HIDDEN; R->o = s->pf_o + r * QW_HIDDEN; R->winj = s->pf_winj + r * 4;
    R->mix = s->pf_mix + r * QW_HIDDEN; R->mix_q8 = (uint8_t *)s->pf_mix_q8 + r * q8b(QW_HIDDEN);
    R->moe = s->pf_moe + r * QW_HIDDEN; R->sg = s->pf_sg + r;
    R->topk_ids = s->pf_topk_ids + r * 8; R->topk_w = s->pf_topk_w + r * 8;
    R->ids_h = s->pf_topk_ids_h + r * 8; R->w_h = s->pf_topk_w_h + r * 8;
    R->mix_h = s->pf_mix_h + r * QW_HIDDEN; R->moe_h = s->pf_moe_h + r * QW_HIDDEN;
    R->ple_rows = s->ple_rows_dev + r * QW_NGRAM_HEADS * PLE_ROW_BYTES;
    R->o_prev = NULL; R->winj_prev = NULL;
}

/* phase A: [PLE] + mixer block + MoE-side HC + router; ends with the router result copied to the host */
static void lp_a(qw_model *m, qw_state *s, qw_layer *L, int l, qw_dn_state *dns, qw_qsa_state *qsa, pf_part *R) {
    cudaStream_t st = s->st;
    const int E = m->n_experts, T = R->T, P = R->P;
    float *h = R->h;
    (void)E;
    if (L->has_ple) {
        KC(qw_ple_dequant(T, R->ple_rows, s->pf_E, s->pf_E_q8, st));
        rq_gemv_mat pm[2] = {{L->ple_key, s->pf_ple_kv, qw_dense_type, QW_HC_HIDDEN, QW_HC_HIDDEN},
                             {L->ple_val, s->pf_ple_kv + (size_t)T * QW_HC_HIDDEN, qw_dense_type, QW_HIDDEN, QW_HIDDEN}};
        KC(rq_gemv_multi_batched(pm, 2, QW_PLE_DIM, T, s->pf_E, QW_PLE_DIM, s->pf_E_q8, st));
        KC(qw_ple_prefill(L->ple, s->ple_ring, P, T, s->pf_ple_kv, s->pf_ple_kv + (size_t)T * QW_HC_HIDDEN,
                          h, R->o_prev, R->winj_prev, s->pf_ws, st));
        R->o_prev = NULL; R->winj_prev = NULL;
        DT("_hple", l, h, QW_HC_HIDDEN, QW_HC_HIDDEN);
    }
    hc_block(T, &L->hc_attn, h, R->o_prev, R->winj_prev, s->pf_nx, s->pf_nx_q8, s->pf_bpart, s->pf_d,
             s->pf_a_q8, s->pf_u, R->mix, R->mix_q8, R->winj, st);
    DT("attn_in", l, R->mix, QW_HIDDEN, QW_HIDDEN);
    DT("attn_inj", l, R->winj, 4, 4);
    float *p = s->pf_proj;
    if (!L->is_attn) {
        rq_gemv_mat mm[4] = {{L->dn_qkv, p, qw_dense_type, 8192, DN_LD}, {L->dn_z, p + 8192, qw_dense_type, 4096, DN_LD},
                             {L->dn_a, p + 12288, qw_dense_type, 32, DN_LD}, {L->dn_b, p + 12320, qw_dense_type, 32, DN_LD}};
        KC(rq_gemv_multi_batched(mm, 4, QW_HIDDEN, T, R->mix, QW_HIDDEN, R->mix_q8, st));
        KC(qw_dn_prefill(L->dn, *dns, T, p, p + 8192, p + 12288, p + 12320, DN_LD, s->pf_blk, s->pf_blk_q8,
                         s->pf_ws, st));
        KC(rq_gemv_batched(qw_dense_type, L->dn_out, QW_HIDDEN, QW_LA_VAL_DIM, T, s->pf_blk, QW_LA_VAL_DIM,
                           s->pf_blk_q8, R->o, QW_HIDDEN, st));
    } else {
        rq_gemv_mat mm[4] = {{L->q, p, qw_dense_type, 8192, QSA_LD}, {L->k, p + 8192, qw_dense_type, 512, QSA_LD},
                             {L->v, p + 8704, qw_dense_type, 512, QSA_LD}, {L->iqk, p + 9216, qw_dense_type, 640, QSA_LD}};
        KC(rq_gemv_multi_batched(mm, 4, QW_HIDDEN, T, R->mix, QW_HIDDEN, R->mix_q8, st));
        KC(qw_qsa_prefill(L->qsa, *qsa, P, T, p, p + 8192, p + 8704, p + 9216, QSA_LD, s->pf_blk,
                          s->pf_blk_q8, s->pf_ws, s->pf_ws_bytes, st));
        KC(rq_gemv_batched(qw_dense_type, L->o, QW_HIDDEN, 4096, T, s->pf_blk, 4096, s->pf_blk_q8, R->o,
                           QW_HIDDEN, st));
    }
    DT("attn_out", l, R->o, QW_HIDDEN, QW_HIDDEN);
    hc_block(T, &L->hc_mlp, h, R->o, R->winj, s->pf_nx, s->pf_nx_q8, s->pf_bpart, s->pf_d,
             s->pf_a_q8, s->pf_u, R->mix, R->mix_q8, R->winj, st);
    DT("h_mid", l, h, QW_HC_HIDDEN, QW_HC_HIDDEN);
    DT("moe_in", l, R->mix, QW_HIDDEN, QW_HIDDEN);
    DT("moe_inj", l, R->winj, 4, 4);
    router_gate(m, L, T, R->mix, s->pf_rlogits, R->topk_ids, R->topk_w, R->sg, st);
    DT("router_logits", l, s->pf_rlogits, E, E);
    if (s->xs_on) CK(cudaEventRecord(R->ev_xr, st));
    CK(cudaMemcpyAsync(R->ids_h, R->topk_ids, 4 * (size_t)T * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(R->w_h, R->topk_w, 4 * (size_t)T * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(R->mix_h, R->mix, 4 * (size_t)T * QW_HIDDEN, cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(R->ev, st));
}

/* The busiest CPU experts of this part (>= xs_min tokens, at most xs_k): their weights go over PCIe
 * (13.4 GB/s, ~135 us per expert) to a staging buffer and run on the GPU on stream sx, instead of
 * costing the CPU ~5 us per token.  Result in xs_out[idx], added in lp_b_cpu. */
static void xs_launch(qw_model *m, qw_state *s, int li, pf_part *R) {
    const int E = m->n_experts, T = R->T, i = R->idx;
    int cnt[1024];
    memset(cnt, 0, sizeof(int) * E);
    for (int t = 0; t < T; t++) for (int k = 0; k < 8; k++) {
        const int e = R->ids_h[t * 8 + k];
        if (!m->gpu_resident[li * E + e]) cnt[e]++;
    }
    uint8_t *sel = s->xs_sel[i];
    rq_expert_ptrs *tab = s->xs_tab_h[i];
    memset(sel, 0, E); memset(tab, 0, sizeof(rq_expert_ptrs) * E);
    int n = 0;
    while (n < s->xs_k) {
        int best = -1, bc = s->xs_min - 1;
        for (int e = 0; e < E; e++) if (!sel[e] && cnt[e] > bc) { bc = cnt[e]; best = e; }
        if (best < 0) break;
        sel[best] = 1;
        uint8_t *dst = s->xs_buf[i] + (size_t)n * QW_EXPERT_BYTES;
        CK(cudaMemcpyAsync(dst, m->exp_host_gu[li * E + best], QW_EXPERT_BYTES, cudaMemcpyHostToDevice, s->sx));
        tab[best].gate_up = dst; tab[best].down = dst + QW_EXPERT_GU_BYTES;
        n++;
    }
    R->xs_n = n;
    if (!n) return;
    CK(cudaMemcpyAsync(s->xs_tab_d[i], tab, sizeof(rq_expert_ptrs) * E, cudaMemcpyHostToDevice, s->sx));
    CK(cudaStreamWaitEvent(s->sx, R->ev_xr, 0));
    KC(rq_moe_prefill(s->xs_tab_d[i], 0, E, T, R->topk_ids, R->topk_w, R->mix_q8, s->xs_out[i], s->xs_ws, s->sx));
    CK(cudaEventRecord(R->ev_xd, s->sx));
}

/* phase B, GPU side: wait for the router result, queue the GPU experts + shared expert */
static void lp_b_gpu(qw_model *m, qw_state *s, qw_layer *L, int l, int li, pf_part *R) {
    cudaStream_t st = s->st;
    const int E = m->n_experts, T = R->T, P = R->P;
    (void)P; (void)l;
    double tp0 = pf_now();
    CK(cudaEventSynchronize(R->ev));
    double tp1 = pf_now();
    qw_pf_t[0] += tp0 - pf_last; qw_pf_t[1] += tp1 - tp0; pf_last = tp1;
    if (s->profile) profile_counts(m, s, R->ids_h, T, li);
    DT("router_idx", l, R->ids_h, 8, 8);
    DT("router_w", l, R->w_h, 8, 8);
    R->xs_n = 0;
    if (s->xs_on && m->host_experts_pinned && T >= 64 && T <= s->xs_tmax) xs_launch(m, s, li, R);
    /* GPU experts: grouped by expert (weights read once per 16 tokens), per token when T is small */
    if (T >= s->moe_pf_min_t)
        KC(rq_moe_prefill(m->exp_dev_table, li, E, T, R->topk_ids, R->topk_w, R->mix_q8, R->moe, s->pf_moe_ws, st));
    else
        for (int t = 0; t < T; t++)
            KC(rq_moe_decode(m->exp_dev_table, li, E, R->topk_ids + 8 * t, R->topk_w + 8 * t,
                             (const uint8_t *)R->mix_q8 + (size_t)t * q8b(QW_HIDDEN),
                             R->moe + (size_t)t * QW_HIDDEN, 0, s->moe_ws, st));
    shared_gate_up(L, T, R->mix, R->mix_q8, s->pf_sh_h, R->sg, st);
    KC(qw_silu_mul(T, 512, s->pf_sh_h, s->pf_sh_h + 512, SH_LD, s->pf_blk, s->pf_sh_q8, st));
    KC(rq_gemv_batched(qw_dense_type, L->sh_down, QW_HIDDEN, 512, T, s->pf_blk, 512, s->pf_sh_q8, s->pf_sh_o,
                       QW_HIDDEN, st));
    KC(qw_moe_combine(T, R->moe, R->sg, s->pf_sh_o, R->o, st));
}

/* phase B, CPU side: the host experts of these rows (overlaps with the GPU work queued before) */
static void lp_b_cpu(qw_model *m, qw_state *s, int l, int li, pf_part *R) {
    cudaStream_t st = s->st;
    const int E = m->n_experts, T = R->T, P = R->P;
    (void)P; (void)l;
    double tp1 = pf_now();
    int any = 0;
    static int32_t off[1025], cnt[1024], *tid; static float *tw; static int cap;
    if (cap < T * 8) { free(tid); free(tw); cap = T * 8; tid = malloc(4 * (size_t)cap); tw = malloc(4 * (size_t)cap); }
    static const void *gu[1024], *dn[1024]; static int eidx[1024];
    memset(cnt, 0, sizeof(int32_t) * E);
    const uint8_t *xsel = R->xs_n ? s->xs_sel[R->idx] : NULL;   /* experts streamed to the GPU */
    for (int t = 0; t < T; t++) for (int k = 0; k < 8; k++) {
        int e = R->ids_h[t * 8 + k];
        if (!m->gpu_resident[li * E + e] && !(xsel && xsel[e])) cnt[e]++, any = 1;
    }
    if (any) {
        int ne = 0, pos = 0;
        for (int e = 0; e < E; e++) if (cnt[e]) { eidx[e] = ne; off[ne] = pos; pos += cnt[e];
            gu[ne] = m->exp_host_gu[li * E + e]; dn[ne] = m->exp_host_dn[li * E + e]; ne++; }
        off[ne] = pos;
        int fill[1024]; for (int i = 0; i < ne; i++) fill[i] = off[i];
        for (int t = 0; t < T; t++) for (int k = 0; k < 8; k++) {
            int e = R->ids_h[t * 8 + k];
            if (m->gpu_resident[li * E + e] || (xsel && xsel[e])) continue;
            int j = fill[eidx[e]]++; tid[j] = t; tw[j] = R->w_h[t * 8 + k];
        }
        if (cpu_moe_run_batch(gu, dn, ne, off, tid, tw, T, R->mix_h, R->moe_h)) {
            fprintf(stderr, "cpu_moe_run_batch failed\n"); exit(1);
        }
        qw_pf_t[3] += ne;
        CK(cudaMemcpyAsync(R->moe, R->moe_h, 4 * (size_t)T * QW_HIDDEN, cudaMemcpyHostToDevice, st));
        KC(qw_add(T * QW_HIDDEN, R->o, R->moe, st));
    }
    if (R->xs_n) {
        CK(cudaStreamWaitEvent(st, R->ev_xd, 0));
        KC(qw_add(T * QW_HIDDEN, R->o, s->xs_out[R->idx], st));
    }
    double tp2 = pf_now();
    qw_pf_t[2] += tp2 - tp1; pf_last = tp2;
    R->o_prev = R->o; R->winj_prev = R->winj;
    if (qw_debug_dump) {
        DT("moe_out", l, R->o, QW_HIDDEN, QW_HIDDEN);
        KC(qw_hc_inject(T, R->h, R->o, R->winj, st));
        R->o_prev = NULL; R->winj_prev = NULL;
        DT("h", l, R->h, QW_HC_HIDDEN, QW_HC_HIDDEN);
    }
}

static cudaEvent_t pf_event(int i) {
    static cudaEvent_t ev[2]; static int init;
    if (!init) { for (int k = 0; k < 2; k++) CK(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming)); init = 1; }
    return ev[i];
}

/* one decoder layer over T rows (prefill path). l: layer index for dumps; li: expert-table layer.
 * h: residual rows [T][8192]; o_prev/winj_prev: pending inject (in/out). */
static void layer_prefill(qw_model *m, qw_state *s, qw_layer *L, int l, int li, qw_dn_state *dns,
                          qw_qsa_state *qsa, int P, int T, float *h, const float **o_prev,
                          const float **winj_prev) {
    pf_part R;
    pf_part_init(s, &R, h, 0, T, P, pf_event(0), 0);
    R.o_prev = *o_prev; R.winj_prev = *winj_prev;
    lp_a(m, s, L, l, dns, qsa, &R);
    lp_b_gpu(m, s, L, l, li, &R);
    lp_b_cpu(m, s, l, li, &R);
    *o_prev = R.o_prev; *winj_prev = R.winj_prev;
}

/* All layers over a chunk split in two parts: while the CPU computes the host experts of one part, the
 * GPU runs the other part's mixer/router (or the next layer of the first part). Same math as two
 * chunks of T/2 (every op already handles arbitrary chunk boundaries); the order per layer is kept. */
static void layers_prefill_split(qw_model *m, qw_state *s, int P, int T, const float **o_prev, const float **winj_prev) {
    pf_part A, B;
    const int T1 = T / 2;
    pf_part_init(s, &A, s->pf_h, 0, T1, P, pf_event(0), 0);
    pf_part_init(s, &B, s->pf_h, T1, T - T1, P + T1, pf_event(1), 1);
    const int n = m->n_layers;
    lp_a(m, s, &m->L[0], 0, &s->dn[0], &s->qsa[0], &A);
    for (int l = 0; l < n; l++) {
        lp_b_gpu(m, s, &m->L[l], l, l, &A);
        lp_a(m, s, &m->L[l], l, &s->dn[l], &s->qsa[l], &B);
        lp_b_cpu(m, s, l, l, &A);
        lp_b_gpu(m, s, &m->L[l], l, l, &B);
        if (l + 1 < n) lp_a(m, s, &m->L[l + 1], l + 1, &s->dn[l + 1], &s->qsa[l + 1], &A);
        lp_b_cpu(m, s, l, l, &B);
    }
    /* both parts end with their MoE output pending in pf_o / pf_winj rows [0, T) */
    *o_prev = s->pf_o; *winj_prev = s->pf_winj;
}

/* rp_p0 >= 0: s->pf_rpos holds the rope positions of slots rp_p0 .. P+T-1 (image prompts);
 * n_img: rows mm_rows_host[0..n_img) of the chunk take the embeddings mm_emb_host (image tokens) */
static void prefill_chunk(qw_model *m, qw_state *s, const int32_t *toks, int T, int want_logits, int rp_p0, int n_img) {
    cudaStream_t st = s->st;
    const int P = s->n_past;
    memcpy(s->tok_host, toks, 4 * (size_t)T);
    if (m->ple_layer >= 0) {
        uint64_t *rows = malloc(sizeof(uint64_t) * T * QW_NGRAM_HEADS);
        ple_host_rows(&m->ple, toks, T, rows);
        ple_host_prefetch(&m->ple, rows, T * QW_NGRAM_HEADS);
        ple_host_gather(&m->ple, rows, T * QW_NGRAM_HEADS, s->ple_rows_host);
        free(rows);
    }
    pf_last = pf_now();
    KC(qw_embed_q8_0(m->embed_dev, s->d_tok, T, s->pf_h, st));
    if (n_img) KC(qw_vis_embed_rows(n_img, s->mm_rows_dev, s->mm_emb_dev, s->pf_h, st));
    DT("embed", -1, s->pf_h, QW_HIDDEN, QW_HC_HIDDEN);
    const float *o_prev = NULL, *winj_prev = NULL;
    for (int l = 0; l < m->n_layers; l++) {
        s->qsa[l].rpos3 = rp_p0 >= 0 ? s->pf_rpos : NULL;
        s->qsa[l].rpos_p0 = rp_p0;
    }
    if (!qw_debug_dump && T >= s->pf_split_min)
        layers_prefill_split(m, s, P, T, &o_prev, &winj_prev);
    else
        for (int l = 0; l < m->n_layers; l++)
            layer_prefill(m, s, &m->L[l], l, l, &s->dn[l], &s->qsa[l], P, T, s->pf_h, &o_prev, &winj_prev);
    for (int l = 0; l < m->n_layers; l++) s->qsa[l].rpos3 = NULL;
    if (s->spec) {
        /* MTP rows of this chunk: (H_t, token t+1) for t = P-1 (pending) .. P+T-2; row P+T-1 waits */
        const int dbg = qw_debug_dump; qw_debug_dump = 0;
        if (o_prev) KC(qw_hc_inject(T, s->pf_h, o_prev, winj_prev, st));
        o_prev = NULL; winj_prev = NULL;
        int n = 0;
        if (s->mtp_pending) {
            CK(cudaMemcpyAsync(s->mtp_hin, s->mtp_hlast, 4 * QW_HC_HIDDEN, cudaMemcpyDeviceToDevice, st));
            s->mtp_tok_host[n++] = toks[0];
        }
        if (T > 1)
            CK(cudaMemcpyAsync(s->mtp_hin + (size_t)n * QW_HC_HIDDEN, s->pf_h, 4 * (size_t)(T - 1) * QW_HC_HIDDEN,
                               cudaMemcpyDeviceToDevice, st));
        for (int t = 1; t < T; t++) s->mtp_tok_host[n++] = toks[t];
        CK(cudaMemcpyAsync(s->mtp_hlast, s->pf_h + (size_t)(T - 1) * QW_HC_HIDDEN, 4 * QW_HC_HIDDEN,
                           cudaMemcpyDeviceToDevice, st));
        if (n > 0) {
            const float *mo = NULL, *mw = NULL;
            mtp_input(m, s, n, s->mtp_hin, s->mtp_tok_dev);
            layer_prefill(m, s, &m->mtp, m->n_layers, m->n_layers, NULL, &s->mtp_qsa, s->n_mtp, n, s->mtp_x, &mo, &mw);
            KC(qw_pos_advance(s->d_mpos, n, st));
            s->n_mtp += n;
        }
        s->mtp_pending = 1;
        qw_debug_dump = dbg;
    }
    if (qw_debug_dump) {
        /* every row (up to the last qw_debug_last): mixer + lm_head (h is fully injected here) */
        int t0 = T > qw_debug_last ? T - qw_debug_last : 0;
        for (int t = t0; t < T; t++) {
            hc_block(1, &m->mixer, s->pf_h + (size_t)t * QW_HC_HIDDEN, NULL, NULL, s->nx, s->nx_q8, s->bpart, s->d,
                     s->a_q8, s->u, s->mix, s->mix_q8, NULL, st);
            lm_head(m, s, 1, s->mix, s->mix_q8, s->logits, st);
            dumpt("mixer", P + t, 1, s->mix, QW_HIDDEN, QW_HIDDEN, st);
            dumpt("logits", P + t, 1, s->logits, m->vocab, m->vocab, st);
        }
    } else if (want_logits) {
        /* last token only: mixer + lm_head */
        float *hl = s->pf_h + (size_t)(T - 1) * QW_HC_HIDDEN;
        hc_block(1, &m->mixer, hl, o_prev ? o_prev + (size_t)(T - 1) * QW_HIDDEN : NULL,
                 winj_prev ? winj_prev + (size_t)(T - 1) * 4 : NULL, s->nx, s->nx_q8, s->bpart, s->d, s->a_q8,
                 s->u, s->mix, s->mix_q8, NULL, st);
        lm_head(m, s, 1, s->mix, s->mix_q8, s->logits, st);
    }
    KC(qw_pos_advance(s->d_pos, T, st));
    CK(cudaStreamSynchronize(st));
    s->n_past += T;
}


/* ------------------------------------------------------------ speculative decoding
 * MTP head (input at main position t: H_t = 4-stream residual after the last layer, e = embedding of
 * token t+1):  X_s = fc_hidden(RMS_s(H_t)(1+wh)) + fc_embedding(RMS(e)(1+we)), s = 0..3, then one
 * QSA+MoE decoder layer with its own KV cache (MTP row t in slot t), its mixer and the lm_head
 * (first draft_vocab rows) -> draft for token t+2.
 * Verify: one graph runs [cur, draft] at positions P, P+1 (dense weights read once), DeltaNet layers
 * snapshot the state after row 0. Rejection restores it by flipping the buffer parity (no copy);
 * QSA K/V/indexer and the PLE ring are slot-indexed by position and are simply overwritten.        */

/* MTP input rows: mtp_hin [T][8192], mtp_tok -> mtp_x [T][8192] (graph-capturable) */
static void mtp_input(qw_model *m, qw_state *s, int T, const float *hin, const int32_t *tok_dev) {
    cudaStream_t st = s->st;
    KC(qw_embed_q8_0(m->embed_dev, tok_dev, T, s->mtp_fe, st));          /* e tiled x4 */
    KC(qw_hc_norm(T, s->mtp_fe, NULL, NULL, m->mtp_norm_e4, NULL, s->pf_nx, NULL, NULL, st));
    KC(rq_quantize_q8(s->pf_nx, QW_HIDDEN, QW_HIDDEN, 4 * T, s->pf_nx_q8, st));
    KC(rq_gemv_batched(qw_dense_type, m->mtp_fc_e, QW_HIDDEN, QW_HIDDEN, 4 * T, s->pf_nx, QW_HIDDEN, s->pf_nx_q8,
                       s->mtp_x, QW_HIDDEN, st));
    KC(qw_hc_norm(T, (float *)hin, NULL, NULL, m->mtp_norm_h, NULL, s->pf_nx, NULL, NULL, st));   /* not modified (no inject) */
    KC(rq_quantize_q8(s->pf_nx, QW_HIDDEN, QW_HIDDEN, 4 * T, s->pf_nx_q8, st));
    KC(rq_gemv_batched(qw_dense_type, m->mtp_fc_h, QW_HIDDEN, QW_HIDDEN, 4 * T, s->pf_nx, QW_HIDDEN, s->pf_nx_q8,
                       s->mtp_tmp, QW_HIDDEN, st));
    KC(qw_add(T * QW_HC_HIDDEN, s->mtp_x, s->mtp_tmp, st));
}

/* one decoder layer over T <= 2 rows at device positions posv[0..T-1]; graph-capturable.
 * DeltaNet: state after row 0 -> S_mid / c_mid.  CPU experts through the handshake. */
static void layer_graph(qw_model *m, qw_state *s, qw_layer *L, int li, qw_dn_state *dns, float *S_mid,
                        float *c_mid, float *S_mid2, float *c_mid2, qw_qsa_state *qsa, const int32_t *posv, int T, float *h,
                        const float **o_prev, const float **winj_prev, int any_cpu) {
    cudaStream_t st = s->st;
    const int E = m->n_experts;
    if (L->has_ple) {
        if (s->ple_async) {
            qw_ple_wait_copy(s->ple_flag_dev, s->d_ple_seq, s->ple_rows_dev, s->ple_dbuf,
                             T * QW_NGRAM_HEADS * PLE_ROW_BYTES, st);
            KC(qw_ple_dequant(T, s->ple_dbuf, s->pf_E, s->pf_E_q8, st));
        } else KC(qw_ple_dequant(T, s->ple_rows_dev, s->pf_E, s->pf_E_q8, st));
        rq_gemv_mat pm[2] = {{L->ple_key, s->pf_ple_kv, qw_dense_type, QW_HC_HIDDEN, QW_HC_HIDDEN},
                             {L->ple_val, s->pf_ple_kv + (size_t)T * QW_HC_HIDDEN, qw_dense_type, QW_HIDDEN, QW_HIDDEN}};
        KC(rq_gemv_multi_batched(pm, 2, QW_PLE_DIM, T, s->pf_E, QW_PLE_DIM, s->pf_E_q8, st));
        for (int r = 0; r < T; r++)
            KC(qw_ple_decode(L->ple, s->ple_ring, posv + r, s->pf_ple_kv + (size_t)r * QW_HC_HIDDEN,
                             s->pf_ple_kv + (size_t)T * QW_HC_HIDDEN + (size_t)r * QW_HIDDEN, h + (size_t)r * QW_HC_HIDDEN,
                             *o_prev ? *o_prev + (size_t)r * QW_HIDDEN : NULL, *winj_prev ? *winj_prev + 4 * r : NULL, st));
        *o_prev = NULL; *winj_prev = NULL;
    }
    hc_block(T, &L->hc_attn, h, *o_prev, *winj_prev, s->pf_nx, s->pf_nx_q8, s->pf_bpart, s->pf_d,
             s->pf_a_q8, s->pf_u, s->pf_mix, s->pf_mix_q8, s->pf_winj, st);
    float *p = s->pf_proj;
    if (!L->is_attn) {
        rq_gemv_mat mm[4] = {{L->dn_qkv, p, qw_dense_type, 8192, DN_LD}, {L->dn_z, p + 8192, qw_dense_type, 4096, DN_LD},
                             {L->dn_a, p + 12288, qw_dense_type, 32, DN_LD}, {L->dn_b, p + 12320, qw_dense_type, 32, DN_LD}};
        KC(rq_gemv_multi_batched(mm, 4, QW_HIDDEN, T, s->pf_mix, QW_HIDDEN, s->pf_mix_q8, st));
        KC(qw_dn_prefill_snap2(L->dn, *dns, T, p, p + 8192, p + 12288, p + 12320, DN_LD, s->pf_blk, s->pf_blk_q8,
                               s->pf_ws, S_mid, c_mid, 0, S_mid2, c_mid2, 1, st));
        KC(rq_gemv_batched(qw_dense_type, L->dn_out, QW_HIDDEN, QW_LA_VAL_DIM, T, s->pf_blk, QW_LA_VAL_DIM,
                           s->pf_blk_q8, s->pf_o, QW_HIDDEN, st));
    } else {
        rq_gemv_mat mm[4] = {{L->q, p, qw_dense_type, 8192, QSA_LD}, {L->k, p + 8192, qw_dense_type, 512, QSA_LD},
                             {L->v, p + 8704, qw_dense_type, 512, QSA_LD}, {L->iqk, p + 9216, qw_dense_type, 640, QSA_LD}};
        KC(rq_gemv_multi_batched(mm, 4, QW_HIDDEN, T, s->pf_mix, QW_HIDDEN, s->pf_mix_q8, st));
        for (int r = 0; r < T; r++) {
            float *pr = p + (size_t)r * QSA_LD;
            KC(qw_qsa_decode(L->qsa, *qsa, posv + r, pr, pr + 8192, pr + 8704, pr + 9216,
                             s->pf_blk + (size_t)r * 4096, (uint8_t *)s->pf_blk_q8 + (size_t)r * q8b(4096),
                             s->qsa_ws, st));
        }
        KC(rq_gemv_batched(qw_dense_type, L->o, QW_HIDDEN, 4096, T, s->pf_blk, 4096, s->pf_blk_q8, s->pf_o,
                           QW_HIDDEN, st));
    }
    hc_block(T, &L->hc_mlp, h, s->pf_o, s->pf_winj, s->pf_nx, s->pf_nx_q8, s->pf_bpart, s->pf_d,
             s->pf_a_q8, s->pf_u, s->pf_mix, s->pf_mix_q8, s->pf_winj, st);
    shared_expert_fork(s, L, T, s->pf_mix, s->pf_mix_q8, s->pf_sh_h, s->pf_blk, s->pf_sh_q8, s->pf_sh_o, s->pf_sg);
    router_gate(m, L, T, s->pf_mix, s->pf_rlogits, s->pf_topk_ids, s->pf_topk_w, s->pf_sg, st);
    if (any_cpu) qw_moe_post_T(s->pf_topk_ids, s->pf_topk_w, s->pf_mix, T, m->gpu_resident_dev, li, E,
                               s->sh_dev, s->d_seq, st);
    KC(rq_moe_decode_multi(m->exp_dev_table, li, E, T, s->pf_topk_ids, s->pf_topk_w, s->pf_mix_q8, s->pf_moe,
                           s->moe_ws, st));   /* each distinct expert read once for the T rows */
    shared_expert_join(s);
    KC(qw_moe_combine(T, s->pf_moe, s->pf_sg, s->pf_sh_o, s->pf_o, st));
    if (any_cpu) qw_moe_wait_add_T(s->pf_o, T, s->sh_dev, s->d_seq, st);
    *o_prev = s->pf_o; *winj_prev = s->pf_winj;
}

static int any_cpu_experts(qw_model *m) {
    return m->n_gpu_experts < m->n_moe_layers * m->n_experts && !getenv("QW_SKIP_CPU");
}

double qw_launch_t[4];
/* posv[r] = *pos + r, r < T */
static void posv_init(const int32_t *pos, int32_t *posv, int T, cudaStream_t st) {
    for (int r = 0; r < T; r++) {
        CK(cudaMemcpyAsync(posv + r, pos, 4, cudaMemcpyDeviceToDevice, st));
        if (r) KC(qw_pos_advance(posv + r, r, st));
    }
}

/* DeltaNet state buffers: physical buffer bi[0] is the live state, bi[1] / bi[2] receive the snapshots
 * after verify rows 0 / 1. A rollback makes a snapshot buffer live (no copy). */
static void dn_bind(qw_model *m, qw_state *s) {
    for (int l = 0; l < m->n_layers; l++)
        if (!m->L[l].is_attn) {
            s->dn[l].S = s->dn_SB[l][s->dn_bi[0]]; s->dn[l].conv = s->dn_cB[l][s->dn_bi[0]];
            s->dn_Smid[l] = s->dn_SB[l][s->dn_bi[1]]; s->dn_cmid[l] = s->dn_cB[l][s->dn_bi[1]];
            s->dn_Smid2[l] = s->dn_SB[l][s->dn_bi[2]]; s->dn_cmid2[l] = s->dn_cB[l][s->dn_bi[2]];
        }
}

/* verify graph: rows [cur, drafts] (tok_host[0..T-1]) at P..P+T-1 -> spec_logits[T][vocab], mtp_hin rows */
static void enqueue_verify(qw_model *m, qw_state *s, int T) {
    cudaStream_t st = s->st;
    const int any_cpu = any_cpu_experts(m);
    posv_init(s->d_pos, s->d_posv, T, st);
    KC(qw_embed_q8_0(m->embed_dev, s->d_tok, T, s->pf_h, st));
    const float *o_prev = NULL, *winj_prev = NULL;
    for (int l = 0; l < m->n_layers; l++) {
        qw_layer *L = &m->L[l];
        if (!L->is_attn)   /* snapshots after rows 0 .. T-2 */
            layer_graph(m, s, L, l, &s->dn[l], s->dn_Smid[l], s->dn_cmid[l], T > 2 ? s->dn_Smid2[l] : NULL,
                        T > 2 ? s->dn_cmid2[l] : NULL, NULL, s->d_posv, T, s->pf_h, &o_prev, &winj_prev, any_cpu);
        else
            layer_graph(m, s, L, l, NULL, NULL, NULL, NULL, NULL, &s->qsa[l], s->d_posv, T, s->pf_h, &o_prev,
                        &winj_prev, any_cpu);
    }
    /* the mixer's norm injects the last layer's output into pf_h: H rows for the MTP */
    hc_block(T, &m->mixer, s->pf_h, o_prev, winj_prev, s->pf_nx, s->pf_nx_q8, s->pf_bpart, s->pf_d,
             s->pf_a_q8, s->pf_u, s->pf_mix, s->pf_mix_q8, NULL, st);
    CK(cudaMemcpyAsync(s->mtp_hin, s->pf_h, 4 * (size_t)T * QW_HC_HIDDEN, cudaMemcpyDeviceToDevice, st));
    lm_head(m, s, T, s->pf_mix, s->pf_mix_q8, s->spec_logits, st);
    KC(qw_pos_advance(s->d_pos, T, st));
}

/* MTP head over 1 row from (hin, token at tok_dev) at MTP slot posv -> argmax into draft_out.
 * h: residual buffer (in/out). */
static void mtp_tail(qw_model *m, qw_state *s, int T, const float *o, const float *w, int32_t *draft_out,
                     float *prob_out) {
    cudaStream_t st = s->st;
    hc_block(1, &m->mtp_mixer, s->mtp_x + (size_t)(T - 1) * QW_HC_HIDDEN, o + (size_t)(T - 1) * QW_HIDDEN,
             w + 4 * (T - 1), s->nx, s->nx_q8, s->bpart, s->d, s->a_q8, s->u, s->mix, s->mix_q8, NULL, st);
    if (m->draft_lm) KC(rq_gemv(RQ_Q4_K, m->draft_lm, m->draft_vocab, QW_HIDDEN, s->mix, s->mix_q8, s->draft_logits, st));
    else KC(rq_gemv(RQ_Q6_K, m->lm_head, m->draft_vocab, QW_HIDDEN, s->mix, s->mix_q8, s->draft_logits, st));
    KC(qw_argmax_prob(s->draft_logits, m->draft_vocab, draft_out, prob_out, s->topk_ws, st));
    if (m->draft_perm) KC(qw_map_ids(1, draft_out, m->draft_perm, st));   /* draft row -> token id */
}

/* MTP graph over T confirmed rows (mtp_hin, mtp_tok) at MTP slots n_mtp.. -> draft_dev[0]; with
 * spec_nd == 2 a chained pass (the MTP's own residual of the last row + draft 0, at the next slot,
 * which the next real row overwrites) -> draft_dev[1]. */
static void enqueue_mtp(qw_model *m, qw_state *s, int T) {
    cudaStream_t st = s->st;
    const int any_cpu = any_cpu_experts(m);
    posv_init(s->d_mpos, s->d_mposv, T + 1, st);
    mtp_input(m, s, T, s->mtp_hin, s->mtp_tok_dev);
    const float *o = NULL, *w = NULL;
    layer_graph(m, s, &m->mtp, m->n_layers, NULL, NULL, NULL, NULL, NULL, &s->mtp_qsa, s->d_mposv, T, s->mtp_x,
                &o, &w, any_cpu);
    float *probs = (float *)(s->draft_dev + 2);
    mtp_tail(m, s, T, o, w, s->draft_dev, probs);    /* also injects o into mtp_x row T-1 */
    if (s->spec_nd == 2) {
        float *h2 = s->mtp_hin + (size_t)QW_MOE_SYNC_TMAX * QW_HC_HIDDEN;
        CK(cudaMemcpyAsync(h2, s->mtp_x + (size_t)(T - 1) * QW_HC_HIDDEN, 4 * QW_HC_HIDDEN, cudaMemcpyDeviceToDevice, st));
        mtp_input(m, s, 1, h2, s->draft_dev);
        o = NULL; w = NULL;
        layer_graph(m, s, &m->mtp, m->n_layers, NULL, NULL, NULL, NULL, NULL, &s->mtp_qsa, s->d_mposv + T, 1,
                    s->mtp_x, &o, &w, any_cpu);
        mtp_tail(m, s, 1, o, w, s->draft_dev + 1, probs + 1);
    }
    KC(qw_pos_advance(s->d_mpos, T, st));
}

static void run_graph(qw_model *m, qw_state *s, cudaGraphExec_t *g, int *ok, void (*enq)(qw_model *, qw_state *, int),
                      int arg) {
    if (!*ok) {
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(s->st, cudaStreamCaptureModeThreadLocal));
        enq(m, s, arg);
        CK(cudaStreamEndCapture(s->st, &gr));
        CK(cudaGraphInstantiate(g, gr, 0));
        CK(cudaGraphDestroy(gr));
        *ok = 1;
    }
    static cudaEvent_t e0, e1; static int ev_init;
    if (!ev_init) { CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); ev_init = 1; }
    double l0 = spec_now();
    CK(cudaEventRecord(e0, s->st));
    CK(cudaGraphLaunch(*g, s->st));
    if (s->ple_pending_n) { ple_publish(m, s, s->ple_pending, s->ple_pending_n); s->ple_pending_n = 0; }
    CK(cudaEventRecord(e1, s->st));
    double l1 = spec_now();
    CK(cudaEventRecord(s->ev_done, s->st));
    serve_cpu_experts(m, s);
    CK(cudaGetLastError());
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    qw_launch_t[0] += l1 - l0; qw_launch_t[1] += spec_now() - l1; qw_launch_t[2] += 1; qw_launch_t[3] += ms * 1e-3;
}

/* T confirmed MTP rows -> drafts */
static void mtp_step(qw_model *m, qw_state *s, int T, int32_t *drafts) {
    run_graph(m, s, &s->g_mtp[T], &s->g_mtp_ok[T], enqueue_mtp, T);
    s->n_mtp += T;
    drafts[0] = s->draft_host[0];
    drafts[1] = s->spec_nd == 2 ? s->draft_host[1] : 0;
    s->draft_p[0] = ((const float *)(s->draft_host + 2))[0];
    s->draft_p[1] = s->spec_nd == 2 ? ((const float *)(s->draft_host + 2))[1] : 0.f;
}

int qw_spec_init(qw_model *m, qw_state *s, int n_draft) {
    if (!m->has_mtp) { fprintf(stderr, "spec: model has no MTP head loaded\n"); return -1; }
    s->spec = 1;
    s->spec_nd = n_draft == 1 ? 1 : 2;
    s->spec_c = getenv("QW_SPEC_C") ? (float)atof(getenv("QW_SPEC_C")) : 0.17f;
    s->d_posv = dalloc(16); s->d_mpos = dalloc(4); s->d_mposv = dalloc(16);
    qsa_alloc_kv(s, &s->mtp_qsa);
    s->mtp_qsa.ik = dalloc((size_t)(s->max_ctx / 4) * QW_IDX_HEAD_DIM * 2);
    s->mtp_qsa.tail = dalloc(sizeof(float) * 4 * QW_IDX_HEAD_DIM);
    s->mtp_qsa.max_ctx = s->max_ctx;
    s->mtp_qsa.rdelta = s->d_rdelta;
    const size_t nS = sizeof(float) * QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM, nc = sizeof(float) * QW_LA_CONV_DIM * 4;
    for (int l = 0; l < m->n_layers; l++)
        if (!m->L[l].is_attn) {
            s->dn_SB[l][0] = s->dn[l].S; s->dn_cB[l][0] = s->dn[l].conv;
            for (int b = 1; b < 3; b++) {
                if (b == 2 && s->spec_nd < 2) { s->dn_SB[l][b] = NULL; s->dn_cB[l][b] = NULL; continue; }
                s->dn_SB[l][b] = dalloc(nS); s->dn_cB[l][b] = dalloc(nc);
            }
        }
    s->dn_bi[0] = 0; s->dn_bi[1] = 1; s->dn_bi[2] = 2;
    dn_bind(m, s);
    size_t rows = (size_t)s->pf_max + 1;
    s->mtp_x = dalloc(4 * rows * QW_HC_HIDDEN); s->mtp_hin = dalloc(4 * rows * QW_HC_HIDDEN);
    s->mtp_tmp = dalloc(4 * rows * QW_HC_HIDDEN); s->mtp_fe = dalloc(4 * rows * QW_HC_HIDDEN);
    s->mtp_hlast = dalloc(4 * QW_HC_HIDDEN);
    void *dp;
    s->mtp_tok_host = halloc_mapped(4 * rows, &dp); s->mtp_tok_dev = dp;
    s->draft_host = halloc_mapped(16, &dp); s->draft_dev = dp;
    s->spec_logits = dalloc(4 * (size_t)QW_MOE_SYNC_TMAX * m->vocab);
    s->draft_logits = dalloc(4 * (size_t)m->draft_vocab);
    CK(cudaDeviceSynchronize());
    return 0;
}

int qw_spec_start(qw_model *m, qw_state *s, int32_t first, int32_t *drafts) {
    if (!s->mtp_pending) { fprintf(stderr, "spec: no pending MTP row (prefill first)\n"); return -1; }
    if (s->n_past + 1 > s->max_ctx) { fprintf(stderr, "context full (%d)\n", s->max_ctx); return -1; }
    CK(cudaMemcpyAsync(s->mtp_hin, s->mtp_hlast, 4 * QW_HC_HIDDEN, cudaMemcpyDeviceToDevice, s->st));
    s->mtp_tok_host[0] = first;
    s->mtp_pending = 0;
    mtp_step(m, s, 1, drafts);
    return 0;
}

double qw_spec_t[4];   /* verify, sample, mtp, total (s) */

int qw_spec_step(qw_model *m, qw_state *s, int32_t cur, const int32_t *drafts, qw_sample_fn fn, void *ctx,
                 int32_t out[3], int32_t *next) {
    /* second draft only when its expected gain beats the cost of the larger verify:
     * P(both accepted) / (1 + P(first accepted)) > spec_c, with the MTP's own probabilities */
    const float p1 = s->draft_p[0], p2 = s->draft_p[1];
    const int nd = s->spec_nd == 2 && p1 * p2 > s->spec_c * (1.f + p1) ? 2 : 1, T = nd + 1;
    s->spec_nd2 += nd == 2;
    /* + 1: the chained MTP pass writes MTP slot n_past + k + 1 */
    if (s->n_past + T + 1 > s->max_ctx) { fprintf(stderr, "context full (%d)\n", s->max_ctx); return -1; }
    double t0 = spec_now();
    s->tok_host[0] = cur;
    for (int i = 0; i < nd; i++) s->tok_host[1 + i] = drafts[i];
    int64_t ctx_save[2] = {0, 0};
    if (m->ple_layer >= 0) {
        uint64_t rows[QW_MOE_SYNC_TMAX * QW_NGRAM_HEADS];
        memcpy(ctx_save, m->ple.ctx, sizeof ctx_save);
        ple_host_rows(&m->ple, s->tok_host, T, rows);
        if (s->ple_async) { memcpy(s->ple_pending, rows, sizeof(uint64_t) * T * QW_NGRAM_HEADS); s->ple_pending_n = T * QW_NGRAM_HEADS; }
        else ple_publish(m, s, rows, T * QW_NGRAM_HEADS);
    }
    const int gi = (nd - 1) * 9 + s->dn_bi[0] * 3 + s->dn_bi[1];
    run_graph(m, s, &s->g_verify[gi], &s->g_verify_ok[gi], enqueue_verify, T);
    double t1 = spec_now();
    s->spec_steps++;
    /* exact acceptance: row r's sample is the true next token; continue while it equals the draft */
    int k = 0;                       /* accepted drafts */
    for (;;) {
        out[k] = fn(ctx, s->spec_logits + (size_t)k * m->vocab);
        if (k < nd && out[k] == drafts[k]) { k++; continue; }
        break;
    }
    double t2 = spec_now();
    s->spec_acc += k > 0; s->spec_acc2 += k > 1; s->spec_tok += k + 1;
    s->n_past += k + 1;
    if (k < nd) {
        /* rollback to the state after row k */
        KC(qw_pos_advance(s->d_pos, k + 1 - T, s->st));
        const int b = s->dn_bi[0], m0 = s->dn_bi[1], m1 = s->dn_bi[2];
        if (k == 0) { s->dn_bi[0] = m0; s->dn_bi[1] = b; s->dn_bi[2] = m1; }
        else        { s->dn_bi[0] = m1; s->dn_bi[1] = b; s->dn_bi[2] = m0; }
        dn_bind(m, s);
        if (m->ple_layer >= 0) {
            uint64_t rows[QW_MOE_SYNC_TMAX * QW_NGRAM_HEADS];
            memcpy(m->ple.ctx, ctx_save, sizeof ctx_save);
            ple_host_rows(&m->ple, s->tok_host, k + 1, rows);
        }
    }
    if (m->ple_layer >= 0 && s->ple_prefetch) {   /* next step's first token is out[k]: start its PLE reads now */
        uint64_t nr[QW_NGRAM_HEADS];
        ple_host_rows_peek(&m->ple, out[k], nr);
        ple_host_prefetch(&m->ple, nr, QW_NGRAM_HEADS);
    }
    /* MTP rows P..P+k with the confirmed next tokens out[0..k] */
    for (int i = 0; i <= k; i++) s->mtp_tok_host[i] = out[i];
    mtp_step(m, s, k + 1, next);
    double t3 = spec_now();
    qw_spec_t[0] += t1 - t0; qw_spec_t[1] += t2 - t1; qw_spec_t[2] += t3 - t2; qw_spec_t[3] += t3 - t0;
    return k + 1;
}

int qw_prefill(qw_model *m, qw_state *s, const int32_t *toks, int T) {
    if (s->n_past + T > s->max_ctx) { fprintf(stderr, "context full\n"); return -1; }
    if (m->ple_layer >= 0 && T > s->pf_max && !getenv("QW_NO_PLE_PREFETCH")) {
        /* readahead of the PLE rows of every later chunk now: their NVMe reads overlap the first chunks */
        ple_host_t tmp = m->ple;
        uint64_t *rows = malloc(sizeof(uint64_t) * (size_t)T * QW_NGRAM_HEADS);
        ple_host_rows(&tmp, toks, T, rows);
        ple_host_prefetch(&m->ple, rows + (size_t)s->pf_max * QW_NGRAM_HEADS, (T - s->pf_max) * QW_NGRAM_HEADS);
        free(rows);
    }
    return qw_prefill_mm(m, s, toks, T, NULL, 0);
}

int qw_prefill_mm(qw_model *m, qw_state *s, const int32_t *toks, int T, const qw_mm_image *imgs, int nimg) {
    if (s->n_past + T > s->max_ctx) { fprintf(stderr, "context full\n"); return -1; }
    const int P = s->n_past, P0 = P & ~3;
    const int32_t *orig = toks;
    int has_img = 0;
    for (int i = 0; i < T; i++) if (toks[i] < 0) { has_img = 1; break; }
    const int use_rp = has_img || s->rdelta != 0 || s->mm_tail_slot >= 0;
    int32_t *real = NULL, *rp = NULL;
    const qw_mm_image **img_of = NULL;
    int r_next = P - s->rdelta;
    if (use_rp) {
        /* rope positions of slots P0 .. P+T-1 (Qwen get_rope_index): text rows count up from r_next; an image
         * of LLM grid lh x lw starting at r gets (r, r + i, r + j) and the next text row is r + max(lh, lw) */
        real = malloc(4 * (size_t)T);
        rp = malloc(12 * ((size_t)T + 4));
        img_of = calloc(T, sizeof *img_of);
        for (int q = P0; q < P; q++) {
            int32_t *r = rp + 3 * (q - P0);
            if (q == s->mm_tail_slot) memcpy(r, s->mm_tail_rpos, 12);
            else r[0] = r[1] = r[2] = q - s->rdelta;
        }
        const qw_mm_image *cur = NULL; int start = 0;
        for (int i = 0; i < T; i++) {
            int32_t *r = rp + 3 * (P + i - P0);
            const int32_t t = toks[i];
            if (t >= 0) {
                if (cur) { free(real); free(rp); free(img_of); return -2; }   /* image run cut short */
                real[i] = t;
                r[0] = r[1] = r[2] = r_next++;
                continue;
            }
            const uint32_t key = qw_img_tok_key(t);
            const int idx = qw_img_tok_idx(t);
            if (idx == 0) {
                if (cur) { free(real); free(rp); free(img_of); return -2; }
                for (int k = 0; k < nimg; k++) if ((imgs[k].key & 0x7FFFFu) == key) { cur = &imgs[k]; break; }
                if (!cur || !cur->emb) { free(real); free(rp); free(img_of); return -2; }
                start = r_next;
            } else if (!cur || (cur->key & 0x7FFFFu) != key) { free(real); free(rp); free(img_of); return -2; }
            const int lw = cur->gw / 2, lh = cur->gh / 2, n = lh * lw;
            if (idx >= n) { free(real); free(rp); free(img_of); return -2; }
            real[i] = QW_TOK_IMAGE_PAD;
            img_of[i] = cur;
            r[0] = start; r[1] = start + idx / lw; r[2] = start + idx % lw;
            if (idx == n - 1) { r_next = start + (lh > lw ? lh : lw); cur = NULL; }
        }
        if (cur) { free(real); free(rp); free(img_of); return -2; }
        toks = real;
    }
    if (m->ple_layer >= 0 && T > s->pf_max && !getenv("QW_NO_PLE_PREFETCH")) {
        /* readahead of the PLE rows of every later chunk now: their NVMe reads overlap the first chunks */
        ple_host_t tmp = m->ple;
        uint64_t *rows = malloc(sizeof(uint64_t) * (size_t)T * QW_NGRAM_HEADS);
        ple_host_rows(&tmp, toks, T, rows);
        ple_host_prefetch(&m->ple, rows + (size_t)s->pf_max * QW_NGRAM_HEADS, (T - s->pf_max) * QW_NGRAM_HEADS);
        free(rows);
    }
    for (int i = 0; i < T; i += s->pf_max) {
        int n = T - i < s->pf_max ? T - i : s->pf_max;
        int rp_p0 = -1, n_img = 0;
        if (use_rp) {
            const int Pc = P + i, p0c = Pc & ~3;
            rp_p0 = p0c;
            CK(cudaMemcpyAsync(s->pf_rpos, rp + 3 * (p0c - P0), 12 * (size_t)(Pc + n - p0c), cudaMemcpyHostToDevice, s->st));
            for (int t = 0; t < n; t++) {
                const qw_mm_image *im = img_of[i + t];
                if (!im) continue;
                s->mm_rows_host[n_img] = t;
                memcpy(s->mm_emb_host + (size_t)n_img * QW_HIDDEN, im->emb + (size_t)qw_img_tok_idx(orig[i + t]) * QW_HIDDEN,
                       sizeof(float) * QW_HIDDEN);
                n_img++;
            }
        }
        prefill_chunk(m, s, toks + i, n, i + n == T, rp_p0, n_img);
    }
    if (use_rp) {
        s->rdelta = P + T - r_next;
        CK(cudaMemcpyAsync(s->d_rdelta, &s->rdelta, 4, cudaMemcpyHostToDevice, s->st));
        const int tail = (P + T) & ~3;
        const int32_t *r = rp + 3 * (tail - P0);
        if (r[0] == r[1] && r[1] == r[2] && r[0] == tail - s->rdelta) s->mm_tail_slot = -1;
        else { s->mm_tail_slot = tail; memcpy(s->mm_tail_rpos, r, 12); }
        CK(cudaStreamSynchronize(s->st));
        free(real); free(rp); free(img_of);
    }
    return 0;
}

int qw_get_logits(qw_model *m, qw_state *s, float *dst) {
    CK(cudaMemcpy(dst, s->logits, 4 * (size_t)m->vocab, cudaMemcpyDeviceToHost));
    return 0;
}

/* ------------------------------------------------------------ state snapshots
 * Everything that depends on the token history and is not indexed by position: DeltaNet recurrent and
 * conv states, QSA indexer tails, the PLE conv ring and n-gram context, the position, and the MTP head's
 * position / tail / pending row.  KV caches (QSA k, v, pooled ik; MTP KV) are indexed by position: the
 * entries below the restored position are untouched by later tokens, the ones above are rewritten.     */
static size_t snap_layout(qw_model *m, qw_state *s, size_t *off_mtp) {
    size_t b = 64;   /* header: n_past, n_mtp, mtp_pending, ple ctx */
    for (int l = 0; l < m->n_layers; l++)
        b += m->L[l].is_attn ? sizeof(float) * 4 * QW_IDX_HEAD_DIM
                             : sizeof(float) * ((size_t)QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM + QW_LA_CONV_DIM * 4);
    b += sizeof(float) * 9 * QW_HC_HIDDEN;
    *off_mtp = b;
    if (s->spec) b += sizeof(float) * (4 * QW_IDX_HEAD_DIM + QW_HC_HIDDEN);
    b += sizeof(float) * (size_t)m->vocab;   /* logits after the last token: lets an identical prompt skip prefill */
    return b;
}
size_t qw_snapshot_bytes(qw_model *m, qw_state *s) { size_t o; return snap_layout(m, s, &o); }

int qw_snapshot_save(qw_model *m, qw_state *s, void *host) {
    size_t om; snap_layout(m, s, &om);
    uint8_t *p = host;
    int64_t *hdr = (int64_t *)p;
    hdr[0] = s->n_past; hdr[1] = s->n_mtp; hdr[2] = s->mtp_pending;
    hdr[3] = m->ple_layer >= 0 ? m->ple.ctx[0] : 0; hdr[4] = m->ple_layer >= 0 ? m->ple.ctx[1] : 0;
    hdr[5] = s->rdelta; hdr[6] = s->mm_tail_slot;
    hdr[7] = (int64_t)(((uint64_t)(uint32_t)s->mm_tail_rpos[0] & 0x1FFFFF) | (((uint64_t)(uint32_t)s->mm_tail_rpos[1] & 0x1FFFFF) << 21) |
                       (((uint64_t)(uint32_t)s->mm_tail_rpos[2] & 0x1FFFFF) << 42));
    p += 64;
#define SV(dev, n) do { CK(cudaMemcpyAsync(p, dev, n, cudaMemcpyDeviceToHost, s->st)); p += (n); } while (0)
    for (int l = 0; l < m->n_layers; l++) {
        if (m->L[l].is_attn) SV(s->qsa[l].tail, sizeof(float) * 4 * QW_IDX_HEAD_DIM);
        else {
            SV(s->dn[l].S, sizeof(float) * QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM);
            SV(s->dn[l].conv, sizeof(float) * QW_LA_CONV_DIM * 4);
        }
    }
    SV(s->ple_ring, sizeof(float) * 9 * QW_HC_HIDDEN);
    if (s->spec) {
        SV(s->mtp_qsa.tail, sizeof(float) * 4 * QW_IDX_HEAD_DIM);
        SV(s->mtp_hlast, sizeof(float) * QW_HC_HIDDEN);
    }
    SV(s->logits, sizeof(float) * (size_t)m->vocab);
#undef SV
    CK(cudaStreamSynchronize(s->st));
    return (size_t)(p - (uint8_t *)host) == qw_snapshot_bytes(m, s) ? 0 : -1;
}

int qw_snapshot_restore(qw_model *m, qw_state *s, const void *host) {
    const uint8_t *p = host;
    const int64_t *hdr = (const int64_t *)p;
    CK(cudaStreamSynchronize(s->st));
    s->n_past = (int)hdr[0];
    if (m->ple_layer >= 0) { m->ple.ctx[0] = hdr[3]; m->ple.ctx[1] = hdr[4]; }
    s->rdelta = (int)hdr[5]; s->mm_tail_slot = (int)hdr[6];
    for (int i = 0; i < 3; i++) s->mm_tail_rpos[i] = (int32_t)(((uint64_t)hdr[7] >> (21 * i)) & 0x1FFFFF);
    CK(cudaMemcpyAsync(s->d_rdelta, &s->rdelta, 4, cudaMemcpyHostToDevice, s->st));
    p += 64;
#define RS(dev, n) do { CK(cudaMemcpyAsync(dev, p, n, cudaMemcpyHostToDevice, s->st)); p += (n); } while (0)
    for (int l = 0; l < m->n_layers; l++) {
        if (m->L[l].is_attn) RS(s->qsa[l].tail, sizeof(float) * 4 * QW_IDX_HEAD_DIM);
        else {
            RS(s->dn[l].S, sizeof(float) * QW_LA_V_HEADS * QW_LA_HEAD_DIM * QW_LA_HEAD_DIM);
            RS(s->dn[l].conv, sizeof(float) * QW_LA_CONV_DIM * 4);
        }
    }
    RS(s->ple_ring, sizeof(float) * 9 * QW_HC_HIDDEN);
    if (s->spec) {
        RS(s->mtp_qsa.tail, sizeof(float) * 4 * QW_IDX_HEAD_DIM);
        RS(s->mtp_hlast, sizeof(float) * QW_HC_HIDDEN);
        s->n_mtp = (int)hdr[1]; s->mtp_pending = (int)hdr[2];
        int32_t mp = s->n_mtp;
        CK(cudaMemcpyAsync(s->d_mpos, &mp, 4, cudaMemcpyHostToDevice, s->st));
    }
    RS(s->logits, sizeof(float) * (size_t)m->vocab);
#undef RS
    int32_t pos = s->n_past;
    CK(cudaMemcpyAsync(s->d_pos, &pos, 4, cudaMemcpyHostToDevice, s->st));
    CK(cudaStreamSynchronize(s->st));
    return 0;
}

/* ---- KV cache rows <-> host (conversation parking)
 * Host layout for `cap` positions (cap % 4 == 0), per attention layer in order, then the MTP layer:
 *   K [heads][cap][row]  V [heads][cap][row]  (row = 256 B int8 or 512 B fp16)
 *   KS [heads][cap][16]  VS [heads][cap][16]  (int8 only: fp16 scale per 32 values)
 *   IK [cap/4][256]                           (pooled indexer keys, one row per complete group of 4)
 * The device layout is the same with max_ctx in place of cap, so rows [a, b) of each head are contiguous. */
static size_t kv_row_bytes(const qw_state *s) { return s->kv_q8 ? 256 : 512; }
static size_t kv_layer_bytes(const qw_state *s, size_t cap) {
    size_t b = 2 * (size_t)QW_ATT_KV_HEADS * cap * kv_row_bytes(s);
    if (s->kv_q8) b += 2 * (size_t)QW_ATT_KV_HEADS * cap * 16;
    return b + cap / 4 * QW_IDX_HEAD_DIM * 2;
}
size_t qw_kv_host_bytes(qw_model *m, qw_state *s, int cap) {
    int nl = s->spec ? 1 : 0;
    for (int l = 0; l < m->n_layers; l++) nl += m->L[l].is_attn;
    return (size_t)nl * kv_layer_bytes(s, (size_t)((cap + 3) & ~3));
}
/* dir 0: device -> host, 1: host -> device */
static void kv_copy_layer(qw_state *s, qw_qsa_state *q, uint8_t *h, size_t cap, int a, int b, int dir) {
    a &= ~3;
    if (b <= a) return;
    const size_t mc = (size_t)s->max_ctx, rb = kv_row_bytes(s), n = (size_t)(b - a);
    const enum cudaMemcpyKind k = dir ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
#define KVC(dev, host, bytes) CK(cudaMemcpyAsync(dir ? (void *)(dev) : (void *)(host), dir ? (const void *)(host) : (const void *)(dev), bytes, k, s->st))
    uint8_t *hp = h;
    void *arr[4] = { q->k, q->v, q->ks, q->vs };
    const size_t rbs[4] = { rb, rb, 16, 16 };
    for (int i = 0; i < (s->kv_q8 ? 4 : 2); i++) {
        for (int g = 0; g < QW_ATT_KV_HEADS; g++)
            KVC((uint8_t *)arr[i] + ((size_t)g * mc + a) * rbs[i], hp + ((size_t)g * cap + a) * rbs[i], n * rbs[i]);
        hp += (size_t)QW_ATT_KV_HEADS * cap * rbs[i];
    }
    const size_t g0 = (size_t)a / 4, g1 = (size_t)b / 4, ikr = QW_IDX_HEAD_DIM * 2;
    if (g1 > g0) KVC((uint8_t *)q->ik + g0 * ikr, hp + g0 * ikr, (g1 - g0) * ikr);
#undef KVC
}
static int kv_copy(qw_model *m, qw_state *s, void *host, int cap, int a, int b, int ma, int mb, int dir) {
    if (cap & 3 || b > cap || mb > cap || b > s->max_ctx || mb > s->max_ctx) return -1;
    if (!dir) CK(cudaStreamSynchronize(s->st));
    uint8_t *h = host;
    const size_t lb = kv_layer_bytes(s, (size_t)cap);
    for (int l = 0; l < m->n_layers; l++)
        if (m->L[l].is_attn) { kv_copy_layer(s, &s->qsa[l], h, (size_t)cap, a, b, dir); h += lb; }
    if (s->spec) kv_copy_layer(s, &s->mtp_qsa, h, (size_t)cap, ma, mb, dir);
    CK(cudaStreamSynchronize(s->st));
    return 0;
}
int qw_kv_save(qw_model *m, qw_state *s, void *host, int cap, int a, int b, int ma, int mb) {
    return kv_copy(m, s, host, cap, a, b, ma, mb, 0);
}
int qw_kv_restore(qw_model *m, qw_state *s, const void *host, int cap, int a, int b, int ma, int mb) {
    return kv_copy(m, s, (void *)host, cap, a, b, ma, mb, 1);
}
int qw_n_mtp(const qw_state *s) { return s->spec ? s->n_mtp : 0; }

/* ---- vision tower scratch: the prefill buffers are idle while an image is encoded (between prefills) */
int qw_vis_scratch_lend(qw_model *m, qw_state *s, size_t unit_bytes, void *scp) {
    (void)m;
    qw_vis_scratch *sc = scp;
    memset(sc, 0, sizeof *sc);
    const size_t T = (size_t)s->pf_max;
    sc->x = s->pf_ple_kv;  sc->x_bytes = 4 * T * (QW_HC_HIDDEN + QW_HIDDEN);
    sc->ln = s->pf_nx;     sc->ln_bytes = 4 * T * QW_HC_HIDDEN;
    sc->q = s->pf_proj;    sc->q_bytes = 4 * T * PROJ_LD;
    sc->k = s->pf_h;       sc->k_bytes = 4 * T * QW_HC_HIDDEN;
    sc->v = s->pf_u;       sc->v_bytes = 4 * T * QW_HC_HIDDEN;
    if (s->xs_on && (size_t)s->xs_k * QW_EXPERT_BYTES >= unit_bytes) {
        sc->w[0] = s->xs_buf[0]; sc->w[1] = s->xs_buf[1];
        sc->w_bytes = (size_t)s->xs_k * QW_EXPERT_BYTES;
    } else {   /* QW_NO_XS: own stream buffers (VRAM taken from the experts) */
        sc->w[0] = dalloc(unit_bytes); sc->w[1] = dalloc(unit_bytes);
        sc->w_bytes = unit_bytes;
    }
    sc->small_bytes = 40 * (sc->x_bytes / (4 * 1152));
    sc->small = dalloc(sc->small_bytes);
    return 0;
}
