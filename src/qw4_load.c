/*
 * qw4_load.c — loads the RQ files: dense weights to a VRAM arena, embedding
 * table to pinned mapped host memory, routed experts split between VRAM
 * (hottest first) and huge-page host RAM (computed by the CPU).
 */
#define _GNU_SOURCE
#include "qw4.h"
#include "quants.h"
#include <pthread.h>

/* Q6_K -> Q4_K re-quantization of the draft lm_head rows, split over threads */
typedef struct { const uint8_t *src; uint8_t *dst; size_t rb, qb, i0, i1; } draft_q4_job;
static void *draft_q4_worker(void *arg) {
    const draft_q4_job *j = arg;
    float row[QW_HIDDEN];
    for (size_t i = j->i0; i < j->i1; i++) {
        rq_dequantize_row(RQ_Q6_K, j->src + j->rb * i, row, QW_HIDDEN);
        rq_quantize_row(RQ_Q4_K, row, j->dst + j->qb * i, QW_HIDDEN);
    }
    return NULL;
}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cuda_runtime_api.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

#define PFX "model.language_model."
#define GU_BYTES ((size_t)2 * QW_MOE_INTER * (QW_HIDDEN / QK_K) * sizeof(block_q4_K))   /* 1,179,648 */
#define DN_BYTES ((size_t)QW_HIDDEN * (QW_MOE_INTER / QK_K) * sizeof(block_q5_K))       /*   720,896 */

/* ------------------------------------------------------------ dense arena */
static uint8_t *g_arena; static size_t g_arena_size, g_arena_used;
static void **g_devptr;     /* per core tensor index */

static int is_expert(const char *n) { return strstr(n, ".mlp.experts.") != NULL; }
static int g_load_mtp;
static int is_skipped(const char *n) {
    return (!g_load_mtp && strncmp(n, "mtp.", 4) == 0) || strstr(n, "embed_tokens") || strstr(n, "ngram_embedding") ||
           strstr(n, "layer_multipliers") || strstr(n, "ngram_heads_");
}

/* dense Q8_0 projections come from the Q6_P overlay (models/qwen4-dense6.rq, tools/requant6) when it is open */
int qw_dense_type = RQ_Q8_0;
int qw_hc_up_perm;   /* HC up rows permuted (set once the Q6_P overlay is open, unless QW_NO_HCUP) */
static rq_file_t g_d6; static int g_d6_open;
static const void *dev_tensor(qw_model *m, const char *name, int type) {
    const rq_tensor_t *t = rq_need(&m->core, name, type);
    size_t idx = (size_t)(t - m->core.t);
    if (g_devptr[idx]) return g_devptr[idx];
    const void *src = rq_data(&m->core, t);
    size_t nb = t->nbytes;
    if (g_d6_open && type == RQ_Q8_0) {
        const rq_tensor_t *t6 = rq_need(&g_d6, name, RQ_Q6_P);
        src = rq_data(&g_d6, t6); nb = t6->nbytes;
    }
    size_t off = (g_arena_used + 255) & ~(size_t)255;
    if (off + nb > g_arena_size) { fprintf(stderr, "arena overflow at %s\n", name); exit(1); }
    CK(cudaMemcpy(g_arena + off, src, nb, cudaMemcpyHostToDevice));
    g_arena_used = off + nb;
    g_devptr[idx] = g_arena + off;
    return g_devptr[idx];
}

static const char *g_lpre;   /* layer prefix used by lw(), e.g. "model.language_model.layers.3." */
static const void *lw(qw_model *m, int l, const char *suffix, int type) {
    (void)l;
    char name[RQ_NAME_MAX];
    snprintf(name, sizeof name, "%s%s", g_lpre, suffix);
    return dev_tensor(m, name, type);
}

static void load_hc(qw_model *m, qw_hc_w *hc, const char *prefix, int with_inject) {
    char n[RQ_NAME_MAX];
    snprintf(n, sizeof n, "%s.hc_norm.weight", prefix);               hc->hc_norm = dev_tensor(m, n, RQ_F32);
    snprintf(n, sizeof n, "%s.input_mix_weight_down.weight", prefix); hc->down = dev_tensor(m, n, RQ_Q8_0);
    snprintf(n, sizeof n, "%s.input_mix_weight_up.weight", prefix);   hc->up = dev_tensor(m, n, RQ_Q8_0);
    if (qw_hc_up_perm) {   /* rows to (position j, stream s) order: row 4j+s = row 2048s+j (rq_hc_up_mix) */
        const size_t rb = QW_HC_RANK / 64 * 52;
        uint8_t *src = malloc(rb * QW_HC_HIDDEN), *dst = malloc(rb * QW_HC_HIDDEN);
        CK(cudaMemcpy(src, hc->up, rb * QW_HC_HIDDEN, cudaMemcpyDeviceToHost));
        for (int j = 0; j < QW_HIDDEN; j++)
            for (int s4 = 0; s4 < QW_HC; s4++) memcpy(dst + rb * (4 * j + s4), src + rb * ((size_t)s4 * QW_HIDDEN + j), rb);
        CK(cudaMemcpy((void *)hc->up, dst, rb * QW_HC_HIDDEN, cudaMemcpyHostToDevice));
        free(src); free(dst);
    }
    if (with_inject) { snprintf(n, sizeof n, "%s.block_inject_weight.weight", prefix); hc->inject = dev_tensor(m, n, RQ_F32); }
    else hc->inject = NULL;
}

/* one decoder layer by tensor-name prefix (e.g. PFX "layers.3." or "mtp.layers.0.") */
static void load_layer(qw_model *m, qw_layer *L, const char *pre, int with_ple) {
    char name[RQ_NAME_MAX], hp[RQ_NAME_MAX];
    const int l = 0;
    g_lpre = pre;
    snprintf(name, sizeof name, "%slinear_attn.in_proj_qkv.weight", pre);
    L->is_attn = rq_find(&m->core, name) == NULL;
    snprintf(hp, sizeof hp, "%sattn_hyper_connection", pre); load_hc(m, &L->hc_attn, hp, 1);
    snprintf(hp, sizeof hp, "%smlp_hyper_connection", pre);  load_hc(m, &L->hc_mlp, hp, 1);
    if (!L->is_attn) {
        L->dn_qkv = lw(m, l, "linear_attn.in_proj_qkv.weight", RQ_Q8_0);
        L->dn_z   = lw(m, l, "linear_attn.in_proj_z.weight", RQ_Q8_0);
        L->dn_a   = lw(m, l, "linear_attn.in_proj_a.weight", RQ_Q8_0);
        L->dn_b   = lw(m, l, "linear_attn.in_proj_b.weight", RQ_Q8_0);
        L->dn_out = lw(m, l, "linear_attn.out_proj.weight", RQ_Q8_0);
        L->dn.conv_w  = lw(m, l, "linear_attn.conv1d.weight", RQ_F32);
        L->dn.A_log   = lw(m, l, "linear_attn.A_log", RQ_F32);
        L->dn.dt_bias = lw(m, l, "linear_attn.dt_bias", RQ_F32);
        L->dn.norm_w  = lw(m, l, "linear_attn.norm.weight", RQ_F32);
    } else {
        L->q   = lw(m, l, "self_attn.q_proj.weight", RQ_Q8_0);
        L->k   = lw(m, l, "self_attn.k_proj.weight", RQ_Q8_0);
        L->v   = lw(m, l, "self_attn.v_proj.weight", RQ_Q8_0);
        L->o   = lw(m, l, "self_attn.o_proj.weight", RQ_Q8_0);
        L->iqk = lw(m, l, "self_attn.indexer.index_qk_proj.weight", RQ_Q8_0);
        L->qsa.q_norm  = lw(m, l, "self_attn.q_norm.weight", RQ_F32);
        L->qsa.k_norm  = lw(m, l, "self_attn.k_norm.weight", RQ_F32);
        L->qsa.iq_norm = lw(m, l, "self_attn.indexer.q_layernorm.weight", RQ_F32);
        L->qsa.ik_norm = lw(m, l, "self_attn.indexer.k_layernorm.weight", RQ_F32);
    }
    L->router  = lw(m, l, "mlp.gate.weight", RQ_BF16);
    L->sh_gate = lw(m, l, "mlp.shared_expert.gate_proj.weight", RQ_Q8_0);
    L->sh_up   = lw(m, l, "mlp.shared_expert.up_proj.weight", RQ_Q8_0);
    L->sh_down = lw(m, l, "mlp.shared_expert.down_proj.weight", RQ_Q8_0);
    L->sh_gate_w = lw(m, l, "mlp.shared_expert_gate.weight", RQ_F32);
    {   /* BF16 copy when exact (the checkpoint is bf16): lets the router GEMV compute the gate too */
        snprintf(name, sizeof name, "%smlp.shared_expert_gate.weight", pre);
        const rq_tensor_t *t = rq_need(&m->core, name, RQ_F32);
        const uint32_t *f = rq_data(&m->core, t);
        const size_t n = t->nbytes / 4;
        uint16_t *b = malloc(2 * n); int exact = 1;
        for (size_t i = 0; i < n; i++) { if (f[i] & 0xffff) exact = 0; b[i] = (uint16_t)(f[i] >> 16); }
        L->sh_gate_bf16 = NULL;
        if (exact) { void *d; CK(cudaMalloc(&d, 2 * n)); CK(cudaMemcpy(d, b, 2 * n, cudaMemcpyHostToDevice)); L->sh_gate_bf16 = d; }
        free(b);
    }
    if (with_ple) {
        L->has_ple = 1;
        L->ple_key = lw(m, l, "ple.key_proj.weight", RQ_Q8_0);
        L->ple_val = lw(m, l, "ple.value_proj.weight", RQ_Q8_0);
        L->ple.norm_key   = lw(m, l, "ple.norm_key.weight", RQ_F32);
        L->ple.norm_query = lw(m, l, "ple.norm_query.weight", RQ_F32);
        L->ple.norm_conv  = lw(m, l, "ple.norm_conv.weight", RQ_F32);
        L->ple.conv_w     = lw(m, l, "ple.conv1d.weight", RQ_F32);
    }
    (void)l;
}

int qw_load(qw_model *m, const char *core_path, const char *ple_path, const qw_opts *o) {
    memset(m, 0, sizeof *m);
    g_load_mtp = o->spec;
    if (rq_open(&m->core, core_path) || rq_open(&m->plef, ple_path)) return -1;
    {   /* Q6_P dense overlay: $QW_DENSE6, else qwen4-dense6.rq next to the core file; QW_DENSE8=1 disables */
        char d6[4096];
        const char *e = getenv("QW_DENSE6");
        if (e) snprintf(d6, sizeof d6, "%s", e);
        else {
            const char *sl = strrchr(core_path, '/');
            snprintf(d6, sizeof d6, "%.*sqwen4-dense6.rq", sl ? (int)(sl - core_path + 1) : 0, core_path);
        }
        if (!getenv("QW_DENSE8") && access(d6, R_OK) == 0) {
            if (rq_open(&g_d6, d6)) return -1;
            g_d6_open = 1;
            qw_dense_type = RQ_Q6_P;
            qw_hc_up_perm = !getenv("QW_NO_HCUP");
        }
        if (o->verbose) fprintf(stderr, "dense projections: %s\n", g_d6_open ? "Q6_P (qwen4-dense6.rq)" : "Q8_0");
    }
    CK(cudaSetDevice(0));
    CK(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleSpin));
    if (rq_gemv_init() || qw_core_init()) { fprintf(stderr, "kernel init failed\n"); return -1; }

    /* geometry */
    char name[RQ_NAME_MAX];
    for (m->n_layers = 0; m->n_layers < QW_MAX_LAYERS; m->n_layers++) {
        snprintf(name, sizeof name, PFX "layers.%d.mlp.gate.weight", m->n_layers);
        if (!rq_find(&m->core, name)) break;
    }
    const rq_tensor_t *tg = rq_need(&m->core, PFX "layers.0.mlp.gate.weight", RQ_BF16);
    m->n_experts = (int)tg->shape[0];
    const rq_tensor_t *te = rq_need(&m->core, PFX "embed_tokens.weight", RQ_Q8_0);
    m->vocab = (int)te->shape[0];
    m->ple_layer = -1;
    for (int l = 0; l < m->n_layers; l++) {
        snprintf(name, sizeof name, PFX "layers.%d.ple.key_proj.weight", l);
        if (rq_find(&m->core, name)) m->ple_layer = l;
    }
    if (o->verbose)
        fprintf(stderr, "model: %d layers, %d experts, vocab %d, PLE layer %d\n",
                m->n_layers, m->n_experts, m->vocab, m->ple_layer);

    /* dense arena size */
    g_devptr = calloc(m->core.n, sizeof *g_devptr);
    size_t total = 0;
    for (uint32_t i = 0; i < m->core.n; i++) {
        const char *n = m->core.t[i].name;
        if (is_expert(n) || is_skipped(n)) continue;
        const rq_tensor_t *t6 = g_d6_open && m->core.t[i].type == RQ_Q8_0 ? rq_find(&g_d6, n) : NULL;
        total += ((t6 ? t6->nbytes : m->core.t[i].nbytes) + 255) & ~(size_t)255;
    }
    g_arena_size = total + 4096;
    CK(cudaMalloc((void **)&g_arena, g_arena_size));
    m->dev_weights = g_arena; m->dev_weights_bytes = g_arena_size;

    char lpre[RQ_NAME_MAX];
    for (int l = 0; l < m->n_layers; l++) {
        snprintf(lpre, sizeof lpre, PFX "layers.%d.", l);
        load_layer(m, &m->L[l], lpre, l == m->ple_layer);
    }
    m->n_moe_layers = m->n_layers;
    if (o->spec && rq_find(&m->core, "mtp.fc_hidden.weight")) {
        m->has_mtp = 1;
        load_layer(m, &m->mtp, "mtp.layers.0.", 0);
        if (!m->mtp.is_attn) { fprintf(stderr, "MTP layer is not attention\n"); return -1; }
        m->mtp_fc_h = dev_tensor(m, "mtp.fc_hidden.weight", RQ_Q8_0);
        m->mtp_fc_e = dev_tensor(m, "mtp.fc_embedding.weight", RQ_Q8_0);
        m->mtp_norm_h = dev_tensor(m, "mtp.pre_fc_norm_hidden.weight", RQ_F32);
        const rq_tensor_t *tn = rq_need(&m->core, "mtp.pre_fc_norm_embedding.weight", RQ_F32);
        float w4[QW_HC_HIDDEN];
        for (int i = 0; i < QW_HC_HIDDEN; i++) w4[i] = ((const float *)rq_data(&m->core, tn))[i % QW_HIDDEN];
        CK(cudaMalloc((void **)&m->mtp_norm_e4, sizeof w4));
        CK(cudaMemcpy(m->mtp_norm_e4, w4, sizeof w4, cudaMemcpyHostToDevice));
        load_hc(m, &m->mtp_mixer, "mtp.hyper_connection_mixer", 0);
        m->n_moe_layers = m->n_layers + 1;
        m->draft_vocab = o->draft_vocab > 0 && o->draft_vocab < m->vocab ? o->draft_vocab : m->vocab;
    }
    load_hc(m, &m->mixer, PFX "hyper_connection_mixer", 0);
    m->lm_head = dev_tensor(m, "lm_head.weight", RQ_Q6_K);
    if ((o->spec || getenv("QW_DRAFT_ORDER_TEST")) && o->draft_order_path) {   /* _TEST: permuted lm_head without spec, for bit-exact checks */
        /* lm_head rows in draft order (most used tokens first; tools/draft_order): the MTP draft uses the
         * first draft_vocab rows, the full lm_head output is scattered back to token order */
        FILE *f = fopen(o->draft_order_path, "rb");
        int32_t *perm = malloc(4 * (size_t)m->vocab);
        uint8_t *seen = calloc(m->vocab, 1);
        int ok = f && fread(perm, 4, m->vocab, f) == (size_t)m->vocab && fgetc(f) == EOF;
        for (int i = 0; ok && i < m->vocab; i++) {
            if (perm[i] < 0 || perm[i] >= m->vocab || seen[perm[i]]) ok = 0; else seen[perm[i]] = 1;
        }
        if (f) fclose(f);
        free(seen);
        if (!ok) { fprintf(stderr, "%s: not a permutation of %d token ids, ignored\n", o->draft_order_path, m->vocab); free(perm); }
        else {
            const rq_tensor_t *t = rq_need(&m->core, "lm_head.weight", RQ_Q6_K);
            const size_t rb = rq_row_bytes(t);
            const uint8_t *src = rq_data(&m->core, t);
            uint8_t *tmp = malloc(rb * m->vocab);
            for (int i = 0; i < m->vocab; i++) memcpy(tmp + rb * i, src + rb * (size_t)perm[i], rb);
            CK(cudaMemcpy((void *)m->lm_head, tmp, rb * m->vocab, cudaMemcpyHostToDevice));
            const char *dq = getenv("QW_DRAFT_Q4");   /* default on; QW_DRAFT_Q4=0 keeps the Q6_K rows */
            if (o->spec && !(dq && dq[0] == '0') && m->draft_vocab < m->vocab) {
                /* 4-bit copy of the draft rows: the draft logits only rank candidates (verify decides) */
                const size_t qb = rq_row_size(RQ_Q4_K, QW_HIDDEN), n = m->draft_vocab;
                uint8_t *q = malloc(qb * n);
                draft_q4_job jobs[16]; pthread_t th[16];
                for (int j = 0; j < 16; j++) {
                    jobs[j] = (draft_q4_job){tmp, q, rb, qb, n * j / 16, n * (j + 1) / 16};
                    pthread_create(&th[j], NULL, draft_q4_worker, &jobs[j]);
                }
                for (int j = 0; j < 16; j++) pthread_join(th[j], NULL);
                CK(cudaMalloc(&m->draft_lm, qb * n));
                CK(cudaMemcpy(m->draft_lm, q, qb * n, cudaMemcpyHostToDevice));
                free(q);
                if (o->verbose) fprintf(stderr, "draft lm_head: Q4_K copy of %zu rows (%.1f MiB)\n", n, qb * n / 1048576.0);
            }
            free(tmp);
            CK(cudaMalloc((void **)&m->draft_perm, 4 * (size_t)m->vocab));
            CK(cudaMemcpy(m->draft_perm, perm, 4 * (size_t)m->vocab, cudaMemcpyHostToDevice));
            free(perm);
            if (o->verbose) fprintf(stderr, "lm_head rows in draft order (%s)\n", o->draft_order_path);
        }
    }

    /* embedding: pinned + mapped host memory (row gather over PCIe, 2 KB/token) */
    CK(cudaHostAlloc(&m->embed_host, te->nbytes, cudaHostAllocMapped | cudaHostAllocWriteCombined));
    memcpy(m->embed_host, rq_data(&m->core, te), te->nbytes);
    CK(cudaHostGetDevicePointer(&m->embed_dev, m->embed_host, 0));

    if (m->ple_layer >= 0 && ple_host_init(&m->ple, &m->core, &m->plef, m->ple_layer)) return -1;
    if (o->verbose)
        fprintf(stderr, "dense weights: %.2f GiB in VRAM, embedding %.2f GiB pinned host\n",
                g_arena_used / 1073741824.0, te->nbytes / 1073741824.0);
    return 0;
}

/* ------------------------------------------------------------ experts */
typedef struct { double c; int idx; } rank_t;
static int cmp_rank(const void *a, const void *b) {
    const rank_t *x = a, *y = b;
    if (x->c != y->c) return x->c < y->c ? 1 : -1;
    return x->idx - y->idx;
}

/* Called after qw_state_init so that every other allocation is done. */
int qw_place_experts(qw_model *m, const qw_opts *o) {
    const int LE = m->n_moe_layers * m->n_experts, LE0 = m->n_layers * m->n_experts;
    size_t free_b, total_b;
    CK(cudaMemGetInfo(&free_b, &total_b));
    /* each instantiated CUDA graph takes ~11.5 MiB of VRAM: with spec up to 23 of them (decode, 18 verify
     * variants, 4 MTP) are created on demand, so keep room for all of them */
    size_t reserve = o->vram_reserve ? o->vram_reserve : ((size_t)(o->spec ? 330 : 200) << 20);
    size_t per = GU_BYTES + DN_BYTES;
    if (o->verbose) fprintf(stderr, "VRAM before experts: %.2f GiB free of %.2f GiB\n", free_b / 1073741824.0, total_b / 1073741824.0);
    long n_gpu = free_b > reserve ? (long)((free_b - reserve) / per) : 0;
    if (n_gpu > LE) n_gpu = LE;
    if (o->max_gpu_experts >= 0 && n_gpu > o->max_gpu_experts) n_gpu = o->max_gpu_experts;

    /* ranking: stats file (double counts [L][E]) or uniform per layer */
    rank_t *r = malloc(sizeof(rank_t) * LE);
    int have_stats = 0;
    if (o->stats_path) {
        FILE *f = fopen(o->stats_path, "rb");
        if (f) {
            uint64_t *cnt = calloc(LE, sizeof(uint64_t));
            size_t got = fread(cnt, sizeof(uint64_t), LE, f);
            if (got == (size_t)LE || got == (size_t)LE0) {
                for (int i = 0; i < LE; i++) { r[i].c = (double)cnt[i]; r[i].idx = i; }
                if (got == (size_t)LE0 && LE > LE0)   /* no MTP stats: average layer frequency */
                    for (int e = 0; e < m->n_experts; e++) {
                        double a = 0;
                        for (int l = 0; l < m->n_layers; l++) a += (double)cnt[l * m->n_experts + e];
                        r[LE0 + e].c = a / m->n_layers;
                    }
                have_stats = 1;
            }
            free(cnt); fclose(f);
        }
    }
    if (!have_stats) /* round-robin across layers: expert e of every layer before e+1 */
        for (int i = 0; i < LE; i++) { int l = i / m->n_experts, e = i % m->n_experts;
            r[i].c = (double)(m->n_experts - e) + (double)(m->n_moe_layers - l) * 1e-3; r[i].idx = i; }
    qsort(r, LE, sizeof *r, cmp_rank);

    m->gpu_resident = calloc(LE, 1);
    for (long i = 0; i < n_gpu; i++) m->gpu_resident[r[i].idx] = 1;
    free(r);
    m->n_gpu_experts = (int)n_gpu;
    long n_cpu = LE - n_gpu;

    rq_expert_ptrs *tab = calloc(LE, sizeof *tab);
    m->exp_host_gu = calloc(LE, sizeof(void *));
    m->exp_host_dn = calloc(LE, sizeof(void *));
    if (n_gpu) CK(cudaMalloc(&m->dev_experts, (size_t)n_gpu * per));
    m->dev_experts_bytes = (size_t)n_gpu * per;
    if (n_cpu) {
        size_t hb = ((size_t)n_cpu * per + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1);
        m->host_experts = aligned_alloc(2u << 20, hb);
        if (!m->host_experts) { fprintf(stderr, "host expert alloc failed\n"); return -1; }
        madvise(m->host_experts, hb, MADV_HUGEPAGE);
        m->host_experts_bytes = hb;
    }
    uint8_t *gp = m->dev_experts, *hp = m->host_experts;
    char name[RQ_NAME_MAX];
    for (int l = 0; l < m->n_moe_layers; l++) {
        if (l < m->n_layers) snprintf(name, sizeof name, PFX "layers.%d.mlp.experts.gate_up_proj", l);
        else snprintf(name, sizeof name, "mtp.layers.0.mlp.experts.gate_up_proj");
        const rq_tensor_t *tgu = rq_need(&m->core, name, RQ_Q4_K);
        if (l < m->n_layers) snprintf(name, sizeof name, PFX "layers.%d.mlp.experts.down_proj", l);
        else snprintf(name, sizeof name, "mtp.layers.0.mlp.experts.down_proj");
        const rq_tensor_t *tdn = rq_need(&m->core, name, RQ_Q5_K);
        const uint8_t *gu = rq_data(&m->core, tgu), *dn = rq_data(&m->core, tdn);
        madvise((void *)((uintptr_t)gu & ~(uintptr_t)4095), tgu->nbytes, MADV_SEQUENTIAL);
        for (int e = 0; e < m->n_experts; e++) {
            int i = l * m->n_experts + e;
            const uint8_t *sgu = gu + (size_t)e * GU_BYTES, *sdn = dn + (size_t)e * DN_BYTES;
            if (m->gpu_resident[i]) {
                CK(cudaMemcpy(gp, sgu, GU_BYTES, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(gp + GU_BYTES, sdn, DN_BYTES, cudaMemcpyHostToDevice));
                tab[i].gate_up = gp; tab[i].down = gp + GU_BYTES;
                gp += per;
            } else {
                memcpy(hp, sgu, GU_BYTES); memcpy(hp + GU_BYTES, sdn, DN_BYTES);
                m->exp_host_gu[i] = hp; m->exp_host_dn[i] = hp + GU_BYTES;
                hp += per;
            }
        }
        /* the mmap'd source pages are no longer needed */
        madvise((void *)((uintptr_t)gu & ~(uintptr_t)4095), tgu->nbytes, MADV_DONTNEED);
        madvise((void *)((uintptr_t)dn & ~(uintptr_t)4095), tdn->nbytes, MADV_DONTNEED);
    }
    if (n_cpu && !getenv("QW_NO_XS"))   /* pinned: the prefill streams the busiest CPU experts to the GPU */
        m->host_experts_pinned = cudaHostRegister(m->host_experts, m->host_experts_bytes, cudaHostRegisterDefault) == cudaSuccess;
    CK(cudaMalloc((void **)&m->exp_dev_table, sizeof(rq_expert_ptrs) * LE));
    CK(cudaMemcpy(m->exp_dev_table, tab, sizeof(rq_expert_ptrs) * LE, cudaMemcpyHostToDevice));
    CK(cudaMalloc((void **)&m->gpu_resident_dev, LE));
    CK(cudaMemcpy(m->gpu_resident_dev, m->gpu_resident, LE, cudaMemcpyHostToDevice));
    free(tab);
    m->expert_bytes_gpu = (size_t)n_gpu * per;
    m->expert_bytes_cpu = (size_t)n_cpu * per;
    if (o->verbose) {   /* how much of the host expert memory got 2 MB pages (TLB reach of the CPU expert GEMVs) */
        FILE *f = fopen("/proc/self/smaps_rollup", "r");
        char ln[256]; long kb = -1;
        while (f && fgets(ln, sizeof ln, f)) if (sscanf(ln, "AnonHugePages: %ld kB", &kb) == 1) break;
        if (f) fclose(f);
        fprintf(stderr, "host experts: %.2f GiB, anon huge pages %.2f GiB\n", m->host_experts_bytes / 1073741824.0,
                kb / 1048576.0);
    }
    if (o->verbose)
        fprintf(stderr, "experts: %ld on GPU (%.2f GiB), %ld on CPU (%.2f GiB)%s\n",
                n_gpu, m->expert_bytes_gpu / 1073741824.0, n_cpu, m->expert_bytes_cpu / 1073741824.0,
                have_stats ? " [placement from stats]" : " [uniform placement]");
    return 0;
}
