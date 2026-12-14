/*
 * qw4.h — Qwen4-35B-A3B runner: model, state and forward API.
 * Host code is C11; device work is done by the kernels in src/gpu/.
 */
#ifndef QW4_H
#define QW4_H
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>
#include "model.h"
#include "rq_file.h"
#include "ple_host.h"
#include "gpu/gemv.cuh"
#include "gpu/core.cuh"
#include "gpu/hostsync.cuh"
#include "gpu/moe_prefill.cuh"

#define QW_MAX_LAYERS 64

/* Hyper-connection (GatedResidual) weights */
typedef struct {
    const float *hc_norm;     /* F32 [8192] (dev) */
    const void  *down;        /* Q8_0 [256,8192]  */
    const void  *up;          /* Q8_0 [8192,256]  */
    const float *inject;      /* F32 [4,8192] or NULL (final mixer) */
} qw_hc_w;

typedef struct {
    int is_attn;                       /* 0: DeltaNet, 1: QSA */
    qw_hc_w hc_attn, hc_mlp;
    /* DeltaNet */
    const void *dn_qkv, *dn_z, *dn_a, *dn_b, *dn_out;   /* Q8_0 */
    qw_dn_weights dn;
    /* QSA */
    const void *q, *k, *v, *o, *iqk;                    /* Q8_0 */
    qw_qsa_weights qsa;
    /* MoE */
    const void *router;                                 /* BF16 [E,2048] */
    const void *sh_gate, *sh_up, *sh_down;              /* Q8_0 */
    const float *sh_gate_w;                             /* F32 [1,2048] */
    const void *sh_gate_bf16;                           /* same, BF16 (exact) or NULL: fused with the router GEMV */
    /* PLE (only on the PLE layer) */
    int has_ple;
    const void *ple_key, *ple_val;                      /* Q8_0 */
    qw_ple_weights ple;
} qw_layer;

typedef struct {
    /* files */
    rq_file_t core, plef;
    ple_host_t ple;
    /* geometry read from the file */
    int n_layers, n_experts, vocab, ple_layer;
    /* weights */
    qw_layer L[QW_MAX_LAYERS];
    qw_hc_w mixer;
    const void *lm_head;                 /* Q6_K dev */
    /* MTP head (speculative decoding): one QSA+MoE layer, expert layer index n_layers */
    int has_mtp;
    qw_layer mtp;
    const void *mtp_fc_h, *mtp_fc_e;     /* Q8_0 [2048,2048] */
    const float *mtp_norm_h;             /* F32 [8192] pre_fc_norm_hidden */
    float *mtp_norm_e4;                  /* F32 [8192] pre_fc_norm_embedding tiled x4 (dev) */
    qw_hc_w mtp_mixer;
    int n_moe_layers;                    /* n_layers + has_mtp (expert tables) */
    int draft_vocab;                     /* rows of lm_head used by the MTP draft */
    int32_t *draft_perm;                 /* dev [vocab]: token of lm_head row i (rows in draft order), or NULL */
    void *draft_lm;                      /* dev: Q4_K copy of the first draft_vocab lm_head rows (draft only), or NULL */
    void *embed_host;                    /* Q8_0 [vocab,2048], pinned mapped */
    void *embed_dev;                     /* device alias of embed_host */
    /* experts */
    rq_expert_ptrs *exp_dev_table;       /* device [L*E] (NULL entries = CPU) */
    const void **exp_host_gu, **exp_host_dn;/* host [L*E] (NULL = GPU only)  */
    uint8_t *gpu_resident_dev;           /* device [L*E] */
    uint8_t *gpu_resident;               /* host copy */
    int n_gpu_experts;
    size_t expert_bytes_gpu, expert_bytes_cpu;
    /* device arenas */
    void *dev_weights; size_t dev_weights_bytes;
    void *dev_experts; size_t dev_experts_bytes;
    void *host_experts; size_t host_experts_bytes;
    int host_experts_pinned;              /* cudaHostRegister'ed: async H2D of CPU experts (prefill streaming) */
} qw_model;

typedef struct {
    int max_ctx;
    int kv_q8;                            /* KV cache in int8 (q8 blocks of 32) instead of fp16 */
    int n_past;                           /* host mirror of the position */
    cudaStream_t st;
    /* device state */
    int32_t *d_pos;                       /* [1] */
    qw_dn_state dn[QW_MAX_LAYERS];
    qw_qsa_state qsa[QW_MAX_LAYERS];
    float *ple_ring;                      /* [9][8192] */
    /* decode activations */
    float *h, *o, *winj, *nx, *bpart, *d, *u, *mix;
    void  *nx_q8, *a_q8, *mix_q8, *blk_q8;
    float *proj;                          /* multi-GEMV outputs (big enough) */
    float *blk;                           /* block internal output [4096] */
    float *moe, *sh_h, *sh_g; void *sh_q8; float *sh_o, *sg;
    int32_t *topk_ids; float *topk_w;
    float *logits;
    float *E; void *E_q8; float *ple_kv;
    void *moe_ws, *qsa_ws, *topk_ws;
    float *cand_val; int32_t *cand_id;    /* device top-K */
    int32_t *d_tok;                       /* device token for decode */
    uint8_t *ple_rows_host, *ple_rows_dev;/* pinned mapped Q8_0 rows [T*16*136] */
    int32_t *tok_host;                    /* pinned [max prefill] */
    /* CPU expert handshake */
    qw_moe_shared_t *sh_host, *sh_dev;
    uint32_t *d_seq;
    uint32_t last_seq;
    /* graph */
    cudaGraphExec_t graph; int graph_ok;
    cudaEvent_t ev_done;
    int ple_prefetch;                     /* madvise(WILLNEED) the PLE rows before gathering them */
    int ple_async;                        /* gather PLE rows after the graph launch (graph waits on ple_flag) */
    uint32_t *ple_flag, *ple_flag_dev, *d_ple_seq, ple_seq;
    uint8_t *ple_dbuf;                    /* device copy of the step's PLE rows */
    uint64_t ple_pending[QW_MOE_SYNC_TMAX * QW_NGRAM_HEADS]; int ple_pending_n;
    float *lm_tmp;                        /* lm_head output in row order (draft-ordered lm_head) */
    void *q6_ws;                          /* Q6_P -> Q8_0 expansion workspace (prefill GEMM) */
    cudaStream_t st2; cudaEvent_t ev_fork, ev_join;   /* parallel graph branch (shared expert) */
    /* prefill: the most loaded CPU experts of a part are copied over PCIe and run on the GPU (stream sx) */
    cudaStream_t sx; int xs_on, xs_k, xs_min, xs_tmax;
    uint8_t *xs_buf[2]; rq_expert_ptrs *xs_tab_d[2], *xs_tab_h[2]; float *xs_out[2]; void *xs_ws; uint8_t *xs_sel[2];
    /* prefill scratch */
    int pf_max;                           /* max tokens per prefill chunk */
    float *pf_h, *pf_o, *pf_winj, *pf_nx, *pf_bpart, *pf_d, *pf_u, *pf_mix, *pf_proj, *pf_blk;
    void *pf_nx_q8, *pf_a_q8, *pf_mix_q8, *pf_blk_q8;
    void *pf_ws; size_t pf_ws_bytes;
    void *pf_moe_ws; int moe_pf_min_t, pf_split_min;     /* grouped MoE prefill (T >= moe_pf_min_t) */
    float *pf_E, *pf_ple_kv; void *pf_E_q8;
    int32_t *pf_ids_dev; int32_t *pf_topk_ids; float *pf_topk_w; float *pf_rlogits;
    int32_t *pf_topk_ids_h; float *pf_topk_w_h; float *pf_mix_h; float *pf_moe_h;
    float *pf_moe; float *pf_sh_h; void *pf_sh_q8; float *pf_sh_o; float *pf_sg;
    /* speculative decoding (MTP draft, T=2 verify) */
    int spec;                             /* enabled */
    int32_t *d_posv, *d_mpos, *d_mposv;   /* [4] row positions, MTP position */
    qw_qsa_state mtp_qsa;
    float *dn_Smid[QW_MAX_LAYERS], *dn_cmid[QW_MAX_LAYERS];   /* DeltaNet snapshots */
    float *mtp_x, *mtp_hin, *mtp_hlast, *mtp_tmp, *mtp_fe;     /* MTP buffers */
    void *mtp_hq8, *mtp_eq8;
    int mtp_pending;                      /* mtp_hlast waits for its next token */
    int n_mtp, graph_par, spec_nd;        /* MTP rows done; live DN buffer of the decode graph; drafts/step */
    float *dn_SB[QW_MAX_LAYERS][3], *dn_cB[QW_MAX_LAYERS][3];   /* DeltaNet physical buffers */
    int dn_bi[3];                         /* live, snapshot-after-row-0, snapshot-after-row-1 */
    float *dn_Smid2[QW_MAX_LAYERS], *dn_cmid2[QW_MAX_LAYERS];
    uint64_t spec_steps, spec_acc, spec_acc2, spec_tok, spec_nd2;   /* stats: steps, >=1 / 2 accepted, tokens, 2-draft steps */
    float draft_p[2], spec_c;             /* MTP probabilities of the drafts; 2nd-draft threshold */
    int32_t *mtp_tok_host, *mtp_tok_dev;  /* mapped [pf_max+1] MTP embedding ids */
    float *spec_logits;                   /* [2][vocab] verify logits */
    float *draft_logits;                  /* [2][draft_vocab] */
    int32_t *draft_host, *draft_dev;      /* mapped [2] draft argmax */
    cudaGraphExec_t g_verify[18], g_mtp[4]; int g_verify_ok[18], g_mtp_ok[4];
    /* images: M-RoPE positions.  Rope position of a text row (and of every decode row) = slot - rdelta;
     * image rows get 3D positions in qw_prefill_mm.  mm_tail_slot (or -1): slot whose rope position
     * mm_tail_rpos is not the text formula (the start of the incomplete indexer group, see k_qsa_pool). */
    int rdelta; int32_t *d_rdelta;
    int mm_tail_slot; int32_t mm_tail_rpos[3];
    int32_t *pf_rpos;                     /* dev [pf_max + 4][3] rope positions of a prefill chunk */
    float *mm_emb_host, *mm_emb_dev;      /* mapped [pf_max][2048] image embedding rows of a chunk */
    int32_t *mm_rows_host, *mm_rows_dev;  /* mapped [pf_max] their rows in the chunk */
    /* stats */
    uint64_t *exp_count;                  /* host [L*E] activation counts (profiling) */
    int profile;
} qw_state;

typedef struct {
    int    max_ctx;          /* KV capacity */
    size_t vram_reserve;     /* bytes kept free on the GPU */
    const char *stats_path;  /* expert activation stats (optional) */
    int    cpu_threads;      /* CPU MoE threads (8) */
    int    max_gpu_experts;  /* -1 = as many as fit (tests can force CPU path) */
    int    verbose;
    int    spec;             /* load the MTP head for speculative decoding */
    int    draft_vocab;      /* lm_head rows used for the draft (0 = all) */
    const char *draft_order_path;  /* int32[vocab] token permutation for the lm_head rows (NULL = token order) */
    int    kv_q8;            /* 1: int8 KV cache (half the VRAM of fp16) */
} qw_opts;

int  qw_load(qw_model *m, const char *core_path, const char *ple_path, const qw_opts *o);
int  qw_state_init(qw_model *m, qw_state *s, const qw_opts *o);
/* after qw_state_init: fills the remaining VRAM with the hottest experts */
int  qw_place_experts(qw_model *m, const qw_opts *o);
void qw_reset(qw_model *m, qw_state *s);
/* Prefill T tokens; on return logits of the LAST token are in s->logits. */
int  qw_prefill(qw_model *m, qw_state *s, const int32_t *toks, int T);
/* ---- images.  An image of n_tokens LLM tokens appears in the prompt as n_tokens consecutive "image
 * tokens" QW_IMG_TOK(key, 0 .. n_tokens-1) (negative ids; key = image hash, so that equal prompts have equal
 * ids and the prefix caches work).  The forward runs them as <|image_pad|> with the image's embedding rows.
 * A run of image tokens must start at index 0 of its image within one call. */
#define QW_IMG_TOK(key, idx) ((int32_t)(-1 - (int32_t)((((uint32_t)(key) & 0x7FFFFu) << 12) | (uint32_t)(idx))))
#define QW_IMG_MAX_TOKENS 4096
#define QW_TOK_IMAGE_PAD 248056
static inline uint32_t qw_img_tok_key(int32_t t) { return ((uint32_t)(-1 - t)) >> 12; }
static inline int qw_img_tok_idx(int32_t t) { return (int)(((uint32_t)(-1 - t)) & 4095u); }
typedef struct {
    uint32_t key;            /* low 19 bits used */
    int gh, gw;              /* vision patch grid (LLM grid gh/2 x gw/2), n_tokens = gh*gw/4 */
    const float *emb;        /* host fp32 [n_tokens][2048], NULL if none of its tokens is fed */
} qw_mm_image;
/* prefill with image tokens; images: every image whose tokens appear in toks (by key). 0 = ok, -1 error,
 * -2 bad image token sequence (unknown key, missing embeddings, run not starting at index 0) */
int  qw_prefill_mm(qw_model *m, qw_state *s, const int32_t *toks, int T, const qw_mm_image *imgs, int nimg);
/* vision tower scratch lent from the prefill buffers (vision.h); 0 = ok */
int  qw_vis_scratch_lend(qw_model *m, qw_state *s, size_t unit_bytes, void *sc /* qw_vis_scratch * */);
/* Decode one token; logits in s->logits (device). */
int  qw_decode(qw_model *m, qw_state *s, int32_t tok);
/* Copy logits to host (vocab floats). */
int  qw_get_logits(qw_model *m, qw_state *s, float *dst);
/* ---- speculative decoding with the MTP head (exact: output distribution unchanged) */
extern int qw_dense_type;
extern int qw_hc_up_perm;
extern double qw_ple_t;   /* RQ_Q6_P with the dense6 overlay, else RQ_Q8_0 */
typedef int32_t (*qw_sample_fn)(void *ctx, const float *dev_logits);
/* allocate spec state (n_draft = 1 or 2 drafted tokens per step); call after qw_state_init and
 * before qw_place_experts. 0 = ok */
int  qw_spec_init(qw_model *m, qw_state *s, int n_draft);
/* after a prefill, `first` is the first sampled token (not yet decoded): computes the drafts[n_draft]. */
int  qw_spec_start(qw_model *m, qw_state *s, int32_t first, int32_t *drafts);
/* verifies [cur, drafts...] in one forward and returns the number n (1..n_draft+1, -1 on error) of
 * tokens written to out: out[i] is sampled with fn from the true distribution after cur, out[0..i-1];
 * out[0..n-2] equal the accepted drafts and are decoded; out[n-1] is not decoded (the next `cur`).
 * next[] receives the next drafts. Drafts may be any token ids (they only affect speed). */
int  qw_spec_step(qw_model *m, qw_state *s, int32_t cur, const int32_t *drafts, qw_sample_fn fn, void *ctx,
                  int32_t out[3], int32_t *next);
/* history-dependent state (no KV caches: they are indexed by position) to / from host memory of
 * qw_snapshot_bytes() bytes (pinned memory makes the copies faster); restore returns to that position */
size_t qw_snapshot_bytes(qw_model *m, qw_state *s);
int  qw_snapshot_save(qw_model *m, qw_state *s, void *host);
int  qw_snapshot_restore(qw_model *m, qw_state *s, const void *host);
/* KV cache rows of positions [a, b) (attention layers) and MTP rows [ma, mb) to / from a host buffer laid out
 * for `cap` positions (qw_kv_host_bytes(cap) bytes, cap % 4 == 0; a is rounded down to a multiple of 4).
 * With a snapshot taken at the same point, the rows [0, n_past) / [0, qw_n_mtp) restore the whole state. */
size_t qw_kv_host_bytes(qw_model *m, qw_state *s, int cap);
int  qw_kv_save(qw_model *m, qw_state *s, void *host, int cap, int a, int b, int ma, int mb);
int  qw_kv_restore(qw_model *m, qw_state *s, const void *host, int cap, int a, int b, int ma, int mb);
int  qw_n_mtp(const qw_state *s);
extern double qw_pf_t[4];    /* prefill: host, GPU wait, CPU experts (s), CPU experts run */
extern double qw_spec_t[4];   /* accumulated: verify, sample, mtp, total (s) */
/* debug: dump residual stream after every layer of the next forward */
extern int qw_debug_dump;
extern const char *qw_debug_dir;
extern int qw_debug_last;

#endif
