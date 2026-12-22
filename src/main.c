/*
 * qw4 — Qwen4-35B-A3B runner for this machine (7800X3D + RTX 4060 Ti 16 GB).
 *
 *   qw4 [options]                 interactive chat
 *   qw4 -p "prompt"               one chat turn, then exit
 *   qw4 --raw "text" -n N         plain completion (no chat template)
 *   qw4 --bench [-pp N] [-tg N]   prefill / decode throughput
 *   qw4 --ppl file.txt            perplexity (token by token)
 *   qw4 --profile out.bin --text-file f.txt   expert activation statistics
 *   qw4 --ids 1,2,3 --dump DIR [--decode-steps K]   per-layer dumps (tests)
 */
#define _GNU_SOURCE
#include "qw4.h"
#include "tokenizer.h"
#include "cpu_moe.h"
#include <math.h>
#include <stdio.h>
#include <sys/resource.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

#include "sample.h"
#include "server.h"
#include "vision.h"

static int32_t sample(qw_model *m, qw_state *s, sampler *sp) { return sample_l(m, s, sp, s->logits); }
typedef struct { qw_model *m; qw_state *s; sampler *sp; } spec_ctx;
static int32_t spec_sample(void *c, const float *logits) {
    spec_ctx *x = c; return sample_l(x->m, x->s, x->sp, logits);
}

/* teacher-forced spec check: the "sampler" dumps the logits row and returns the forced next token */
typedef struct { qw_model *m; const int32_t *dec; int ndec, N, pos; const char *dir; } forced_ctx;
static int32_t forced_sample(void *c, const float *dev_logits) {
    forced_ctx *x = c;
    int p = x->pos++;
    if (x->dir) {
        float *lg = malloc(4 * (size_t)x->m->vocab);
        CK(cudaMemcpy(lg, dev_logits, 4 * (size_t)x->m->vocab, cudaMemcpyDeviceToHost));
        char fn[1024]; snprintf(fn, sizeof fn, "%s/logits@%dx1.bin", x->dir, p);
        FILE *f = fopen(fn, "wb"); if (f) { fwrite(lg, 4, x->m->vocab, f); fclose(f); }
        free(lg);
    }
    int i = p - x->N + 1;
    return i < x->ndec ? x->dec[i] : 0;     /* past the end: any valid token */
}

/* ------------------------------------------------------------ helpers */
static int parse_ids(const char *s, int32_t **out) {
    int cap = 64, n = 0; int32_t *v = malloc(4 * cap);
    while (*s) {
        char *e; long x = strtol(s, &e, 10);
        if (e == s) { s++; continue; }
        if (n == cap) v = realloc(v, 4 * (cap *= 2));
        v[n++] = (int32_t)x; s = e;
    }
    *out = v; return n;
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    b[n] = 0; fclose(f); *len = n; return b;
}

/* generate until stop / n_max; streams text; returns number of generated tokens.
 * With s->spec: MTP drafts + one-forward verification (same output distribution). */
static int generate(qw_model *m, qw_state *s, tokenizer *tk, sampler *sp, int n_max, int show_think,
                    int in_think, tok_ids *hist, double *t_dec) {
    tok_stream ts; tok_stream_init(&ts);
    char out[TOK_STREAM_OUT_MAX + 8];
    int n = 0;
    if (in_think && show_think) fputs("--- thinking ---\n", stdout);
    double t0 = now_s();
    spec_ctx sc = { m, s, sp };
    /* q[qi..qn-1]: tokens to emit; all but the last are already decoded (accepted drafts) */
    int32_t q[4], drafts[2] = {0, 0}; int qi = 0, qn = 1;
    q[0] = sample(m, s, sp);
    if (s->spec && qw_spec_start(m, s, q[0], drafts)) return 0;
    for (;;) {
        int32_t tok = q[qi++];
        const int dec = qi < qn;
        if (hist) tok_ids_push(hist, tok);
        if (tok_is_stop(tok)) break;
        if (tok == TOK_THINK) in_think = 1;
        if (tok == TOK_THINK_END) { in_think = 0; if (show_think) fputs("\n--- end of thinking ---\n", stdout); }
        else if (!in_think || show_think) {
            int k = tok_stream_push(tk, &ts, tok, out);
            if (k > 0) { fwrite(out, 1, k, stdout); fflush(stdout); }
        }
        if (++n >= n_max) { if (!dec) qw_decode(m, s, tok); break; }   /* the state holds every emitted token */
        if (dec) continue;
        if (!s->spec) {
            if (qw_decode(m, s, tok)) break;
            q[0] = sample(m, s, sp); qi = 0; qn = 1;
            continue;
        }
        for (int i = 0; i < 2; i++) if (tok_is_stop(drafts[i])) drafts[i] = 0;   /* never decode a stop token */
        int k = qw_spec_step(m, s, tok, drafts, spec_sample, &sc, q, drafts);
        if (k < 0) break;
        qi = 0; qn = k;
    }
    int k = tok_stream_flush(&ts, out); if (k > 0) fwrite(out, 1, k, stdout);
    fflush(stdout);
    if (t_dec) *t_dec = now_s() - t0;
    return n;
}

static void usage(void) {
    fprintf(stderr,
        "usage: qw4 [options]\n"
        "  -m DIR            model dir (qwen4-core.rq, qwen4-ple.rq)        [models]\n"
        "  -p TEXT           single chat turn            --raw TEXT  plain completion\n"
        "  -s TEXT           system prompt               --effort off|low|high|xhigh\n"
        "  -n N              max new tokens [4096]        --ctx N     context size [16384]\n"
        "  --kv f16|q8       KV cache precision [f16]\n"
        "  --temp T --top-k K --top-p P --min-p P --seed S   (default: Qwen thinking preset)\n"
        "  --show-think      print the reasoning          --threads N CPU expert threads [8]\n"
        "  --gpu-experts N   cap experts in VRAM          --reserve MB VRAM kept free [200]\n"
        "  --bench [-pp N] [-tg N]   --ppl FILE   --profile OUT --text-file F\n"
        "  --ids LIST --dump DIR [--decode-steps K]   -v verbose\n"
        "  --spec / --no-spec  MTP speculative decoding, on by default for chat (up to 2 drafts/step; --spec-n 1)\n"
        "  --draft-vocab N   lm_head rows used for drafting [65536]\n"
        "  --image FILE      image for -p (or replaces <|image_pad|> in --ids)   --vis-max-px N  cap resized image area\n"
        "  --vision PATH     vision weights [DIR/vision/visual.safetensors]      --no-vision\n"
        "  --hf-chat         tokenize the chat prompt as HF apply_chat_template (fine-tunes trained with it)\n");
}

/* ---- images on the command line (--image FILE): the vision tower borrows the prefill scratch */
static qw_vision *g_vis; static qw_vis_scratch g_vsc; static int g_vis_maxpx;
/* replaces the first <|image_pad|> of ids by the image's tokens (or inserts the image span after the last
 * "<|im_start|>user\n" when ids has none) and encodes the image; 0 = ok */
static int cli_image(tokenizer *tk, qw_model *m, qw_state *s, const char *path, tok_ids *ids, qw_mm_image *mi) {
    size_t len; uint8_t *data = (uint8_t *)read_file(path, &len);
    if (!data) return -1;
    qw_image img; char err[256];
    if (qw_image_load(data, len, g_vis_maxpx, &img, err, sizeof err)) { fprintf(stderr, "%s: %s\n", path, err); return -1; }
    const uint32_t key = (uint32_t)(img.hash ^ (img.hash >> 32)) & 0x7FFFFu;
    free(data);
    float *emb = malloc(sizeof(float) * (size_t)img.n_tokens * QW_HIDDEN);
    if (qw_vis_encode(g_vis, &g_vsc, &img, emb, s->st)) { fprintf(stderr, "vision encode failed\n"); return -1; }
    fprintf(stderr, "[image %s: %dx%d patches -> %d tokens, encoded in %.0f ms (%.0f ms waiting on weights)]\n", path,
            img.gh, img.gw, img.n_tokens, qw_vis_t[0] * 1e3, qw_vis_t[1] * 1e3);
    if (getenv("QW_IMG_DUMP")) { FILE *f = fopen(getenv("QW_IMG_DUMP"), "wb"); fwrite(emb, 4, (size_t)img.n_tokens * QW_HIDDEN, f); fclose(f); }
    *mi = (qw_mm_image){ key, img.gh, img.gw, emb };
    size_t at = ids->n;
    for (size_t i = 0; i < ids->n; i++) if (ids->ids[i] == TOK_IMAGE_PAD) { at = i; break; }
    tok_ids o = {0};
    if (at == ids->n) {
        tok_ids u = {0}, sp = {0};
        tok_encode(tk, "<|im_start|>user\n", strlen("<|im_start|>user\n"), 1, &u);
        tok_encode(tk, "<|vision_start|><|image_pad|><|vision_end|>", strlen("<|vision_start|><|image_pad|><|vision_end|>"), 1, &sp);
        size_t pos = ids->n;
        for (size_t i = 0; i + u.n <= ids->n; i++) if (!memcmp(ids->ids + i, u.ids, 4 * u.n)) pos = i + u.n;
        if (pos == ids->n) { fprintf(stderr, "--image: no user turn\n"); return -1; }
        for (size_t i = 0; i < pos; i++) tok_ids_push(&o, ids->ids[i]);
        for (size_t i = 0; i < sp.n; i++) tok_ids_push(&o, sp.ids[i]);
        for (size_t i = pos; i < ids->n; i++) tok_ids_push(&o, ids->ids[i]);
        tok_ids_free(&u); tok_ids_free(&sp);
        tok_ids_free(ids); *ids = o; o = (tok_ids){0};
        for (size_t i = 0; i < ids->n; i++) if (ids->ids[i] == TOK_IMAGE_PAD) { at = i; break; }
    }
    size_t run = 1;   /* an already expanded run of n_tokens pads (golden token lists) is replaced as a whole */
    while (at + run < ids->n && ids->ids[at + run] == TOK_IMAGE_PAD) run++;
    if (run != (size_t)img.n_tokens) run = 1;
    for (size_t i = 0; i < at; i++) tok_ids_push(&o, ids->ids[i]);
    for (int t = 0; t < img.n_tokens; t++) tok_ids_push(&o, QW_IMG_TOK(key, t));
    for (size_t i = at + run; i < ids->n; i++) tok_ids_push(&o, ids->ids[i]);
    tok_ids_free(ids); *ids = o;
    qw_image_free(&img);
    (void)m;
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = "models", *prompt = NULL, *raw = NULL, *sys = NULL, *effort_s = NULL;
    const char *ppl_file = NULL, *profile_out = NULL, *text_file = NULL, *ids_s = NULL, *dump_dir = NULL;
    const char *core_override = NULL, *ple_override = NULL, *dec_s = NULL;
    int graph_decode = 0, spec_off = 0, snaptest = 0, ppl_tail = 0;
    const char *ppl_save = NULL, *ppl_ref = NULL;
    int serve = 0, port = 8080, n_snap = 4, park_mb = 6144; const char *host = "127.0.0.1", *key_file = NULL, *model_name = NULL; int hf_chat = 0;
    int n_max = 4096, bench = 0, pp = 512, tg = 128, show_think = 0, decode_steps = 0;
    sampler sp = { 1.0f, 0.95f, 0.0f, 20, 0 };
    int temp_set = 0;
    const char *image_file = NULL, *vision_path = NULL; int no_vision = 0, vis_max_px = 0;
    qw_opts o = { 16384, 0, NULL, 8, -1, 0, 0, 65536, NULL, 0 };
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT (i + 1 < argc ? argv[++i] : (usage(), exit(1), ""))
        if (!strcmp(a, "-m")) dir = NEXT;
        else if (!strcmp(a, "--core")) core_override = NEXT;
        else if (!strcmp(a, "--ple")) ple_override = NEXT;
        else if (!strcmp(a, "-p")) prompt = NEXT;
        else if (!strcmp(a, "--raw")) raw = NEXT;
        else if (!strcmp(a, "-s")) sys = NEXT;
        else if (!strcmp(a, "--effort")) effort_s = NEXT;
        else if (!strcmp(a, "-n")) n_max = atoi(NEXT);
        else if (!strcmp(a, "--ctx")) o.max_ctx = atoi(NEXT);
        else if (!strcmp(a, "--kv")) { const char *k = NEXT; o.kv_q8 = !strcmp(k, "q8");
                                       if (!o.kv_q8 && strcmp(k, "f16")) { fprintf(stderr, "--kv f16|q8\n"); return 1; } }
        else if (!strcmp(a, "--temp")) { sp.temp = atof(NEXT); temp_set = 1; }
        else if (!strcmp(a, "--top-k")) sp.top_k = atoi(NEXT);
        else if (!strcmp(a, "--top-p")) sp.top_p = atof(NEXT);
        else if (!strcmp(a, "--min-p")) sp.min_p = atof(NEXT);
        else if (!strcmp(a, "--seed")) sp.rng = strtoull(NEXT, NULL, 10);
        else if (!strcmp(a, "--show-think")) show_think = 1;
        else if (!strcmp(a, "--threads")) o.cpu_threads = atoi(NEXT);
        else if (!strcmp(a, "--gpu-experts")) o.max_gpu_experts = atoi(NEXT);
        else if (!strcmp(a, "--reserve")) o.vram_reserve = (size_t)atoi(NEXT) << 20;
        else if (!strcmp(a, "--bench")) bench = 1;
        else if (!strcmp(a, "-pp")) pp = atoi(NEXT);
        else if (!strcmp(a, "-tg")) tg = atoi(NEXT);
        else if (!strcmp(a, "--ppl")) ppl_file = NEXT;
        else if (!strcmp(a, "--ppl-tail")) ppl_tail = atoi(NEXT);
        else if (!strcmp(a, "--ppl-save")) ppl_save = NEXT;
        else if (!strcmp(a, "--ppl-ref")) ppl_ref = NEXT;
        else if (!strcmp(a, "--profile")) profile_out = NEXT;
        else if (!strcmp(a, "--text-file")) text_file = NEXT;
        else if (!strcmp(a, "--ids")) ids_s = NEXT;
        else if (!strcmp(a, "--dump")) dump_dir = NEXT;
        else if (!strcmp(a, "--decode-steps")) decode_steps = atoi(NEXT);
        else if (!strcmp(a, "--decode-ids")) dec_s = NEXT;
        else if (!strcmp(a, "--graph-decode")) graph_decode = 1;
        else if (!strcmp(a, "--dump-last")) qw_debug_last = atoi(NEXT);
        else if (!strcmp(a, "-v")) o.verbose = 1;
        else if (!strcmp(a, "--spec")) o.spec = 2;
        else if (!strcmp(a, "--no-spec")) spec_off = 1;
        else if (!strcmp(a, "--snaptest")) snaptest = 1;
        else if (!strcmp(a, "--serve")) serve = 1;
        else if (!strcmp(a, "--host")) host = NEXT;
        else if (!strcmp(a, "--port")) port = atoi(NEXT);
        else if (!strcmp(a, "--api-key-file")) key_file = NEXT;
        else if (!strcmp(a, "--model-name")) model_name = NEXT;
        else if (!strcmp(a, "--snapshots")) n_snap = atoi(NEXT);
        else if (!strcmp(a, "--park-mb")) park_mb = atoi(NEXT);
        else if (!strcmp(a, "--spec-n")) o.spec = atoi(NEXT) == 1 ? 1 : 2;
        else if (!strcmp(a, "--draft-vocab")) o.draft_vocab = atoi(NEXT);
        else if (!strcmp(a, "--image")) image_file = NEXT;
        else if (!strcmp(a, "--vision")) vision_path = NEXT;
        else if (!strcmp(a, "--no-vision")) no_vision = 1;
        else if (!strcmp(a, "--hf-chat")) hf_chat = 1;
        else if (!strcmp(a, "--vis-max-px")) vis_max_px = atoi(NEXT);
        else { usage(); return 1; }
    }
    /* chat / completion: MTP speculative decoding by default (exact: same output distribution) */
    if (!o.spec && !spec_off && !bench && !ids_s && !ppl_file && !profile_out && !dump_dir) o.spec = 2;
    if (spec_off) o.spec = 0;
    if (!sp.rng) sp.rng = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ULL | 1;

    char core_p[1024], ple_p[1024], stats_p[1024];
    snprintf(core_p, sizeof core_p, "%s/qwen4-core.rq", dir);
    snprintf(ple_p, sizeof ple_p, "%s/qwen4-ple.rq", dir);
    snprintf(stats_p, sizeof stats_p, "%s/expert_stats.bin", dir);
    if (core_override) snprintf(core_p, sizeof core_p, "%s", core_override);
    if (ple_override) snprintf(ple_p, sizeof ple_p, "%s", ple_override);
    if (getenv("QW_STATS")) snprintf(stats_p, sizeof stats_p, "%s", getenv("QW_STATS"));   /* placement stats override */
    if (!profile_out && access(stats_p, R_OK) == 0) o.stats_path = stats_p;
    char order_p[1024];
    snprintf(order_p, sizeof order_p, "%s/draft_order.bin", dir);
    if (!getenv("QW_NO_DRAFT_ORDER") && access(order_p, R_OK) == 0) o.draft_order_path = order_p;

    double t0 = now_s();
    qw_model m; qw_state s;
    if (qw_load(&m, core_p, ple_p, &o)) return 1;
    if (o.verbose) { size_t f0, t0; CK(cudaMemGetInfo(&f0, &t0)); fprintf(stderr, "VRAM before state: %.2f GiB free\n", f0 / 1073741824.0); }
    if (qw_state_init(&m, &s, &o)) return 1;
    if (o.spec && qw_spec_init(&m, &s, o.spec)) return 1;
    if ((serve || image_file) && !no_vision) {
        char vp[1024];
        snprintf(vp, sizeof vp, "%s/vision/visual.safetensors", dir);
        g_vis = qw_vis_open(vision_path ? vision_path : vp, o.verbose || image_file);
        if (g_vis) {
            qw_vis_scratch_lend(&m, &s, qw_vis_unit_bytes(g_vis), &g_vsc);
            const int mp = qw_vis_max_patches(&g_vsc);
            g_vis_maxpx = mp * 256;
            if (vis_max_px > 0 && vis_max_px < g_vis_maxpx) g_vis_maxpx = vis_max_px;
            if (o.verbose || image_file || serve) fprintf(stderr, "vision: up to %d patches (%d tokens, %.2f Mpx) per image, no VRAM of its own\n",
                                                 g_vis_maxpx / 256, g_vis_maxpx / 1024, g_vis_maxpx / 1e6);
        }
        if (image_file && !g_vis) return 1;
    }
    if (qw_place_experts(&m, &o)) return 1;
    qw_reset(&m, &s);
    if (o.verbose) fprintf(stderr, "loaded in %.1f s\n", now_s() - t0);

    /* ---------------------------------------------------------- dump mode */
    if (ids_s) {
        int32_t *ids; int n = parse_ids(ids_s, &ids);
        int32_t *dec = NULL; int ndec = dec_s ? parse_ids(dec_s, &dec) : 0;
        qw_debug_dump = dump_dir != NULL; qw_debug_dir = dump_dir;
        if (image_file) {
            char e2[256]; tokenizer *tk0 = tok_load(NULL, e2, sizeof e2);
            tok_ids v = {0}; for (int i = 0; i < n; i++) tok_ids_push(&v, ids[i]);
            qw_mm_image mi;
            if (!tk0 || cli_image(tk0, &m, &s, image_file, &v, &mi)) return 1;
            ids = v.ids; n = (int)v.n;
            if (qw_prefill_mm(&m, &s, ids, n, &mi, 1)) return 1;
        } else if (qw_prefill(&m, &s, ids, n)) return 1;
        float *lg = malloc(4 * (size_t)m.vocab);
        qw_get_logits(&m, &s, lg);
        int best = 0; for (int i = 1; i < m.vocab; i++) if (lg[i] > lg[best]) best = i;
        printf("prefill %d tokens: argmax %d (%.4f)\n", n, best, lg[best]);
        int32_t next = best;
        if (ndec && graph_decode && s.spec && !getenv("QW_NOSPEC_LOOP")) {
            qw_debug_dump = 0;
            forced_ctx fc = { &m, dec, ndec, n, 0, dump_dir };
            int32_t cur = dec[0], drafts[2], o3[3];
            if (qw_spec_start(&m, &s, cur, drafts)) return 1;
            int i = 0;
            while (i < ndec - 1) {
                fc.pos = s.n_past;
                int k = qw_spec_step(&m, &s, cur, drafts, forced_sample, &fc, o3, drafts);
                if (k < 0) return 1;
                i += k;
                cur = o3[k - 1];
            }
            printf("spec: %llu steps, %.2f tokens/step, first draft accepted %.1f%%, second %.1f%%, %d tokens\n",
                   (unsigned long long)s.spec_steps, (double)s.spec_tok / (s.spec_steps ? s.spec_steps : 1),
                   100.0 * s.spec_acc / (s.spec_steps ? s.spec_steps : 1),
                   100.0 * s.spec_acc2 / (s.spec_acc ? s.spec_acc : 1), i);
            return 0;
        }
        if (ndec) decode_steps = ndec;
        for (int k = 0; k < decode_steps; k++) {
            if (k < ndec) next = dec[k];
            if (graph_decode) qw_debug_dump = 0;     /* real decode path: CUDA graph + CPU-expert handshake */
            if (qw_decode(&m, &s, next)) return 1;
            qw_get_logits(&m, &s, lg);
            if (graph_decode && dump_dir) {
                char p[1024]; snprintf(p, sizeof p, "%s/logits@%dx1.bin", dump_dir, s.n_past - 1);
                FILE *f = fopen(p, "wb"); fwrite(lg, 4, m.vocab, f); fclose(f);
            }
            best = 0; for (int i = 1; i < m.vocab; i++) if (lg[i] > lg[best]) best = i;
            printf("decode %d (in %d): argmax %d (%.4f)\n", k, next, best, lg[best]);
            next = best;
        }
        return 0;
    }

    char err[256];
    tokenizer *tk = tok_load(NULL, err, sizeof err);
    if (!tk) { fprintf(stderr, "tokenizer: %s\n", err); return 1; }

    /* ---------------------------------------------------------- bench */
    if (bench) {
        const int nt = pp > 16 ? pp : 16;   /* the warm-up prefills 16 tokens */
        int32_t *toks = malloc(4 * (size_t)nt);
        for (int i = 0; i < nt; i++) toks[i] = 1000 + (int)(((long)i * 7919) % 100000);
        qw_prefill(&m, &s, toks, 16); qw_decode(&m, &s, 42); qw_reset(&m, &s);   /* warm-up */
        double a = now_s();
        if (qw_prefill(&m, &s, toks, pp)) return 1;
        double b = now_s();
        sampler g = { 0, 1, 0, 1, 1 };
        int32_t tok = sample(&m, &s, &g);
        double c = now_s();
        for (int i = 0; i < tg; i++) { if (qw_decode(&m, &s, tok)) return 1; tok = sample(&m, &s, &g); }
        double d = now_s();
        printf("prefill: %d tokens in %.3f s = %.1f tok/s\n", pp, b - a, pp / (b - a));
        if (o.verbose) printf("  prefill phases (incl. warm-up): host %.0f ms, GPU wait %.0f ms, CPU experts %.0f ms (%.0f expert runs)\n",
                              qw_pf_t[0] * 1e3, qw_pf_t[1] * 1e3, qw_pf_t[2] * 1e3, qw_pf_t[3]);
        printf("decode : %d tokens in %.3f s = %.2f tok/s (%.2f ms/token)\n", tg, d - c, tg / (d - c),
               1000 * (d - c) / tg);
        printf("experts: %d/%d on GPU\n", m.n_gpu_experts, m.n_layers * m.n_experts);
        return 0;
    }

    /* ---------------------------------------------------------- profile */
    if (profile_out) {
        if (!text_file) { fprintf(stderr, "--profile needs --text-file\n"); return 1; }
        size_t len; char *txt = read_file(text_file, &len); if (!txt) return 1;
        tok_ids ids = {0}; tok_encode(tk, txt, len, 0, &ids);
        s.profile = 1;
        size_t chunk = 2048;
        for (size_t i = 0; i < ids.n; i += chunk) {
            size_t n = ids.n - i < chunk ? ids.n - i : chunk;
            qw_reset(&m, &s);
            if (qw_prefill(&m, &s, ids.ids + i, (int)n)) return 1;
            fprintf(stderr, "\rprofiled %zu/%zu tokens", i + n, ids.n);
        }
        FILE *f = fopen(profile_out, "wb");
        /* with --spec the MTP layer's routing (counted in its prefill pass) is layer n_layers */
        fwrite(s.exp_count, sizeof(uint64_t), (size_t)m.n_moe_layers * m.n_experts, f); fclose(f);
        fprintf(stderr, "\nwrote %s\n", profile_out);
        return 0;
    }

    /* ---------------------------------------------------------- perplexity */
    if (ppl_file) {
        size_t len; char *txt = read_file(ppl_file, &len); if (!txt) return 1;
        tok_ids ids = {0}; tok_encode(tk, txt, len, 0, &ids);
        int N = (int)ids.n; if (N > s.max_ctx) N = s.max_ctx;
        float *lg = malloc(4 * (size_t)m.vocab);
        double nll = 0; int cnt = 0, top1 = 0;
        int first = N < 64 ? N / 2 : 64;    /* prefill a prefix, then score token by token */
        if (ppl_tail > 0 && ppl_tail < N) first = N - ppl_tail;   /* long context: prefill all but the tail */
        double pa = now_s();
        qw_prefill(&m, &s, ids.ids, first);
        if (ppl_tail) fprintf(stderr, "prefill %d tok in %.1f s\n", first, now_s() - pa);
        /* KL vs a reference run: per scored position, ref lse + its top-100 (id, logit) */
        enum { TOPK = 100 };
        FILE *fsave = ppl_save ? fopen(ppl_save, "wb") : NULL, *fref = ppl_ref ? fopen(ppl_ref, "rb") : NULL;
        double kl = 0; int agree = 0, nref = 0;
        double a = now_s();
        for (int i = first; i < N; i++) {
            qw_get_logits(&m, &s, lg);
            double mx = lg[0]; int am = 0;
            for (int j = 1; j < m.vocab; j++) if (lg[j] > mx) { mx = lg[j]; am = j; }
            double z = 0; for (int j = 0; j < m.vocab; j++) z += exp(lg[j] - mx);
            nll += -(lg[ids.ids[i]] - mx - log(z)); cnt++; top1 += am == ids.ids[i];
            const double lse = mx + log(z);
            if (fsave) {
                int32_t tid[TOPK]; float tlg[TOPK];
                for (int k = 0; k < TOPK; k++) { tid[k] = -1; tlg[k] = -INFINITY; }
                for (int j = 0; j < m.vocab; j++) if (lg[j] > tlg[TOPK - 1]) {
                    int k = TOPK - 1; while (k > 0 && tlg[k - 1] < lg[j]) { tlg[k] = tlg[k - 1]; tid[k] = tid[k - 1]; k--; }
                    tlg[k] = lg[j]; tid[k] = j;
                }
                fwrite(&lse, 8, 1, fsave); fwrite(tid, 4, TOPK, fsave); fwrite(tlg, 4, TOPK, fsave);
            }
            if (fref) {
                double rl; int32_t tid[TOPK]; float tlg[TOPK];
                if (fread(&rl, 8, 1, fref) == 1 && fread(tid, 4, TOPK, fref) == TOPK && fread(tlg, 4, TOPK, fref) == TOPK) {
                    double k1 = 0;
                    for (int k = 0; k < TOPK; k++) { const double lp = tlg[k] - rl, lq = lg[tid[k]] - lse; k1 += exp(lp) * (lp - lq); }
                    kl += k1; agree += tid[0] == am; nref++;
                }
            }
            if (i + 1 < N && qw_decode(&m, &s, ids.ids[i])) return 1;
            if (cnt % 64 == 0) fprintf(stderr, "\r%d/%d ppl %.4f", cnt, N - first, exp(nll / cnt));
        }
        printf("\nperplexity over %d tokens: %.4f  (top-1 acc %.2f%%, %.1f tok/s)\n", cnt, exp(nll / cnt),
               100.0 * top1 / cnt, cnt / (now_s() - a));
        if (nref) printf("vs reference: KL %.5f nats/token (top-100 approx), top-1 agreement %.2f%% over %d\n",
                         kl / nref, 100.0 * agree / nref, nref);
        if (fsave) fclose(fsave);
        if (fref) fclose(fref);
        return 0;
    }

    /* ---------------------------------------------------------- raw completion */
    if (raw) {
        tok_ids ids = {0}; tok_encode(tk, raw, strlen(raw), 1, &ids);
        double a = now_s(); qw_prefill(&m, &s, ids.ids, (int)ids.n); double b = now_s();
        fputs(raw, stdout);
        double td; int n = generate(&m, &s, tk, &sp, n_max, 1, 0, NULL, &td);
        fprintf(stderr, "\n[prefill %zu tok %.1f tok/s | decode %d tok %.2f tok/s]\n", ids.n, ids.n / (b - a), n,
                n / td);
        return 0;
    }

    if (serve) {
        char *key = NULL;
        if (key_file) {
            size_t kl; key = read_file(key_file, &kl);
            if (!key) return 1;
            while (kl && (key[kl - 1] == '\n' || key[kl - 1] == '\r' || key[kl - 1] == ' ')) key[--kl] = 0;
        } else if (getenv("QW_API_KEY")) key = strdup(getenv("QW_API_KEY"));
        qw_server_cfg sc = { host, port, key, model_name, n_snap, TOK_EFFORT_HIGH, o.verbose, park_mb, g_vis, &g_vsc, g_vis_maxpx, hf_chat };
        if (effort_s) {
            if (!strcmp(effort_s, "off")) sc.default_effort = TOK_EFFORT_OFF;
            else if (!strcmp(effort_s, "low")) sc.default_effort = TOK_EFFORT_LOW;
            else if (!strcmp(effort_s, "xhigh")) sc.default_effort = TOK_EFFORT_XHIGH;
        }
        return qw_serve(&m, &s, tk, &sc);
    }
    if (snaptest && !prompt && text_file) { size_t len; prompt = read_file(text_file, &len); if (!prompt) return 1; }
    if (snaptest && prompt) {   /* snapshot/restore must not change anything (greedy, same chunking) */
        tok_msg um = { .role = "user", .content = prompt };
        tok_chat_opts c0 = tok_chat_defaults(); c0.effort = TOK_EFFORT_OFF;
        tok_ids pr = {0};
        if (tok_chat_encode(tk, &um, 1, &c0, &pr, err, sizeof err)) return 1;
        const int na = (int)pr.n / 2 + 3, nb = (int)pr.n - na;
        sampler g = { 0.0f, 1.0f, 0.0f, 1, 1 };
        size_t sb = qw_snapshot_bytes(&m, &s); void *snap; CK(cudaMallocHost(&snap, sb));
        tok_ids out1 = {0}, out2 = {0}, junk = {0};
        qw_reset(&m, &s);
        qw_prefill(&m, &s, pr.ids, na); qw_prefill(&m, &s, pr.ids + na, nb);
        generate(&m, &s, tk, &g, n_max, 0, 0, &out1, NULL);
        qw_reset(&m, &s);
        qw_prefill(&m, &s, pr.ids, na);
        double a = now_s(); qw_snapshot_save(&m, &s, snap); double b = now_s();
        qw_prefill(&m, &s, pr.ids + 5, (int)pr.n - 5);           /* move the state somewhere else */
        generate(&m, &s, tk, &g, 37, 0, 0, &junk, NULL);
        double c = now_s(); qw_snapshot_restore(&m, &s, snap); double d = now_s();
        qw_prefill(&m, &s, pr.ids + na, nb);
        generate(&m, &s, tk, &g, n_max, 0, 0, &out2, NULL);
        int same = out1.n == out2.n && !memcmp(out1.ids, out2.ids, 4 * out1.n);
        printf("\nsnapshot %.1f MB, save %.1f ms, restore %.1f ms: %s (%zu vs %zu tokens)\n", sb / 1e6,
               1e3 * (b - a), 1e3 * (d - c), same ? "IDENTICAL" : "DIFFERENT", out1.n, out2.n);
        /* parking: snapshot + KV rows (saved in two parts, like a conversation parked twice), the whole state
         * overwritten from position 0 by another prompt, then restored */
        const int cap = ((int)pr.n + 2 * n_max + 256 + 3) & ~3;
        const size_t kb = qw_kv_host_bytes(&m, &s, cap); void *kv; CK(cudaMallocHost(&kv, kb));
        tok_ids out3 = {0}, out4 = {0}, g1 = {0};
        qw_reset(&m, &s);
        qw_prefill(&m, &s, pr.ids, na);
        const int n1 = s.n_past, mn1 = qw_n_mtp(&s);
        qw_kv_save(&m, &s, kv, cap, 0, n1, 0, mn1);                 /* first park */
        generate(&m, &s, tk, &g, 40, 0, 0, &g1, NULL);              /* the conversation goes on */
        double e = now_s();
        qw_snapshot_save(&m, &s, snap);
        qw_kv_save(&m, &s, kv, cap, n1, s.n_past, mn1, qw_n_mtp(&s));   /* second park: only the new rows */
        double f = now_s();
        const int np = s.n_past;
        qw_prefill(&m, &s, pr.ids + na, nb);
        generate(&m, &s, tk, &g, n_max, 0, 0, &out3, NULL);
        qw_reset(&m, &s);                                           /* another conversation takes the state */
        qw_prefill(&m, &s, pr.ids + 7, (int)pr.n - 7);
        generate(&m, &s, tk, &g, 37, 0, 0, &junk, NULL);
        double h = now_s();
        qw_snapshot_restore(&m, &s, snap);
        qw_kv_restore(&m, &s, kv, cap, 0, np, 0, qw_n_mtp(&s));
        double k = now_s();
        qw_prefill(&m, &s, pr.ids + na, nb);
        generate(&m, &s, tk, &g, n_max, 0, 0, &out4, NULL);
        int same2 = out3.n == out4.n && !memcmp(out3.ids, out4.ids, 4 * out3.n);
        printf("park %d tok (KV %.1f MB for %d positions), save %.1f ms, restore %.1f ms: %s (%zu vs %zu tokens)\n",
               np, qw_kv_host_bytes(&m, &s, (np + 3) & ~3) / 1e6, np, 1e3 * (f - e), 1e3 * (k - h),
               same2 ? "IDENTICAL" : "DIFFERENT", out3.n, out4.n);
        return same && same2 ? 0 : 1;
    }
    /* ---------------------------------------------------------- chat */
    tok_chat_opts co = tok_chat_defaults(); co.join_text = hf_chat;
    if (effort_s) {
        if (!strcmp(effort_s, "off")) co.effort = TOK_EFFORT_OFF;
        else if (!strcmp(effort_s, "low")) co.effort = TOK_EFFORT_LOW;
        else if (!strcmp(effort_s, "high")) co.effort = TOK_EFFORT_HIGH;
        else if (!strcmp(effort_s, "xhigh")) co.effort = TOK_EFFORT_XHIGH;
    }
    if (co.effort == TOK_EFFORT_OFF && !temp_set) { sp.temp = 0.7f; sp.top_p = 0.8f; }
    /* conversation kept as messages; the prompt is re-encoded each turn and only
     * the new suffix is prefilled (the KV/recurrent state already holds the prefix) */
    int cap = 64, nmsg = 0;
    tok_msg *msgs = calloc(cap, sizeof *msgs);
    char **owned = calloc(cap * 2, sizeof(char *)); int nowned = 0;
    if (sys) { msgs[nmsg].role = "system"; msgs[nmsg].content = sys; nmsg++; }
    tok_ids ctx = {0};   /* ids currently in the state */
    tok_ids hist1 = {0}; /* template rendering of the finished history */
    char line[1 << 16];
    for (;;) {
        const char *user;
        if (prompt) user = prompt;
        else {
            fputs("\n\033[1m> \033[0m", stdout); fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            size_t l = strlen(line); while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (!l) continue;
            if (!strcmp(line, "/reset")) { qw_reset(&m, &s); ctx.n = 0; hist1.n = 0; nmsg = sys ? 1 : 0; continue; }
            if (!strcmp(line, "/quit")) break;
            user = owned[nowned++] = strdup(line);
        }
        if (nmsg + 2 >= cap) { cap *= 2; msgs = realloc(msgs, cap * sizeof *msgs); owned = realloc(owned, cap * 2 * sizeof(char *)); }
        memset(&msgs[nmsg], 0, sizeof msgs[0]);
        msgs[nmsg].role = "user"; msgs[nmsg].content = user; nmsg++;
        tok_ids pr = {0};
        if (tok_chat_encode(tk, msgs, nmsg, &co, &pr, err, sizeof err)) { fprintf(stderr, "chat: %s\n", err); return 1; }
        static qw_mm_image cli_mi; static int cli_has_img;
        if (image_file && prompt) {
            if (cli_image(tk, &m, &s, image_file, &pr, &cli_mi)) return 1;
            cli_has_img = 1;
        }
        /* tokens to feed: normally only the new turn. The state holds the ids the model really
         * generated (re-encoding the answer text may tokenize differently), so the suffix is
         * taken from the template: pr = hist1 + new_turn, and from hist1 we take everything
         * after the last assistant content (its <|im_end|> + separator). */
        tok_ids feed = {0};
        size_t c = 0;
        if (hist1.n && pr.n >= hist1.n && !memcmp(pr.ids, hist1.ids, 4 * hist1.n)) {
            size_t j = hist1.n; while (j > 0 && hist1.ids[j - 1] != TOK_IM_END) j--;
            if (j > 0) j--;                                   /* index of the last <|im_end|> */
            for (size_t i = j; i < hist1.n; i++) tok_ids_push(&feed, hist1.ids[i]);
            for (size_t i = hist1.n; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
            c = pr.n - feed.n;
        } else {
            while (c < ctx.n && c < pr.n && ctx.ids[c] == pr.ids[c]) c++;
            if (c < ctx.n) { qw_reset(&m, &s); c = 0; ctx.n = 0; }   /* history rewritten: start over */
            for (size_t i = c; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
        }
        double a = now_s();
        if (feed.n && qw_prefill_mm(&m, &s, feed.ids, (int)feed.n, &cli_mi, cli_has_img)) return 1;
        double b = now_s();
        for (size_t i = 0; i < feed.n; i++) tok_ids_push(&ctx, feed.ids[i]);
        tok_ids gen = {0};
        double td;
        /* the template may open the reasoning block itself (<think> at the end of the prompt) */
        int think0 = 0;
        for (size_t i = pr.n; i-- > 0 && pr.ids[i] != TOK_IM_START;)
            if (pr.ids[i] == TOK_THINK) { think0 = 1; break; } else if (pr.ids[i] == TOK_THINK_END) break;
        int n = generate(&m, &s, tk, &sp, n_max, show_think, think0, &gen, &td);
        { extern double qw_launch_t[4]; if (o.verbose && qw_launch_t[2] > 0)
            fprintf(stderr, "\n[graph launch call %.3f ms, launch->done %.3f ms, GPU event time %.3f ms, %d launches]",
                    1e3 * qw_launch_t[0] / qw_launch_t[2], 1e3 * qw_launch_t[1] / qw_launch_t[2],
                    1e3 * qw_launch_t[3] / qw_launch_t[2], (int)qw_launch_t[2]); }
        if (o.verbose && n > 0) {
            struct rusage ru; getrusage(RUSAGE_SELF, &ru);
            fprintf(stderr, "\n[PLE gathers %.3f ms per token; process major faults %ld]", 1e3 * qw_ple_t / n, ru.ru_majflt);
            { size_t fb, tb; CK(cudaMemGetInfo(&fb, &tb)); int ng = s.graph_ok; for (int i = 0; i < 18; i++) ng += s.g_verify_ok[i]; for (int i = 0; i < 4; i++) ng += s.g_mtp_ok[i];
              fprintf(stderr, "\n[VRAM free %.0f MiB, %d graphs]", fb / 1048576.0, ng); }
            fprintf(stderr, "\n[prefill phases: host %.0f ms, GPU wait %.0f ms, CPU experts %.0f ms (%.0f expert runs)]",
                    qw_pf_t[0] * 1e3, qw_pf_t[1] * 1e3, qw_pf_t[2] * 1e3, qw_pf_t[3]);
            qw_ple_t = 0;
        }
        if (s.spec && o.verbose && s.spec_steps)
            fprintf(stderr, "\n[spec: %llu steps (%.0f%% with 2 drafts), %.2f tok/step, draft 1 accepted %.1f%%, draft 2 %.1f%% | per step: "
                    "verify %.2f ms, sample %.2f ms, mtp %.2f ms]", (unsigned long long)s.spec_steps,
                    100.0 * s.spec_nd2 / s.spec_steps,
                    (double)s.spec_tok / s.spec_steps, 100.0 * s.spec_acc / s.spec_steps,
                    100.0 * s.spec_acc2 / (s.spec_nd2 ? s.spec_nd2 : 1), 1e3 * qw_spec_t[0] / s.spec_steps,
                    1e3 * qw_spec_t[1] / s.spec_steps, 1e3 * qw_spec_t[2] / s.spec_steps);
        for (size_t i = 0; i < gen.n; i++) tok_ids_push(&ctx, gen.ids[i]);
        /* the last generated id (stop token) was not decoded into the state; drop it */
        if (gen.n && tok_is_stop(gen.ids[gen.n - 1])) ctx.n--;
        fprintf(stderr, "\n\033[2m[prefill %zu tok %.0f tok/s | %d tok %.1f tok/s | ctx %d]\033[0m\n",
                feed.n, feed.n / (b - a + 1e-9), n, n / (td + 1e-9), s.n_past);
        /* store the assistant answer (reasoning + content) as a message */
        tok_range rr, cr, calls[4];
        int think = co.effort != TOK_EFFORT_OFF;
        tok_split_response(gen.ids, gen.n, think, &rr, &cr, calls, 4);
        size_t l1, l2;
        char *reason = tok_decode(tk, gen.ids + rr.start, rr.end - rr.start, &l1);
        char *content = tok_decode(tk, gen.ids + cr.start, cr.end - cr.start, &l2);
        owned[nowned++] = reason; owned[nowned++] = content;
        memset(&msgs[nmsg], 0, sizeof msgs[0]);
        msgs[nmsg].role = "assistant"; msgs[nmsg].content = content; msgs[nmsg].reasoning = reason; nmsg++;
        /* template rendering of the history so far (no generation prompt), for the next turn */
        hist1.n = 0;
        { tok_chat_opts h = co; h.add_generation_prompt = 0;
          if (tok_chat_encode(tk, msgs, nmsg, &h, &hist1, err, sizeof err)) hist1.n = 0; }
        tok_ids_free(&pr); tok_ids_free(&gen); tok_ids_free(&feed); (void)c;
        if (prompt) break;
    }
    return 0;
}
