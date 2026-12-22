/*
 * tok — command-line front end of the Qwen4 tokenizer (testing/debugging).
 *
 *   tok [--vocab PATH] encode [--special]   stdin text  -> ids (space separated)
 *   tok [--vocab PATH] decode               stdin ids   -> text (UTF-8, errors=replace)
 *   tok [--vocab PATH] stream               stdin ids   -> text via the streaming decoder
 *   tok [--vocab PATH] pieces               stdin text  -> pre-tokenizer pieces (one per line, C-escaped)
 *   tok [--vocab PATH] chat [--effort off|low|high|xhigh] [--thinking on|off]
 *                           [--no-gen] [--no-preserve] [--text]
 *                                           stdin JSON (messages array or {"messages":..,"tools":..})
 *                                           -> prompt ids (or the rendered text with --text)
 *   tok [--vocab PATH] bench FILE [REPS]    encode throughput
 *
 * Vocabulary: --vocab, else $QW_TOKENIZER, else assets/tiktoken.model.
 */
#define _POSIX_C_SOURCE 200809L
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static char *read_all(FILE *f, size_t *len) {
    size_t cap = 1 << 16, n = 0;
    char *b = malloc(cap);
    if (!b) return NULL;
    for (;;) {
        if (n == cap) {
            char *nb = realloc(b, cap *= 2);
            if (!nb) { free(b); return NULL; }
            b = nb;
        }
        size_t r = fread(b + n, 1, cap - n, f);
        if (!r) break;
        n += r;
    }
    *len = n;
    return b;
}

static void print_ids(const tok_ids *v) {
    for (size_t i = 0; i < v->n; i++) printf(i ? " %d" : "%d", v->ids[i]);
    printf("\n");
}

static int read_ids(tok_ids *v) {
    long x;
    while (scanf("%ld", &x) == 1) if (tok_ids_push(v, (int32_t)x)) return -1;
    return 0;
}

static void piece_cb(const char *p, size_t n, void *ctx) {
    (void)ctx;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20 || c == 0x7f) printf("\\x%02x", c);
        else putchar(c);
    }
    putchar('\n');
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int usage(void) {
    fprintf(stderr, "usage: tok [--vocab PATH] encode [--special] | decode | stream | pieces |\n"
                    "           chat [--effort E] [--thinking on|off] [--no-gen] [--no-preserve] [--hf-chat] [--text] |\n"
                    "           bench FILE [REPS]\n");
    return 2;
}

int main(int argc, char **argv) {
    const char *vocab = NULL;
    int a = 1;
    if (a + 1 < argc && !strcmp(argv[a], "--vocab")) { vocab = argv[a + 1]; a += 2; }
    if (a >= argc) return usage();
    const char *cmd = argv[a++];

    char err[256];
    double t0 = now();
    tokenizer *t = tok_load(vocab, err, sizeof err);
    if (!t) { fprintf(stderr, "tok: %s\n", err); return 1; }
    double tload = now() - t0;

    int rc = 0;
    tok_ids ids = { 0 };
    if (!strcmp(cmd, "encode")) {
        int special = a < argc && !strcmp(argv[a], "--special");
        size_t n; char *s = read_all(stdin, &n);
        if (!s || tok_encode(t, s, n, special, &ids)) { fprintf(stderr, "tok: encode failed\n"); rc = 1; }
        else print_ids(&ids);
        free(s);
    } else if (!strcmp(cmd, "decode")) {
        if (read_ids(&ids)) rc = 1;
        size_t n; char *s = rc ? NULL : tok_decode(t, ids.ids, ids.n, &n);
        if (!s) { fprintf(stderr, "tok: decode failed (invalid id?)\n"); rc = 1; }
        else { fwrite(s, 1, n, stdout); free(s); }
    } else if (!strcmp(cmd, "stream")) {
        if (read_ids(&ids)) rc = 1;
        tok_stream st; tok_stream_init(&st);
        char out[TOK_STREAM_OUT_MAX];
        for (size_t i = 0; i < ids.n && !rc; i++) {
            int k = tok_stream_push(t, &st, ids.ids[i], out);
            if (k < 0) { fprintf(stderr, "tok: invalid id %d\n", ids.ids[i]); rc = 1; break; }
            fwrite(out, 1, (size_t)k, stdout);
        }
        int k = tok_stream_flush(&st, out);
        fwrite(out, 1, (size_t)k, stdout);
    } else if (!strcmp(cmd, "pieces")) {
        size_t n; char *s = read_all(stdin, &n);
        if (!s) return 1;
        size_t on; char *v = malloc(3 * n + 1);
        tok_utf8_replace((const uint8_t *)s, n, 1, (uint8_t *)v, &on);
        tok_pretokenize(v, on, piece_cb, NULL);
        free(s); free(v);
    } else if (!strcmp(cmd, "chat")) {
        tok_chat_opts o = tok_chat_defaults();
        int text = 0;
        for (; a < argc; a++) {
            if (!strcmp(argv[a], "--effort") && a + 1 < argc) {
                const char *e = argv[++a];
                o.effort = !strcmp(e, "off") ? TOK_EFFORT_OFF : !strcmp(e, "low") ? TOK_EFFORT_LOW :
                           !strcmp(e, "high") ? TOK_EFFORT_HIGH : !strcmp(e, "xhigh") ? TOK_EFFORT_XHIGH :
                           (tok_effort)-1;
                if ((int)o.effort < 0) return usage();
            } else if (!strcmp(argv[a], "--thinking") && a + 1 < argc) {
                o.enable_thinking = !strcmp(argv[++a], "on");
            } else if (!strcmp(argv[a], "--no-gen")) o.add_generation_prompt = 0;
            else if (!strcmp(argv[a], "--no-preserve")) o.preserve_thinking = 0;
            else if (!strcmp(argv[a], "--hf-chat")) o.join_text = 1;
            else if (!strcmp(argv[a], "--text")) text = 1;
            else return usage();
        }
        size_t n; char *s = read_all(stdin, &n);
        if (!s || tok_chat_encode_json(t, s, n, &o, &ids, err, sizeof err)) {
            fprintf(stderr, "tok: chat: %s\n", s ? err : "read failed");
            rc = 1;
        } else if (text) {
            size_t on; char *d = tok_decode(t, ids.ids, ids.n, &on);
            fwrite(d, 1, on, stdout); free(d);
        } else print_ids(&ids);
        free(s);
    } else if (!strcmp(cmd, "bench")) {
        if (a >= argc) return usage();
        FILE *f = fopen(argv[a], "rb");
        if (!f) { perror(argv[a]); return 1; }
        size_t n; char *s = read_all(f, &n);
        fclose(f);
        int reps = a + 1 < argc ? atoi(argv[a + 1]) : 5;
        double best = 1e30;
        size_t ntok = 0;
        for (int r = 0; r < reps; r++) {
            ids.n = 0;
            double t1 = now();
            tok_encode(t, s, n, 0, &ids);
            double dt = now() - t1;
            if (dt < best) best = dt;
            ntok = ids.n;
        }
        size_t npieces = tok_utf8_valid((const uint8_t *)s, n) ? tok_pretokenize(s, n, NULL, NULL) : 0;
        double t2 = now();
        size_t dn; char *d = tok_decode(t, ids.ids, ids.n, &dn);
        double tdec = now() - t2;
        printf("load %.1f ms | %zu bytes -> %zu tokens (%zu pieces), %.3f bytes/token\n"
               "encode best of %d: %.1f ms = %.1f MB/s, %.2f Mtok/s | decode %.1f ms = %.0f MB/s, roundtrip %s\n",
               tload * 1e3, n, ntok, npieces, (double)n / (double)(ntok ? ntok : 1), reps, best * 1e3,
               n / best / 1e6, ntok / best / 1e6, tdec * 1e3, dn / tdec / 1e6,
               (dn == n && !memcmp(d, s, n)) ? "exact" : "DIFFERS (input not valid utf-8?)");
        free(d); free(s);
    } else {
        rc = usage();
    }
    tok_ids_free(&ids);
    tok_free(t);
    return rc;
}
