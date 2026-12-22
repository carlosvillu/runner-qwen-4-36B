/*
 * tokenizer.c — Qwen4 tokenizer + chat format. See tokenizer.h and
 * docs/spec/06-tokenizer.md. Pure C11 + libc.
 */
#include "tokenizer.h"
#include "unicode_tables.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UNUSED(x) (void)(x)
#if defined(__GNUC__)
#define LIKELY(x)   __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#endif

static void seterr(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* ======================================================================== */
/* id vector                                                                 */
/* ======================================================================== */
void tok_ids_free(tok_ids *v) { free(v->ids); v->ids = NULL; v->n = v->cap = 0; }

static int ids_reserve(tok_ids *v, size_t extra) {
    if (v->n + extra <= v->cap) return 0;
    size_t nc = v->cap ? v->cap : 64;
    while (nc < v->n + extra) nc *= 2;
    int32_t *p = realloc(v->ids, nc * sizeof *p);
    if (!p) return -1;
    v->ids = p; v->cap = nc;
    return 0;
}

int tok_ids_push(tok_ids *v, int32_t id) {
    if (UNLIKELY(v->n == v->cap) && ids_reserve(v, 1)) return -1;
    v->ids[v->n++] = id;
    return 0;
}

/* ======================================================================== */
/* tokenizer object                                                          */
/* ======================================================================== */
#define HT_BITS 19                      /* 524288 slots for 248044 keys     */
#define HT_SIZE (1u << HT_BITS)
#define SP_BITS 10
#define SP_SIZE (1u << SP_BITS)
#define N_SPECIAL (TOK_N_VOCAB - TOK_N_BASE)

struct tokenizer {
    uint8_t  *arena;                    /* token bytes, all ids, + padding  */
    uint32_t *off;                      /* [TOK_N_VOCAB + 1]                */
    uint64_t *ht;                       /* (tag << 32) | (id + 1)           */
    int32_t  *rank2;                    /* [65536] rank of 2-byte strings   */
    int32_t   rank1[256];               /* rank of single bytes             */
    uint32_t  sp_ht[SP_SIZE];           /* special strings: id + 1          */
};

static const char *const k_named_specials[] = {
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
    "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
    "<think>", "</think>", "<|audio_start|>", "<|audio_end|>", "<tts_pad>",
    "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>",
};
#define N_NAMED_SPECIALS (int)(sizeof k_named_specials / sizeof *k_named_specials)

static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

/* hash of a byte string (n >= 1). Reads only p[0..n). */
static inline uint64_t hbytes(const uint8_t *p, size_t n) {
    uint64_t h = (uint64_t)n * 0x9E3779B97F4A7C15ull;
    while (n > 8) {
        uint64_t v; memcpy(&v, p, 8);
        h = rotl64((h ^ v) * 0xff51afd7ed558ccdull, 31);
        p += 8; n -= 8;
    }
    uint64_t v;
    if (n >= 4) {
        uint32_t a, b; memcpy(&a, p, 4); memcpy(&b, p + n - 4, 4);
        v = ((uint64_t)a << 32) | b;
    } else {
        v = (uint64_t)p[0] | ((uint64_t)p[n >> 1] << 8) | ((uint64_t)p[n - 1] << 16);
    }
    h ^= v;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 29;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 32;
    return h;
}

static inline int32_t ht_get(const tokenizer *t, const uint8_t *p, size_t n) {
    uint64_t h = hbytes(p, n);
    uint32_t tag = (uint32_t)(h >> 32), i = (uint32_t)h & (HT_SIZE - 1);
    for (;;) {
        uint64_t e = t->ht[i];
        if (!e) return -1;
        if ((uint32_t)(e >> 32) == tag) {
            uint32_t id = (uint32_t)e - 1;
            uint32_t o = t->off[id];
            if (t->off[id + 1] - o == n && memcmp(t->arena + o, p, n) == 0) return (int32_t)id;
        }
        i = (i + 1) & (HT_SIZE - 1);
    }
}

/* rank of p[0..n) (n >= 1), -1 if not a token */
static inline int32_t rank_of(const tokenizer *t, const uint8_t *p, size_t n) {
    if (n == 2) return t->rank2[(p[0] << 8) | p[1]];
    if (n == 1) return t->rank1[p[0]];
    if (n > TOK_MAX_TOKEN_BYTES) return -1;
    return ht_get(t, p, n);
}

int32_t tok_rank(const tokenizer *t, const void *bytes, size_t len) {
    if (!len) return -1;
    return rank_of(t, bytes, len);
}

static uint32_t sp_hash(const uint8_t *p, size_t n) { return (uint32_t)hbytes(p, n); }

int32_t tok_special_id(const tokenizer *t, const char *s, size_t len) {
    if (len < 3 || len > TOK_MAX_SPECIAL_BYTES) return -1;
    uint32_t i = sp_hash((const uint8_t *)s, len) & (SP_SIZE - 1);
    for (;;) {
        uint32_t e = t->sp_ht[i];
        if (!e) return -1;
        uint32_t id = e - 1, o = t->off[id];
        if (t->off[id + 1] - o == len && memcmp(t->arena + o, s, len) == 0) return (int32_t)id;
        i = (i + 1) & (SP_SIZE - 1);
    }
}

static int b64val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

void tok_free(tokenizer *t) {
    if (!t) return;
    free(t->arena); free(t->off); free(t->ht); free(t->rank2);
    free(t);
}

tokenizer *tok_load(const char *path, char *err, size_t errlen) {
    if (!path) path = getenv("QW_TOKENIZER");
    if (!path) path = "assets/tiktoken.model";
    FILE *f = fopen(path, "rb");
    if (!f) { seterr(err, errlen, "open %s: %s", path, strerror(errno)); return NULL; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)fsz + 1);
    tokenizer *t = calloc(1, sizeof *t);
    if (!buf || !t || fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) {
        fclose(f); free(buf); free(t);
        seterr(err, errlen, "read %s failed", path);
        return NULL;
    }
    fclose(f);
    buf[fsz] = 0;

    /* decoded size <= 3/4 of the file; + specials + padding for wide loads */
    size_t acap = (size_t)fsz + N_SPECIAL * 40 + 64;
    t->arena = calloc(acap, 1);
    t->off = malloc((TOK_N_VOCAB + 1) * sizeof *t->off);
    t->ht = calloc(HT_SIZE, sizeof *t->ht);
    t->rank2 = malloc(65536 * sizeof *t->rank2);
    if (!t->arena || !t->off || !t->ht || !t->rank2) { seterr(err, errlen, "OOM"); goto fail; }

    size_t ap = 0;
    const char *p = buf, *end = buf + fsz;
    int32_t nid = 0;
    while (p < end) {
        if (*p == '\n' || *p == '\r') { p++; continue; }
        if (nid >= TOK_N_BASE) { seterr(err, errlen, "%s: more than %d tokens", path, TOK_N_BASE); goto fail; }
        /* base64 token */
        uint32_t acc = 0; int bits = 0;
        size_t start = ap;
        while (p < end && *p != ' ') {
            int v = b64val((unsigned char)*p);
            if (v < 0) {
                if (*p == '=') { p++; continue; }
                seterr(err, errlen, "%s: bad base64 at token %d", path, nid); goto fail;
            }
            acc = (acc << 6) | (uint32_t)v; bits += 6;
            if (bits >= 8) { bits -= 8; t->arena[ap++] = (uint8_t)(acc >> bits); }
            p++;
        }
        if (p >= end) { seterr(err, errlen, "%s: truncated line %d", path, nid); goto fail; }
        p++;
        long r = strtol(p, (char **)&p, 10);
        if (r != nid) { seterr(err, errlen, "%s: line %d has rank %ld (ranks must be contiguous)", path, nid, r); goto fail; }
        size_t len = ap - start;
        if (len == 0 || len > TOK_MAX_TOKEN_BYTES) { seterr(err, errlen, "%s: token %d has length %zu", path, nid, len); goto fail; }
        t->off[nid++] = (uint32_t)start;
    }
    if (nid != TOK_N_BASE) { seterr(err, errlen, "%s: %d tokens, expected %d", path, nid, TOK_N_BASE); goto fail; }
    /* control tokens */
    for (int id = TOK_N_BASE; id < TOK_N_VOCAB; id++) {
        t->off[id] = (uint32_t)ap;
        int k = id - TOK_N_BASE;
        if (k < N_NAMED_SPECIALS) ap += (size_t)sprintf((char *)t->arena + ap, "%s", k_named_specials[k]);
        else ap += (size_t)sprintf((char *)t->arena + ap, "<|reserved_token_%d|>", id);
    }
    t->off[TOK_N_VOCAB] = (uint32_t)ap;

    /* hash tables */
    for (int i = 0; i < 65536; i++) t->rank2[i] = -1;
    for (int i = 0; i < 256; i++) t->rank1[i] = -1;
    for (int32_t id = 0; id < TOK_N_BASE; id++) {
        const uint8_t *s = t->arena + t->off[id];
        size_t n = t->off[id + 1] - t->off[id];
        if (n == 1) t->rank1[s[0]] = id;
        if (n == 2) t->rank2[(s[0] << 8) | s[1]] = id;
        uint64_t h = hbytes(s, n);
        uint32_t i = (uint32_t)h & (HT_SIZE - 1);
        while (t->ht[i]) {
            uint32_t o = (uint32_t)t->ht[i] - 1;
            if (t->off[o + 1] - t->off[o] == n && !memcmp(t->arena + t->off[o], s, n)) {
                seterr(err, errlen, "%s: duplicate token %d / %u", path, id, o); goto fail;
            }
            i = (i + 1) & (HT_SIZE - 1);
        }
        t->ht[i] = ((h >> 32) << 32) | (uint64_t)(id + 1);
    }
    for (int i = 0; i < 256; i++)
        if (t->rank1[i] < 0) { seterr(err, errlen, "%s: byte 0x%02x missing from vocabulary", path, i); goto fail; }
    for (int32_t id = TOK_N_BASE; id < TOK_N_VOCAB; id++) {
        const uint8_t *s = t->arena + t->off[id];
        size_t n = t->off[id + 1] - t->off[id];
        uint32_t i = sp_hash(s, n) & (SP_SIZE - 1);
        while (t->sp_ht[i]) i = (i + 1) & (SP_SIZE - 1);
        t->sp_ht[i] = (uint32_t)id + 1;
    }
    free(buf);
    return t;
fail:
    free(buf);
    tok_free(t);
    return NULL;
}

const uint8_t *tok_token_bytes(const tokenizer *t, int32_t id, size_t *len) {
    if (id < 0 || id >= TOK_N_VOCAB) { if (len) *len = 0; return NULL; }
    if (len) *len = t->off[id + 1] - t->off[id];
    return t->arena + t->off[id];
}

/* ======================================================================== */
/* UTF-8                                                                     */
/* ======================================================================== */
/* Lead byte -> (sequence length, allowed range of the second byte). Per
 * Unicode Table 3-7; this is also exactly what CPython checks, so the
 * "maximal subpart" error positions match bytes.decode(errors="replace"). */
static inline int u8_lead(uint8_t b, uint8_t *lo, uint8_t *hi) {
    *lo = 0x80; *hi = 0xBF;
    if (b < 0x80) return 1;
    if (b < 0xC2) return 0;
    if (b < 0xE0) return 2;
    if (b < 0xF0) {
        if (b == 0xE0) *lo = 0xA0;
        else if (b == 0xED) *hi = 0x9F;
        return 3;
    }
    if (b < 0xF5) {
        if (b == 0xF0) *lo = 0x90;
        else if (b == 0xF4) *hi = 0x8F;
        return 4;
    }
    return 0;
}

/* length of the valid sequence at s[i] (1..4), 0 if invalid, -k if a valid
 * prefix of k bytes is cut by the end of the buffer, else the length of the
 * maximal subpart as a negative... see below. Returns:
 *   >0 : complete valid sequence of that length
 *    0 : invalid; *bad = length of the maximal ill-formed subpart (>= 1)
 *   <0 : valid but incomplete prefix of -ret bytes at end of buffer       */
static inline int u8_check(const uint8_t *s, size_t i, size_t n, int *bad) {
    uint8_t lo, hi;
    int len = u8_lead(s[i], &lo, &hi);
    if (len == 1) return 1;
    if (len == 0) { *bad = 1; return 0; }
    for (int k = 1; k < len; k++) {
        if (i + (size_t)k >= n) return -k;
        uint8_t c = s[i + (size_t)k];
        if (k == 1 ? (c < lo || c > hi) : (c < 0x80 || c > 0xBF)) { *bad = k; return 0; }
    }
    return len;
}

int tok_utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        /* ASCII fast path, 8 bytes at a time */
        while (i + 8 <= n) {
            uint64_t v; memcpy(&v, s + i, 8);
            if (v & 0x8080808080808080ull) break;
            i += 8;
        }
        if (i >= n) break;
        if (s[i] < 0x80) { i++; continue; }
        int bad, l = u8_check(s, i, n, &bad);
        if (l <= 0) return 0;
        i += (size_t)l;
    }
    return 1;
}

size_t tok_utf8_replace(const uint8_t *in, size_t n, int final, uint8_t *out, size_t *outn) {
    size_t i = 0, o = 0;
    while (i < n) {
        if (in[i] < 0x80) { out[o++] = in[i++]; continue; }
        int bad, l = u8_check(in, i, n, &bad);
        if (l > 0) {
            memcpy(out + o, in + i, (size_t)l); o += (size_t)l; i += (size_t)l;
        } else if (l == 0) {
            out[o++] = 0xEF; out[o++] = 0xBF; out[o++] = 0xBD;
            i += (size_t)bad;
        } else {               /* incomplete tail */
            if (!final) break;
            out[o++] = 0xEF; out[o++] = 0xBF; out[o++] = 0xBD;
            i = n;
        }
    }
    *outn = o;
    return i;
}

/* decode one code point of VALID utf-8 */
static inline uint32_t u8_dec(const uint8_t *s, int *len) {
    uint32_t b = s[0];
    if (b < 0x80) { *len = 1; return b; }
    if (b < 0xE0) { *len = 2; return ((b & 0x1F) << 6) | (s[1] & 0x3F); }
    if (b < 0xF0) { *len = 3; return ((b & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F); }
    *len = 4;
    return ((b & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) | ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
}

/* ======================================================================== */
/* decoding                                                                  */
/* ======================================================================== */
char *tok_decode(const tokenizer *t, const int32_t *ids, size_t n, size_t *outlen) {
    size_t total = 0;
    for (size_t i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= TOK_N_VOCAB) return NULL;
        total += t->off[ids[i] + 1] - t->off[ids[i]];
    }
    uint8_t *raw = malloc(total + 1);
    uint8_t *out = malloc(3 * total + 1);
    if (!raw || !out) { free(raw); free(out); return NULL; }
    size_t p = 0;
    for (size_t i = 0; i < n; i++) {
        size_t l = t->off[ids[i] + 1] - t->off[ids[i]];
        memcpy(raw + p, t->arena + t->off[ids[i]], l);
        p += l;
    }
    size_t on;
    tok_utf8_replace(raw, total, 1, out, &on);
    free(raw);
    out[on] = 0;
    if (outlen) *outlen = on;
    return (char *)out;
}

int tok_stream_push(const tokenizer *t, tok_stream *s, int32_t id, char *out) {
    size_t len;
    const uint8_t *b = tok_token_bytes(t, id, &len);
    if (!b) return -1;
    uint8_t buf[4 + TOK_MAX_TOKEN_BYTES];
    memcpy(buf, s->pend, (size_t)s->npend);
    memcpy(buf + s->npend, b, len);
    size_t n = (size_t)s->npend + len, on;
    size_t used = tok_utf8_replace(buf, n, 0, (uint8_t *)out, &on);
    s->npend = (int)(n - used);           /* <= 3 */
    memcpy(s->pend, buf + used, (size_t)s->npend);
    return (int)on;
}

int tok_stream_flush(tok_stream *s, char *out) {
    size_t on;
    tok_utf8_replace(s->pend, (size_t)s->npend, 1, (uint8_t *)out, &on);
    s->npend = 0;
    return (int)on;
}

/* ======================================================================== */
/* pre-tokenizer                                                             */
/* ======================================================================== */
static inline int cls_at(const uint8_t *s, size_t i, int *len) {
    uint8_t b = s[i];
    if (b < 0x80) { *len = 1; return ut_stage2[b]; }   /* block 0 is stage2[0..255] */
    return ut_class(u8_dec(s + i, len));
}
#define IS_LM(k) ((unsigned)((k) - UT_L) <= (unsigned)(UT_M - UT_L))

/* (?i) fold of the contraction letters: returns the lower-case ASCII letter
 * or 0. Membership from the generated UT_FOLD_* sets (s also has U+017F). */
static int fold_letter(uint32_t c) {
    static const uint32_t fs[] = UT_FOLD_S, ft[] = UT_FOLD_T, fm[] = UT_FOLD_M, fd[] = UT_FOLD_D,
                          fr[] = UT_FOLD_R, fe[] = UT_FOLD_E, fv[] = UT_FOLD_V, fl[] = UT_FOLD_L;
#define FOLD_IN(arr, ch) for (size_t q = 0; q < sizeof arr / sizeof *arr; q++) if (arr[q] == c) return ch;
    FOLD_IN(fs, 's') FOLD_IN(ft, 't') FOLD_IN(fm, 'm') FOLD_IN(fd, 'd')
    FOLD_IN(fr, 'r') FOLD_IN(fe, 'e') FOLD_IN(fv, 'v') FOLD_IN(fl, 'l')
#undef FOLD_IN
    return 0;
}

/* End (byte offset) of the regex piece starting at s[i], i < n; s valid UTF-8. */
static size_t next_piece(const uint8_t *s, size_t i, size_t n) {
    int l, l2;
    uint8_t c0 = s[i];
    int k = cls_at(s, i, &l);
    size_t j = i + (size_t)l;

    /* A1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c0 == '\'' && j < n) {
        int la; uint32_t a = (s[j] < 0x80) ? (la = 1, s[j]) : u8_dec(s + j, &la);
        int fa = fold_letter(a);
        if (fa == 's' || fa == 't' || fa == 'm' || fa == 'd') return j + (size_t)la;
        if ((fa == 'r' || fa == 'v' || fa == 'l') && j + (size_t)la < n) {
            int lb; uint32_t b = (s[j + la] < 0x80) ? (lb = 1, s[j + la]) : u8_dec(s + j + la, &lb);
            int fb = fold_letter(b);
            if ((fa == 'l') ? fb == 'l' : fb == 'e') return j + (size_t)la + (size_t)lb;
        }
    }
    /* A2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (IS_LM(k)) goto letters;
    if (k != UT_N && c0 != '\n' && c0 != '\r' && j < n && IS_LM(cls_at(s, j, &l2))) {
        j += (size_t)l2;
        goto letters;
    }
    /* A3: \p{N} */
    if (k == UT_N) return j;
    /* A4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    if (k == UT_OTHER || (c0 == ' ' && j < n && cls_at(s, j, &l2) == UT_OTHER)) {
        if (k != UT_OTHER) j += (size_t)l2;
        while (j < n && cls_at(s, j, &l2) == UT_OTHER) j += (size_t)l2;
        while (j < n && (s[j] == '\n' || s[j] == '\r')) j++;
        return j;
    }
    /* A5/A6/A7: whitespace run */
    {
        size_t last_nl_end = 0, last_start = i, p = i;
        int count = 0;
        while (p < n) {
            int lw;
            if (cls_at(s, p, &lw) != UT_WS) break;
            if (s[p] == '\n' || s[p] == '\r') last_nl_end = p + 1;
            last_start = p;
            p += (size_t)lw;
            count++;
        }
        if (last_nl_end) return last_nl_end;     /* \s*[\r\n]+ */
        if (p == n) return n;                    /* \s+(?!\S) at end */
        if (count >= 2) return last_start;       /* \s+(?!\S) */
        return j;                                /* \s+ */
    }
letters:
    for (;;) {
        if (j >= n) return j;
        uint8_t b = s[j];
        if (b < 0x80) {
            if ((uint8_t)((b | 0x20) - 'a') < 26) { j++; continue; }
            return j;
        }
        if (!IS_LM(cls_at(s, j, &l2))) return j;
        j += (size_t)l2;
    }
}

size_t tok_pretokenize(const char *text, size_t len,
                       void (*cb)(const char *piece, size_t len, void *ctx), void *ctx) {
    const uint8_t *s = (const uint8_t *)text;
    size_t i = 0, cnt = 0;
    while (i < len) {
        size_t e = next_piece(s, i, len);
        if (cb) cb(text + i, e - i, ctx);
        i = e; cnt++;
    }
    return cnt;
}

/* ======================================================================== */
/* BPE                                                                       */
/* ======================================================================== */
#define BPE_SMALL_MAX 192
#define RANK_NONE 0x7fffffff

/* tiktoken _byte_pair_merge, for 2 <= n <= BPE_SMALL_MAX */
static int bpe_small(const tokenizer *t, const uint8_t *p, size_t n, tok_ids *out) {
    uint32_t st[BPE_SMALL_MAX + 1];
    int32_t rk[BPE_SMALL_MAX + 1];
    size_t m = n + 1;                  /* parts incl. end sentinel */
    for (size_t i = 0; i + 1 < n; i++) {
        int32_t r = t->rank2[(p[i] << 8) | p[i + 1]];
        st[i] = (uint32_t)i; rk[i] = r < 0 ? RANK_NONE : r;
    }
    st[n - 1] = (uint32_t)(n - 1); rk[n - 1] = RANK_NONE;
    st[n] = (uint32_t)n; rk[n] = RANK_NONE;
    for (;;) {
        int32_t best = RANK_NONE; size_t bi = 0;
        for (size_t i = 0; i + 1 < m; i++)
            if (rk[i] < best) { best = rk[i]; bi = i; }
        if (best == RANK_NONE) break;
        /* merge parts bi and bi+1; new ranks before removal (tiktoken get_rank) */
        if (bi > 0) {
            int32_t r = (bi + 2 < m) ? rank_of(t, p + st[bi - 1], st[bi + 2] - st[bi - 1]) : -1;
            rk[bi - 1] = r < 0 ? RANK_NONE : r;
        }
        {
            int32_t r = (bi + 3 < m) ? rank_of(t, p + st[bi], st[bi + 3] - st[bi]) : -1;
            rk[bi] = r < 0 ? RANK_NONE : r;
        }
        memmove(st + bi + 1, st + bi + 2, (m - bi - 2) * sizeof *st);
        memmove(rk + bi + 1, rk + bi + 2, (m - bi - 2) * sizeof *rk);
        m--;
    }
    if (ids_reserve(out, m - 1)) return -1;
    for (size_t i = 0; i + 1 < m; i++)
        out->ids[out->n++] = rank_of(t, p + st[i], st[i + 1] - st[i]);
    return 0;
}

/* Same result for any n, O(n log n): doubly linked list of parts (indexed by
 * byte offset) + binary min-heap of candidate pairs keyed (rank, start).
 * A pair is identified by (start, end); stale entries are skipped. Popping
 * the minimum (rank, start) == "leftmost lowest rank" of tiktoken. */
typedef struct { int32_t rank; uint32_t start, end; } hent;

static inline int hless(const hent *a, const hent *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->start < b->start);
}
static void hpush(hent *h, size_t *hn, hent e) {
    size_t i = (*hn)++;
    while (i) {
        size_t pa = (i - 1) / 2;
        if (!hless(&e, &h[pa])) break;
        h[i] = h[pa]; i = pa;
    }
    h[i] = e;
}
static hent hpop(hent *h, size_t *hn) {
    hent top = h[0], e = h[--(*hn)];
    size_t i = 0, n = *hn;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && hless(&h[c + 1], &h[c])) c++;
        if (!hless(&h[c], &e)) break;
        h[i] = h[c]; i = c;
    }
    if (n) h[i] = e;
    return top;
}

static int bpe_large(const tokenizer *t, const uint8_t *p, size_t n, tok_ids *out) {
    uint32_t *nx = malloc((n + 1) * sizeof *nx);
    uint32_t *pv = malloc((n + 1) * sizeof *pv);
    uint8_t *live = malloc(n + 1);
    size_t hcap = 3 * n + 4, hn = 0;
    hent *h = malloc(hcap * sizeof *h);
    if (!nx || !pv || !live || !h) { free(nx); free(pv); free(live); free(h); return -1; }
    for (size_t i = 0; i <= n; i++) { nx[i] = (uint32_t)i + 1; pv[i] = (uint32_t)i - 1; live[i] = 1; }
    for (size_t i = 0; i + 1 < n; i++) {
        int32_t r = t->rank2[(p[i] << 8) | p[i + 1]];
        if (r >= 0) hpush(h, &hn, (hent){ r, (uint32_t)i, (uint32_t)i + 2 });
    }
    while (hn) {
        hent e = hpop(h, &hn);
        uint32_t a = e.start;
        if (!live[a]) continue;
        uint32_t b = nx[a];
        if (b >= n || nx[b] != e.end) continue;
        /* merge [a,b) + [b,end) */
        live[b] = 0;
        nx[a] = e.end;
        pv[e.end] = a;   /* e.end <= n; index n is the sentinel */
        if (hn + 2 > hcap) {
            hcap *= 2;
            hent *nh = realloc(h, hcap * sizeof *h);
            if (!nh) { free(nx); free(pv); free(live); free(h); return -1; }
            h = nh;
        }
        if (a > 0) {
            uint32_t l = pv[a];
            int32_t r = rank_of(t, p + l, e.end - l);
            if (r >= 0) hpush(h, &hn, (hent){ r, l, e.end });
        }
        if (e.end < n) {
            uint32_t r2e = nx[e.end];
            int32_t r = rank_of(t, p + a, r2e - a);
            if (r >= 0) hpush(h, &hn, (hent){ r, a, r2e });
        }
    }
    size_t cnt = 0;
    for (uint32_t i = 0; i < n; i = nx[i]) cnt++;
    int rc = ids_reserve(out, cnt);
    if (!rc)
        for (uint32_t i = 0; i < n; i = nx[i]) out->ids[out->n++] = rank_of(t, p + i, nx[i] - i);
    free(nx); free(pv); free(live); free(h);
    return rc;
}

static inline int encode_piece(const tokenizer *t, const uint8_t *p, size_t n, tok_ids *out) {
    int32_t r = rank_of(t, p, n);          /* whole-piece shortcut */
    if (r >= 0) {
        if (UNLIKELY(out->n == out->cap) && ids_reserve(out, 1)) return -1;
        out->ids[out->n++] = r;
        return 0;
    }
    if (n <= BPE_SMALL_MAX) return bpe_small(t, p, n, out);
    return bpe_large(t, p, n, out);
}

/* exposed for the self-test (forces one algorithm) */
int tok__bpe_force(const tokenizer *t, const uint8_t *p, size_t n, int large, tok_ids *out);
int tok__bpe_force(const tokenizer *t, const uint8_t *p, size_t n, int large, tok_ids *out) {
    if (n == 1) return tok_ids_push(out, t->rank1[p[0]]);
    if (!large && n <= BPE_SMALL_MAX) return bpe_small(t, p, n, out);
    return bpe_large(t, p, n, out);
}

/* ordinary encode of VALID utf-8 */
static int encode_ordinary_valid(const tokenizer *t, const uint8_t *s, size_t n, tok_ids *out) {
    size_t i = 0;
    while (i < n) {
        size_t e = next_piece(s, i, n);
        if (encode_piece(t, s + i, e - i, out)) return -1;
        i = e;
    }
    return 0;
}

int tok_encode(const tokenizer *t, const char *text, size_t len, int allow_special, tok_ids *out) {
    const uint8_t *s = (const uint8_t *)text;
    uint8_t *fixed = NULL;
    if (!tok_utf8_valid(s, len)) {
        fixed = malloc(3 * len + 1);
        if (!fixed) return -1;
        size_t on;
        tok_utf8_replace(s, len, 1, fixed, &on);
        s = fixed; len = on;
    }
    if (ids_reserve(out, len / 4 + 16)) { free(fixed); return -1; }
    int rc = 0;
    if (!allow_special) {
        rc = encode_ordinary_valid(t, s, len, out);
    } else {
        size_t start = 0, scan = 0;
        while (scan < len) {
            const uint8_t *lt = memchr(s + scan, '<', len - scan);
            if (!lt) break;
            size_t i = (size_t)(lt - s);
            size_t lim = len - i < TOK_MAX_SPECIAL_BYTES ? len - i : TOK_MAX_SPECIAL_BYTES;
            const uint8_t *gt = memchr(s + i + 1, '>', lim > 1 ? lim - 1 : 0);
            int32_t id = gt ? tok_special_id(t, (const char *)s + i, (size_t)(gt - (s + i)) + 1) : -1;
            if (id < 0) { scan = i + 1; continue; }
            if ((rc = encode_ordinary_valid(t, s + start, i - start, out))) break;
            if ((rc = tok_ids_push(out, id))) break;
            start = scan = (size_t)(gt - s) + 1;
        }
        if (!rc) rc = encode_ordinary_valid(t, s + start, len - start, out);
    }
    free(fixed);
    return rc;
}

/* ======================================================================== */
/* chat format                                                               */
/* ======================================================================== */
typedef struct { const char *p; size_t n; } sv;
static sv sv_c(const char *s) { sv r = { s, s ? strlen(s) : 0 }; return r; }

/* bump arena */
typedef struct ablk { struct ablk *next; size_t used, cap; char data[]; } ablk;
typedef struct { ablk *head; } arena;
static void *aalloc(arena *a, size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (!a->head || a->head->used + n > a->head->cap) {
        size_t cap = n > 65536 ? n : 65536;
        ablk *b = malloc(sizeof *b + cap);
        if (!b) return NULL;
        b->next = a->head; b->used = 0; b->cap = cap; a->head = b;
    }
    void *r = a->head->data + a->head->used;
    a->head->used += n;
    return r;
}
static void afree(arena *a) {
    while (a->head) { ablk *n = a->head->next; free(a->head); a->head = n; }
}

/* growable string builder (in the arena when finished) */
typedef struct { char *p; size_t n, cap; int oom; } sbuf;
static void sb_put(sbuf *b, const void *s, size_t n) {
    if (b->oom || !n) return;
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 256;
        while (nc < b->n + n + 1) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) { b->oom = 1; return; }
        b->p = np; b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_putc(sbuf *b, char c) { sb_put(b, &c, 1); }
static sv sb_to_arena(sbuf *b, arena *a) {
    sv r = { "", 0 };
    if (b->oom) return r;
    char *p = aalloc(a, b->n + 1);
    if (!p) { b->oom = 1; return r; }
    if (b->n) memcpy(p, b->p, b->n);
    p[b->n] = 0;
    r.p = p; r.n = b->n;
    free(b->p); b->p = NULL; b->n = b->cap = 0;
    return r;
}

/* Python str.isspace() code points (what strip()/lstrip()/rstrip() remove) */
static int py_isspace(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 ||
           c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}
/* strings here are valid utf-8 (sanitized up front) */
static sv sv_lstrip(sv s) {
    while (s.n) {
        int l; uint32_t c = u8_dec((const uint8_t *)s.p, &l);
        if (!py_isspace(c)) break;
        s.p += l; s.n -= (size_t)l;
    }
    return s;
}
static sv sv_rstrip(sv s) {
    while (s.n) {
        size_t k = s.n - 1;
        while (k > 0 && ((uint8_t)s.p[k] & 0xC0) == 0x80) k--;
        int l; uint32_t c = u8_dec((const uint8_t *)s.p + k, &l);
        if (!py_isspace(c)) break;
        s.n = k;
    }
    return s;
}
static sv sv_strip(sv s) { return sv_rstrip(sv_lstrip(s)); }

enum { R_SYSTEM, R_USER, R_ASSISTANT, R_TOOL };

typedef struct { int type; sv text; } ipart;
typedef struct { sv id; int has_id; sv body; } icall;
typedef struct {
    int role;
    ipart *parts; int nparts;
    sv reasoning;
    icall *calls; int ncalls;
    int has_tcid; sv tcid;
} imsg;

typedef struct {
    const tokenizer *t; tok_ids *out; int rc;
    int join; sbuf run;      /* join_text: plain text since the last special token */
} emitter;
static void emit_flush(emitter *e) {
    if (e->run.oom) e->rc = -1;
    if (!e->rc && e->run.n && tok_encode(e->t, e->run.p, e->run.n, 0, e->out)) e->rc = -1;
    e->run.n = 0;
}
static void emit(emitter *e, sv s, int special) {
    if (e->rc || !s.n) return;               /* empty segments are skipped */
    if (e->join) { sb_put(&e->run, s.p, s.n); return; }
    if (tok_encode(e->t, s.p, s.n, special, e->out)) e->rc = -1;
}
/* template text, may hold special tokens; with join_text only these split the text runs (content never does) */
static void emit_S(emitter *e, const char *s) {
    static const char *const sp[] = { "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>" };
    if (!e->join) { emit(e, sv_c(s), 1); return; }
    while (*s && !e->rc) {
        size_t l = 0;
        for (size_t i = 0; *s == '<' && !l && i < sizeof sp / sizeof *sp; i++)
            if (!strncmp(s, sp[i], strlen(sp[i]))) l = strlen(sp[i]);
        if (!l) { sb_putc(&e->run, *s++); continue; }
        emit_flush(e);
        if (!e->rc && tok_encode(e->t, s, l, 1, e->out)) e->rc = -1;
        s += l;
    }
}

static void emit_media(emitter *e, int type) {
    if (type == TOK_PART_IMAGE) emit_S(e, "<|vision_start|><|image_pad|><|vision_end|>");
    else if (type == TOK_PART_VIDEO) emit_S(e, "<|vision_start|><|video_pad|><|vision_end|>");
    else if (type == TOK_PART_AUDIO) emit_S(e, "<|audio_start|><|audio_pad|><|audio_end|>");
}
static void emit_content(emitter *e, const imsg *m) {
    for (int i = 0; i < m->nparts; i++) {
        if (m->parts[i].type == TOK_PART_TEXT) emit(e, m->parts[i].text, 0);
        else emit_media(e, m->parts[i].type);
    }
}

int tok_effective_effort(int enable_thinking, tok_effort effort) {
    if (effort < TOK_EFFORT_DEFAULT || effort > TOK_EFFORT_XHIGH) return -1;
    if (enable_thinking < 0) return effort == TOK_EFFORT_DEFAULT ? TOK_EFFORT_HIGH : (int)effort;
    if (enable_thinking == 0)
        return (effort == TOK_EFFORT_DEFAULT || effort == TOK_EFFORT_OFF) ? TOK_EFFORT_OFF : -1;
    if (effort == TOK_EFFORT_OFF) return -1;
    return effort == TOK_EFFORT_DEFAULT ? TOK_EFFORT_HIGH : (int)effort;
}

static const char *effort_name(int e) {
    switch (e) {
    case TOK_EFFORT_OFF: return "off";
    case TOK_EFFORT_LOW: return "low";
    case TOK_EFFORT_HIGH: return "high";
    case TOK_EFFORT_XHIGH: return "xhigh";
    default: return NULL;
    }
}

/* EQ _reorder_tool_results: msgs is an array of pointers, reordered in place */
static void reorder_tool_results(imsg **msgs, int n) {
    const imsg *last_asst = NULL;
    int i = 0;
    while (i < n) {
        if (msgs[i]->role == R_ASSISTANT) { last_asst = msgs[i]; i++; continue; }
        if (msgs[i]->role != R_TOOL) { i++; continue; }
        int s = i;
        while (i < n && msgs[i]->role == R_TOOL) i++;
        int cnt = i - s, ok = 1;
        int pos[cnt > 0 ? cnt : 1];
        for (int k = 0; k < cnt && ok; k++) {
            const imsg *tm = msgs[s + k];
            pos[k] = -1;
            if (tm->has_tcid && last_asst) {
                for (int c = 0; c < last_asst->ncalls; c++) {
                    const icall *ic = &last_asst->calls[c];
                    if (ic->has_id && ic->id.n == tm->tcid.n && !memcmp(ic->id.p, tm->tcid.p, ic->id.n)) {
                        pos[k] = c; break;   /* first occurrence wins */
                    }
                }
            }
            if (pos[k] < 0) ok = 0;
        }
        if (!ok) continue;
        /* stable insertion sort by position */
        for (int a = 1; a < cnt; a++) {
            imsg *mv = msgs[s + a]; int pk = pos[a], b = a - 1;
            while (b >= 0 && pos[b] > pk) { msgs[s + b + 1] = msgs[s + b]; pos[b + 1] = pos[b]; b--; }
            msgs[s + b + 1] = mv; pos[b + 1] = pk;
        }
    }
}

/* the common renderer (EQ encode) */
static int chat_render(const tokenizer *t, imsg *in, int n, const tok_chat_opts *o,
                       const sv *tools, int ntools, tok_ids *out, char *err, size_t errlen) {
    int effort = tok_effective_effort(o->enable_thinking, o->effort);
    if (effort < 0) {
        seterr(err, errlen, "conflict thinking settings: enable_thinking=%d reasoning_effort=%d",
               o->enable_thinking, (int)o->effort);
        return -1;
    }
    imsg **msgs = malloc((size_t)(n > 0 ? n : 1) * sizeof *msgs);
    if (!msgs) { seterr(err, errlen, "OOM"); return -1; }
    for (int i = 0; i < n; i++) msgs[i] = &in[i];
    if (!o->preserve_thinking) {
        int last_user = -1;
        for (int i = n - 1; i >= 0; i--) if (msgs[i]->role == R_USER) { last_user = i; break; }
        for (int i = 0; i < last_user; i++)
            if (msgs[i]->role == R_ASSISTANT) msgs[i]->reasoning = sv_c("");
    }
    reorder_tool_results(msgs, n);

    emitter E = { .t = t, .out = out, .join = o->join_text }, *e = &E;
    char hdr[64];
    snprintf(hdr, sizeof hdr, "Reasoning effort is set to %s.", effort_name(effort));
    /* effort system turn (always msgs[0]); tools attach to it */
    emit_S(e, "<|im_start|>system\n");
    emit(e, sv_c(hdr), 0);
    if (ntools > 0) {
        emit_S(e, "\n\n");     /* content is non-empty */
        emit_S(e, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                  "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (int i = 0; i < ntools; i++) { emit(e, tools[i], 0); emit_S(e, "\n"); }
        emit_S(e, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        emit_S(e, "<tool_call>\n");
        emit(e, sv_c("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                     "</parameter>\n</function>\n"), 0);
        emit_S(e, "</tool_call>");
    }
    emit_S(e, "<|im_end|>\n");

    for (int i = 0; i < n; i++) {
        imsg *m = msgs[i];
        switch (m->role) {
        case R_SYSTEM:
            emit_S(e, "<|im_start|>system\n"); emit_content(e, m); emit_S(e, "<|im_end|>\n");
            break;
        case R_USER:
            emit_S(e, "<|im_start|>user\n"); emit_content(e, m); emit_S(e, "<|im_end|>\n");
            break;
        case R_TOOL:
            emit_S(e, "<|im_start|>tool\n"); emit_content(e, m); emit_S(e, "\n<|im_end|>\n");
            break;
        case R_ASSISTANT: {
            emit_S(e, "<|im_start|>assistant\n");
            /* outer strip walk over the content parts (stop at media) */
            ipart tmp[m->nparts > 0 ? m->nparts : 1];
            if (m->nparts) memcpy(tmp, m->parts, (size_t)m->nparts * sizeof *tmp);
            for (int k = 0; k < m->nparts; k++) {
                if (tmp[k].type == TOK_PART_TEXT && !tmp[k].text.n) continue;
                if (tmp[k].type != TOK_PART_TEXT) break;
                tmp[k].text = sv_lstrip(tmp[k].text);
                if (tmp[k].text.n) break;
            }
            for (int k = m->nparts - 1; k >= 0; k--) {
                if (tmp[k].type == TOK_PART_TEXT && !tmp[k].text.n) continue;
                if (tmp[k].type != TOK_PART_TEXT) break;
                tmp[k].text = sv_rstrip(tmp[k].text);
                if (tmp[k].text.n) break;
            }
            emit_S(e, "<think>");
            emit(e, sv_strip(m->reasoning), 0);
            emit_S(e, "</think>");
            for (int k = 0; k < m->nparts; k++) {
                if (tmp[k].type == TOK_PART_TEXT) emit(e, tmp[k].text, 0);
                else emit_media(e, tmp[k].type);
            }
            for (int c = 0; c < m->ncalls; c++) {
                emit_S(e, "<tool_call>\n");
                emit(e, m->calls[c].body, 0);
                emit_S(e, "</tool_call>");
            }
            emit_S(e, "<|im_end|>");
            emit_S(e, "\n");
            break;
        }
        }
    }
    if (o->add_generation_prompt) {
        emit_S(e, "<|im_start|>assistant\n");
        emit_S(e, "<think>");
        if (effort == TOK_EFFORT_OFF) emit_S(e, "</think>");
    }
    emit_flush(e);
    free(E.run.p);
    free(msgs);
    if (E.rc) { seterr(err, errlen, "OOM"); return -1; }
    return 0;
}

static int role_of(sv r) {
#define RIS(s) (r.n == sizeof(s) - 1 && !memcmp(r.p, s, r.n))
    if (RIS("system") || RIS("developer")) return R_SYSTEM;
    if (RIS("user")) return R_USER;
    if (RIS("assistant")) return R_ASSISTANT;
    if (RIS("tool")) return R_TOOL;
#undef RIS
    return -1;
}

/* sanitize (invalid utf-8 -> U+FFFD) into the arena if needed */
static sv sv_clean(arena *a, sv s, int *oom) {
    if (!s.p || tok_utf8_valid((const uint8_t *)s.p, s.n)) return s;
    uint8_t *o = aalloc(a, 3 * s.n + 1);
    if (!o) { *oom = 1; return s; }
    size_t on;
    tok_utf8_replace((const uint8_t *)s.p, s.n, 1, o, &on);
    o[on] = 0;
    sv r = { (const char *)o, on };
    return r;
}

static sv render_call_body(arena *a, sv name, const sv *keys, const sv *vals, int nargs, int *oom) {
    sbuf b = { 0 };
    sb_puts(&b, "<function="); sb_put(&b, name.p, name.n); sb_puts(&b, ">\n");
    for (int k = 0; k < nargs; k++) {
        sb_puts(&b, "<parameter="); sb_put(&b, keys[k].p, keys[k].n); sb_puts(&b, ">\n");
        sb_put(&b, vals[k].p, vals[k].n); sb_puts(&b, "\n</parameter>\n");
    }
    sb_puts(&b, "</function>\n");
    sv r = sb_to_arena(&b, a);
    if (b.oom) { *oom = 1; free(b.p); }
    return r;
}

int tok_chat_encode(const tokenizer *t, const tok_msg *msgs, int n, const tok_chat_opts *opts,
                    tok_ids *out, char *err, size_t errlen) {
    tok_chat_opts o = opts ? *opts : tok_chat_defaults();
    arena A = { 0 };
    int oom = 0, rc = -1;
    imsg *im = aalloc(&A, (size_t)(n > 0 ? n : 1) * sizeof *im);
    sv *tools = aalloc(&A, (size_t)(o.n_tools > 0 ? o.n_tools : 1) * sizeof *tools);
    if (!im || !tools) { seterr(err, errlen, "OOM"); goto done; }
    for (int i = 0; i < o.n_tools; i++) tools[i] = sv_clean(&A, sv_c(o.tools_json[i]), &oom);
    for (int i = 0; i < n; i++) {
        const tok_msg *m = &msgs[i];
        imsg *x = &im[i];
        memset(x, 0, sizeof *x);
        x->role = m->role ? role_of(sv_c(m->role)) : -1;
        if (x->role < 0) { seterr(err, errlen, "unsupported message role: %s", m->role ? m->role : "(null)"); goto done; }
        if (m->parts) {
            x->nparts = m->n_parts;
            x->parts = aalloc(&A, (size_t)(m->n_parts > 0 ? m->n_parts : 1) * sizeof *x->parts);
            if (!x->parts) { oom = 1; break; }
            for (int k = 0; k < m->n_parts; k++) {
                x->parts[k].type = m->parts[k].type;
                sv s = { m->parts[k].text ? m->parts[k].text : "",
                         m->parts[k].text ? (m->parts[k].len ? m->parts[k].len : strlen(m->parts[k].text)) : 0 };
                x->parts[k].text = sv_clean(&A, s, &oom);
            }
        } else if (m->content) {
            x->nparts = 1;
            x->parts = aalloc(&A, sizeof *x->parts);
            if (!x->parts) { oom = 1; break; }
            x->parts[0].type = TOK_PART_TEXT;
            x->parts[0].text = sv_clean(&A, sv_c(m->content), &oom);
        }
        x->reasoning = sv_clean(&A, sv_c(m->reasoning ? m->reasoning : ""), &oom);
        if (m->tool_call_id) { x->has_tcid = 1; x->tcid = sv_clean(&A, sv_c(m->tool_call_id), &oom); }
        if (x->role == R_ASSISTANT && m->n_tool_calls > 0) {
            x->ncalls = m->n_tool_calls;
            x->calls = aalloc(&A, (size_t)m->n_tool_calls * sizeof *x->calls);
            if (!x->calls) { oom = 1; break; }
            for (int c = 0; c < m->n_tool_calls; c++) {
                const tok_tool_call *tc = &m->tool_calls[c];
                int na = tc->n_args;
                sv *ks = aalloc(&A, (size_t)(na > 0 ? na : 1) * sizeof *ks);
                sv *vs = aalloc(&A, (size_t)(na > 0 ? na : 1) * sizeof *vs);
                if (!ks || !vs) { oom = 1; break; }
                for (int k = 0; k < na; k++) {
                    ks[k] = sv_c(tc->args[k].key ? tc->args[k].key : "");
                    vs[k] = sv_c(tc->args[k].value ? tc->args[k].value : "");
                }
                sv body = render_call_body(&A, sv_c(tc->name ? tc->name : ""), ks, vs, na, &oom);
                x->calls[c].body = sv_clean(&A, body, &oom);
                x->calls[c].has_id = tc->id != NULL;
                if (tc->id) x->calls[c].id = sv_clean(&A, sv_c(tc->id), &oom);
            }
        }
    }
    if (oom) { seterr(err, errlen, "OOM"); goto done; }
    rc = chat_render(t, im, n, &o, tools, o.n_tools, out, err, errlen);
done:
    afree(&A);
    return rc;
}

/* ======================================================================== */
/* minimal JSON (for tok_chat_encode_json)                                   */
/* ======================================================================== */
enum { J_NULL, J_FALSE, J_TRUE, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct jv jv;
struct jv {
    int type;
    sv s;               /* string (decoded utf-8) or number text */
    int is_int;
    jv **items;         /* array items / object values */
    sv *keys;           /* object keys */
    int n;
};

typedef struct {
    const char *p, *e;
    arena *a;
    char *err; size_t errlen;
    int failed, depth;
} jparser;

static void jfail(jparser *J, const char *msg) {
    if (!J->failed) seterr(J->err, J->errlen, "JSON: %s (%ld bytes before end)", msg, (long)(J->e - J->p));
    J->failed = 1;
}
static void jws(jparser *J) {
    while (J->p < J->e && (*J->p == ' ' || *J->p == '\t' || *J->p == '\n' || *J->p == '\r')) J->p++;
}
static int hex4(const char *p, uint32_t *v) {
    *v = 0;
    for (int i = 0; i < 4; i++) {
        int c = p[i], d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1;
        *v = (*v << 4) | (uint32_t)d;
    }
    return 0;
}
static void sb_cp(sbuf *b, uint32_t c) {
    char u[4];
    if (c < 0x80) { sb_putc(b, (char)c); return; }
    if (c < 0x800) { u[0] = (char)(0xC0 | (c >> 6)); u[1] = (char)(0x80 | (c & 0x3F)); sb_put(b, u, 2); return; }
    if (c < 0x10000) {
        u[0] = (char)(0xE0 | (c >> 12)); u[1] = (char)(0x80 | ((c >> 6) & 0x3F));
        u[2] = (char)(0x80 | (c & 0x3F)); sb_put(b, u, 3); return;
    }
    u[0] = (char)(0xF0 | (c >> 18)); u[1] = (char)(0x80 | ((c >> 12) & 0x3F));
    u[2] = (char)(0x80 | ((c >> 6) & 0x3F)); u[3] = (char)(0x80 | (c & 0x3F)); sb_put(b, u, 4);
}
static sv jstring(jparser *J) {
    sbuf b = { 0 };
    J->p++;  /* opening quote */
    for (;;) {
        if (J->p >= J->e) { jfail(J, "unterminated string"); break; }
        const char *q = J->p;
        while (q < J->e && *q != '"' && *q != '\\' && (unsigned char)*q >= 0x20) q++;
        sb_put(&b, J->p, (size_t)(q - J->p));
        J->p = q;
        if (q >= J->e) { jfail(J, "unterminated string"); break; }
        if (*q == '"') { J->p++; break; }
        if ((unsigned char)*q < 0x20) { jfail(J, "control character in string"); break; }
        /* escape */
        if (q + 1 >= J->e) { jfail(J, "bad escape"); break; }
        char c = q[1];
        J->p = q + 2;
        switch (c) {
        case '"': sb_putc(&b, '"'); break;
        case '\\': sb_putc(&b, '\\'); break;
        case '/': sb_putc(&b, '/'); break;
        case 'b': sb_putc(&b, '\b'); break;
        case 'f': sb_putc(&b, '\f'); break;
        case 'n': sb_putc(&b, '\n'); break;
        case 'r': sb_putc(&b, '\r'); break;
        case 't': sb_putc(&b, '\t'); break;
        case 'u': {
            uint32_t v, v2;
            if (J->e - J->p < 4 || hex4(J->p, &v)) { jfail(J, "bad \\u escape"); goto out; }
            J->p += 4;
            if (v >= 0xD800 && v <= 0xDBFF && J->e - J->p >= 6 && J->p[0] == '\\' && J->p[1] == 'u' &&
                !hex4(J->p + 2, &v2) && v2 >= 0xDC00 && v2 <= 0xDFFF) {
                J->p += 6;
                v = 0x10000 + ((v - 0xD800) << 10) + (v2 - 0xDC00);
            }
            /* lone surrogates: the reference's tiktoken turns them into U+FFFD */
            if (v >= 0xD800 && v <= 0xDFFF) v = 0xFFFD;
            sb_cp(&b, v);
            break;
        }
        default: jfail(J, "bad escape"); goto out;
        }
    }
out:;
    sv r = sb_to_arena(&b, J->a);
    if (b.oom) { free(b.p); jfail(J, "OOM"); }
    return r;
}

static jv *jvalue(jparser *J);
static jv *jnew(jparser *J, int type) {
    jv *v = aalloc(J->a, sizeof *v);
    if (!v) { jfail(J, "OOM"); return NULL; }
    memset(v, 0, sizeof *v);
    v->type = type;
    return v;
}
static jv *jcontainer(jparser *J, int obj) {
    jv *v = jnew(J, obj ? J_OBJ : J_ARR);
    if (!v) return NULL;
    if (++J->depth > 200) { jfail(J, "nesting too deep"); return NULL; }
    J->p++;
    int cap = 0;
    jws(J);
    if (J->p < J->e && *J->p == (obj ? '}' : ']')) { J->p++; J->depth--; return v; }
    for (;;) {
        sv key = { 0 };
        jws(J);
        if (obj) {
            if (J->p >= J->e || *J->p != '"') { jfail(J, "expected key"); return NULL; }
            key = jstring(J);
            jws(J);
            if (J->p >= J->e || *J->p != ':') { jfail(J, "expected ':'"); return NULL; }
            J->p++;
        }
        jv *item = jvalue(J);
        if (J->failed) return NULL;
        int dup = -1;
        if (obj)
            for (int k = 0; k < v->n; k++)
                if (v->keys[k].n == key.n && !memcmp(v->keys[k].p, key.p, key.n)) { dup = k; break; }
        if (dup >= 0) {
            v->items[dup] = item;      /* python dict: first position, last value */
        } else {
            if (v->n == cap) {
                int nc = cap ? cap * 2 : 8;
                jv **ni = aalloc(J->a, (size_t)nc * sizeof *ni);
                sv *nk = obj ? aalloc(J->a, (size_t)nc * sizeof *nk) : NULL;
                if (!ni || (obj && !nk)) { jfail(J, "OOM"); return NULL; }
                if (v->n) {
                    memcpy(ni, v->items, (size_t)v->n * sizeof *ni);
                    if (obj) memcpy(nk, v->keys, (size_t)v->n * sizeof *nk);
                }
                v->items = ni; v->keys = nk; cap = nc;
            }
            v->items[v->n] = item;
            if (obj) v->keys[v->n] = key;
            v->n++;
        }
        jws(J);
        if (J->p < J->e && *J->p == ',') { J->p++; continue; }
        if (J->p < J->e && *J->p == (obj ? '}' : ']')) { J->p++; break; }
        jfail(J, obj ? "expected ',' or '}'" : "expected ',' or ']'");
        return NULL;
    }
    J->depth--;
    return v;
}
static jv *jvalue(jparser *J) {
    jws(J);
    if (J->p >= J->e) { jfail(J, "unexpected end"); return NULL; }
    char c = *J->p;
    if (c == '{') return jcontainer(J, 1);
    if (c == '[') return jcontainer(J, 0);
    if (c == '"') { jv *v = jnew(J, J_STR); if (v) v->s = jstring(J); return v; }
#define LIT(str, ty) if ((size_t)(J->e - J->p) >= sizeof(str) - 1 && !memcmp(J->p, str, sizeof(str) - 1)) \
        { J->p += sizeof(str) - 1; return jnew(J, ty); }
    LIT("null", J_NULL) LIT("true", J_TRUE) LIT("false", J_FALSE)
#undef LIT
    /* python json.loads extensions */
    static const char *const nonfinite[] = { "NaN", "Infinity", "-Infinity" };
    for (int k = 0; k < 3; k++) {
        size_t kl = strlen(nonfinite[k]);
        if ((size_t)(J->e - J->p) >= kl && !memcmp(J->p, nonfinite[k], kl)) {
            jv *v = jnew(J, J_NUM);
            if (v) { v->s.p = J->p; v->s.n = kl; v->is_int = 0; }
            J->p += kl;
            return v;
        }
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char *s = J->p;
        int isint = 1;
        if (*J->p == '-') J->p++;
        if (J->p >= J->e || *J->p < '0' || *J->p > '9') { jfail(J, "bad number"); return NULL; }
        if (*J->p == '0') J->p++;
        else while (J->p < J->e && *J->p >= '0' && *J->p <= '9') J->p++;
        if (J->p < J->e && *J->p == '.') {
            isint = 0; J->p++;
            if (J->p >= J->e || *J->p < '0' || *J->p > '9') { jfail(J, "bad number"); return NULL; }
            while (J->p < J->e && *J->p >= '0' && *J->p <= '9') J->p++;
        }
        if (J->p < J->e && (*J->p == 'e' || *J->p == 'E')) {
            isint = 0; J->p++;
            if (J->p < J->e && (*J->p == '+' || *J->p == '-')) J->p++;
            if (J->p >= J->e || *J->p < '0' || *J->p > '9') { jfail(J, "bad number"); return NULL; }
            while (J->p < J->e && *J->p >= '0' && *J->p <= '9') J->p++;
        }
        jv *v = jnew(J, J_NUM);
        if (v) { v->s.p = s; v->s.n = (size_t)(J->p - s); v->is_int = isint; }
        return v;
    }
    jfail(J, "unexpected character");
    return NULL;
}

static jv *jget(const jv *o, const char *key) {
    if (!o || o->type != J_OBJ) return NULL;
    size_t kn = strlen(key);
    for (int i = 0; i < o->n; i++)
        if (o->keys[i].n == kn && !memcmp(o->keys[i].p, key, kn)) return o->items[i];
    return NULL;
}
static int jhas(const jv *o, const char *key) { return jget(o, key) != NULL; }

/* python repr(float) */
static void py_float_repr(sbuf *b, double x) {
    if (isnan(x)) { sb_puts(b, "NaN"); return; }
    if (isinf(x)) { sb_puts(b, x < 0 ? "-Infinity" : "Infinity"); return; }
    if (x == 0) { sb_puts(b, signbit(x) ? "-0.0" : "0.0"); return; }
    char tmp[64];
    for (int p = 1; p <= 17; p++) {
        snprintf(tmp, sizeof tmp, "%.*e", p - 1, x);
        if (strtod(tmp, NULL) == x) break;
    }
    const char *q = tmp;
    if (*q == '-') { sb_putc(b, '-'); q++; }
    char dig[32]; int nd = 0;
    while (*q && *q != 'e') { if (*q != '.') dig[nd++] = *q; q++; }
    int ex = atoi(q + 1);
    while (nd > 1 && dig[nd - 1] == '0') nd--;
    int decpt = ex + 1;
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) {
            sb_puts(b, "0.");
            for (int i = 0; i < -decpt; i++) sb_putc(b, '0');
            sb_put(b, dig, (size_t)nd);
        } else if (decpt >= nd) {
            sb_put(b, dig, (size_t)nd);
            for (int i = nd; i < decpt; i++) sb_putc(b, '0');
            sb_puts(b, ".0");
        } else {
            sb_put(b, dig, (size_t)decpt); sb_putc(b, '.'); sb_put(b, dig + decpt, (size_t)(nd - decpt));
        }
    } else {
        sb_putc(b, dig[0]);
        if (nd > 1) { sb_putc(b, '.'); sb_put(b, dig + 1, (size_t)(nd - 1)); }
        char e[16];
        snprintf(e, sizeof e, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
        sb_puts(b, e);
    }
}

static void py_num(sbuf *b, const jv *v) {
    if (v->is_int) {
        const char *p = v->s.p; size_t n = v->s.n;
        if (n == 2 && p[0] == '-' && p[1] == '0') { sb_putc(b, '0'); return; }
        sb_put(b, p, n);
        return;
    }
    char tmp[512];
    size_t n = v->s.n < sizeof tmp - 1 ? v->s.n : sizeof tmp - 1;
    memcpy(tmp, v->s.p, n); tmp[n] = 0;
    py_float_repr(b, strtod(tmp, NULL));
}

/* json.dumps(v, ensure_ascii=False) */
static void jdump(sbuf *b, const jv *v);
static void jdump_str(sbuf *b, sv s) {
    sb_putc(b, '"');
    size_t st = 0;
    for (size_t i = 0; i < s.n; i++) {
        unsigned char c = (unsigned char)s.p[i];
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        sb_put(b, s.p + st, i - st);
        st = i + 1;
        switch (c) {
        case '"': sb_puts(b, "\\\""); break;
        case '\\': sb_puts(b, "\\\\"); break;
        case '\n': sb_puts(b, "\\n"); break;
        case '\r': sb_puts(b, "\\r"); break;
        case '\t': sb_puts(b, "\\t"); break;
        case '\b': sb_puts(b, "\\b"); break;
        case '\f': sb_puts(b, "\\f"); break;
        default: { char u[8]; snprintf(u, sizeof u, "\\u%04x", c); sb_puts(b, u); }
        }
    }
    sb_put(b, s.p + st, s.n - st);
    sb_putc(b, '"');
}
static void jdump(sbuf *b, const jv *v) {
    switch (v->type) {
    case J_NULL: sb_puts(b, "null"); break;
    case J_TRUE: sb_puts(b, "true"); break;
    case J_FALSE: sb_puts(b, "false"); break;
    case J_NUM: py_num(b, v); break;
    case J_STR: jdump_str(b, v->s); break;
    case J_ARR:
        sb_putc(b, '[');
        for (int i = 0; i < v->n; i++) { if (i) sb_puts(b, ", "); jdump(b, v->items[i]); }
        sb_putc(b, ']');
        break;
    case J_OBJ:
        sb_putc(b, '{');
        for (int i = 0; i < v->n; i++) {
            if (i) sb_puts(b, ", ");
            jdump_str(b, v->keys[i]); sb_puts(b, ": "); jdump(b, v->items[i]);
        }
        sb_putc(b, '}');
        break;
    }
}
static sv jdumps(arena *a, const jv *v, int *oom) {
    sbuf b = { 0 };
    jdump(&b, v);
    sv r = sb_to_arena(&b, a);
    if (b.oom) { *oom = 1; free(b.p); }
    return r;
}
/* python str(x) for ids (strings verbatim; numbers/bools like Python) */
static sv jstr(arena *a, const jv *v, int *oom) {
    if (v->type == J_STR) return v->s;
    if (v->type == J_TRUE) return sv_c("True");
    if (v->type == J_FALSE) return sv_c("False");
    return jdumps(a, v, oom);  /* numbers: same as repr; containers: approximation */
}
/* _as_text: str verbatim, else json.dumps */
static sv jastext(arena *a, const jv *v, int *oom) {
    return v->type == J_STR ? v->s : jdumps(a, v, oom);
}
static int jtruthy(const jv *v) {
    if (!v) return 0;
    switch (v->type) {
    case J_NULL: case J_FALSE: return 0;
    case J_TRUE: return 1;
    case J_NUM: {
        char tmp[64]; size_t n = v->s.n < 63 ? v->s.n : 63;
        memcpy(tmp, v->s.p, n); tmp[n] = 0;
        return strtod(tmp, NULL) != 0.0;
    }
    case J_STR: return v->s.n > 0;
    default: return v->n > 0;
    }
}

/* tool-call arguments -> (key, value-text) pairs (EQ _normalize_arguments, strict) */
static int json_args(jparser *J, const jv *args, sv **ks, sv **vs, int *na) {
    int oom = 0;
    *na = 0; *ks = *vs = NULL;
    if (!args || args->type == J_NULL) return 0;
    const jv *a = args;
    if (args->type == J_STR) {
        sv s = sv_strip(args->s);
        if (!s.n) return 0;
        jparser J2 = { s.p, s.p + s.n, J->a, J->err, J->errlen, 0, 0 };
        a = jvalue(&J2);
        jws(&J2);
        if (J2.failed || J2.p != J2.e) {
            J->failed = 1;
            seterr(J->err, J->errlen, "tool arguments not valid JSON");
            return -1;
        }
    }
    int cnt = 0;
    if (a->type == J_OBJ) cnt = a->n;
    else if (a->type == J_ARR) {
        for (int i = 0; i < a->n; i++) {
            if (a->items[i]->type != J_OBJ) {
                seterr(J->err, J->errlen, "list argument element must be dict"); J->failed = 1; return -1;
            }
            cnt += a->items[i]->n;
        }
    } else {
        seterr(J->err, J->errlen, "unsupported arguments type"); J->failed = 1; return -1;
    }
    *ks = aalloc(J->a, (size_t)(cnt > 0 ? cnt : 1) * sizeof **ks);
    *vs = aalloc(J->a, (size_t)(cnt > 0 ? cnt : 1) * sizeof **vs);
    if (!*ks || !*vs) { jfail(J, "OOM"); return -1; }
    const jv *const *objs = a->type == J_OBJ ? (const jv *const *)&a : (const jv *const *)a->items;
    int nobj = a->type == J_OBJ ? 1 : a->n;
    for (int o = 0; o < nobj; o++)
        for (int i = 0; i < objs[o]->n; i++) {
            (*ks)[*na] = objs[o]->keys[i];
            (*vs)[*na] = jastext(J->a, objs[o]->items[i], &oom);
            (*na)++;
        }
    if (oom) { jfail(J, "OOM"); return -1; }
    return 0;
}

/* _reasoning_to_text */
static int json_reasoning(jparser *J, const jv *r, sv *out) {
    int oom = 0;
    *out = sv_c("");
    if (!r || r->type == J_NULL) return 0;
    if (r->type == J_STR) { *out = r->s; return 0; }
    if (r->type != J_ARR) { *out = jdumps(J->a, r, &oom); return oom ? -1 : 0; }
    sbuf b = { 0 };
    for (int i = 0; i < r->n; i++) {
        const jv *p = r->items[i];
        if (p->type == J_STR) { sb_put(&b, p->s.p, p->s.n); continue; }
        const jv *ty = jget(p, "type");
        if (p->type == J_OBJ && (!ty || ty->type == J_NULL || (ty->type == J_STR && ty->s.n == 4 && !memcmp(ty->s.p, "text", 4)))) {
            const jv *tx = jget(p, "text");
            if (!tx) continue;
            if (tx->type != J_STR) { free(b.p); seterr(J->err, J->errlen, "reasoning text part must be a string"); J->failed = 1; return -1; }
            sb_put(&b, tx->s.p, tx->s.n);
            continue;
        }
        sv d = jdumps(J->a, p, &oom);
        sb_put(&b, d.p, d.n);
    }
    *out = sb_to_arena(&b, J->a);
    if (b.oom || oom) { free(b.p); jfail(J, "OOM"); return -1; }
    return 0;
}

static int sv_is(sv s, const char *lit) { size_t n = strlen(lit); return s.n == n && !memcmp(s.p, lit, n); }

/* content -> parts (EQ _render_content) */
static int json_content(jparser *J, const jv *c, imsg *x) {
    int oom = 0;
    x->nparts = 0; x->parts = NULL;
    if (!c || c->type == J_NULL) return 0;
    if (c->type != J_ARR) {
        x->parts = aalloc(J->a, sizeof *x->parts);
        if (!x->parts) { jfail(J, "OOM"); return -1; }
        x->nparts = 1;
        x->parts[0].type = TOK_PART_TEXT;
        x->parts[0].text = jastext(J->a, c, &oom);
        return oom ? -1 : 0;
    }
    x->parts = aalloc(J->a, (size_t)(c->n > 0 ? c->n : 1) * sizeof *x->parts);
    if (!x->parts) { jfail(J, "OOM"); return -1; }
    for (int i = 0; i < c->n; i++) {
        const jv *p = c->items[i];
        ipart *q = &x->parts[x->nparts];
        if (p->type == J_STR) { q->type = TOK_PART_TEXT; q->text = p->s; x->nparts++; continue; }
        if (p->type != J_OBJ) { seterr(J->err, J->errlen, "unsupported content part"); J->failed = 1; return -1; }
        const jv *ty = jget(p, "type");
        sv t = (ty && ty->type == J_STR) ? ty->s : sv_c("");
        if (ty && ty->type == J_STR && sv_is(t, "text")) {
            const jv *tx = jget(p, "text");
            q->type = TOK_PART_TEXT;
            if (!tx || tx->type == J_NULL) q->text = sv_c("");
            else if (tx->type == J_STR) q->text = tx->s;
            else { seterr(J->err, J->errlen, "text part must be a string"); J->failed = 1; return -1; }
        } else if (sv_is(t, "image") || sv_is(t, "image_url")) q->type = TOK_PART_IMAGE;
        else if (sv_is(t, "video") || sv_is(t, "video_url")) q->type = TOK_PART_VIDEO;
        else if (sv_is(t, "audio") || sv_is(t, "audio_url")) q->type = TOK_PART_AUDIO;
        else { seterr(J->err, J->errlen, "unsupported content part type: %.*s", (int)t.n, t.p); J->failed = 1; return -1; }
        x->nparts++;
    }
    return 0;
}

static int parse_effort(const jv *v, tok_effort *e) {
    if (!v || v->type == J_NULL) { *e = TOK_EFFORT_DEFAULT; return 0; }
    if (v->type != J_STR) return -1;
    if (sv_is(v->s, "off")) *e = TOK_EFFORT_OFF;
    else if (sv_is(v->s, "low")) *e = TOK_EFFORT_LOW;
    else if (sv_is(v->s, "high")) *e = TOK_EFFORT_HIGH;
    else if (sv_is(v->s, "xhigh")) *e = TOK_EFFORT_XHIGH;
    else return -1;
    return 0;
}
static int parse_tribool(const jv *v, int *out) {
    if (!v || v->type == J_NULL) { *out = -1; return 0; }
    if (v->type == J_TRUE) { *out = 1; return 0; }
    if (v->type == J_FALSE) { *out = 0; return 0; }
    return -1;
}

int tok_chat_encode_json(const tokenizer *t, const char *json, size_t len, const tok_chat_opts *opts,
                         tok_ids *out, char *err, size_t errlen) {
    tok_chat_opts o = opts ? *opts : tok_chat_defaults();
    arena A = { 0 };
    int rc = -1, oom = 0;
    sv src = sv_clean(&A, (sv){ json, len }, &oom);
    jparser J = { src.p, src.p + src.n, &A, err, errlen, 0, 0 };
    jv *root = oom ? NULL : jvalue(&J);
    if (!root) { if (oom) seterr(err, errlen, "OOM"); goto done; }
    jws(&J);
    if (J.p != J.e) { jfail(&J, "trailing data"); goto done; }
    const jv *msgs = root, *tools = NULL;
    if (root->type == J_OBJ) {
        msgs = jget(root, "messages");
        tools = jget(root, "tools");
        const jv *v;
        if ((v = jget(root, "reasoning_effort")) && parse_effort(v, &o.effort)) {
            seterr(err, errlen, "unsupported reasoning_effort value"); goto done; }
        if ((v = jget(root, "enable_thinking")) && parse_tribool(v, &o.enable_thinking)) {
            seterr(err, errlen, "unsupported enable_thinking value"); goto done; }
        if ((v = jget(root, "preserve_thinking"))) {
            int pt;
            if (parse_tribool(v, &pt)) { seterr(err, errlen, "unsupported preserve_thinking value"); goto done; }
            o.preserve_thinking = pt != 0;   /* None -> True */
        }
        if ((v = jget(root, "add_generation_prompt"))) o.add_generation_prompt = jtruthy(v);
    }
    if (!msgs || msgs->type != J_ARR) { seterr(err, errlen, "messages must be a JSON array"); goto done; }

    /* tools (EQ _normalize_tools) */
    int ntools = 0;
    sv *tl = NULL;
    if (tools && tools->type != J_NULL) {
        if (tools->type != J_ARR) { seterr(err, errlen, "tools must be a list"); goto done; }
        tl = aalloc(&A, (size_t)(tools->n > 0 ? tools->n : 1) * sizeof *tl);
        if (!tl) { seterr(err, errlen, "OOM"); goto done; }
        for (int i = 0; i < tools->n; i++) {
            const jv *tv = tools->items[i];
            if (tv->type != J_OBJ) { seterr(err, errlen, "unsupported tool spec"); goto done; }
            const jv *ty = jget(tv, "type"), *fn = jget(tv, "function");
            if (ty && ty->type == J_STR && sv_is(ty->s, "function") && fn) {
                tl[ntools++] = jdumps(&A, tv, &oom);
            } else {
                sbuf b = { 0 };
                sb_puts(&b, "{\"type\": \"function\", \"function\": ");
                jdump(&b, fn ? fn : tv);
                sb_putc(&b, '}');
                tl[ntools++] = sb_to_arena(&b, &A);
                if (b.oom) { free(b.p); oom = 1; }
            }
        }
    }

    int n = msgs->n;
    imsg *im = aalloc(&A, (size_t)(n > 0 ? n : 1) * sizeof *im);
    if (!im) { seterr(err, errlen, "OOM"); goto done; }
    for (int i = 0; i < n; i++) {
        const jv *m = msgs->items[i];
        imsg *x = &im[i];
        memset(x, 0, sizeof *x);
        if (m->type != J_OBJ) { seterr(err, errlen, "message %d is not an object", i); goto done; }
        const jv *role = jget(m, "role");
        if (!role) { seterr(err, errlen, "message %d has no role", i); goto done; }
        x->role = role->type == J_STR ? role_of(role->s) : -1;
        if (x->role < 0) { seterr(err, errlen, "unsupported message role in message %d", i); goto done; }
        if (json_content(&J, jget(m, "content"), x)) goto done;
        const jv *rs = jhas(m, "reasoning_content") ? jget(m, "reasoning_content") : jget(m, "reasoning");
        if (x->role == R_ASSISTANT && json_reasoning(&J, rs, &x->reasoning)) goto done;
        /* tool_call_id (falls back to legacy id only when the key is absent) */
        const jv *cid = jhas(m, "tool_call_id") ? jget(m, "tool_call_id") : jget(m, "id");
        if (cid && cid->type != J_NULL) { x->has_tcid = 1; x->tcid = jstr(&A, cid, &oom); }
        /* tool calls */
        const jv *tcs = jget(m, "tool_calls");
        if (x->role == R_ASSISTANT && jtruthy(tcs)) {
            if (tcs->type != J_ARR) { seterr(err, errlen, "tool_calls must be a list"); goto done; }
            x->calls = aalloc(&A, (size_t)tcs->n * sizeof *x->calls);
            if (!x->calls) { seterr(err, errlen, "OOM"); goto done; }
            x->ncalls = tcs->n;
            for (int c = 0; c < tcs->n; c++) {
                const jv *tc = tcs->items[c];
                icall *ic = &x->calls[c];
                memset(ic, 0, sizeof *ic);
                if (tc->type != J_OBJ) { seterr(err, errlen, "tool call must be an object"); goto done; }
                const jv *idv = jget(tc, "id");
                if (idv && idv->type != J_NULL) { ic->has_id = 1; ic->id = jstr(&A, idv, &oom); }
                const jv *fn = jget(tc, "function"), *src2 = (fn && fn->type == J_OBJ) ? fn : tc;
                const jv *name = jget(src2, "name");
                if (name && name->type != J_STR) { seterr(err, errlen, "tool call name must be a string"); goto done; }
                sv *ks, *vs; int na;
                if (json_args(&J, jget(src2, "arguments"), &ks, &vs, &na)) goto done;
                ic->body = render_call_body(&A, name ? name->s : sv_c(""), ks, vs, na, &oom);
            }
        }
    }
    if (oom || J.failed) { if (oom) seterr(err, errlen, "OOM"); goto done; }
    rc = chat_render(t, im, n, &o, tl, ntools, out, err, errlen);
done:
    afree(&A);
    return rc;
}

/* ======================================================================== */
/* response splitting                                                        */
/* ======================================================================== */
int tok_split_response(const int32_t *ids, size_t n, int think_prefilled,
                       tok_range *reasoning, tok_range *content, tok_range *calls, int max_calls) {
    for (size_t i = 0; i < n; i++) if (ids[i] == TOK_IM_END) { n = i; break; }
    size_t start = 0;
    reasoning->start = reasoning->end = 0;
    size_t rs = SIZE_MAX;
    if (think_prefilled) rs = 0;
    else if (n && ids[0] == TOK_THINK) rs = 1;
    if (rs != SIZE_MAX) {
        size_t c = rs;
        while (c < n && ids[c] != TOK_THINK_END) c++;
        reasoning->start = rs;
        reasoning->end = c;
        if (c == n) { content->start = content->end = n; return -1; }
        start = c + 1;
    }
    size_t first = start;
    while (first < n && ids[first] != TOK_TOOL_CALL) first++;
    content->start = start; content->end = first;
    int nc = 0;
    size_t pos = first;
    while (pos < n) {
        size_t c = pos + 1;
        while (c < n && ids[c] != TOK_TOOL_CALL_END) c++;
        if (c == n) return -2;
        if (nc < max_calls) { calls[nc].start = pos + 1; calls[nc].end = c; }
        nc++;
        pos = c + 1;
        while (pos < n && ids[pos] != TOK_TOOL_CALL) pos++;
    }
    return nc < max_calls ? nc : max_calls;
}
