/*
 * server.c — OpenAI-compatible HTTP API for the qw4 runner, in pure C (POSIX sockets, pthreads, libc).
 *
 *   GET  /health, /v1/health          liveness (no auth)
 *   GET  /v1/models, /models          the served model
 *   POST /v1/chat/completions         chat (stream / non-stream), tools, reasoning
 *
 * One GPU, one sequence: requests are served one at a time (the model mutex); HTTP parsing, prompt
 * encoding and the response encoding run in a thread per connection.
 *
 * Prompt cache: the GPU state keeps the last conversation.  A new request reuses it when
 *   (a) its prompt starts with the template rendering of the previous request + our answer (the agent
 *       loop: the state already holds the generated tokens; only the new turn is prefilled), or
 *   (b) its prompt extends the token sequence in the state, or
 *   (c) its prompt extends the prompt of an earlier request: the state right after that prompt was saved
 *       to pinned host memory (qw_snapshot_save, ~67 MB, 5 ms) and is restored (exact: same output).
 * Otherwise the state is reset and the whole prompt is prefilled.
 *
 * Parked conversations (several users / agents): before the state is given to another conversation, the
 * current one (>= PARK_MIN tokens) is parked in pinned host memory: a snapshot plus its KV cache rows (only
 * the rows added since it was last parked).  A request that continues a parked conversation brings it back
 * (~0.1 s per GB over PCIe) instead of prefilling it again.  LRU within --park-mb.  Requests waiting for the
 * model get keep-alives, so proxies don't drop them while another one runs.
 *
 * Reasoning: the model thinks between <think> and </think>; that text goes to message.reasoning_content
 * (delta.reasoning_content when streaming), the answer to content.  Tool calls (<tool_call> blocks with
 * <function=NAME><parameter=KEY>VALUE</parameter></function>) become OpenAI tool_calls; parameter values
 * are typed with the request's JSON schema (strings stay strings, the rest is parsed as JSON).
 */
#define _GNU_SOURCE
#include "server.h"
#include "sample.h"
#include "vision.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MAX_BODY   (64u << 20)
#define MAX_HEADER (64u << 10)
#define MAX_STOPS  8

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* ============================================================== string builder */
typedef struct { char *p; size_t n, cap; } sb;
static void sb_reserve(sb *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return;
    size_t c = b->cap ? b->cap : 256;
    while (c < b->n + add + 1) c *= 2;
    char *q = realloc(b->p, c);
    if (!q) { fprintf(stderr, "server: out of memory\n"); exit(1); }
    b->p = q; b->cap = c;
}
static void sb_put(sb *b, const char *s, size_t n) { sb_reserve(b, n); memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0; }
static void sb_puts(sb *b, const char *s) { sb_put(b, s, strlen(s)); }
static void sb_putc(sb *b, char c) { sb_put(b, &c, 1); }
static void sb_printf(sb *b, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    char tmp[512]; int k = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap);
    if (k < (int)sizeof tmp) { sb_put(b, tmp, (size_t)k); return; }
    sb_reserve(b, (size_t)k);
    va_start(ap, fmt); vsnprintf(b->p + b->n, (size_t)k + 1, fmt, ap); va_end(ap);
    b->n += (size_t)k;
}
static void sb_free(sb *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }
/* JSON string literal (UTF-8 kept as is) */
static void sb_jstr(sb *b, const char *s, size_t n) {
    sb_reserve(b, n + 2);
    sb_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': sb_put(b, "\\\"", 2); break;
        case '\\': sb_put(b, "\\\\", 2); break;
        case '\n': sb_put(b, "\\n", 2); break;
        case '\r': sb_put(b, "\\r", 2); break;
        case '\t': sb_put(b, "\\t", 2); break;
        default:
            if (c < 0x20) sb_printf(b, "\\u%04x", c);
            else sb_putc(b, (char)c);
        }
    }
    sb_putc(b, '"');
}

/* ================================================================ JSON (DOM) */
enum { J_NULL, J_FALSE, J_TRUE, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct jnode {
    int t;
    const char *raw; size_t rawn;    /* source span of the value */
    char *s; size_t sn;              /* J_STR: decoded */
    double num;
    int n, cap;                      /* J_ARR / J_OBJ */
    struct jnode **kid; char **key;
} jnode;
typedef struct { const char *p, *e; int bad; int depth; } jparse;

static void jfree(jnode *v) {
    if (!v) return;
    for (int i = 0; i < v->n; i++) { jfree(v->kid[i]); if (v->key) free(v->key[i]); }
    free(v->kid); free(v->key); free(v->s); free(v);
}
static void jskip(jparse *J) { while (J->p < J->e && (*J->p == ' ' || *J->p == '\t' || *J->p == '\n' || *J->p == '\r')) J->p++; }
static int hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i]; v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v; return 0;
}
static void put_utf8(sb *b, unsigned cp) {
    char t[4];
    if (cp < 0x80) { t[0] = (char)cp; sb_put(b, t, 1); }
    else if (cp < 0x800) { t[0] = (char)(0xC0 | (cp >> 6)); t[1] = (char)(0x80 | (cp & 63)); sb_put(b, t, 2); }
    else if (cp < 0x10000) { t[0] = (char)(0xE0 | (cp >> 12)); t[1] = (char)(0x80 | ((cp >> 6) & 63)); t[2] = (char)(0x80 | (cp & 63)); sb_put(b, t, 3); }
    else { t[0] = (char)(0xF0 | (cp >> 18)); t[1] = (char)(0x80 | ((cp >> 12) & 63)); t[2] = (char)(0x80 | ((cp >> 6) & 63)); t[3] = (char)(0x80 | (cp & 63)); sb_put(b, t, 4); }
}
static int jstring(jparse *J, sb *out) {   /* at '"' */
    J->p++;
    while (J->p < J->e) {
        char c = *J->p++;
        if (c == '"') return 0;
        if ((unsigned char)c < 0x20) return -1;
        if (c != '\\') { sb_putc(out, c); continue; }
        if (J->p >= J->e) return -1;
        c = *J->p++;
        switch (c) {
        case '"': sb_putc(out, '"'); break;
        case '\\': sb_putc(out, '\\'); break;
        case '/': sb_putc(out, '/'); break;
        case 'b': sb_putc(out, '\b'); break;
        case 'f': sb_putc(out, '\f'); break;
        case 'n': sb_putc(out, '\n'); break;
        case 'r': sb_putc(out, '\r'); break;
        case 't': sb_putc(out, '\t'); break;
        case 'u': {
            unsigned cp, lo;
            if (J->e - J->p < 4 || hex4(J->p, &cp)) return -1;
            J->p += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && J->e - J->p >= 6 && J->p[0] == '\\' && J->p[1] == 'u' &&
                !hex4(J->p + 2, &lo) && lo >= 0xDC00 && lo < 0xE000) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); J->p += 6;
            } else if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;
            put_utf8(out, cp);
            break;
        }
        default: return -1;
        }
    }
    return -1;
}
static jnode *jvalue(jparse *J) {
    jskip(J);
    if (J->p >= J->e || ++J->depth > 256) { J->bad = 1; return NULL; }
    jnode *v = calloc(1, sizeof *v);
    if (!v) { J->bad = 1; return NULL; }
    v->raw = J->p;
    char c = *J->p;
    if (c == '{' || c == '[') {
        const int obj = c == '{';
        v->t = obj ? J_OBJ : J_ARR;
        J->p++; jskip(J);
        if (J->p < J->e && *J->p == (obj ? '}' : ']')) { J->p++; goto done; }
        for (;;) {
            char *k = NULL;
            jskip(J);
            if (obj) {
                sb ks = {0};
                if (J->p >= J->e || *J->p != '"' || jstring(J, &ks)) { sb_free(&ks); goto fail; }
                k = ks.p ? ks.p : strdup("");
                jskip(J);
                if (J->p >= J->e || *J->p != ':') { free(k); goto fail; }
                J->p++;
            }
            jnode *x = jvalue(J);
            if (!x) { free(k); goto fail; }
            if (v->n == v->cap) {
                v->cap = v->cap ? 2 * v->cap : 8;
                v->kid = realloc(v->kid, sizeof(jnode *) * (size_t)v->cap);
                if (obj) v->key = realloc(v->key, sizeof(char *) * (size_t)v->cap);
            }
            v->kid[v->n] = x; if (obj) v->key[v->n] = k;
            v->n++;
            jskip(J);
            if (J->p < J->e && *J->p == ',') { J->p++; continue; }
            if (J->p < J->e && *J->p == (obj ? '}' : ']')) { J->p++; break; }
            goto fail;
        }
    } else if (c == '"') {
        sb s = {0};
        v->t = J_STR;
        if (jstring(J, &s)) { sb_free(&s); goto fail; }
        v->s = s.p ? s.p : strdup(""); v->sn = s.n;
    } else if (c == 't' && J->e - J->p >= 4 && !memcmp(J->p, "true", 4)) { v->t = J_TRUE; J->p += 4; }
    else if (c == 'f' && J->e - J->p >= 5 && !memcmp(J->p, "false", 5)) { v->t = J_FALSE; J->p += 5; }
    else if (c == 'n' && J->e - J->p >= 4 && !memcmp(J->p, "null", 4)) { v->t = J_NULL; J->p += 4; }
    else if (c == '-' || (c >= '0' && c <= '9')) {
        const char *q = J->p;
        if (*q == '-') q++;
        if (q >= J->e || !isdigit((unsigned char)*q)) goto fail;
        if (*q == '0') q++; else while (q < J->e && isdigit((unsigned char)*q)) q++;
        if (q < J->e && *q == '.') { q++; if (q >= J->e || !isdigit((unsigned char)*q)) goto fail; while (q < J->e && isdigit((unsigned char)*q)) q++; }
        if (q < J->e && (*q == 'e' || *q == 'E')) {
            q++; if (q < J->e && (*q == '+' || *q == '-')) q++;
            if (q >= J->e || !isdigit((unsigned char)*q)) goto fail;
            while (q < J->e && isdigit((unsigned char)*q)) q++;
        }
        char tmp[64]; size_t l = (size_t)(q - J->p) < sizeof tmp - 1 ? (size_t)(q - J->p) : sizeof tmp - 1;
        memcpy(tmp, J->p, l); tmp[l] = 0;
        v->t = J_NUM; v->num = strtod(tmp, NULL); J->p = q;
    } else goto fail;
done:
    v->rawn = (size_t)(J->p - v->raw);
    J->depth--;
    return v;
fail:
    J->bad = 1; jfree(v); return NULL;
}
static jnode *jparse_all(const char *s, size_t n) {
    jparse J = { s, s + n, 0, 0 };
    jnode *v = jvalue(&J);
    if (!v) return NULL;
    jskip(&J);
    if (J.p != J.e) { jfree(v); return NULL; }
    return v;
}
static jnode *jget(const jnode *o, const char *k) {
    if (!o || o->t != J_OBJ) return NULL;
    for (int i = 0; i < o->n; i++) if (!strcmp(o->key[i], k)) return o->kid[i];
    return NULL;
}
static int jis_str(const jnode *v, const char *s) { return v && v->t == J_STR && !strcmp(v->s, s); }
static double jnum(const jnode *v, double dflt) { return v && v->t == J_NUM ? v->num : dflt; }
static int jbool(const jnode *v, int dflt) { return !v || v->t == J_NULL ? dflt : v->t == J_TRUE; }

/* ================================================================ HTTP */
typedef struct {
    char method[16], path[512];
    char auth[1024];
    size_t clen; int has_clen, expect100, chunked;
    char *body; size_t bodyn;
} http_req;

static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
        if (k < 0) { if (errno == EINTR) continue; return -1; }
        p += k; n -= (size_t)k;
    }
    return 0;
}
static const char *status_text(int st) {
    switch (st) {
    case 200: return "OK"; case 400: return "Bad Request"; case 401: return "Unauthorized";
    case 404: return "Not Found"; case 405: return "Method Not Allowed"; case 411: return "Length Required";
    case 413: return "Payload Too Large"; case 500: return "Internal Server Error"; case 503: return "Service Unavailable";
    default: return "Error";
    }
}
static void send_json(int fd, int st, const char *body, size_t n) {
    sb h = {0};
    sb_printf(&h, "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: %zu\r\n"
                  "Connection: close\r\n\r\n", st, status_text(st), n);
    send_all(fd, h.p, h.n); send_all(fd, body, n);
    sb_free(&h);
}
static void send_error(int fd, int st, const char *type, const char *code, const char *msg) {
    sb b = {0};
    sb_puts(&b, "{\"error\":{\"message\":"); sb_jstr(&b, msg, strlen(msg));
    sb_puts(&b, ",\"type\":"); sb_jstr(&b, type, strlen(type));
    if (code) { sb_puts(&b, ",\"code\":"); sb_jstr(&b, code, strlen(code)); }
    else sb_printf(&b, ",\"code\":%d", st);
    sb_puts(&b, "}}");
    send_json(fd, st, b.p, b.n);
    sb_free(&b);
}
static int hdr_is(const char *line, size_t n, const char *name) {
    size_t l = strlen(name);
    return n > l && line[l] == ':' && !strncasecmp(line, name, l);
}
static void hdr_val(const char *line, size_t n, size_t namelen, char *out, size_t cap) {
    const char *p = line + namelen + 1, *e = line + n;
    while (p < e && (*p == ' ' || *p == '\t')) p++;
    while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) e--;
    size_t l = (size_t)(e - p) < cap - 1 ? (size_t)(e - p) : cap - 1;
    memcpy(out, p, l); out[l] = 0;
}
/* 0 ok, else an HTTP status to answer with */
static int read_request(int fd, http_req *r) {
    memset(r, 0, sizeof *r);
    sb buf = {0};
    size_t hend = 0;
    for (;;) {
        sb_reserve(&buf, 8192);
        ssize_t k = recv(fd, buf.p + buf.n, 8192, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { sb_free(&buf); return -1; }
        buf.n += (size_t)k; buf.p[buf.n] = 0;
        char *e = strstr(buf.p, "\r\n\r\n");
        if (e) { hend = (size_t)(e - buf.p) + 4; break; }
        if (buf.n > MAX_HEADER) { sb_free(&buf); return 413; }
    }
    /* request line */
    char *line = buf.p, *eol = strstr(line, "\r\n");
    if (sscanf(line, "%15s %511s", r->method, r->path) != 2) { sb_free(&buf); return 400; }
    char *q = strchr(r->path, '?'); if (q) *q = 0;
    for (line = eol + 2; line < buf.p + hend - 2; line = eol + 2) {
        eol = strstr(line, "\r\n");
        size_t n = (size_t)(eol - line);
        char v[1024];
        if (hdr_is(line, n, "content-length")) { hdr_val(line, n, 14, v, sizeof v); r->clen = strtoull(v, NULL, 10); r->has_clen = 1; }
        else if (hdr_is(line, n, "authorization")) {
            hdr_val(line, n, 13, v, sizeof v);
            if (!strncasecmp(v, "Bearer ", 7)) { const char *t = v + 7; while (*t == ' ') t++; snprintf(r->auth, sizeof r->auth, "%s", t); }
        } else if (hdr_is(line, n, "x-api-key")) { hdr_val(line, n, 9, v, sizeof v); snprintf(r->auth, sizeof r->auth, "%s", v); }
        else if (hdr_is(line, n, "expect")) { hdr_val(line, n, 6, v, sizeof v); r->expect100 = !strcasecmp(v, "100-continue"); }
        else if (hdr_is(line, n, "transfer-encoding")) { hdr_val(line, n, 17, v, sizeof v); r->chunked = strcasestr(v, "chunked") != NULL; }
    }
    if (r->chunked) { sb_free(&buf); return 411; }
    if (r->has_clen && r->clen > MAX_BODY) { sb_free(&buf); return 413; }
    if (r->has_clen && r->clen > 0) {
        if (r->expect100 && buf.n == hend) send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
        r->body = malloc(r->clen + 1);
        size_t have = buf.n - hend < r->clen ? buf.n - hend : r->clen;
        memcpy(r->body, buf.p + hend, have);
        while (have < r->clen) {
            ssize_t k = recv(fd, r->body + have, r->clen - have, 0);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) { free(r->body); r->body = NULL; sb_free(&buf); return -1; }
            have += (size_t)k;
        }
        r->body[r->clen] = 0; r->bodyn = r->clen;
    }
    sb_free(&buf);
    return 0;
}
/* peer closed (or reset) the connection? */
static int peer_gone(int fd) {
    struct pollfd p = { fd, POLLIN | POLLRDHUP, 0 };
    if (poll(&p, 1, 0) <= 0) return 0;
    if (p.revents & (POLLRDHUP | POLLHUP | POLLERR)) return 1;
    char c; ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return k == 0;
}

/* ================================================================ server state */
typedef struct { tok_ids toks; void *mem; uint64_t used; } snapshot;
/* a conversation parked in host memory: snapshot + KV rows [0, kv_n) (MTP rows [0, mtp_n)) of the state after toks */
typedef struct {
    tok_ids toks, hist; int hist_ok;
    void *snap, *kv; int cap; size_t bytes;
    int kv_n, mtp_n;
    uint64_t used;
} parked;
#define MAX_PARK 6
#define PARK_MIN 4096
static struct {
    qw_model *m; qw_state *s; tokenizer *tk; qw_server_cfg cfg;
    pthread_mutex_t mu;
    tok_ids ctx;            /* tokens in the GPU state */
    tok_ids hist;           /* template rendering of the last conversation + our answer (no generation prompt) */
    int hist_ok;            /* the state ends with that answer (clean finish) */
    snapshot *snap; int nsnap; size_t snap_bytes; uint64_t clock;
    parked park[MAX_PARK]; size_t park_budget, park_used;
    time_t t0;
    uint64_t req_id;
} G;

static void ids_copy(tok_ids *dst, const int32_t *src, size_t n) {
    dst->n = 0;
    for (size_t i = 0; i < n; i++) tok_ids_push(dst, src[i]);
}
static int ids_prefix(const tok_ids *p, const tok_ids *of) { return p->n <= of->n && !memcmp(p->ids, of->ids, 4 * p->n); }

/* how much of the GPU state a prompt can reuse: 0 reset, 1 answer-hist, 2 ctx extension, 3 snapshot */
static void live_reuse(const tok_ids *pr, int *mode, size_t *reuse, int *si) {
    *mode = 0; *reuse = 0; *si = -1;
    if (G.hist_ok && G.hist.n && pr->n > G.hist.n && ids_prefix(&G.hist, pr)) {
        size_t j = G.hist.n; while (j > 0 && G.hist.ids[j - 1] != TOK_IM_END) j--;
        if (j > 0) { *mode = 1; *reuse = G.ctx.n; }
    }
    if (!*mode && G.ctx.n && pr->n > G.ctx.n && ids_prefix(&G.ctx, pr)) { *mode = 2; *reuse = G.ctx.n; }
    for (int i = 0; i < G.nsnap; i++) {
        snapshot *x = &G.snap[i];
        /* the KV cache is not in the snapshot: positions < toks.n must still hold this history (prefix of ctx) */
        if (x->toks.n && x->toks.n <= pr->n && x->toks.n > *reuse && ids_prefix(&x->toks, pr) && ids_prefix(&x->toks, &G.ctx)) {
            *si = i; *reuse = x->toks.n; *mode = 3;
        }
    }
}

/* ---- parked conversations */
static size_t park_bytes(int cap) { return qw_kv_host_bytes(G.m, G.s, cap) + G.snap_bytes; }
static void park_drop(parked *p) {
    if (p->kv) cudaFreeHost(p->kv);
    if (p->snap) cudaFreeHost(p->snap);
    G.park_used -= p->bytes;
    p->kv = p->snap = NULL; p->cap = 0; p->bytes = 0; p->kv_n = p->mtp_n = 0;
    p->toks.n = 0; p->hist.n = 0; p->hist_ok = 0;
}
/* tokens of the conversation a prompt continues from parked slot i (0 = none) */
static size_t park_match(const parked *p, const tok_ids *pr) {
    if (!p->toks.n) return 0;
    if (p->hist_ok && p->hist.n && pr->n > p->hist.n && ids_prefix(&p->hist, pr)) return p->toks.n;
    if (pr->n > p->toks.n && ids_prefix(&p->toks, pr)) return p->toks.n;
    return 0;
}
/* park the GPU state's conversation (never evicting slot `keep`); returns the bytes copied or -1 */
static long park_live(int keep) {
    qw_model *m = G.m; qw_state *s = G.s;
    const int n = (int)G.ctx.n, mn = qw_n_mtp(s);
    if (!G.park_budget || n < PARK_MIN || n != s->n_past) return -1;
    int w = -1;
    for (int i = 0; i < MAX_PARK; i++)
        if (i != keep && G.park[i].toks.n && ids_prefix(&G.park[i].toks, &G.ctx) && (w < 0 || G.park[i].toks.n > G.park[w].toks.n)) w = i;
    for (int i = 0; i < MAX_PARK; i++)   /* older copies of this conversation */
        if (i != keep && i != w && G.park[i].toks.n && ids_prefix(&G.park[i].toks, &G.ctx)) park_drop(&G.park[i]);
    const int need = n > mn ? n : mn;
    int a = 0, ma = 0;
    if (w >= 0 && need <= G.park[w].cap) {
        parked *p = &G.park[w];
        if (p->toks.n == G.ctx.n) {   /* already parked as it is: only the answer rendering may be new */
            ids_copy(&p->hist, G.hist.ids, G.hist.n); p->hist_ok = G.hist_ok; p->used = ++G.clock;
            return 0;
        }
        a = p->kv_n; ma = p->mtp_n;
    } else {
        if (w >= 0) park_drop(&G.park[w]);
        /* room to grow before the next reallocation (a full copy, ~0.4 s per GB): small, since the budget has to
         * hold two long conversations at once (the one being parked and `keep`, which is about to be restored) */
        int cap = need + (need / 32 < 8192 ? need / 32 : 8192) + 2048;
        cap = (cap + 4095) & ~4095;
        if (cap > s->max_ctx) cap = s->max_ctx & ~3;
        size_t bytes = park_bytes(cap);
        const size_t avail = G.park_budget - (keep >= 0 ? G.park[keep].bytes : 0);   /* what evictions can free */
        if (bytes > avail) { cap = (need + 3) & ~3; bytes = park_bytes(cap); }
        if (bytes > avail) return -1;   /* does not fit even exactly: evict nothing */
        for (;;) {   /* room: a free slot and the budget (evict least recently used) */
            int fr = -1, lru = -1;
            for (int i = 0; i < MAX_PARK; i++) {
                if (!G.park[i].toks.n) { if (fr < 0) fr = i; continue; }
                if (i != keep && (lru < 0 || G.park[i].used < G.park[lru].used)) lru = i;
            }
            if (fr >= 0 && G.park_used + bytes <= G.park_budget) { w = fr; break; }
            if (lru < 0) return -1;
            park_drop(&G.park[lru]);
        }
        parked *p = &G.park[w];
        if (cudaMallocHost(&p->snap, G.snap_bytes) != cudaSuccess) { p->snap = NULL; return -1; }
        if (cudaMallocHost(&p->kv, bytes - G.snap_bytes) != cudaSuccess) { cudaFreeHost(p->snap); p->snap = p->kv = NULL; return -1; }
        p->cap = cap; p->bytes = bytes; G.park_used += bytes;
    }
    parked *p = &G.park[w];
    if (qw_snapshot_save(m, s, p->snap) || qw_kv_save(m, s, p->kv, p->cap, a, n, ma, mn)) { park_drop(p); return -1; }
    ids_copy(&p->toks, G.ctx.ids, G.ctx.n);
    ids_copy(&p->hist, G.hist.ids, G.hist.n); p->hist_ok = G.hist_ok;
    p->kv_n = n; p->mtp_n = mn; p->used = ++G.clock;
    return (long)(qw_kv_host_bytes(m, s, (n - (a & ~3) + 3) & ~3) + G.snap_bytes);
}
/* load parked slot i into the GPU state (the current one must already be parked or be disposable); 0 ok */
static int park_restore(int i) {
    qw_model *m = G.m; qw_state *s = G.s;
    parked *p = &G.park[i];
    if (qw_snapshot_restore(m, s, p->snap) || qw_kv_restore(m, s, p->kv, p->cap, 0, p->kv_n, 0, p->mtp_n)
        || s->n_past != p->kv_n) {
        qw_reset(m, s); G.ctx.n = 0; G.hist.n = 0; G.hist_ok = 0;
        return -1;
    }
    ids_copy(&G.ctx, p->toks.ids, p->toks.n);
    ids_copy(&G.hist, p->hist.ids, p->hist.n); G.hist_ok = p->hist_ok;
    p->used = ++G.clock;
    return 0;
}

/* ================================================================ chat completion */
typedef struct {
    sb all;                 /* emitted text (stripped like the template: no leading / trailing whitespace) */
    sb ws;                  /* pending whitespace (dropped at the end of the channel) */
    int started;
    tok_stream ts;
} chan;

typedef struct {
    int fd, stream, aborted, include_usage;
    char id[48]; time_t created;
    const char *model;
    chan rc, cc;            /* reasoning, content */
    /* stop strings (content) */
    char *stops[MAX_STOPS]; int nstops; size_t maxstop; sb hold; int stopped;
    sb content;             /* final content (after stop strings) */
    /* tool calls */
    const jnode *tools;
    sb calls_json;          /* [{"id":..,"type":"function","function":{..}}, ...] (no brackets) */
    int ncalls;
    int sent_role;
    int early;              /* non-stream: 200 headers already sent (keep-alive spaces before the JSON body) */
    double t_tx;            /* when the last bytes went to the client (now_s) */
} resp;

/* keep long requests alive through proxies (cloudflared drops ~100 s of silence): SSE comment when
 * streaming; otherwise send the 200 headers early and then spaces (leading whitespace is valid JSON). */
static void keepalive(resp *R, const char *what) {
    if (R->aborted) return;
    char kb[128]; int kn;
    if (R->stream) kn = snprintf(kb, sizeof kb, ": %s\n\n", what);
    else if (!R->early) {
        kn = snprintf(kb, sizeof kb, "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\n"
                                     "Connection: close\r\n\r\n ");
        R->early = 1;
    } else kn = snprintf(kb, sizeof kb, " ");
    if (send_all(R->fd, kb, (size_t)kn)) R->aborted = 1;
    R->t_tx = now_s();
}
static void sse_send(resp *R, const sb *chunk) {
    if (!R->stream || R->aborted) return;
    if (send_all(R->fd, chunk->p, chunk->n)) R->aborted = 1;
    R->t_tx = now_s();
}
static void sse_head(resp *R, sb *b) {
    sb_puts(b, "data: {\"id\":"); sb_jstr(b, R->id, strlen(R->id));
    sb_printf(b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", (long)R->created);
    sb_jstr(b, R->model, strlen(R->model));
    sb_puts(b, ",\"choices\":[{\"index\":0,\"delta\":{");
}
static void sse_delta_text(resp *R, const char *field, const char *t, size_t n) {
    if (!R->stream || !n) return;
    sb b = {0};
    sse_head(R, &b);
    sb_printf(&b, "\"%s\":", field); sb_jstr(&b, t, n);
    sb_puts(&b, "},\"finish_reason\":null}]}\n\n");
    sse_send(R, &b); sb_free(&b);
}

/* content after the template-like stripping: stop strings, then out */
static void content_out(resp *R, const char *t, size_t n) {
    if (R->stopped || !n) return;
    if (!R->nstops) { sb_put(&R->content, t, n); sse_delta_text(R, "content", t, n); return; }
    sb_put(&R->hold, t, n);
    for (int i = 0; i < R->nstops; i++) {
        char *f = memmem(R->hold.p, R->hold.n, R->stops[i], strlen(R->stops[i]));
        if (f) {
            size_t k = (size_t)(f - R->hold.p);
            sb_put(&R->content, R->hold.p, k); sse_delta_text(R, "content", R->hold.p, k);
            R->hold.n = 0; R->stopped = 1;
            return;
        }
    }
    if (R->hold.n >= R->maxstop) {
        size_t k = R->hold.n - (R->maxstop - 1);
        while (k > 0 && ((unsigned char)R->hold.p[k] & 0xC0) == 0x80) k--;   /* UTF-8 boundary */
        if (k) {
            sb_put(&R->content, R->hold.p, k); sse_delta_text(R, "content", R->hold.p, k);
            memmove(R->hold.p, R->hold.p + k, R->hold.n - k); R->hold.n -= k;
        }
    }
}
static void content_end(resp *R) {
    if (!R->stopped && R->hold.n) { sb_put(&R->content, R->hold.p, R->hold.n); sse_delta_text(R, "content", R->hold.p, R->hold.n); }
    R->hold.n = 0;
}

static int is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }
static void chan_emit(resp *R, chan *c, int reasoning, const char *t, size_t n) {
    if (reasoning) { sb_put(&c->all, t, n); sse_delta_text(R, "reasoning_content", t, n); }
    else { sb_put(&c->all, t, n); content_out(R, t, n); }
}
/* strip semantics on a stream: leading whitespace skipped, trailing whitespace held until more text */
static void chan_text(resp *R, chan *c, int reasoning, const char *t, size_t n) {
    if (!c->started) {
        while (n && is_ws(*t)) { t++; n--; }
        if (!n) return;
        c->started = 1;
    }
    size_t body = n;
    while (body && is_ws(t[body - 1])) body--;
    if (!body) { sb_put(&c->ws, t, n); return; }
    if (c->ws.n) { chan_emit(R, c, reasoning, c->ws.p, c->ws.n); c->ws.n = 0; }
    chan_emit(R, c, reasoning, t, body);
    if (body < n) sb_put(&c->ws, t + body, n - body);
}
static void chan_tok(resp *R, chan *c, int reasoning, int32_t tok) {
    char out[TOK_STREAM_OUT_MAX + 8];
    int k = tok_stream_push(G.tk, &c->ts, tok, out);
    if (k > 0) chan_text(R, c, reasoning, out, (size_t)k);
}
static void chan_end(resp *R, chan *c, int reasoning) {
    char out[TOK_STREAM_OUT_MAX + 8];
    int k = tok_stream_flush(&c->ts, out);
    if (k > 0) chan_text(R, c, reasoning, out, (size_t)k);
    c->ws.n = 0;
}

/* JSON schema type of parameter `key` of tool `name` ("" if unknown) */
static const char *param_type(const jnode *tools, const char *name, const char *key) {
    if (!tools || tools->t != J_ARR) return "";
    for (int i = 0; i < tools->n; i++) {
        const jnode *t = tools->kid[i], *f = jget(t, "function");
        if (!f) f = t;
        const jnode *nm = jget(f, "name");
        if (!jis_str(nm, name)) continue;
        const jnode *pr = jget(jget(f, "parameters"), "properties"), *p = jget(pr, key);
        const jnode *ty = jget(p, "type");
        if (ty && ty->t == J_STR) return ty->s;
        if (ty && ty->t == J_ARR) {   /* ["string", "null"] etc.: string wins */
            for (int k = 0; k < ty->n; k++) if (jis_str(ty->kid[k], "string")) return "string";
            if (ty->n && ty->kid[0]->t == J_STR) return ty->kid[0]->s;
        }
        if (p && (jget(p, "anyOf") || jget(p, "oneOf"))) return "any";
        return "";
    }
    return "";
}
/* <function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function> -> tool call JSON; 0 ok */
static int parse_tool_call(resp *R, const char *t, size_t n) {
    const char *e = t + n;
    const char *f = memmem(t, n, "<function=", 10);
    if (!f) return -1;
    f += 10;
    const char *fe = memchr(f, '>', (size_t)(e - f));
    if (!fe) return -1;
    char name[256]; size_t nl = (size_t)(fe - f) < sizeof name - 1 ? (size_t)(fe - f) : sizeof name - 1;
    memcpy(name, f, nl); name[nl] = 0;
    while (nl && is_ws(name[nl - 1])) name[--nl] = 0;
    sb args = {0};
    sb_putc(&args, '{');
    int na = 0;
    const char *p = fe + 1;
    for (;;) {
        const char *ps = memmem(p, (size_t)(e - p), "<parameter=", 11);
        if (!ps) break;
        ps += 11;
        const char *pe = memchr(ps, '>', (size_t)(e - ps));
        if (!pe) break;
        char key[256]; size_t kl = (size_t)(pe - ps) < sizeof key - 1 ? (size_t)(pe - ps) : sizeof key - 1;
        memcpy(key, ps, kl); key[kl] = 0;
        while (kl && is_ws(key[kl - 1])) key[--kl] = 0;
        const char *v = pe + 1;
        const char *ve = memmem(v, (size_t)(e - v), "</parameter>", 12);
        const char *next;
        if (ve) next = ve + 12;
        else {   /* unterminated: up to </function> or the end */
            ve = memmem(v, (size_t)(e - v), "</function>", 11);
            if (!ve) ve = e;
            next = ve;
        }
        /* the template writes "\n" + value + "\n" */
        const char *vs = v, *vend = ve;
        if (vs < vend && *vs == '\n') vs++;
        if (vend > vs && vend[-1] == '\n') vend--;
        if (na++) sb_putc(&args, ',');
        sb_jstr(&args, key, kl); sb_putc(&args, ':');
        const char *ty = param_type(R->tools, name, key);
        int raw = 0;
        if (strcmp(ty, "string")) {
            jnode *x = jparse_all(vs, (size_t)(vend - vs));
            if (x) {
                /* untyped parameter: only structured values / numbers / booleans are taken as JSON */
                raw = *ty || x->t != J_STR;
                jfree(x);
            }
        }
        if (raw) sb_put(&args, vs, (size_t)(vend - vs));
        else sb_jstr(&args, vs, (size_t)(vend - vs));
        p = next;
    }
    sb_putc(&args, '}');
    /* emit */
    char cid[40];
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    uint64_t r = (uint64_t)time(NULL) ^ ((uint64_t)R->ncalls << 32) ^ (uint64_t)(uintptr_t)R ^ (uint64_t)(now_s() * 1e9);
    strcpy(cid, "call_");
    for (int i = 0; i < 24; i++) { r = r * 6364136223846793005ULL + 1442695040888963407ULL; cid[5 + i] = al[(r >> 33) % 62]; }
    cid[29] = 0;
    sb one = {0};
    sb_puts(&one, "{\"id\":"); sb_jstr(&one, cid, strlen(cid));
    sb_puts(&one, ",\"type\":\"function\",\"function\":{\"name\":"); sb_jstr(&one, name, strlen(name));
    sb_puts(&one, ",\"arguments\":"); sb_jstr(&one, args.p, args.n); sb_puts(&one, "}}");
    if (R->ncalls) sb_putc(&R->calls_json, ',');
    sb_put(&R->calls_json, one.p, one.n);
    if (R->stream) {
        sb b = {0};
        sse_head(R, &b);
        sb_printf(&b, "\"tool_calls\":[{\"index\":%d,", R->ncalls);
        sb_put(&b, one.p + 1, one.n - 1);   /* {"id":...} without the leading brace */
        sb_puts(&b, "]},\"finish_reason\":null}]}\n\n");
        sse_send(R, &b); sb_free(&b);
    }
    R->ncalls++;
    sb_free(&one); sb_free(&args);
    return 0;
}

/* sampler with a one-shot forced token (thinking budget) */
typedef struct { qw_model *m; qw_state *s; sampler *sp; int32_t force; } gsamp;
static int32_t g_sample(void *c, const float *logits) {
    gsamp *g = c;
    if (g->force >= 0) { int32_t t = g->force; g->force = -1; return t; }
    return sample_l(g->m, g->s, g->sp, logits);
}

static tok_effort effort_of(const char *v, int *ok) {
    *ok = 1;
    if (!strcmp(v, "none") || !strcmp(v, "off") || !strcmp(v, "disabled")) return TOK_EFFORT_OFF;
    if (!strcmp(v, "minimal") || !strcmp(v, "low")) return TOK_EFFORT_LOW;
    if (!strcmp(v, "medium") || !strcmp(v, "high") || !strcmp(v, "default")) return TOK_EFFORT_HIGH;
    if (!strcmp(v, "xhigh") || !strcmp(v, "max") || !strcmp(v, "maximum")) return TOK_EFFORT_XHIGH;
    *ok = 0; return TOK_EFFORT_DEFAULT;
}

/* append the raw JSON array `arr` with one more element `el` */
static void json_array_append(sb *out, const jnode *arr, const char *el, size_t eln) {
    const char *p = arr->raw, *e = arr->raw + arr->rawn;
    while (e > p && e[-1] != ']') e--;
    e--;                                   /* at ']' */
    sb_put(out, p, (size_t)(e - p));
    if (arr->n) sb_putc(out, ',');
    sb_put(out, el, eln);
    sb_putc(out, ']');
}

/* ---- images: content parts {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}} (also
 * "image_url":"data:...", {"type":"image","image":"data:..."}, {"type":"input_image","image_url":"data:..."}).
 * Each <|image_pad|> the template renders (one per image part, in order) becomes the image's n_tok image
 * tokens QW_IMG_TOK(key, i); only the images whose tokens are actually prefilled get encoded. */
typedef struct { uint8_t *data; size_t len; uint32_t key; int gh, gw, n_tok; float *emb; } req_img;
static int b64v(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}
static uint8_t *b64_decode(const char *p, size_t n, size_t *out) {
    uint8_t *o = malloc(n / 4 * 3 + 4);
    if (!o) return NULL;
    size_t k = 0; unsigned acc = 0; int bits = 0;
    for (size_t i = 0; i < n; i++) {
        const int c = (unsigned char)p[i];
        if (c == '=' ) break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        const int v = b64v(c);
        if (v < 0) { free(o); return NULL; }
        acc = (acc << 6) | (unsigned)v; bits += 6;
        if (bits >= 8) { bits -= 8; o[k++] = (uint8_t)(acc >> bits); }
    }
    *out = k;
    return o;
}
static void free_images(req_img *im, int n) {
    for (int i = 0; i < n; i++) { free(im[i].data); free(im[i].emb); }
    free(im);
}
static int collect_images(const jnode *msgs, req_img **out, int *nout, char *err, size_t errlen) {
    req_img *im = NULL; int n = 0, cap = 0;
    for (int i = 0; i < msgs->n; i++) {
        const jnode *c = msgs->kid[i]->t == J_OBJ ? jget(msgs->kid[i], "content") : NULL;
        if (!c || c->t != J_ARR) continue;
        for (int j = 0; j < c->n; j++) {
            const jnode *part = c->kid[j];
            if (part->t != J_OBJ) continue;
            const jnode *ty = jget(part, "type");
            if (!ty || ty->t != J_STR) continue;
            if (!strcmp(ty->s, "video") || !strcmp(ty->s, "video_url") || !strcmp(ty->s, "audio") ||
                !strcmp(ty->s, "audio_url") || !strcmp(ty->s, "input_audio")) {
                snprintf(err, errlen, "%s inputs are not supported (images only)", ty->s); goto fail;
            }
            if (strcmp(ty->s, "image_url") && strcmp(ty->s, "image") && strcmp(ty->s, "input_image")) continue;
            const jnode *u = jget(part, "image_url");
            if (u && u->t == J_OBJ) u = jget(u, "url");
            if (!u || u->t != J_STR) u = jget(part, "image");
            if (!u || u->t != J_STR) { snprintf(err, errlen, "image part without a url"); goto fail; }
            const char *b = u->sn > 5 && !strncmp(u->s, "data:", 5) ? strstr(u->s, ";base64,") : NULL;
            if (!b) { snprintf(err, errlen, "only base64 data: URLs are supported for images"); goto fail; }
            b += 8;
            if (n == cap) { cap = cap ? 2 * cap : 4; im = realloc(im, cap * sizeof *im); }
            req_img *x = &im[n];
            memset(x, 0, sizeof *x);
            x->data = b64_decode(b, u->sn - (size_t)(b - u->s), &x->len);
            if (!x->data || !x->len) { snprintf(err, errlen, "image %d: bad base64 data", n + 1); goto fail; }
            n++;
            if (qw_image_probe(x->data, x->len, G.cfg.vis_max_pixels, &x->gh, &x->gw)) {
                snprintf(err, errlen, "image %d: unsupported or corrupt image (PNG, JPEG, BMP and GIF are supported)", n); goto fail;
            }
            x->n_tok = x->gh * x->gw / 4;
            if (x->n_tok > QW_IMG_MAX_TOKENS) { snprintf(err, errlen, "image %d too large", n); goto fail; }
            uint64_t h = 1469598103934665603ull;
            for (size_t k = 0; k < x->len; k++) { h ^= x->data[k]; h *= 1099511628211ull; }
            x->key = (uint32_t)(h ^ (h >> 32)) & 0x7FFFFu;
        }
    }
    *out = im; *nout = n;
    return 0;
fail:
    free_images(im, n);
    *out = NULL; *nout = 0;
    return -1;
}
/* each <|image_pad|> -> the image's tokens; -1 if the pads and the images do not match */
static int expand_images(tok_ids *ids, const req_img *im, int n) {
    tok_ids o = {0};
    int k = 0;
    for (size_t i = 0; i < ids->n; i++) {
        if (ids->ids[i] != TOK_IMAGE_PAD) { tok_ids_push(&o, ids->ids[i]); continue; }
        if (k >= n) { tok_ids_free(&o); return -1; }
        for (int t = 0; t < im[k].n_tok; t++) tok_ids_push(&o, QW_IMG_TOK(im[k].key, t));
        k++;
    }
    if (k != n) { tok_ids_free(&o); return -1; }
    tok_ids_free(ids);
    *ids = o;
    return 0;
}

static void handle_chat(int fd, http_req *rq) {
    jnode *root = rq->body ? jparse_all(rq->body, rq->bodyn) : NULL;
    if (!root || root->t != J_OBJ) { send_error(fd, 400, "invalid_request_error", NULL, "request body must be a JSON object"); jfree(root); return; }
    const jnode *msgs = jget(root, "messages");
    if (!msgs || msgs->t != J_ARR || !msgs->n) { send_error(fd, 400, "invalid_request_error", NULL, "messages must be a non-empty array"); jfree(root); return; }
    const jnode *tools = jget(root, "tools");
    if (tools && tools->t != J_ARR) tools = NULL;
    if (tools && !tools->n) tools = NULL;
    if (jis_str(jget(root, "tool_choice"), "none")) tools = NULL;
    const jnode *kw = jget(root, "chat_template_kwargs");

    /* ---- reasoning effort: enable_thinking=false wins, then reasoning_effort, then the default */
    tok_effort effort = G.cfg.default_effort;
    int ok;
    const jnode *re = jget(root, "reasoning_effort");
    if (!re) re = jget(kw, "reasoning_effort");
    if (!re) re = jget(jget(root, "reasoning"), "effort");
    if (re && re->t == J_STR) {
        tok_effort e = effort_of(re->s, &ok);
        if (!ok) { send_error(fd, 400, "invalid_request_error", NULL, "unsupported reasoning_effort (none, low, medium, high, xhigh)"); jfree(root); return; }
        effort = e;
    }
    const jnode *et = jget(kw, "enable_thinking");
    if (!et) et = jget(root, "enable_thinking");
    if (et && et->t == J_FALSE) effort = TOK_EFFORT_OFF;
    if (et && et->t == J_TRUE && effort == TOK_EFFORT_OFF) effort = TOK_EFFORT_HIGH;
    int budget = -1;
    const char *bf[] = { "thinking_budget_tokens", "thinking_budget", "thinking_token_budget", "reasoning_budget" };
    for (int i = 0; i < 4; i++) {
        const jnode *b = jget(root, bf[i]); if (!b) b = jget(kw, bf[i]);
        if (b && b->t == J_NUM) { budget = (int)b->num; break; }
    }
    if (budget == 0) effort = TOK_EFFORT_OFF;
    const jnode *pt = jget(kw, "preserve_thinking");
    if (!pt) pt = jget(root, "preserve_thinking");
    const int preserve = jbool(pt, 1);

    /* ---- sampling */
    const int think = effort != TOK_EFFORT_OFF;
    sampler sp = { think ? 1.0f : 0.7f, think ? 0.95f : 0.8f, 0.0f, 20, 0 };
    const jnode *v;
    if ((v = jget(root, "temperature")) && v->t == J_NUM) sp.temp = (float)v->num;
    if ((v = jget(root, "top_p")) && v->t == J_NUM) sp.top_p = (float)v->num;
    if ((v = jget(root, "min_p")) && v->t == J_NUM) sp.min_p = (float)v->num;
    if ((v = jget(root, "top_k")) && v->t == J_NUM) sp.top_k = (int)v->num;
    if (sp.top_k <= 0 || sp.top_k > 64) sp.top_k = 64;
    if (sp.top_p <= 0.0f || sp.top_p > 1.0f) sp.top_p = 1.0f;
    uint64_t seed = (v = jget(root, "seed")) && v->t == J_NUM ? (uint64_t)(int64_t)v->num
                                                            : (uint64_t)time(NULL) ^ ((uint64_t)(now_s() * 1e9) << 7);
    sp.rng = seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL; if (!sp.rng) sp.rng = 1;
    long max_tokens = (long)jnum(jget(root, "max_completion_tokens"), jnum(jget(root, "max_tokens"), -1));

    resp R; memset(&R, 0, sizeof R);
    R.fd = fd; R.created = time(NULL); R.model = G.cfg.model_name; R.tools = tools;
    R.stream = jbool(jget(root, "stream"), 0);
    R.include_usage = jbool(jget(jget(root, "stream_options"), "include_usage"), 0);
    tok_stream_init(&R.rc.ts); tok_stream_init(&R.cc.ts);
    const jnode *st = jget(root, "stop");
    if (st && st->t == J_STR && st->sn) R.stops[R.nstops++] = st->s;
    if (st && st->t == J_ARR)
        for (int i = 0; i < st->n && R.nstops < MAX_STOPS; i++) if (st->kid[i]->t == J_STR && st->kid[i]->sn) R.stops[R.nstops++] = st->kid[i]->s;
    for (int i = 0; i < R.nstops; i++) if (strlen(R.stops[i]) > R.maxstop) R.maxstop = strlen(R.stops[i]);

    /* ---- prompt (outside the model lock) */
    sb enc = {0};
    sb_puts(&enc, "{\"messages\":"); sb_put(&enc, msgs->raw, msgs->rawn);
    if (tools) { sb_puts(&enc, ",\"tools\":"); sb_put(&enc, tools->raw, tools->rawn); }
    sb_putc(&enc, '}');
    tok_chat_opts co = tok_chat_defaults();
    co.effort = effort; co.enable_thinking = -1; co.preserve_thinking = preserve; co.add_generation_prompt = 1; co.join_text = G.cfg.hf_chat;
    tok_ids pr = {0};
    char err[512];
    req_img *imgs = NULL; int nimg = 0;
    if (collect_images(msgs, &imgs, &nimg, err, sizeof err)) {
        char m2[600]; snprintf(m2, sizeof m2, "invalid messages: %s", err);
        send_error(fd, 400, "invalid_request_error", NULL, m2);
        sb_free(&enc); jfree(root); return;
    }
    if (nimg && !G.cfg.vis) {
        send_error(fd, 400, "invalid_request_error", NULL, "this server has no vision weights: image inputs are not supported");
        free_images(imgs, nimg); sb_free(&enc); jfree(root); return;
    }
    if (tok_chat_encode_json(G.tk, enc.p, enc.n, &co, &pr, err, sizeof err) || (nimg && expand_images(&pr, imgs, nimg))) {
        char m2[600]; snprintf(m2, sizeof m2, "invalid messages: %s", nimg ? "image parts do not match the rendered prompt" : err);
        send_error(fd, 400, "invalid_request_error", NULL, m2);
        sb_free(&enc); tok_ids_free(&pr); free_images(imgs, nimg); jfree(root); return;
    }
    sb_free(&enc);
    const int max_ctx = G.s->max_ctx;
    if ((int)pr.n + 1 >= max_ctx) {
        char m2[300];
        snprintf(m2, sizeof m2, "This model's maximum context length is %d tokens. However, your messages resulted in %zu tokens. "
                 "Please reduce the length of the messages.", max_ctx, pr.n);
        send_error(fd, 400, "invalid_request_error", "context_length_exceeded", m2);
        tok_ids_free(&pr); free_images(imgs, nimg); jfree(root); return;
    }
    long room = (long)max_ctx - (long)pr.n - 1;
    int n_max = (int)(max_tokens > 0 && max_tokens < room ? max_tokens : room);

    snprintf(R.id, sizeof R.id, "chatcmpl-%lx%04lx", (long)R.created, (unsigned long)(__atomic_add_fetch(&G.req_id, 1, __ATOMIC_RELAXED) & 0xffff));
    if (R.stream) {
        const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
                        "Connection: close\r\nX-Accel-Buffering: no\r\n\r\n";
        if (send_all(fd, h, strlen(h))) R.aborted = 1;
        sb b = {0};
        sse_head(&R, &b);
        sb_puts(&b, "\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
        sse_send(&R, &b); sb_free(&b);
    }

    /* ================= model section */
    /* wait for the model; keep the client (and proxies) alive meanwhile, give up if it leaves */
    const double t_q0 = now_s();
    for (;;) {
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_sec += 5;
        int e = pthread_mutex_timedlock(&G.mu, &ts);
        if (!e) break;
        if (e != ETIMEDOUT) { pthread_mutex_lock(&G.mu); break; }
        if (peer_gone(fd)) R.aborted = 1;
        else { char what[64]; snprintf(what, sizeof what, "queued %.0f s", now_s() - t_q0); keepalive(&R, what); }
        if (R.aborted) {
            fprintf(stderr, "[%s] prompt %zu tok | client gone while queued (%.0f s)\n", R.id, pr.n, now_s() - t_q0);
            tok_ids_free(&pr); free_images(imgs, nimg); jfree(root);
            return;
        }
    }
    const double t_queue = now_s() - t_q0;
    qw_model *m = G.m; qw_state *s = G.s;
    double t_start = now_s();
    /* ---- reuse */
    size_t reuse = 0;
    int mode = 0;   /* 0 reset, 1 answer-hist, 2 ctx extension, 3 snapshot */
    int si = -1;
    tok_ids feed = {0};
    live_reuse(&pr, &mode, &reuse, &si);
    /* ---- parked conversations: bring back the one this prompt continues; park the current one before it is lost */
    long park_b = -1; int park_n = 0, rest_n = 0, rest_slot = -1; double t_park = 0, t_rest = 0;
    {
        int pk = -1; size_t pk_reuse = 0;
        for (int i = 0; i < MAX_PARK; i++) { size_t r = park_match(&G.park[i], &pr); if (r > pk_reuse) { pk = i; pk_reuse = r; } }
        const int switching = pk >= 0 && pk_reuse > reuse + 1024;
        const int losing = (mode == 0 || mode == 3) && G.ctx.n >= reuse + PARK_MIN;
        if (switching || losing) {
            double t0 = now_s(); park_n = (int)G.ctx.n;
            park_b = park_live(switching ? pk : -1);
            t_park = now_s() - t0;
        }
        if (switching) {
            double t0 = now_s();
            if (!park_restore(pk)) { rest_n = (int)G.ctx.n; rest_slot = pk; }
            t_rest = now_s() - t0;
            live_reuse(&pr, &mode, &reuse, &si);
        }
    }
    if (mode == 1) {
        size_t j = G.hist.n; while (j > 0 && G.hist.ids[j - 1] != TOK_IM_END) j--;
        j--;                                              /* the last <|im_end|> */
        for (size_t i = j; i < G.hist.n; i++) tok_ids_push(&feed, G.hist.ids[i]);
        for (size_t i = G.hist.n; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
        if ((int)(G.ctx.n + feed.n) + 1 >= max_ctx) mode = 0;   /* our longer generated history does not fit */
    } else if (mode == 2) {
        for (size_t i = G.ctx.n; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
    } else if (mode == 3) {
        qw_snapshot_restore(m, s, G.snap[si].mem);
        G.snap[si].used = ++G.clock;
        ids_copy(&G.ctx, pr.ids, reuse);
        for (size_t i = reuse; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
    }
    if (mode == 0) {
        reuse = 0; feed.n = 0;
        qw_reset(m, s); G.ctx.n = 0;
        for (size_t i = 0; i < pr.n; i++) tok_ids_push(&feed, pr.ids[i]);
    }
    if (mode == 1 && (int)(G.ctx.n + feed.n) + 1 < max_ctx) {
        long room2 = (long)max_ctx - (long)(G.ctx.n + feed.n) - 1;
        if (n_max > room2) n_max = (int)room2;
    }
    G.hist_ok = 0;
    int fail = 0;
    /* ---- images whose tokens are fed: encode them (the vision tower borrows the idle prefill buffers) */
    double t_vis = 0; int vis_n = 0;
    qw_mm_image *mmi = nimg ? calloc(nimg, sizeof *mmi) : NULL;
    for (size_t i = 0; i < feed.n && !fail; i++) {
        if (feed.ids[i] >= 0 || qw_img_tok_idx(feed.ids[i]) != 0) continue;
        const uint32_t key = qw_img_tok_key(feed.ids[i]);
        int k = 0; while (k < nimg && imgs[k].key != key) k++;
        if (k == nimg) { fail = 1; break; }
        if (imgs[k].emb) continue;
        const double tv = now_s();
        qw_image ci;
        if (qw_image_load(imgs[k].data, imgs[k].len, G.cfg.vis_max_pixels, &ci, err, sizeof err) || ci.gh != imgs[k].gh || ci.gw != imgs[k].gw) {
            fprintf(stderr, "[%s] image %d: %s\n", R.id, k + 1, err); fail = 1; break;
        }
        imgs[k].emb = malloc(sizeof(float) * (size_t)imgs[k].n_tok * QW_HIDDEN);
        if (!imgs[k].emb || qw_vis_encode(G.cfg.vis, G.cfg.vis_sc, &ci, imgs[k].emb, s->st)) {
            fprintf(stderr, "[%s] image %d: vision encode failed\n", R.id, k + 1); fail = 1;
        }
        qw_image_free(&ci);
        t_vis += now_s() - tv; vis_n++;
    }
    for (int k = 0; k < nimg; k++) mmi[k] = (qw_mm_image){ imgs[k].key, imgs[k].gh, imgs[k].gw, imgs[k].emb };
    if (fail) { qw_reset(m, s); G.ctx.n = 0; feed.n = 0; }
    double t_pf0 = now_s(), t_ka = t_pf0;
    /* long prompts: prefill in pieces; between pieces check the client and keep the stream alive (SSE comment),
     * so proxies (cloudflared: ~100 s idle) don't drop it. An aborted prefill leaves ctx = what was fed: a retry
     * of the same prompt continues from there (mode 2). */
    size_t fed = 0;
    while (fed < feed.n) {
        const size_t PCH = 16384;
        size_t c = feed.n - fed < PCH ? feed.n - fed : PCH;
        while (fed + c < feed.n && feed.ids[fed + c] < 0 && qw_img_tok_idx(feed.ids[fed + c]) != 0) c++;   /* never cut an image */
        if (qw_prefill_mm(m, s, feed.ids + fed, (int)c, mmi, nimg)) { fail = 1; break; }
        fed += c;
        if (fed == feed.n) break;
        if (peer_gone(fd)) { R.aborted = 1; break; }
        if (now_s() - t_ka > 5) {
            char what[64]; snprintf(what, sizeof what, "prefill %zu/%zu", fed, feed.n);
            keepalive(&R, what); t_ka = now_s();
            if (R.aborted) break;
        }
    }
    double t_pf1 = now_s();
    if (!fail) {
        for (size_t i = 0; i < fed; i++) tok_ids_push(&G.ctx, feed.ids[i]);
        /* snapshot of the state right after the prompt (only when the prompt is the state's whole history) */
        if (G.nsnap && mode != 1 && fed == feed.n) {
            int w = -1;
            for (int i = 0; i < G.nsnap; i++) if (G.snap[i].toks.n && ids_prefix(&G.snap[i].toks, &pr)) { w = i; break; }
            if (w < 0) { w = 0; for (int i = 1; i < G.nsnap; i++) if (G.snap[i].used < G.snap[w].used) w = i; }
            qw_snapshot_save(m, s, G.snap[w].mem);
            ids_copy(&G.snap[w].toks, pr.ids, pr.n);
            G.snap[w].used = ++G.clock;
        }
    }

    /* ---- generation */
    int n = 0, n_think = 0, in_think = think, in_tool = 0;
    const char *finish = "stop";
    tok_ids gen = {0}, toolids = {0};
    gsamp gs = { m, s, &sp, -1 };
    int32_t q[4], drafts[2] = {0, 0}; int qi = 0, qn = 1;
    int unstated = 0;   /* the last emitted token is not in the state */
    double t_g0 = now_s();
    if (!fail && !R.aborted) {
        q[0] = g_sample(&gs, s->logits);
        if (s->spec && qw_spec_start(m, s, q[0], drafts)) fail = 1;
    }
    while (!fail && !R.aborted) {
        int32_t tok = q[qi++];
        const int dec = qi < qn;
        if (tok_is_stop(tok)) { finish = R.ncalls ? "tool_calls" : "stop"; break; }   /* never decoded */
        tok_ids_push(&gen, tok);
        n++;
        if (in_think) {
            if (tok == TOK_THINK_END) { in_think = 0; chan_end(&R, &R.rc, 1); }
            else {
                chan_tok(&R, &R.rc, 1, tok);
                ++n_think;
                if (budget > 0 && n_think >= budget && gs.force < 0) gs.force = TOK_THINK_END;
            }
        } else if (in_tool) {
            if (tok == TOK_TOOL_CALL_END) {
                size_t l; char *t = tok_decode(G.tk, toolids.ids, toolids.n, &l);
                if (t) { parse_tool_call(&R, t, l); free(t); }
                in_tool = 0; toolids.n = 0;
            } else tok_ids_push(&toolids, tok);
        } else if (tok == TOK_TOOL_CALL) {
            in_tool = 1; toolids.n = 0;
        } else if (tok == TOK_THINK || tok == TOK_THINK_END) {
            /* stray markers outside the reasoning block: drop */
        } else {
            chan_tok(&R, &R.cc, 0, tok);
            if (R.stopped) { finish = "stop"; unstated = !dec; break; }
        }
        if ((n & 15) == 0 && peer_gone(fd)) R.aborted = 1;
        /* silence while generating: non-stream always, stream inside a tool call (sent only when it closes)
         * or behind held-back content; a long write() is minutes of it and cloudflared drops ~100 s */
        if ((n & 15) == 0 && now_s() - (R.t_tx > t_ka ? R.t_tx : t_ka) > 5) { keepalive(&R, "gen"); t_ka = now_s(); }
        if (R.aborted) { unstated = !dec; break; }
        if (n >= n_max) { if (!dec) { if (qw_decode(m, s, tok)) fail = 1; } finish = "length"; break; }
        if (dec) continue;
        if (!s->spec) {
            if (qw_decode(m, s, tok)) { fail = 1; break; }
            q[0] = g_sample(&gs, s->logits); qi = 0; qn = 1;
            continue;
        }
        for (int i = 0; i < 2; i++) if (tok_is_stop(drafts[i])) drafts[i] = 0;
        int k = qw_spec_step(m, s, tok, drafts, g_sample, &gs, q, drafts);
        if (k < 0) { fail = 1; break; }
        qi = 0; qn = k;
    }
    double t_g1 = now_s();
    /* tokens in the state: the prompt + gen (minus an undecoded last one) + decoded drafts not emitted */
    if (!fail) {
        for (size_t i = 0; i + (size_t)unstated < gen.n; i++) tok_ids_push(&G.ctx, gen.ids[i]);
        if (qi < qn)   /* broke on an accepted draft: the later accepted drafts are decoded too */
            for (int i = qi; i < qn - 1; i++) tok_ids_push(&G.ctx, q[i]);
    } else {
        qw_reset(m, s); G.ctx.n = 0;
    }
    if (G.ctx.n != (size_t)s->n_past) {   /* bookkeeping out of sync: never reuse a state we cannot describe */
        if (G.cfg.verbose) fprintf(stderr, "server: ctx %zu != n_past %d, resetting\n", G.ctx.n, s->n_past);
        qw_reset(m, s); G.ctx.n = 0;
    }
    if (in_think) chan_end(&R, &R.rc, 1);
    chan_end(&R, &R.cc, 0);
    content_end(&R);
    if (R.ncalls && !strcmp(finish, "stop")) finish = "tool_calls";
    /* rendering of the conversation + this answer, for the next request (agent loop) */
    G.hist.n = 0;
    if (!fail && !R.aborted && !R.stopped && G.ctx.n && strcmp(finish, "length")) {
        sb a = {0};
        sb_puts(&a, "{\"role\":\"assistant\",\"content\":"); sb_jstr(&a, R.content.p ? R.content.p : "", R.content.n);
        if (think) { sb_puts(&a, ",\"reasoning_content\":"); sb_jstr(&a, R.rc.all.p ? R.rc.all.p : "", R.rc.all.n); }
        if (R.ncalls) { sb_puts(&a, ",\"tool_calls\":["); sb_put(&a, R.calls_json.p, R.calls_json.n); sb_putc(&a, ']'); }
        sb_putc(&a, '}');
        sb e2 = {0};
        sb_puts(&e2, "{\"messages\":"); json_array_append(&e2, msgs, a.p, a.n);
        if (tools) { sb_puts(&e2, ",\"tools\":"); sb_put(&e2, tools->raw, tools->rawn); }
        sb_putc(&e2, '}');
        tok_chat_opts h = co; h.add_generation_prompt = 0;
        if (!tok_chat_encode_json(G.tk, e2.p, e2.n, &h, &G.hist, err, sizeof err) && !(nimg && expand_images(&G.hist, imgs, nimg)))
            G.hist_ok = 1;
        else G.hist.n = 0;
        sb_free(&a); sb_free(&e2);
    }
    pthread_mutex_unlock(&G.mu);
    /* ================= end of model section */

    const int n_reason = n_think;
    char pk[200] = "";
    {
        int o = 0;
        if (t_queue > 0.5) o += snprintf(pk + o, sizeof pk - o, " | queued %.1f s", t_queue);
        if (park_b > 0) o += snprintf(pk + o, sizeof pk - o, " | parked %d tok (%.0f MB) %.2f s", park_n, park_b / 1e6, t_park);
        else if (park_b < 0 && park_n >= PARK_MIN) o += snprintf(pk + o, sizeof pk - o, " | not parked (%d tok)", park_n);
        if (rest_slot >= 0) o += snprintf(pk + o, sizeof pk - o, " | restored %d tok from slot %d %.2f s", rest_n, rest_slot, t_rest);
        if (nimg) o += snprintf(pk + o, sizeof pk - o, " | images %d, encoded %d in %.2f s", nimg, vis_n, t_vis);
        (void)o;
    }
    fprintf(stderr, "[%s] prompt %zu tok (reused %zu, mode %d) prefill %zu tok %.0f tok/s | gen %d tok %.1f tok/s | %s%s%s | %.2f s%s\n",
            R.id, pr.n, reuse, mode, fed, fed / (t_pf1 - t_pf0 + 1e-9), n, n / (t_g1 - t_g0 + 1e-9), finish,
            R.aborted ? " (client gone)" : "", fail ? " (FAILED)" : "", now_s() - t_start, pk);
    if (fail && !R.stream) {
        if (R.early) { const char *e = "{\"error\":{\"message\":\"generation failed\",\"type\":\"server_error\",\"code\":null}}";
                       send_all(fd, e, strlen(e)); }
        else send_error(fd, 500, "server_error", NULL, "generation failed");
    } else if (R.stream) {
        sb b = {0};
        sse_head(&R, &b);
        sb_printf(&b, "},\"finish_reason\":\"%s\"}]}\n\n", finish);
        if (R.include_usage) {
            sb_puts(&b, "data: {\"id\":"); sb_jstr(&b, R.id, strlen(R.id));
            sb_printf(&b, ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", (long)R.created);
            sb_jstr(&b, R.model, strlen(R.model));
            sb_printf(&b, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                          "\"prompt_tokens_details\":{\"cached_tokens\":%zu},\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}\n\n",
                      pr.n, n, pr.n + (size_t)n, reuse, n_reason);
        }
        sb_puts(&b, "data: [DONE]\n\n");
        sse_send(&R, &b); sb_free(&b);
    } else {
        sb b = {0};
        sb_puts(&b, "{\"id\":"); sb_jstr(&b, R.id, strlen(R.id));
        sb_printf(&b, ",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", (long)R.created);
        sb_jstr(&b, R.model, strlen(R.model));
        sb_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (R.content.n || !R.ncalls) sb_jstr(&b, R.content.p ? R.content.p : "", R.content.n); else sb_puts(&b, "null");
        if (think) { sb_puts(&b, ",\"reasoning_content\":"); sb_jstr(&b, R.rc.all.p ? R.rc.all.p : "", R.rc.all.n); }
        if (R.ncalls) { sb_puts(&b, ",\"tool_calls\":["); sb_put(&b, R.calls_json.p, R.calls_json.n); sb_putc(&b, ']'); }
        sb_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                      "\"prompt_tokens_details\":{\"cached_tokens\":%zu},\"completion_tokens_details\":{\"reasoning_tokens\":%d}}}",
                  finish, pr.n, n, pr.n + (size_t)n, reuse, n_reason);
        if (R.early) send_all(fd, b.p, b.n); else send_json(fd, 200, b.p, b.n);
        sb_free(&b);
    }
    sb_free(&R.rc.all); sb_free(&R.rc.ws); sb_free(&R.cc.all); sb_free(&R.cc.ws); sb_free(&R.hold);
    sb_free(&R.content); sb_free(&R.calls_json);
    tok_ids_free(&pr); tok_ids_free(&feed); tok_ids_free(&gen); tok_ids_free(&toolids);
    free_images(imgs, nimg); free(mmi);
    jfree(root);
}

/* ================================================================ routing */
static int auth_ok(const http_req *r) {
    if (!G.cfg.api_key || !*G.cfg.api_key) return 1;
    size_t a = strlen(r->auth), b = strlen(G.cfg.api_key);
    unsigned d = (unsigned)(a ^ b);
    for (size_t i = 0; i < b; i++) d |= (unsigned)(unsigned char)(i < a ? r->auth[i] : 0) ^ (unsigned char)G.cfg.api_key[i];
    return d == 0;
}
static int g_active;   /* open connections (cap: a flood must not exhaust threads) */
#define MAX_CONN 32
static void *conn_main(void *arg) {
    int fd = (int)(intptr_t)arg;
    http_req r;
    int st = read_request(fd, &r);
    if (st > 0) { send_error(fd, st, "invalid_request_error", NULL, status_text(st)); goto out; }
    if (st < 0) goto out;
    if (!strcmp(r.path, "/health") || !strcmp(r.path, "/v1/health")) {
        const char *b = "{\"status\":\"ok\"}";
        send_json(fd, 200, b, strlen(b));
        goto out;
    }
    if (!auth_ok(&r)) { send_error(fd, 401, "authentication_error", "invalid_api_key", "Invalid API Key"); goto out; }
    if (!strcmp(r.path, "/v1/models") || !strcmp(r.path, "/models")) {
        sb b = {0};
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":"); sb_jstr(&b, G.cfg.model_name, strlen(G.cfg.model_name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"qw4\",\"context_length\":%d}]}", (long)G.t0, G.s->max_ctx);
        send_json(fd, 200, b.p, b.n); sb_free(&b);
        goto out;
    }
    if (!strcmp(r.path, "/v1/chat/completions") || !strcmp(r.path, "/chat/completions")) {
        if (strcmp(r.method, "POST")) { send_error(fd, 405, "invalid_request_error", NULL, "use POST"); goto out; }
        handle_chat(fd, &r);
        goto out;
    }
    send_error(fd, 404, "invalid_request_error", NULL, "unknown endpoint");
out:
    free(r.body);
    shutdown(fd, SHUT_WR);
    { char tmp[512]; struct pollfd p = { fd, POLLIN, 0 };   /* drain briefly so the peer gets the whole response */
      for (int i = 0; i < 4 && poll(&p, 1, 50) > 0 && recv(fd, tmp, sizeof tmp, 0) > 0; i++) {} }
    close(fd);
    __atomic_sub_fetch(&g_active, 1, __ATOMIC_RELAXED);
    return NULL;
}

int qw_serve(qw_model *m, qw_state *s, tokenizer *tk, const qw_server_cfg *cfg) {
    memset(&G, 0, sizeof G);
    G.m = m; G.s = s; G.tk = tk; G.cfg = *cfg; G.t0 = time(NULL);
    if (!G.cfg.model_name) G.cfg.model_name = "qwen4-35b-a3b";
    pthread_mutex_init(&G.mu, NULL);
    signal(SIGPIPE, SIG_IGN);
    G.snap_bytes = qw_snapshot_bytes(m, s);
    G.nsnap = cfg->n_snapshots > 0 ? cfg->n_snapshots : 0;
    G.snap = calloc((size_t)(G.nsnap ? G.nsnap : 1), sizeof *G.snap);
    for (int i = 0; i < G.nsnap; i++)
        if (cudaMallocHost(&G.snap[i].mem, G.snap_bytes) != cudaSuccess) { G.nsnap = i; break; }
    G.park_budget = (size_t)(cfg->park_mb > 0 ? cfg->park_mb : 0) << 20;
    qw_reset(m, s);

    int ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)cfg->port);
    if (inet_pton(AF_INET, cfg->host, &a.sin_addr) != 1) { fprintf(stderr, "server: bad host %s\n", cfg->host); return 1; }
    if (bind(ls, (struct sockaddr *)&a, sizeof a)) { perror("bind"); return 1; }
    if (listen(ls, 64)) { perror("listen"); return 1; }
    fprintf(stderr, "qw4 server: http://%s:%d/v1  model \"%s\"  ctx %d  snapshots %d x %.0f MB  park %zu MB (%.1f KB/token)  auth %s\n",
            cfg->host, cfg->port, G.cfg.model_name, s->max_ctx, G.nsnap, G.snap_bytes / 1e6, G.park_budget >> 20,
            qw_kv_host_bytes(m, s, 4096) / 4096.0 / 1024.0, cfg->api_key && *cfg->api_key ? "on" : "OFF");
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { if (errno == EINTR) continue; perror("accept"); continue; }
        if (__atomic_add_fetch(&g_active, 1, __ATOMIC_RELAXED) > MAX_CONN) {
            const char *b = "{\"error\":{\"message\":\"server busy\",\"type\":\"server_error\",\"code\":503}}";
            send_json(fd, 503, b, strlen(b)); close(fd);
            __atomic_sub_fetch(&g_active, 1, __ATOMIC_RELAXED);
            continue;
        }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval tv = { 300, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        pthread_t th; pthread_attr_t at;
        pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&at, 8 << 20);
        if (pthread_create(&th, &at, conn_main, (void *)(intptr_t)fd)) { close(fd); __atomic_sub_fetch(&g_active, 1, __ATOMIC_RELAXED); }
        pthread_attr_destroy(&at);
    }
    return 0;
}
