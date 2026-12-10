/*
 * convert.c — HF safetensors (BF16) -> RQ files (see src/rq_format.h).
 *
 *   convert plan   <manifest> <out_core.rq> <out_ple.rq> [--sparse]
 *   convert fill   <manifest> <out_core.rq> <out_ple.rq> <shard.safetensors> [-j N] [--allow-nonfinite]
 *   convert check  <manifest> <out_core.rq> <out_ple.rq> <shard name>
 *   convert status <out_core.rq> <out_ple.rq>
 *   convert info   <file.rq>
 *
 * plan computes every tensor's type (quantization policy of rq_format.h),
 * its aligned offset, writes header + tensor table, preallocates the file and
 * creates <out>.done (one byte per tensor, 0 = missing, 1 = written).
 * fill converts every not-yet-done tensor of one shard, writes it with pwrite,
 * fsyncs and marks it done: it can be interrupted and re-run at any time.
 * fill refuses (exit 1, tensor not marked done) inputs with inf/NaN values or
 * whose quantization scales overflow fp16, unless --allow-nonfinite.
 * check exits 0 iff every tensor of that shard is marked done (else 2).
 *
 * In the PLE file the n-gram shards are stored in natural numeric order:
 * table entry i is ngram_embedding.shard_i (lexicographic order is wrong).
 *
 * Only libc, libm and pthreads.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "quants.h"
#include "rq_format.h"

#define MiB (1024ull * 1024ull)
#define BIG_TENSOR (64 * MiB)  /* tensors >= this are aligned to 2 MiB */
#define BIG_ALIGN (2 * MiB)
#define CHUNK_OUT (64 * MiB)   /* output bytes converted per pool round */
#define CHUNK_IN (256 * MiB)   /* input bytes per pool round            */

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "convert: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory (%zu bytes)", n);
    return p;
}

static void xpwrite(int fd, const void *buf, size_t n, uint64_t off, const char *what) {
    const char *p = buf;
    while (n) {
        ssize_t w = pwrite(fd, p, n, (off_t)off);
        if (w < 0) {
            if (errno == EINTR) continue;
            die("write %s: %s", what, strerror(errno));
        }
        if (w == 0) die("write %s: no progress (pwrite returned 0)", what);
        p += w; n -= (size_t)w; off += (uint64_t)w;
    }
}

static void xpread(int fd, void *buf, size_t n, uint64_t off, const char *what) {
    char *p = buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            die("read %s: %s", what, strerror(errno));
        }
        if (r == 0) die("read %s: unexpected end of file", what);
        p += r; n -= (size_t)r; off += (uint64_t)r;
    }
}

/* ================================================================ manifest */

enum { SRC_BF16, SRC_F16, SRC_F32, SRC_I64 };

typedef struct {
    char *name;
    int src;              /* SRC_*                                         */
    const char *dtype;    /* safetensors dtype string                      */
    uint32_t ndim;
    uint64_t shape[4];
    char *shard;
    uint64_t begin, end;  /* relative to the safetensors data section      */
    /* plan */
    int skip;             /* model.visual.*                                */
    int file;             /* 0 core, 1 ple                                 */
    int idx;              /* index in its file's tensor table              */
    uint32_t type;        /* enum rq_type                                  */
} mt_t;

typedef struct {
    mt_t *t;
    int n;
} manifest_t;

static int src_size(int s) { return s == SRC_F32 ? 4 : s == SRC_I64 ? 8 : 2; }

static uint64_t mt_numel(const mt_t *t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->ndim; i++) n *= t->shape[i];
    return n;
}
static uint64_t mt_inner(const mt_t *t) { return t->ndim ? t->shape[t->ndim - 1] : 1; }

static manifest_t load_manifest(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open manifest %s: %s", path, strerror(errno));
    manifest_t m = {0};
    int cap = 0;
    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    int lineno = 0;
    while ((len = getline(&line, &lcap, f)) >= 0) {
        lineno++;
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0 || line[0] == '#') continue;
        char *fld[6];
        int nf = 0;
        char *p = line;
        for (; nf < 6; nf++) {
            fld[nf] = p;
            char *tab = strchr(p, '\t');
            if (!tab) { nf++; break; }
            *tab = 0;
            p = tab + 1;
        }
        if (nf != 6) die("%s:%d: expected 6 tab separated fields", path, lineno);
        if (m.n == cap) {
            cap = cap ? cap * 2 : 1024;
            m.t = realloc(m.t, (size_t)cap * sizeof(mt_t));
            if (!m.t) die("oom");
        }
        mt_t *t = &m.t[m.n++];
        memset(t, 0, sizeof *t);
        t->name = strdup(fld[0]);
        if (strlen(t->name) >= RQ_NAME_MAX) die("%s:%d: tensor name too long: %s", path, lineno, t->name);
        if (!strcmp(fld[1], "BF16")) t->src = SRC_BF16, t->dtype = "BF16";
        else if (!strcmp(fld[1], "F16")) t->src = SRC_F16, t->dtype = "F16";
        else if (!strcmp(fld[1], "F32")) t->src = SRC_F32, t->dtype = "F32";
        else if (!strcmp(fld[1], "I64")) t->src = SRC_I64, t->dtype = "I64";
        else die("%s:%d: unsupported dtype %s", path, lineno, fld[1]);
        char *s = fld[2];
        if (*s) {
            for (;;) {
                if (t->ndim == 4) die("%s:%d: more than 4 dims", path, lineno);
                char *e;
                t->shape[t->ndim++] = strtoull(s, &e, 10);
                if (e == s) die("%s:%d: bad shape", path, lineno);
                if (*e == 0) break;
                if (*e != ',') die("%s:%d: bad shape", path, lineno);
                s = e + 1;
            }
        }
        t->shard = strdup(fld[3]);
        char *e1, *e2;
        t->begin = strtoull(fld[4], &e1, 10);
        t->end = strtoull(fld[5], &e2, 10);
        if (*e1 || *e2 || t->end < t->begin) die("%s:%d: bad offsets", path, lineno);
        if (t->end - t->begin != mt_numel(t) * (uint64_t)src_size(t->src))
            die("%s:%d: %s: byte size does not match shape", path, lineno, t->name);
    }
    free(line);
    fclose(f);
    for (int i = 0; i < m.n; i++)
        for (int j = i + 1; j < m.n; j++)
            if (!strcmp(m.t[i].name, m.t[j].name)) die("duplicate tensor %s in manifest", m.t[i].name);
    return m;
}

/* ================================================================== policy */

static int ends_with(const char *s, const char *suf) {
    size_t a = strlen(s), b = strlen(suf);
    return a >= b && !memcmp(s + a - b, suf, b);
}

/* returns the RQ type for a tensor following rq_format.h; sets file/skip */
static uint32_t policy(mt_t *t) {
    const char *n = t->name;
    uint64_t inner = mt_inner(t), numel = mt_numel(t);
    t->skip = !strncmp(n, "model.visual.", 13);
    t->file = strstr(n, "ngram_embedding.shard_") != NULL;
    if (t->src == SRC_I64) return RQ_I64;

    uint32_t want;
    if (t->file) want = RQ_Q8_0;
    else if (ends_with(n, ".mlp.experts.gate_up_proj")) want = RQ_Q4_K;
    else if (ends_with(n, ".mlp.experts.down_proj")) want = RQ_Q5_K;
    else if (!strcmp(n, "lm_head.weight")) want = RQ_Q6_K;
    else if (ends_with(n, "embed_tokens.weight")) want = RQ_Q8_0;
    else if (ends_with(n, ".mlp.gate.weight")) return RQ_BF16;
    else if (t->ndim == 2 && inner % QK8_0 == 0 && numel >= 65536) want = RQ_Q8_0;
    else return RQ_F32;

    /* block size constraints (never triggered by the real checkpoint) */
    if (want != RQ_Q8_0 && inner % QK_K) {
        fprintf(stderr, "convert: warning: %s inner dim %" PRIu64 " not a multiple of %d, %s -> Q8_0\n",
                n, inner, QK_K, rq_type_name(want));
        want = RQ_Q8_0;
    }
    if (want == RQ_Q8_0 && inner % QK8_0) {
        fprintf(stderr, "convert: warning: %s inner dim %" PRIu64 " not a multiple of %d, Q8_0 -> F32\n",
                n, inner, QK8_0);
        want = RQ_F32;
    }
    return want;
}

static uint64_t type_nbytes(uint32_t type, uint64_t numel, uint64_t inner) {
    uint64_t be = rq_type_block_elems(type), bb = rq_type_block_bytes(type);
    if (be > 1) return numel / inner * (inner / be * bb);
    return numel * bb;
}

/* ==================================================================== plan */

typedef struct {
    rq_header_t hdr;
    rq_tensor_t *tab;
    int n;
    int *mt_index;        /* table index -> manifest index */
} rqplan_t;

typedef struct {
    manifest_t m;
    rqplan_t f[2];
} plan_t;

static void plan_layout(rqplan_t *p) {
    uint64_t off = align_up(sizeof(rq_header_t) + (uint64_t)p->n * sizeof(rq_tensor_t), RQ_ALIGN);
    memset(&p->hdr, 0, sizeof p->hdr);
    p->hdr.magic = RQ_MAGIC;
    p->hdr.version = RQ_VERSION;
    p->hdr.n_tensors = (uint32_t)p->n;
    p->hdr.data_start = off;
    for (int i = 0; i < p->n; i++) {
        rq_tensor_t *t = &p->tab[i];
        off = align_up(off, t->nbytes >= BIG_TENSOR ? BIG_ALIGN : RQ_ALIGN);
        if (i == 0) p->hdr.data_start = off;
        t->offset = off;
        off += t->nbytes;
    }
    p->hdr.file_size = align_up(off, RQ_ALIGN);
}

/* number following "shard_" in a PLE tensor name (-1 if none) */
static long long ple_shard_no(const char *n) {
    const char *s = strstr(n, "ngram_embedding.shard_");
    if (!s) return -1;
    s += strlen("ngram_embedding.shard_");
    if (*s < '0' || *s > '9') return -1;
    return strtoll(s, NULL, 10);
}

static const manifest_t *g_sort_m;
static int cmp_table_order(const void *a, const void *b) {
    const mt_t *x = &g_sort_m->t[*(const int *)a], *y = &g_sort_m->t[*(const int *)b];
    if (x->file != y->file) return x->file - y->file;
    if (x->file == 1) {
        long long p = ple_shard_no(x->name), q = ple_shard_no(y->name);
        if (p != q) return p < q ? -1 : 1;
        int c = strcmp(x->name, y->name);
        if (c) return c;
    }
    return *(const int *)a - *(const int *)b; /* stable: manifest order */
}

static plan_t make_plan(const char *manifest) {
    plan_t P;
    memset(&P, 0, sizeof P);
    P.m = load_manifest(manifest);
    for (int k = 0; k < 2; k++) {
        P.f[k].tab = calloc((size_t)P.m.n + 1, sizeof(rq_tensor_t));
        P.f[k].mt_index = calloc((size_t)P.m.n + 1, sizeof(int));
    }
    for (int i = 0; i < P.m.n; i++) P.m.t[i].type = policy(&P.m.t[i]);
    /* table order: core = manifest order, PLE = natural shard number order */
    int *order = xmalloc(sizeof(int) * (size_t)(P.m.n + 1));
    for (int i = 0; i < P.m.n; i++) order[i] = i;
    g_sort_m = &P.m;
    qsort(order, (size_t)P.m.n, sizeof *order, cmp_table_order);
    for (int oi = 0; oi < P.m.n; oi++) {
        int i = order[oi];
        mt_t *t = &P.m.t[i];
        if (t->skip) { t->idx = -1; continue; }
        rqplan_t *p = &P.f[t->file];
        t->idx = p->n;
        rq_tensor_t *e = &p->tab[p->n];
        memset(e, 0, sizeof *e);
        strncpy(e->name, t->name, RQ_NAME_MAX - 1);
        e->type = t->type;
        e->ndim = t->ndim;
        for (uint32_t d = 0; d < t->ndim; d++) e->shape[d] = t->shape[d];
        e->nbytes = type_nbytes(t->type, mt_numel(t), mt_inner(t));
        p->mt_index[p->n] = i;
        p->n++;
    }
    free(order);
    plan_layout(&P.f[0]);
    plan_layout(&P.f[1]);
    return P;
}

/* serialized header + table (exactly what is stored at offset 0) */
static void *plan_blob(const rqplan_t *p, size_t *len) {
    size_t n = sizeof(rq_header_t) + (size_t)p->n * sizeof(rq_tensor_t);
    char *b = xmalloc(n);
    memcpy(b, &p->hdr, sizeof p->hdr);
    memcpy(b + sizeof p->hdr, p->tab, (size_t)p->n * sizeof(rq_tensor_t));
    *len = n;
    return b;
}

static char *done_path(const char *rq) {
    char *s = xmalloc(strlen(rq) + 8);
    sprintf(s, "%s.done", rq);
    return s;
}

/* 0 = matches, 1 = file missing, -1 = exists but differs */
static int check_planned(const char *path, const rqplan_t *p, int verbose) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 1;
    size_t len;
    char *blob = plan_blob(p, &len);
    char *got = xmalloc(len);
    struct stat st;
    int ok = fstat(fd, &st) == 0 && (uint64_t)st.st_size == p->hdr.file_size &&
             pread(fd, got, len, 0) == (ssize_t)len && !memcmp(blob, got, len);
    if (!ok && verbose) {
        if ((uint64_t)st.st_size != p->hdr.file_size)
            fprintf(stderr, "convert: %s: size %lld, plan says %" PRIu64 "\n", path, (long long)st.st_size,
                    p->hdr.file_size);
        else
            fprintf(stderr, "convert: %s: header/tensor table differ from the plan\n", path);
    }
    close(fd);
    free(blob);
    free(got);
    return ok ? 0 : -1;
}

static void write_plan_file(const char *path, const rqplan_t *p, int sparse) {
    char *dp = done_path(path);
    int st = check_planned(path, p, 1);
    if (st == -1) die("%s exists and does not match the plan; delete it (and %s) to re-plan", path, dp);
    if (st == 0) {
        int dfd = open(dp, O_RDONLY);
        if (dfd >= 0) {
            struct stat s;
            if (fstat(dfd, &s) || s.st_size != p->n) die("%s has wrong size", dp);
            close(dfd);
            printf("%s: already planned (%d tensors, %.3f GiB)\n", path, p->n, p->hdr.file_size / (double)(1 << 30));
            free(dp);
            return;
        }
        /* rq complete but no progress file: nothing can have been filled */
    } else {
        /* new file: remove any stale progress file first */
        unlink(dp);
        char *tmp = xmalloc(strlen(path) + 8);
        sprintf(tmp, "%s.tmp", path);
        int fd = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) die("create %s: %s", tmp, strerror(errno));
        if (sparse) {
            if (ftruncate(fd, (off_t)p->hdr.file_size)) die("ftruncate %s: %s", tmp, strerror(errno));
        } else {
            int e = posix_fallocate(fd, 0, (off_t)p->hdr.file_size);
            if (e) die("posix_fallocate %s (%.2f GiB): %s", tmp, p->hdr.file_size / (double)(1 << 30), strerror(e));
        }
        size_t len;
        char *blob = plan_blob(p, &len);
        xpwrite(fd, blob, len, 0, tmp);
        free(blob);
        if (fsync(fd)) die("fsync %s: %s", tmp, strerror(errno));
        close(fd);
        if (rename(tmp, path)) die("rename %s: %s", tmp, strerror(errno));
        free(tmp);
    }
    int dfd = open(dp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dfd < 0) die("create %s: %s", dp, strerror(errno));
    char *z = calloc((size_t)p->n + 1, 1);
    if (p->n) xpwrite(dfd, z, (size_t)p->n, 0, dp);
    free(z);
    if (fsync(dfd)) die("fsync %s: %s", dp, strerror(errno));
    close(dfd);
    printf("%s: planned %d tensors, %" PRIu64 " bytes (%.3f GiB)%s\n", path, p->n, p->hdr.file_size,
           p->hdr.file_size / (double)(1 << 30), sparse ? " [sparse]" : " [preallocated]");
    free(dp);
}

static int cmd_plan(int argc, char **argv) {
    int sparse = 0;
    char *pos[3];
    int np = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--sparse")) sparse = 1;
        else if (np < 3) pos[np++] = argv[i];
        else die("plan: too many arguments");
    }
    if (np != 3) die("usage: convert plan <manifest> <out_core.rq> <out_ple.rq> [--sparse]");
    plan_t P = make_plan(pos[0]);
    int nskip = 0;
    uint64_t in_bytes[2] = {0, 0};
    for (int i = 0; i < P.m.n; i++) {
        if (P.m.t[i].skip) nskip++;
        else in_bytes[P.m.t[i].file] += P.m.t[i].end - P.m.t[i].begin;
    }
    /* type summary */
    for (int k = 0; k < 2; k++) {
        uint64_t by[32] = {0};
        int cnt[32] = {0};
        for (int i = 0; i < P.f[k].n; i++) {
            uint32_t ty = P.f[k].tab[i].type;
            by[ty & 31] += P.f[k].tab[i].nbytes;
            cnt[ty & 31]++;
        }
        printf("%s: %d tensors, input %.3f GiB ->", k ? "ple " : "core", P.f[k].n, in_bytes[k] / (double)(1 << 30));
        for (int ty = 0; ty < 32; ty++)
            if (cnt[ty]) printf(" %s:%d(%.3f GiB)", rq_type_name((uint32_t)ty), cnt[ty], by[ty] / (double)(1 << 30));
        printf("\n");
    }
    if (nskip) printf("skipped %d tensors (model.visual.*)\n", nskip);
    write_plan_file(pos[1], &P.f[0], sparse);
    write_plan_file(pos[2], &P.f[1], sparse);
    printf("total: %.3f GiB\n", (P.f[0].hdr.file_size + P.f[1].hdr.file_size) / (double)(1 << 30));
    return 0;
}

/* ====================================================== safetensors header */

typedef struct {
    char *name;
    char dtype[16];
    int ndim;
    uint64_t shape[8];
    uint64_t b, e;
} st_t;

typedef struct {
    const char *p, *end;
    const char *err;
} js_t;

static void js_ws(js_t *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++;
}
static int js_eat(js_t *j, char c) {
    js_ws(j);
    if (j->p < j->end && *j->p == c) { j->p++; return 1; }
    return 0;
}
static void js_fail(js_t *j, const char *msg) { if (!j->err) j->err = msg; j->p = j->end; }

static int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* parse a JSON string; returns malloc'd UTF-8 (or NULL on error) */
static char *js_str(js_t *j) {
    js_ws(j);
    if (j->p >= j->end || *j->p != '"') { js_fail(j, "expected string"); return NULL; }
    j->p++;
    size_t cap = 64, n = 0;
    char *o = xmalloc(cap);
    while (1) {
        if (j->p >= j->end) { js_fail(j, "unterminated string"); free(o); return NULL; }
        unsigned char c = (unsigned char)*j->p++;
        if (n + 8 >= cap) { cap *= 2; o = realloc(o, cap); if (!o) die("oom"); }
        if (c == '"') break;
        if (c < 0x20) { js_fail(j, "control char in string"); free(o); return NULL; }
        if (c != '\\') { o[n++] = (char)c; continue; }
        if (j->p >= j->end) { js_fail(j, "bad escape"); free(o); return NULL; }
        c = (unsigned char)*j->p++;
        switch (c) {
        case '"': o[n++] = '"'; break;
        case '\\': o[n++] = '\\'; break;
        case '/': o[n++] = '/'; break;
        case 'b': o[n++] = '\b'; break;
        case 'f': o[n++] = '\f'; break;
        case 'n': o[n++] = '\n'; break;
        case 'r': o[n++] = '\r'; break;
        case 't': o[n++] = '\t'; break;
        case 'u': {
            uint32_t cp = 0;
            for (int k = 0; k < 4; k++) {
                int h = j->p < j->end ? hexv(*j->p++) : -1;
                if (h < 0) { js_fail(j, "bad \\u escape"); free(o); return NULL; }
                cp = cp * 16 + (uint32_t)h;
            }
            if (cp >= 0xD800 && cp < 0xDC00 && j->end - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u') {
                uint32_t lo = 0;
                int okk = 1;
                for (int k = 0; k < 4; k++) {
                    int h = hexv(j->p[2 + k]);
                    if (h < 0) okk = 0;
                    lo = lo * 16 + (uint32_t)(h < 0 ? 0 : h);
                }
                if (okk && lo >= 0xDC00 && lo < 0xE000) {
                    j->p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
            }
            if (cp < 0x80) o[n++] = (char)cp;
            else if (cp < 0x800) { o[n++] = (char)(0xC0 | (cp >> 6)); o[n++] = (char)(0x80 | (cp & 63)); }
            else if (cp < 0x10000) {
                o[n++] = (char)(0xE0 | (cp >> 12)); o[n++] = (char)(0x80 | ((cp >> 6) & 63));
                o[n++] = (char)(0x80 | (cp & 63));
            } else {
                o[n++] = (char)(0xF0 | (cp >> 18)); o[n++] = (char)(0x80 | ((cp >> 12) & 63));
                o[n++] = (char)(0x80 | ((cp >> 6) & 63)); o[n++] = (char)(0x80 | (cp & 63));
            }
            break;
        }
        default: js_fail(j, "bad escape"); free(o); return NULL;
        }
    }
    o[n] = 0;
    return o;
}

static int js_u64(js_t *j, uint64_t *v) {
    js_ws(j);
    if (j->p >= j->end || *j->p < '0' || *j->p > '9') { js_fail(j, "expected unsigned integer"); return 0; }
    uint64_t x = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        uint64_t d = (uint64_t)(*j->p++ - '0');
        if (x > (UINT64_MAX - d) / 10) { js_fail(j, "integer overflow"); return 0; }
        x = x * 10 + d;
    }
    if (j->p < j->end && (*j->p == '.' || *j->p == 'e' || *j->p == 'E')) { js_fail(j, "expected integer"); return 0; }
    *v = x;
    return 1;
}

static void js_skip(js_t *j, int depth) {
    js_ws(j);
    if (depth > 64) { js_fail(j, "nesting too deep"); return; }
    if (j->p >= j->end) { js_fail(j, "unexpected end"); return; }
    char c = *j->p;
    if (c == '"') { free(js_str(j)); return; }
    if (c == '{') {
        j->p++;
        if (js_eat(j, '}')) return;
        do {
            free(js_str(j));
            if (!js_eat(j, ':')) { js_fail(j, "expected ':'"); return; }
            js_skip(j, depth + 1);
        } while (js_eat(j, ','));
        if (!js_eat(j, '}')) js_fail(j, "expected '}'");
        return;
    }
    if (c == '[') {
        j->p++;
        if (js_eat(j, ']')) return;
        do js_skip(j, depth + 1); while (js_eat(j, ','));
        if (!js_eat(j, ']')) js_fail(j, "expected ']'");
        return;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        j->p++;
        while (j->p < j->end && strchr("0123456789.eE+-", *j->p)) j->p++;
        return;
    }
    static const char *lits[] = {"true", "false", "null"};
    for (int k = 0; k < 3; k++) {
        size_t l = strlen(lits[k]);
        if ((size_t)(j->end - j->p) >= l && !memcmp(j->p, lits[k], l)) { j->p += l; return; }
    }
    js_fail(j, "unexpected token");
}

static int js_u64_array(js_t *j, uint64_t *out, int max) {
    if (!js_eat(j, '[')) { js_fail(j, "expected '['"); return -1; }
    int n = 0;
    if (js_eat(j, ']')) return 0;
    do {
        uint64_t v;
        if (!js_u64(j, &v)) return -1;
        if (n >= max) { js_fail(j, "array too long"); return -1; }
        out[n++] = v;
    } while (js_eat(j, ','));
    if (!js_eat(j, ']')) { js_fail(j, "expected ']'"); return -1; }
    return n;
}

/* parse the safetensors JSON header: returns number of tensors */
static int parse_st_header(const char *buf, size_t len, st_t **out, const char **err) {
    js_t j = {buf, buf + len, NULL};
    int n = 0, cap = 0;
    st_t *v = NULL;
    if (!js_eat(&j, '{')) { *err = "header is not a JSON object"; return -1; }
    if (!js_eat(&j, '}')) {
        do {
            char *key = js_str(&j);
            if (!key) break;
            if (!js_eat(&j, ':')) { js_fail(&j, "expected ':'"); free(key); break; }
            if (!strcmp(key, "__metadata__")) { js_skip(&j, 0); free(key); continue; }
            if (n == cap) { cap = cap ? 2 * cap : 256; v = realloc(v, (size_t)cap * sizeof *v); if (!v) die("oom"); }
            st_t *t = &v[n++];
            memset(t, 0, sizeof *t);
            t->name = key;
            int have = 0;
            if (!js_eat(&j, '{')) { js_fail(&j, "tensor entry is not an object"); break; }
            if (!js_eat(&j, '}')) {
                do {
                    char *k = js_str(&j);
                    if (!k) break;
                    if (!js_eat(&j, ':')) { js_fail(&j, "expected ':'"); free(k); break; }
                    if (!strcmp(k, "dtype")) {
                        char *d = js_str(&j);
                        if (d) { snprintf(t->dtype, sizeof t->dtype, "%s", d); free(d); have |= 1; }
                    } else if (!strcmp(k, "shape")) {
                        t->ndim = js_u64_array(&j, t->shape, 8);
                        if (t->ndim >= 0) have |= 2;
                    } else if (!strcmp(k, "data_offsets")) {
                        uint64_t o[2];
                        if (js_u64_array(&j, o, 2) == 2) { t->b = o[0]; t->e = o[1]; have |= 4; }
                        else js_fail(&j, "data_offsets must have 2 entries");
                    } else {
                        js_skip(&j, 1);
                    }
                    free(k);
                } while (js_eat(&j, ','));
                if (!js_eat(&j, '}')) js_fail(&j, "expected '}'");
            }
            if (!j.err && have != 7) js_fail(&j, "tensor entry lacks dtype/shape/data_offsets");
        } while (!j.err && js_eat(&j, ','));
        if (!j.err && !js_eat(&j, '}')) js_fail(&j, "expected '}' at end of header");
    }
    if (!j.err) {
        js_ws(&j);
        if (j.p != j.end) js_fail(&j, "trailing data after header");
    }
    if (j.err) {
        *err = j.err;
        for (int i = 0; i < n; i++) free(v[i].name);
        free(v);
        return -1;
    }
    *out = v;
    return n;
}

/* ============================================================ thread pool */

typedef struct {
    const uint8_t *src;
    int src_kind;           /* SRC_*                                     */
    uint64_t src_row_bytes;
    uint8_t *dst;
    uint32_t dst_type;
    uint64_t dst_row_bytes;
    uint64_t ncols, nrows, grain;
    _Atomic uint64_t next;
    _Atomic uint64_t nonfinite;
    _Atomic uint64_t badscale;
    _Atomic int error;
} job_t;

static int g_allow_nonfinite = 0;

static int fp16_nonfinite(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return (h & 0x7c00u) == 0x7c00u;
}

/* blocks of a quantized row whose fp16 super-scale(s) are inf/NaN (input
 * magnitude beyond what the format can represent: output would be garbage) */
static uint64_t count_bad_scales(uint32_t type, const uint8_t *d, uint64_t ncols) {
    uint64_t nb = ncols / rq_type_block_elems(type), bb = rq_type_block_bytes(type), bad = 0;
    for (uint64_t b = 0; b < nb; b++, d += bb) {
        switch (type) {
        case RQ_Q8_0: bad += fp16_nonfinite(d); break;
        case RQ_Q4_K: case RQ_Q5_K: bad += fp16_nonfinite(d) | fp16_nonfinite(d + 2); break;
        case RQ_Q6_K: bad += fp16_nonfinite(d + offsetof(block_q6_K, d)); break;
        default: break;
        }
    }
    return bad;
}

static uint64_t count_nonfinite_f32(const float *x, uint64_t n) {
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        bad += (u & 0x7f800000u) == 0x7f800000u;
    }
    return bad;
}

static uint64_t count_nonfinite_16(const uint16_t *x, uint64_t n, int is_bf16) {
    uint16_t m = is_bf16 ? 0x7f80u : 0x7c00u;
    uint64_t bad = 0;
    for (uint64_t i = 0; i < n; i++) bad += (x[i] & m) == m;
    return bad;
}

static uint64_t count_nonfinite_src(int src, const void *p, uint64_t n) {
    if (src == SRC_BF16) return count_nonfinite_16(p, n, 1);
    if (src == SRC_F16) return count_nonfinite_16(p, n, 0);
    if (src == SRC_F32) return count_nonfinite_f32(p, n);
    return 0;
}

typedef struct {
    pthread_t *th;
    int n;
    pthread_mutex_t mu;
    pthread_cond_t cv_start, cv_done;
    uint64_t gen;
    int active, quit;
    job_t *job;
} pool_t;

static void run_rows(job_t *jb, float **scratch, uint64_t *scap) {
    for (;;) {
        uint64_t r0 = atomic_fetch_add(&jb->next, jb->grain);
        if (r0 >= jb->nrows) break;
        uint64_t r1 = r0 + jb->grain < jb->nrows ? r0 + jb->grain : jb->nrows;
        uint64_t nf = 0, bs = 0;
        for (uint64_t r = r0; r < r1; r++) {
            const uint8_t *s = jb->src + r * jb->src_row_bytes;
            uint8_t *d = jb->dst + r * jb->dst_row_bytes;
            int64_t n = (int64_t)jb->ncols;
            if (jb->dst_type == RQ_F32) {
                float *o = (float *)d;
                if (jb->src_kind == SRC_BF16) nf += (uint64_t)rq_bf16_to_fp32_row((const uint16_t *)s, o, n);
                else if (jb->src_kind == SRC_F16) { rq_fp16_to_fp32_row((const uint16_t *)s, o, n); nf += count_nonfinite_f32(o, (uint64_t)n); }
                else { memcpy(o, s, (size_t)n * 4); nf += count_nonfinite_f32(o, (uint64_t)n); }
                continue;
            }
            if (*scap < jb->ncols) {
                free(*scratch);
                *scratch = aligned_alloc(64, align_up(jb->ncols * 4, 64));
                if (!*scratch) die("oom");
                *scap = jb->ncols;
            }
            float *x = *scratch;
            if (jb->src_kind == SRC_BF16) nf += (uint64_t)rq_bf16_to_fp32_row((const uint16_t *)s, x, n);
            else if (jb->src_kind == SRC_F16) { rq_fp16_to_fp32_row((const uint16_t *)s, x, n); nf += count_nonfinite_f32(x, (uint64_t)n); }
            else { memcpy(x, s, (size_t)n * 4); nf += count_nonfinite_f32(x, (uint64_t)n); }
            if (rq_quantize_row(jb->dst_type, x, d, n)) atomic_store(&jb->error, 1);
            bs += count_bad_scales(jb->dst_type, d, jb->ncols);
        }
        if (nf) atomic_fetch_add(&jb->nonfinite, nf);
        if (bs) atomic_fetch_add(&jb->badscale, bs);
    }
}

static void *worker(void *arg) {
    pool_t *p = arg;
    float *scratch = NULL;
    uint64_t scap = 0, seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->gen == seen && !p->quit) pthread_cond_wait(&p->cv_start, &p->mu);
        if (p->quit) { pthread_mutex_unlock(&p->mu); break; }
        seen = p->gen;
        job_t *jb = p->job;
        pthread_mutex_unlock(&p->mu);
        run_rows(jb, &scratch, &scap);
        pthread_mutex_lock(&p->mu);
        if (--p->active == 0) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
    free(scratch);
    return NULL;
}

static void pool_init(pool_t *p, int n) {
    memset(p, 0, sizeof *p);
    p->n = n;
    p->th = xmalloc(sizeof(pthread_t) * (size_t)n);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (int i = 0; i < n; i++)
        if (pthread_create(&p->th[i], NULL, worker, p)) die("pthread_create failed");
}

static void pool_start(pool_t *p, job_t *jb) {
    pthread_mutex_lock(&p->mu);
    p->job = jb;
    p->active = p->n;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
}

static void pool_wait(pool_t *p) {
    pthread_mutex_lock(&p->mu);
    while (p->active) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

static void pool_free(pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->quit = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n; i++) pthread_join(p->th[i], NULL);
    free(p->th);
}

/* ==================================================================== fill */

static void *big_alloc(size_t n) {
    size_t sz = align_up(n, BIG_ALIGN);
    void *b = aligned_alloc(BIG_ALIGN, sz);
    if (!b) die("oom (%zu bytes)", n);
    madvise(b, sz, MADV_HUGEPAGE);
    return b;
}

/* inf/NaN inputs never occur in a sane checkpoint: they mean a corrupt
 * download (or garbage output). Fatal unless --allow-nonfinite; the tensor is
 * then not marked done, so the shard is kept.                              */
static void check_finite(const mt_t *t, uint64_t nonfinite, uint64_t badscale) {
    if (!nonfinite && !badscale) return;
    fprintf(stderr, "convert: %s: %s: %" PRIu64 " non-finite input values, %" PRIu64
            " blocks with an inf/NaN fp16 scale\n", g_allow_nonfinite ? "WARNING" : "ERROR", t->name, nonfinite,
            badscale);
    if (!g_allow_nonfinite) die("%s: refusing to mark it done (use --allow-nonfinite to override)", t->name);
}

/* convert one tensor and write it at its offset */
static void convert_tensor(pool_t *pool, const mt_t *t, const rq_tensor_t *e, const uint8_t *src, int fd,
                           const char *path, uint8_t **bufs, size_t *bufcap) {
    uint64_t numel = mt_numel(t), inner = mt_inner(t);
    uint64_t in_bytes = t->end - t->begin;
    int raw = (t->type == RQ_I64 && t->src == SRC_I64) || (t->type == RQ_BF16 && t->src == SRC_BF16) ||
              (t->type == RQ_F32 && t->src == SRC_F32);
    if (t->type == RQ_I64 && t->src != SRC_I64) die("%s: I64 output needs I64 input", t->name);
    if (raw) {
        if (in_bytes != e->nbytes) die("%s: size mismatch", t->name);
        check_finite(t, count_nonfinite_src(t->src, src, numel), 0);
        for (uint64_t o = 0; o < in_bytes; o += CHUNK_IN) {
            uint64_t n = in_bytes - o < CHUNK_IN ? in_bytes - o : CHUNK_IN;
            xpwrite(fd, src + o, n, e->offset + o, path);
        }
        return;
    }
    if (t->type == RQ_BF16) {
        /* F32/F16 -> BF16 (not used by the real checkpoint) */
        check_finite(t, count_nonfinite_src(t->src, src, numel), 0);
        uint8_t *b = xmalloc(e->nbytes);
        float *tmp = xmalloc(inner * 4);
        for (uint64_t r = 0; r < numel / inner; r++) {
            const uint8_t *s = src + r * inner * (uint64_t)src_size(t->src);
            if (t->src == SRC_F16) rq_fp16_to_fp32_row((const uint16_t *)s, tmp, (int64_t)inner);
            else memcpy(tmp, s, inner * 4);
            rq_quantize_row(RQ_BF16, tmp, b + r * inner * 2, (int64_t)inner);
        }
        xpwrite(fd, b, e->nbytes, e->offset, path);
        free(tmp);
        free(b);
        return;
    }
    uint64_t ncols = inner, nrows = numel / inner;
    uint64_t srb = ncols * (uint64_t)src_size(t->src);
    uint64_t drb = e->nbytes / nrows;
    if (drb * nrows != e->nbytes) die("%s: bad row size", t->name);
    uint64_t rpc = CHUNK_OUT / drb;
    if (CHUNK_IN / srb < rpc) rpc = CHUNK_IN / srb;
    if (rpc < 1) rpc = 1;
    if (rpc > nrows) rpc = nrows;
    size_t need = (size_t)(rpc * drb);
    for (int k = 0; k < 2; k++) {
        if (bufcap[k] < need) {
            free(bufs[k]);
            bufs[k] = big_alloc(need);
            bufcap[k] = align_up(need, BIG_ALIGN);
        }
    }
    uint64_t grain = 65536 / (srb ? srb : 1);
    if (grain < 1) grain = 1;
    job_t jb[2];
    uint64_t nonfinite = 0, badscale = 0;
    int cur = 0, have_prev = 0;
    uint64_t prev_off = 0, prev_len = 0;
    for (uint64_t r0 = 0; r0 < nrows; r0 += rpc) {
        uint64_t nr = nrows - r0 < rpc ? nrows - r0 : rpc;
        job_t *j = &jb[cur];
        memset(j, 0, sizeof *j);
        j->src = src + r0 * srb;
        j->src_kind = t->src;
        j->src_row_bytes = srb;
        j->dst = bufs[cur];
        j->dst_type = t->type;
        j->dst_row_bytes = drb;
        j->ncols = ncols;
        j->nrows = nr;
        j->grain = grain;
        /* prefetch the input of this round */
        madvise((void *)((uintptr_t)j->src & ~(uintptr_t)4095), nr * srb + 4096, MADV_WILLNEED);
        pool_start(pool, j);
        if (have_prev) xpwrite(fd, bufs[cur ^ 1], prev_len, prev_off, path); /* overlaps with compute */
        pool_wait(pool);
        if (atomic_load(&j->error)) die("%s: quantization failed", t->name);
        nonfinite += atomic_load(&j->nonfinite);
        badscale += atomic_load(&j->badscale);
        have_prev = 1;
        prev_off = e->offset + r0 * drb;
        prev_len = nr * drb;
        cur ^= 1;
    }
    if (have_prev) xpwrite(fd, bufs[cur ^ 1], prev_len, prev_off, path);
    check_finite(t, nonfinite, badscale);
}

typedef struct {
    int fd, dfd;
    char *path, *dpath;
    uint8_t *done;
} outfile_t;

static void open_outputs(const plan_t *P, char **paths, outfile_t *of) {
    for (int k = 0; k < 2; k++) {
        const rqplan_t *p = &P->f[k];
        int st = check_planned(paths[k], p, 1);
        if (st == 1) die("%s does not exist: run 'convert plan' first", paths[k]);
        if (st == -1) die("%s does not match the manifest plan", paths[k]);
        of[k].path = paths[k];
        of[k].dpath = done_path(paths[k]);
        of[k].fd = open(paths[k], O_RDWR);
        if (of[k].fd < 0) die("open %s: %s", paths[k], strerror(errno));
        of[k].dfd = open(of[k].dpath, O_RDWR);
        if (of[k].dfd < 0) die("open %s: %s", of[k].dpath, strerror(errno));
        struct stat s;
        if (fstat(of[k].dfd, &s) || s.st_size != p->n) die("%s has wrong size", of[k].dpath);
        of[k].done = xmalloc((size_t)p->n + 1);
        if (p->n) xpread(of[k].dfd, of[k].done, (size_t)p->n, 0, of[k].dpath);
    }
}

static int cmp_begin(const void *a, const void *b) {
    const mt_t *x = *(const mt_t *const *)a, *y = *(const mt_t *const *)b;
    return x->begin < y->begin ? -1 : x->begin > y->begin;
}

static int cmd_fill(int argc, char **argv) {
    int nthreads = 16;
    char *pos[4];
    int np = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-j") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--allow-nonfinite")) g_allow_nonfinite = 1;
        else if (np < 4) pos[np++] = argv[i];
        else die("fill: too many arguments");
    }
    if (np != 4 || nthreads < 1 || nthreads > 256)
        die("usage: convert fill <manifest> <out_core.rq> <out_ple.rq> <shard.safetensors> [-j N] [--allow-nonfinite]");
    double t0 = now();
    plan_t P = make_plan(pos[0]);
    outfile_t of[2];
    open_outputs(&P, &pos[1], of);

    /* --- shard header */
    const char *shard = pos[3];
    const char *base = strrchr(shard, '/');
    base = base ? base + 1 : shard;
    int sfd = open(shard, O_RDONLY);
    if (sfd < 0) die("open %s: %s", shard, strerror(errno));
    struct stat sst;
    if (fstat(sfd, &sst)) die("stat %s", shard);
    uint64_t fsize = (uint64_t)sst.st_size;
    uint8_t lenb[8];
    if (fsize < 8) die("%s: too small", shard);
    xpread(sfd, lenb, 8, 0, shard);
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; i--) hlen = hlen << 8 | lenb[i];
    if (hlen > 100 * MiB || 8 + hlen > fsize) die("%s: bad header length %" PRIu64, shard, hlen);
    char *hbuf = xmalloc(hlen + 1);
    xpread(sfd, hbuf, hlen, 8, shard);
    hbuf[hlen] = 0;
    st_t *st = NULL;
    const char *err = NULL;
    int nst = parse_st_header(hbuf, hlen, &st, &err);
    if (nst < 0) die("%s: bad JSON header: %s", shard, err);
    free(hbuf);
    uint64_t data0 = 8 + hlen;

    /* --- tensors of this shard per the manifest, verified against the header */
    mt_t **todo = xmalloc(sizeof(mt_t *) * (size_t)(P.m.n + 1));
    int ntodo = 0, nmine = 0;
    for (int i = 0; i < P.m.n; i++) {
        mt_t *t = &P.m.t[i];
        if (strcmp(t->shard, base)) continue;
        nmine++;
        st_t *h = NULL;
        for (int k = 0; k < nst; k++)
            if (!strcmp(st[k].name, t->name)) { h = &st[k]; break; }
        if (!h) die("%s: tensor %s (from manifest) not in shard header", shard, t->name);
        int ok = !strcmp(h->dtype, t->dtype) && h->ndim == (int)t->ndim && h->b == t->begin && h->e == t->end;
        for (uint32_t d = 0; ok && d < t->ndim; d++) ok = h->shape[d] == t->shape[d];
        if (!ok) die("%s: tensor %s: dtype/shape/offsets differ from manifest", shard, t->name);
        if (data0 + t->end > fsize) die("%s: tensor %s extends past end of file (truncated download?)", shard, t->name);
        if (t->skip) continue;
        todo[ntodo++] = t;
    }
    if (nmine == 0) fprintf(stderr, "convert: warning: manifest lists no tensors in shard %s\n", base);
    /* a safetensors file is exactly 8 + header + data (the reference loader
     * rejects anything else): a size mismatch means a bad/spliced download */
    uint64_t maxend = 0;
    for (int k = 0; k < nst; k++) {
        if (st[k].e < st[k].b) die("%s: tensor %s has data_offsets end < begin", shard, st[k].name);
        if (st[k].e > maxend) maxend = st[k].e;
    }
    if (data0 + maxend > fsize)
        die("%s: data extends past end of file by %" PRIu64 " bytes (truncated download?)", shard, data0 + maxend - fsize);
    if (data0 + maxend < fsize)
        die("%s: %" PRIu64 " trailing bytes after the data section (corrupt download?)", shard, fsize - data0 - maxend);
    qsort(todo, (size_t)ntodo, sizeof *todo, cmp_begin);

    int nleft = 0;
    for (int i = 0; i < ntodo; i++) nleft += !of[todo[i]->file].done[todo[i]->idx];
    printf("%s: %d tensors (%d already done, %d to convert)\n", base, ntodo, ntodo - nleft, nleft);
    if (nleft == 0) return 0;

    const uint8_t *map = mmap(NULL, fsize, PROT_READ, MAP_SHARED, sfd, 0);
    if (map == MAP_FAILED) die("mmap %s: %s", shard, strerror(errno));
    madvise((void *)map, fsize, MADV_SEQUENTIAL);

    pool_t pool;
    pool_init(&pool, nthreads);
    uint8_t *bufs[2] = {NULL, NULL};
    size_t bufcap[2] = {0, 0};
    uint64_t tot_in = 0, tot_out = 0;
    double tconv = 0;
    for (int i = 0; i < ntodo; i++) {
        mt_t *t = todo[i];
        outfile_t *o = &of[t->file];
        if (o->done[t->idx]) continue;
        const rq_tensor_t *e = &P.f[t->file].tab[t->idx];
        double ts = now();
        convert_tensor(&pool, t, e, map + data0 + t->begin, o->fd, o->path, bufs, bufcap);
        if (fdatasync(o->fd)) die("fdatasync %s: %s", o->path, strerror(errno));
        posix_fadvise(o->fd, (off_t)e->offset, (off_t)e->nbytes, POSIX_FADV_DONTNEED);
        posix_fadvise(sfd, (off_t)(data0 + t->begin), (off_t)(t->end - t->begin), POSIX_FADV_DONTNEED);
        uint8_t one = 1;
        xpwrite(o->dfd, &one, 1, (uint64_t)t->idx, o->dpath);
        if (fdatasync(o->dfd)) die("fdatasync %s: %s", o->dpath, strerror(errno));
        o->done[t->idx] = 1;
        double dt = now() - ts;
        uint64_t ib = t->end - t->begin;
        tot_in += ib;
        tot_out += e->nbytes;
        tconv += dt;
        char shp[96];
        int l = 0;
        shp[0] = 0;
        for (uint32_t d = 0; d < t->ndim; d++)
            l += snprintf(shp + l, sizeof shp - (size_t)l, "%s%" PRIu64, d ? "x" : "", t->shape[d]);
        printf("  [%s %4d] %-4s %-18s %9.2f MB -> %9.2f MB %7.2f s %8.1f MB/s  %s\n", t->file ? "ple " : "core",
               t->idx, rq_type_name(t->type), shp, ib / 1e6, e->nbytes / 1e6, dt, dt > 0 ? ib / 1e6 / dt : 0.0,
               t->name);
        fflush(stdout);
    }
    pool_free(&pool);
    free(bufs[0]);
    free(bufs[1]);
    munmap((void *)map, fsize);
    close(sfd);
    for (int k = 0; k < 2; k++) {
        if (fsync(of[k].fd)) die("fsync %s", of[k].path);
        close(of[k].fd);
        close(of[k].dfd);
    }
    double tt = now() - t0;
    printf("%s: converted %.2f GB -> %.2f GB in %.1f s (%.1f MB/s of input; wall %.1f s)\n", base, tot_in / 1e9,
           tot_out / 1e9, tconv, tconv > 0 ? tot_in / 1e6 / tconv : 0.0, tt);
    return 0;
}

/* exit 0 iff every (non-skipped) manifest tensor of shard <name> is done */
static int cmd_check(int argc, char **argv) {
    if (argc != 4) die("usage: convert check <manifest> <out_core.rq> <out_ple.rq> <shard name>");
    plan_t P = make_plan(argv[0]);
    outfile_t of[2];
    open_outputs(&P, &argv[1], of);
    const char *base = strrchr(argv[3], '/');
    base = base ? base + 1 : argv[3];
    int n = 0, missing = 0;
    for (int i = 0; i < P.m.n; i++) {
        const mt_t *t = &P.m.t[i];
        if (t->skip || strcmp(t->shard, base)) continue;
        n++;
        if (of[t->file].done[t->idx] != 1) {
            missing++;
            printf("  missing %s\n", t->name);
        }
    }
    for (int k = 0; k < 2; k++) { close(of[k].fd); close(of[k].dfd); }
    printf("%s: %d tensors, %d missing\n", base, n, missing);
    return missing ? 2 : 0;
}

/* ============================================================ status/info */

typedef struct {
    rq_header_t hdr;
    rq_tensor_t *tab;
    uint8_t *done;    /* NULL if no .done file */
} rqfile_t;

static int read_rq(const char *path, rqfile_t *r, int need_done) {
    memset(r, 0, sizeof *r);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "convert: open %s: %s\n", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) || (uint64_t)st.st_size < sizeof(rq_header_t)) { fprintf(stderr, "convert: %s: too small\n", path); close(fd); return -1; }
    xpread(fd, &r->hdr, sizeof r->hdr, 0, path);
    if (r->hdr.magic != RQ_MAGIC) { fprintf(stderr, "convert: %s: bad magic\n", path); close(fd); return -1; }
    if (r->hdr.version != RQ_VERSION) { fprintf(stderr, "convert: %s: unsupported version %u\n", path, r->hdr.version); close(fd); return -1; }
    uint64_t tb = (uint64_t)r->hdr.n_tensors * sizeof(rq_tensor_t);
    if (sizeof(rq_header_t) + tb > (uint64_t)st.st_size) { fprintf(stderr, "convert: %s: truncated table\n", path); close(fd); return -1; }
    if ((uint64_t)st.st_size != r->hdr.file_size)
        fprintf(stderr, "convert: warning: %s: size %lld != header file_size %" PRIu64 "\n", path, (long long)st.st_size, r->hdr.file_size);
    r->tab = xmalloc(tb + 1);
    if (tb) xpread(fd, r->tab, tb, sizeof r->hdr, path);
    close(fd);
    char *dp = done_path(path);
    int dfd = open(dp, O_RDONLY);
    if (dfd >= 0) {
        struct stat ds;
        if (!fstat(dfd, &ds) && ds.st_size == r->hdr.n_tensors) {
            r->done = xmalloc(r->hdr.n_tensors + 1);
            if (r->hdr.n_tensors) xpread(dfd, r->done, r->hdr.n_tensors, 0, dp);
        } else {
            fprintf(stderr, "convert: %s has wrong size\n", dp);
        }
        close(dfd);
    }
    if (need_done && !r->done) { fprintf(stderr, "convert: missing/invalid %s\n", dp); free(dp); return -1; }
    free(dp);
    return 0;
}

static int cmd_status(int argc, char **argv) {
    if (argc != 2) die("usage: convert status <out_core.rq> <out_ple.rq>");
    int all = 1;
    for (int k = 0; k < 2; k++) {
        rqfile_t r;
        if (read_rq(argv[k], &r, 1)) return 1;
        uint32_t nd = 0;
        uint64_t bd = 0, bt = 0;
        for (uint32_t i = 0; i < r.hdr.n_tensors; i++) {
            nd += r.done[i] == 1;
            bt += r.tab[i].nbytes;
            if (r.done[i] == 1) bd += r.tab[i].nbytes;
        }
        printf("%s: %u/%u tensors done, %u missing (%.2f/%.2f GiB)\n", argv[k], nd, r.hdr.n_tensors,
               r.hdr.n_tensors - nd, bd / (double)(1 << 30), bt / (double)(1 << 30));
        for (uint32_t i = 0; i < r.hdr.n_tensors; i++)
            if (r.done[i] != 1) printf("  missing [%u] %s\n", i, r.tab[i].name);
        if (nd != r.hdr.n_tensors) all = 0;
    }
    printf(all ? "status: COMPLETE\n" : "status: INCOMPLETE\n");
    return all ? 0 : 2;
}

static int cmd_info(int argc, char **argv) {
    if (argc != 1) die("usage: convert info <file.rq>");
    rqfile_t r;
    if (read_rq(argv[0], &r, 0)) return 1;
    printf("file %s\n", argv[0]);
    printf("magic 0x%08x version %u n_tensors %u data_start %" PRIu64 " file_size %" PRIu64
           " header_size %zu entry_size %zu\n",
           r.hdr.magic, r.hdr.version, r.hdr.n_tensors, r.hdr.data_start, r.hdr.file_size, sizeof(rq_header_t),
           sizeof(rq_tensor_t));
    printf("%5s %-5s %-24s %14s %14s %4s  %s\n", "idx", "type", "shape", "offset", "nbytes", "done", "name");
    uint64_t by[32] = {0};
    int cnt[32] = {0};
    for (uint32_t i = 0; i < r.hdr.n_tensors; i++) {
        rq_tensor_t *t = &r.tab[i];
        char shp[96];
        int l = 0;
        shp[0] = 0;
        for (uint32_t d = 0; d < t->ndim && d < 4; d++)
            l += snprintf(shp + l, sizeof shp - (size_t)l, "%s%" PRIu64, d ? "," : "", t->shape[d]);
        char nm[RQ_NAME_MAX + 1];
        memcpy(nm, t->name, RQ_NAME_MAX);
        nm[RQ_NAME_MAX] = 0;
        printf("%5u %-5s %-24s %14" PRIu64 " %14" PRIu64 " %4s  %s\n", i, rq_type_name(t->type), shp, t->offset,
               t->nbytes, r.done ? (r.done[i] == 1 ? "yes" : "no") : "-", nm);
        by[t->type & 31] += t->nbytes;
        cnt[t->type & 31]++;
    }
    printf("totals:");
    for (int ty = 0; ty < 32; ty++)
        if (cnt[ty]) printf(" %s:%d(%.3f GiB)", rq_type_name((uint32_t)ty), cnt[ty], by[ty] / (double)(1 << 30));
    printf("\n");
    return 0;
}

int main(int argc, char **argv) {
    if (sizeof(rq_header_t) != 128) die("rq_header_t must be 128 bytes");
    if (argc < 2) {
        fprintf(stderr,
                "usage:\n"
                "  convert plan   <manifest> <out_core.rq> <out_ple.rq> [--sparse]\n"
                "  convert fill   <manifest> <out_core.rq> <out_ple.rq> <shard.safetensors> [-j N] [--allow-nonfinite]\n"
                "  convert check  <manifest> <out_core.rq> <out_ple.rq> <shard name>\n"
                "  convert status <out_core.rq> <out_ple.rq>\n"
                "  convert info   <file.rq>\n");
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!strcmp(argv[1], "plan")) return cmd_plan(argc - 2, argv + 2);
    if (!strcmp(argv[1], "fill")) return cmd_fill(argc - 2, argv + 2);
    if (!strcmp(argv[1], "check")) return cmd_check(argc - 2, argv + 2);
    if (!strcmp(argv[1], "status")) return cmd_status(argc - 2, argv + 2);
    if (!strcmp(argv[1], "info")) return cmd_info(argc - 2, argv + 2);
    die("unknown command %s", argv[1]);
    return 1;
}
