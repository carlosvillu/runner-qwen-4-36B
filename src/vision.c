/*
 * vision.c — image preprocessing and the host driver of the Qwen4 vision tower (see vision.h).
 */
#define _GNU_SOURCE
#include "vision.h"
#include "gpu/vision.cuh"
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#include "third_party/stb_image.h"
#pragma GCC diagnostic pop

double qw_vis_t[2];
static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ================================================================ preprocessing */
void qw_image_smart_resize(int h, int w, int min_pixels, int max_pixels, int *rh, int *rw) {
    const int f = 32;
    /* python round() = round half to even */
    int hb = (int)nearbyint((double)h / f) * f, wb = (int)nearbyint((double)w / f) * f;
    if ((double)hb * wb > max_pixels) {
        const double beta = sqrt((double)h * w / max_pixels);
        hb = (int)floor(h / beta / f) * f; if (hb < f) hb = f;
        wb = (int)floor(w / beta / f) * f; if (wb < f) wb = f;
    } else if ((double)hb * wb < min_pixels) {
        const double beta = sqrt((double)min_pixels / ((double)h * w));
        hb = (int)ceil(h * beta / f) * f;
        wb = (int)ceil(w * beta / f) * f;
    }
    if (hb < f) hb = f;
    if (wb < f) wb = f;
    *rh = hb; *rw = wb;
}

/* PIL-compatible antialiased bicubic (a = -0.5) resampling of uint8 RGB, fixed point like
 * ImagingResample (torchvision's uint8 antialias path reproduces it): horizontal pass, then vertical. */
#define PREC 22
static double bicubic(double x) {
    const double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
typedef struct { int *xmin, *xn, ksize; int32_t *k; } coeffs;
static void make_coeffs(int in, int out, coeffs *c) {
    const double scale = (double)in / out, fs = scale < 1 ? 1 : scale, support = 2.0 * fs;
    c->ksize = (int)ceil(support) * 2 + 1;
    c->xmin = malloc(sizeof(int) * out); c->xn = malloc(sizeof(int) * out);
    c->k = calloc((size_t)out * c->ksize, sizeof(int32_t));
    double *kk = malloc(sizeof(double) * c->ksize);
    for (int xx = 0; xx < out; xx++) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
        int xmin = (int)(center - support + 0.5); if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5); if (xmax > in) xmax = in;
        xmax -= xmin;
        double ww = 0;
        for (int x = 0; x < xmax; x++) { kk[x] = bicubic((x + xmin - center + 0.5) * ss); ww += kk[x]; }
        for (int x = 0; x < xmax; x++) {
            const double v = ww != 0 ? kk[x] / ww : 0;
            c->k[(size_t)xx * c->ksize + x] = (int32_t)(v < 0 ? v * (1 << PREC) - 0.5 : v * (1 << PREC) + 0.5);
        }
        c->xmin[xx] = xmin; c->xn[xx] = xmax;
    }
    free(kk);
}
static void free_coeffs(coeffs *c) { free(c->xmin); free(c->xn); free(c->k); }
static inline uint8_t clip8(int64_t v) { v >>= PREC; return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

static uint8_t *resize_rgb(const uint8_t *src, int w, int h, int ow, int oh) {
    uint8_t *tmp = (uint8_t *)src;
    int tw = w;
    if (ow != w) {
        coeffs c; make_coeffs(w, ow, &c);
        tmp = malloc((size_t)ow * h * 3);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < ow; x++) {
                const int32_t *k = c.k + (size_t)x * c.ksize;
                int64_t s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
                for (int i = 0; i < c.xn[x]; i++) {
                    const uint8_t *p = src + ((size_t)y * w + c.xmin[x] + i) * 3;
                    s0 += (int64_t)p[0] * k[i]; s1 += (int64_t)p[1] * k[i]; s2 += (int64_t)p[2] * k[i];
                }
                uint8_t *o = tmp + ((size_t)y * ow + x) * 3;
                o[0] = clip8(s0); o[1] = clip8(s1); o[2] = clip8(s2);
            }
        free_coeffs(&c);
        tw = ow;
    }
    if (oh == h) {
        if (tmp == src) { uint8_t *o = malloc((size_t)w * h * 3); memcpy(o, src, (size_t)w * h * 3); return o; }
        return tmp;
    }
    coeffs c; make_coeffs(h, oh, &c);
    uint8_t *out = malloc((size_t)tw * oh * 3);
    for (int y = 0; y < oh; y++) {
        const int32_t *k = c.k + (size_t)y * c.ksize;
        for (int x = 0; x < tw; x++) {
            int64_t s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < c.xn[y]; i++) {
                const uint8_t *p = tmp + ((size_t)(c.xmin[y] + i) * tw + x) * 3;
                s0 += (int64_t)p[0] * k[i]; s1 += (int64_t)p[1] * k[i]; s2 += (int64_t)p[2] * k[i];
            }
            uint8_t *o = out + ((size_t)y * tw + x) * 3;
            o[0] = clip8(s0); o[1] = clip8(s1); o[2] = clip8(s2);
        }
    }
    free_coeffs(&c);
    if (tmp != src) free(tmp);
    return out;
}

int qw_image_load(const uint8_t *data, size_t len, int max_pixels, qw_image *img, char *err, size_t errlen) {
    memset(img, 0, sizeof *img);
    if (len > (size_t)INT32_MAX) { snprintf(err, errlen, "image too large"); return -1; }
    int w, h, ch;
    uint8_t *rgb = stbi_load_from_memory(data, (int)len, &w, &h, &ch, 3);
    if (!rgb) { snprintf(err, errlen, "cannot decode image: %s", stbi_failure_reason()); return -1; }
    if ((w > h ? (double)w / h : (double)h / w) > 200) {
        stbi_image_free(rgb); snprintf(err, errlen, "image aspect ratio over 200"); return -1;
    }
    int rh, rw;
    qw_image_smart_resize(h, w, QW_VIS_MIN_PIXELS, max_pixels, &rh, &rw);
    uint8_t *rs = resize_rgb(rgb, w, h, rw, rh);
    stbi_image_free(rgb);
    img->gh = rh / 16; img->gw = rw / 16;
    img->n_patches = img->gh * img->gw;
    img->n_tokens = img->n_patches / 4;
    img->pixels = malloc(sizeof(float) * (size_t)img->n_patches * QW_VIS_PATCH_IN);
    if (!img->pixels) { free(rs); snprintf(err, errlen, "out of memory"); return -1; }
    /* rescale (x * 1/255) then normalize ((x - 0.5) / 0.5), as the processor does in fp32 */
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = ((float)i * (float)(1.0 / 255.0) - 0.5f) / 0.5f;
    const int bw = img->gw / 2;
    for (int k = 0; k < img->n_patches; k++) {
        const int blk = k >> 2, ih = (k >> 1) & 1, iw = k & 1;
        const int row = (blk / bw) * 2 + ih, col = (blk % bw) * 2 + iw;
        float *dst = img->pixels + (size_t)k * QW_VIS_PATCH_IN;
        for (int c = 0; c < 3; c++)
            for (int py = 0; py < 16; py++)
                for (int px = 0; px < 16; px++)
                    dst[c * 256 + py * 16 + px] = lut[rs[(((size_t)(row * 16 + py)) * rw + col * 16 + px) * 3 + c]];
    }
    free(rs);
    uint64_t hv = 1469598103934665603ull;
    for (size_t i = 0; i < len; i++) { hv ^= data[i]; hv *= 1099511628211ull; }
    img->hash = hv;
    return 0;
}

int qw_image_probe(const uint8_t *data, size_t len, int max_pixels, int *gh, int *gw) {
    int w, h, c;
    if (len > (size_t)INT32_MAX || !stbi_info_from_memory(data, (int)len, &w, &h, &c)) return -1;
    if (w <= 0 || h <= 0 || (w > h ? (double)w / h : (double)h / w) > 200) return -1;
    int rh, rw;
    qw_image_smart_resize(h, w, QW_VIS_MIN_PIXELS, max_pixels, &rh, &rw);
    *gh = rh / 16; *gw = rw / 16;
    return 0;
}

void qw_image_free(qw_image *img) {
    free(img->pixels);
    img->pixels = NULL;
}

/* ================================================================ weights */
#define N_BLK 27
#define N_UNITS (N_BLK + 3)          /* stem, 27 blocks, merger norm+fc1, merger fc2 */
#define MAX_PIECES 12
typedef struct { const void *src; size_t bytes; size_t off; } piece;
typedef struct { int n; piece p[MAX_PIECES]; size_t bytes; } unit;

struct qw_vision {
    int fd; uint8_t *base; size_t size; size_t data0;
    const char *hdr; size_t hdr_len;
    float *stem_w;                    /* host fp32 [1152][768] folded patch weights, then fp32 bias [1152] */
    unit u[N_UNITS];
    size_t unit_max;
    uint8_t *stage[2];                /* pinned staging */
    cudaStream_t cs;                  /* copy stream */
    cudaEvent_t ev_h2d[2], ev_comp[2];
    int verbose;
};

/* finds "name":{... "data_offsets":[a,b] ...} in the safetensors JSON header */
static const void *st_tensor(qw_vision *v, const char *name, size_t expect_bytes) {
    char key[256];
    snprintf(key, sizeof key, "\"model.visual.%s\"", name);
    const char *p = memmem(v->hdr, v->hdr_len, key, strlen(key));
    if (!p) { fprintf(stderr, "vision: tensor %s missing\n", name); return NULL; }
    const char *e = memchr(p, '}', v->hdr + v->hdr_len - p);
    const char *d = e ? memmem(p, e - p, "\"data_offsets\"", 14) : NULL;
    if (!d || !strstr(p, "\"BF16\"") || strstr(p, "\"BF16\"") > e) { fprintf(stderr, "vision: tensor %s malformed\n", name); return NULL; }
    unsigned long long a, b;
    if (sscanf(d, "\"data_offsets\":[%llu,%llu]", &a, &b) != 2 && sscanf(d, "\"data_offsets\": [%llu, %llu]", &a, &b) != 2) {
        fprintf(stderr, "vision: tensor %s offsets\n", name); return NULL;
    }
    if (b - a != expect_bytes || v->data0 + b > v->size) {
        fprintf(stderr, "vision: tensor %s has %llu bytes, expected %zu\n", name, b - a, expect_bytes); return NULL;
    }
    return v->base + v->data0 + a;
}
static float bf16f(uint16_t x) { uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); return f; }

static int add_piece(qw_vision *v, unit *u, const char *name, size_t bytes) {
    const void *s = st_tensor(v, name, bytes);
    if (!s) return -1;
    u->bytes = (u->bytes + 255) & ~(size_t)255;
    u->p[u->n++] = (piece){s, bytes, u->bytes};
    u->bytes += bytes;
    return 0;
}

qw_vision *qw_vis_open(const char *path, int verbose) {
    qw_vision *v = calloc(1, sizeof *v);
    v->verbose = verbose;
    v->fd = open(path, O_RDONLY);
    struct stat sb;
    if (v->fd < 0 || fstat(v->fd, &sb)) { if (verbose) fprintf(stderr, "vision: %s not found (images disabled)\n", path); free(v); return NULL; }
    v->size = sb.st_size;
    v->base = mmap(NULL, v->size, PROT_READ, MAP_SHARED, v->fd, 0);
    if (v->base == MAP_FAILED || v->size < 8) goto fail;
    uint64_t hl; memcpy(&hl, v->base, 8);
    if (hl + 8 > v->size) goto fail;
    v->hdr = (const char *)v->base + 8; v->hdr_len = hl; v->data0 = 8 + hl;
    const size_t D = 1152, FF = 4304, M4 = 4608;
    /* stem: folded fp32 patch weights + fp32 bias (host), position table (bf16) */
    const uint16_t *pw = st_tensor(v, "patch_embed.proj.weight", D * 3 * 2 * 256 * 2);
    const uint16_t *pb = st_tensor(v, "patch_embed.proj.bias", D * 2);
    if (!pw || !pb) goto fail;
    v->stem_w = malloc(sizeof(float) * (D * 768 + D));
    for (size_t o = 0; o < D; o++) {
        for (int c = 0; c < 3; c++)
            for (int p = 0; p < 256; p++) {
                const size_t i0 = ((o * 3 + c) * 2 + 0) * 256 + p, i1 = ((o * 3 + c) * 2 + 1) * 256 + p;
                v->stem_w[o * 768 + c * 256 + p] = bf16f(pw[i0]) + bf16f(pw[i1]);
            }
        v->stem_w[D * 768 + o] = bf16f(pb[o]);
    }
    unit *u = &v->u[0];
    u->p[u->n++] = (piece){v->stem_w, sizeof(float) * (D * 768 + D), 0};
    u->bytes = sizeof(float) * (D * 768 + D);
    if (add_piece(v, u, "pos_embed.weight", 2304 * D * 2)) goto fail;
    for (int b = 0; b < N_BLK; b++) {
        u = &v->u[1 + b];
        char n[128];
#define P(suf, bytes) do { snprintf(n, sizeof n, "blocks.%d.%s", b, suf); if (add_piece(v, u, n, bytes)) goto fail; } while (0)
        P("norm1.weight", D * 2); P("norm1.bias", D * 2);
        P("attn.qkv.weight", 3 * D * D * 2); P("attn.qkv.bias", 3 * D * 2);
        P("attn.proj.weight", D * D * 2); P("attn.proj.bias", D * 2);
        P("norm2.weight", D * 2); P("norm2.bias", D * 2);
        P("mlp.linear_fc1.weight", FF * D * 2); P("mlp.linear_fc1.bias", FF * 2);
        P("mlp.linear_fc2.weight", D * FF * 2); P("mlp.linear_fc2.bias", D * 2);
#undef P
    }
    u = &v->u[N_BLK + 1];
    if (add_piece(v, u, "merger.norm.weight", D * 2) || add_piece(v, u, "merger.norm.bias", D * 2) ||
        add_piece(v, u, "merger.linear_fc1.weight", M4 * M4 * 2) || add_piece(v, u, "merger.linear_fc1.bias", M4 * 2))
        goto fail;
    u = &v->u[N_BLK + 2];
    if (add_piece(v, u, "merger.linear_fc2.weight", 2048 * M4 * 2) || add_piece(v, u, "merger.linear_fc2.bias", 2048 * 2))
        goto fail;
    for (int i = 0; i < N_UNITS; i++) if (v->u[i].bytes > v->unit_max) v->unit_max = v->u[i].bytes;
    v->unit_max = (v->unit_max + 255) & ~(size_t)255;
    for (int i = 0; i < 2; i++) {
        if (cudaMallocHost((void **)&v->stage[i], v->unit_max) != cudaSuccess) goto fail;
        cudaEventCreateWithFlags(&v->ev_h2d[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&v->ev_comp[i], cudaEventDisableTiming);
    }
    cudaStreamCreateWithFlags(&v->cs, cudaStreamNonBlocking);
    if (verbose) fprintf(stderr, "vision: %s mapped (%.0f MB, stream unit %.1f MB)\n", path, v->size / 1e6, v->unit_max / 1e6);
    return v;
fail:
    fprintf(stderr, "vision: cannot use %s (images disabled)\n", path);
    if (v->base && v->base != MAP_FAILED) munmap(v->base, v->size);
    if (v->fd >= 0) close(v->fd);
    free(v->stem_w);
    free(v);
    return NULL;
}

size_t qw_vis_unit_bytes(const qw_vision *v) { return v->unit_max; }

int qw_vis_max_patches(const qw_vis_scratch *sc) {
    size_t n = sc->x_bytes / (4 * 1152);
    size_t m;
    if ((m = sc->ln_bytes / (2 * 1152)) < n) n = m;
    if ((m = sc->q_bytes / (2 * 1152)) < n) n = m;
    if ((m = sc->k_bytes / (2 * 1152)) < n) n = m;
    if ((m = sc->v_bytes / (2 * 1152)) < n) n = m;
    if ((m = sc->small_bytes / 40) < n) n = m;
    if (sc->v_bytes < (size_t)256 * 4304 * 2) n = 0;      /* MLP chunks of >= 256 rows */
    return (int)(n & ~(size_t)3);
}

/* copies unit i into staging buffer b and queues its upload into sc->w[b] */
static void stage_unit(qw_vision *v, const qw_vis_scratch *sc, int i, int first_use[2], double *t_wait) {
    const int b = i & 1;
    double t0 = now_s();
    if (!first_use[b]) cudaEventSynchronize(v->ev_h2d[b]);
    *t_wait += now_s() - t0;
    const unit *u = &v->u[i];
    for (int k = 0; k < u->n; k++) memcpy(v->stage[b] + u->p[k].off, u->p[k].src, u->p[k].bytes);
    if (!first_use[b]) cudaStreamWaitEvent(v->cs, v->ev_comp[b], 0);
    cudaMemcpyAsync(sc->w[b], v->stage[b], u->bytes, cudaMemcpyHostToDevice, v->cs);
    cudaEventRecord(v->ev_h2d[b], v->cs);
    first_use[b] = 0;
}
#define UP(i, k) ((const void *)((const uint8_t *)sc->w[(i) & 1] + v->u[i].p[k].off))

int qw_vis_encode(qw_vision *v, const qw_vis_scratch *sc, const qw_image *img, float *out_host, cudaStream_t st) {
    const int N = img->n_patches, gh = img->gh, gw = img->gw;
    if (N > qw_vis_max_patches(sc) || sc->w_bytes < v->unit_max || (gh & 1) || (gw & 1)) return -1;
    const double t0 = now_s();
    double t_wait = 0;
    /* host tables: rotary positions (h, w) and bilinear (align_corners) taps into the 48x48 position table */
    int32_t *tab = malloc((size_t)N * 40);
    int32_t *pos = tab, *idx = tab + 2 * N;
    float *wt = (float *)(tab + 6 * N);
    const int bw = gw / 2, side = 48;
    for (int k = 0; k < N; k++) {
        const int blk = k >> 2, ih = (k >> 1) & 1, iw = k & 1;
        const int row = (blk / bw) * 2 + ih, col = (blk % bw) * 2 + iw;
        pos[2 * k] = row; pos[2 * k + 1] = col;
        const float sr = (float)row * (float)(side - 1) / (float)(gh > 1 ? gh - 1 : 1);
        const float sc_ = (float)col * (float)(side - 1) / (float)(gw > 1 ? gw - 1 : 1);
        const float fr = floorf(sr), fc = floorf(sc_);
        int hr[2], wc[2]; float whr[2], wwc[2];
        for (int o = 0; o < 2; o++) {
            int t = (int)fr + o; hr[o] = t < 0 ? 0 : t > side - 1 ? side - 1 : t;
            float d = fabsf(sr - fr - o); whr[o] = 1 - d < 0 ? 0 : 1 - d;
            t = (int)fc + o; wc[o] = t < 0 ? 0 : t > side - 1 ? side - 1 : t;
            d = fabsf(sc_ - fc - o); wwc[o] = 1 - d < 0 ? 0 : 1 - d;
        }
        for (int a = 0; a < 2; a++)
            for (int b2 = 0; b2 < 2; b2++) {
                idx[4 * k + 2 * a + b2] = hr[a] * side + wc[b2];
                wt[4 * k + 2 * a + b2] = whr[a] * wwc[b2];
            }
    }
    int32_t *d_pos = sc->small, *d_idx = d_pos + 2 * N;
    float *d_wt = (float *)(d_pos + 6 * N);
    float *x = sc->x;
    uint16_t *ln = sc->ln, *q = sc->q, *k = sc->k, *vv = sc->v;
    int rc = 0;
#define CKV(e) do { if ((e) != 0) { rc = -1; goto out; } } while (0)
    CKV(cudaMemcpyAsync(sc->small, tab, (size_t)N * 40, cudaMemcpyHostToDevice, st));
    CKV(cudaMemcpyAsync(vv, img->pixels, sizeof(float) * (size_t)N * 768, cudaMemcpyHostToDevice, st));
    int first[2] = {1, 1};
    stage_unit(v, sc, 0, first, &t_wait);
    stage_unit(v, sc, 1, first, &t_wait);
    /* stem */
    CKV(cudaStreamWaitEvent(st, v->ev_h2d[0], 0));
    {
        const float *W = UP(0, 0);
        CKV(qw_vis_patch_embed(N, (const float *)vv, W, W + 1152 * 768, x, st));
        CKV(qw_vis_pos_add(N, d_idx, d_wt, UP(0, 1), x, st));
    }
    CKV(cudaEventRecord(v->ev_comp[0], st));
    if (getenv("QW_VIS_STOP") && atoi(getenv("QW_VIS_STOP")) == 0) {
        CKV(cudaMemcpyAsync(out_host, x, sizeof(float) * (size_t)N * 1152, cudaMemcpyDeviceToHost, st));
        CKV(cudaStreamSynchronize(st)); CKV(cudaStreamSynchronize(v->cs));
        goto out;
    }
    const int chunk = (int)((sc->v_bytes / (4304 * 2)) & ~(size_t)63);
    for (int i = 1; i < N_UNITS; i++) {
        if (i + 1 < N_UNITS) stage_unit(v, sc, i + 1, first, &t_wait);
        const int b = i & 1;
        CKV(cudaStreamWaitEvent(st, v->ev_h2d[b], 0));
        if (i <= N_BLK) {
            const uint16_t *n1w = UP(i, 0), *n1b = UP(i, 1), *qkvw = UP(i, 2), *qkvb = UP(i, 3);
            const uint16_t *pw = UP(i, 4), *pb = UP(i, 5), *n2w = UP(i, 6), *n2b = UP(i, 7);
            const uint16_t *f1w = UP(i, 8), *f1b = UP(i, 9), *f2w = UP(i, 10), *f2b = UP(i, 11);
            const size_t DD = (size_t)1152 * 1152;
            CKV(qw_vis_layernorm(N, x, n1w, n1b, ln, st));
            CKV(qw_vis_gemm(N, 1152, 1152, ln, qkvw, qkvb, QW_VIS_ACT_NONE, QW_VIS_EPI_BF16, NULL, q, st));
            CKV(qw_vis_gemm(N, 1152, 1152, ln, qkvw + DD, qkvb + 1152, QW_VIS_ACT_NONE, QW_VIS_EPI_BF16, NULL, k, st));
            CKV(qw_vis_gemm(N, 1152, 1152, ln, qkvw + 2 * DD, qkvb + 2304, QW_VIS_ACT_NONE, QW_VIS_EPI_BF16, NULL, vv, st));
            CKV(qw_vis_rope(N, q, k, d_pos, st));
            CKV(qw_vis_attention(N, q, k, vv, ln, st));
            CKV(qw_vis_gemm(N, 1152, 1152, ln, pw, pb, QW_VIS_ACT_NONE, QW_VIS_EPI_RESID, x, NULL, st));
            CKV(qw_vis_layernorm(N, x, n2w, n2b, ln, st));
            for (int r0 = 0; r0 < N; r0 += chunk) {
                const int R = N - r0 < chunk ? N - r0 : chunk;
                CKV(qw_vis_gemm(R, 4304, 1152, ln + (size_t)r0 * 1152, f1w, f1b, QW_VIS_ACT_GELU_TANH, QW_VIS_EPI_BF16, NULL, vv, st));
                CKV(qw_vis_gemm(R, 1152, 4304, vv, f2w, f2b, QW_VIS_ACT_NONE, QW_VIS_EPI_RESID, x + (size_t)r0 * 1152, NULL, st));
            }
        } else if (i == N_BLK + 1) {
            CKV(qw_vis_layernorm(N, x, UP(i, 0), UP(i, 1), ln, st));
            /* fc1 over merged rows [N/4][4608] -> q|k (bf16 [N/4][4608] = N*1152 elements, fits q) */
            CKV(qw_vis_gemm(N / 4, 4608, 4608, ln, UP(i, 2), UP(i, 3), QW_VIS_ACT_GELU_ERF, QW_VIS_EPI_BF16, NULL, q, st));
        } else {
            CKV(qw_vis_gemm(N / 4, 2048, 4608, q, UP(i, 0), UP(i, 1), QW_VIS_ACT_NONE, QW_VIS_EPI_F32, x, NULL, st));
        }
        CKV(cudaEventRecord(v->ev_comp[b], st));
        if (getenv("QW_VIS_STOP") && atoi(getenv("QW_VIS_STOP")) == i) {   /* debug: residual after unit i */
            CKV(cudaMemcpyAsync(out_host, x, sizeof(float) * (size_t)N * 1152, cudaMemcpyDeviceToHost, st));
            CKV(cudaStreamSynchronize(st)); CKV(cudaStreamSynchronize(v->cs));
            goto out;
        }
    }
    CKV(cudaMemcpyAsync(out_host, x, sizeof(float) * (size_t)img->n_tokens * 2048, cudaMemcpyDeviceToHost, st));
    CKV(cudaStreamSynchronize(st));
    CKV(cudaStreamSynchronize(v->cs));
out:
    if (rc) { cudaStreamSynchronize(st); cudaStreamSynchronize(v->cs); }
    free(tab);
    qw_vis_t[0] = now_s() - t0;
    qw_vis_t[1] = t_wait;
    return rc;
}
