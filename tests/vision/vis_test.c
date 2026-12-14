/* vis_test — checks the vision tower against tests/vision reference dumps (ref_vis.py).
 *   vis_test WEIGHTS REFDIR            encode REFDIR/pixels.f32 (reference preprocessing), compare embeds
 *   vis_test WEIGHTS REFDIR IMAGE MAXPX also preprocess IMAGE in C: compare grid + pixels, then embeds
 * Own scratch allocation (the runner lends its prefill buffers instead). */
#include "vision.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void *rd(const char *dir, const char *f, size_t *n) {
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, f);
    FILE *fp = fopen(p, "rb"); if (!fp) { perror(p); exit(1); }
    fseek(fp, 0, SEEK_END); *n = ftell(fp); fseek(fp, 0, SEEK_SET);
    void *b = malloc(*n); if (fread(b, 1, *n, fp) != *n) exit(1); fclose(fp); return b;
}
static void cmp(const char *what, const float *a, const float *r, size_t n, size_t row) {
    double se = 0, sr = 0, mx = 0, cmin = 1, csum = 0; size_t nr = n / row;
    for (size_t i = 0; i < nr; i++) {
        double d = 0, aa = 0, rr = 0;
        for (size_t j = 0; j < row; j++) {
            const double x = a[i * row + j], y = r[i * row + j];
            se += (x - y) * (x - y); sr += y * y; if (fabs(x - y) > mx) mx = fabs(x - y);
            d += x * y; aa += x * x; rr += y * y;
        }
        const double c = d / sqrt(aa * rr + 1e-30); csum += c; if (c < cmin) cmin = c;
    }
    printf("%-8s rel_rmse %.5f  max_abs %.4f  cos mean %.6f min %.6f\n", what, sqrt(se / sr), mx, csum / nr, cmin);
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: vis_test WEIGHTS REFDIR [IMAGE MAXPX]\n"); return 1; }
    qw_vision *v = qw_vis_open(argv[1], 1);
    if (!v) return 1;
    size_t n; float *ref_px = rd(argv[2], "pixels.f32", &n);
    int T, H, W; { char p[1024]; snprintf(p, sizeof p, "%s/grid.txt", argv[2]); FILE *f = fopen(p, "r"); if (fscanf(f, "%d %d %d", &T, &H, &W) != 3) return 1; fclose(f); }
    const int N = H * W;
    qw_image img = {.gh = H, .gw = W, .n_patches = N, .n_tokens = N / 4};
    img.pixels = malloc(sizeof(float) * N * 768);
    for (int i = 0; i < N; i++)   /* t = 0 half of each channel ((c, t, py, px) layout) */
        for (int c = 0; c < 3; c++) memcpy(img.pixels + (size_t)i * 768 + c * 256, ref_px + (size_t)i * 1536 + c * 512, 256 * 4);
    if (argc >= 5) {
        size_t len; uint8_t *data; { FILE *f = fopen(argv[3], "rb"); fseek(f, 0, SEEK_END); len = ftell(f); fseek(f, 0, SEEK_SET); data = malloc(len); if (fread(data, 1, len, f) != len) return 1; fclose(f); }
        qw_image ci; char err[256];
        if (qw_image_load(data, len, atoi(argv[4]), &ci, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        printf("C grid %dx%d  ref %dx%d\n", ci.gh, ci.gw, H, W);
        if (ci.gh == H && ci.gw == W) {
            size_t diff = 0; double mx = 0;
            for (size_t i = 0; i < (size_t)N * 768; i++) { double d = fabs(ci.pixels[i] - img.pixels[i]); if (d > 1e-5) diff++; if (d > mx) mx = d; }
            printf("pixels: %zu of %zu differ (max %.4f = %.1f levels)\n", diff, (size_t)N * 768, mx, mx * 127.5);
            cmp("pixels", ci.pixels, img.pixels, (size_t)N * 768, 768);
            qw_image_free(&img); img = ci;
        }
    }
    qw_vis_scratch sc = {0};
    const size_t b = (size_t)N * 1152;
    cudaMalloc(&sc.x, sc.x_bytes = b * 4); cudaMalloc(&sc.ln, sc.ln_bytes = b * 2);
    cudaMalloc(&sc.q, sc.q_bytes = b * 2); cudaMalloc(&sc.k, sc.k_bytes = b * 2);
    sc.v_bytes = b * 2 > (size_t)1024 * 4304 * 2 ? b * 2 : (size_t)1024 * 4304 * 2; cudaMalloc(&sc.v, sc.v_bytes);
    sc.w_bytes = qw_vis_unit_bytes(v); cudaMalloc(&sc.w[0], sc.w_bytes); cudaMalloc(&sc.w[1], sc.w_bytes);
    cudaMalloc(&sc.small, sc.small_bytes = (size_t)N * 40);
    cudaStream_t st; cudaStreamCreate(&st);
    float *out = malloc(sizeof(float) * N * 1152);
    for (int it = 0; it < 3; it++) {
        if (qw_vis_encode(v, &sc, &img, out, st)) { fprintf(stderr, "encode failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
        printf("encode %d patches: %.1f ms (waiting on weights %.1f ms)\n", N, qw_vis_t[0] * 1e3, qw_vis_t[1] * 1e3);
    }
    if (getenv("QW_VIS_STOP")) {
        float *r1 = rd(argv[2], atoi(getenv("QW_VIS_STOP")) == 1 ? "blk0.f32" : atoi(getenv("QW_VIS_STOP")) == 0 ? "stem.f32" : "last.f32", &n);
        cmp("resid", out, r1, (size_t)N * 1152, 1152);
        return 0;
    }
    float *ref = rd(argv[2], "embeds.f32", &n);
    if (n != sizeof(float) * (N / 4) * 2048) { fprintf(stderr, "embeds size mismatch\n"); return 1; }
    cmp("embeds", out, ref, (size_t)(N / 4) * 2048, 2048);
    return 0;
}
