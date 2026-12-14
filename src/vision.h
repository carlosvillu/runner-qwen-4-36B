/*
 * vision.h — Qwen4 vision input: image decoding / preprocessing (Qwen2-VL image processor semantics)
 * and the vision tower (src/gpu/vision.cu) driven from the host.
 *
 * VRAM: the tower owns no device memory of its own.  Its weights (models/vision/visual.safetensors,
 * bf16, ~0.85 GB) stay in the page cache and are streamed to the GPU one block at a time through two
 * device buffers, and its activations live in scratch buffers lent by the caller (the runner lends its
 * prefill scratch and the expert streaming buffers, which are idle while an image is encoded).
 */
#ifndef QW_VISION_H
#define QW_VISION_H
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#define QW_VIS_MIN_PIXELS 65536        /* preprocessor_config.json shortest_edge */

typedef struct {
    int gh, gw;              /* patch grid (16 px patches), both even */
    int n_patches, n_tokens; /* gh*gw, n_patches/4 (LLM tokens) */
    float *pixels;           /* host [n_patches][768]: normalized (c, py, px), merge-block patch order */
    uint64_t hash;           /* FNV-1a of the encoded file bytes (prompt cache identity) */
} qw_image;

/* decode (PNG / JPEG / BMP / GIF first frame) and preprocess; max_pixels caps the resized area.
 * 0 = ok, -1 = error (message in err). */
int  qw_image_load(const uint8_t *data, size_t len, int max_pixels, qw_image *img, char *err, size_t errlen);
void qw_image_free(qw_image *img);
/* size only (no decode): the patch grid qw_image_load would produce; 0 = ok */
int  qw_image_probe(const uint8_t *data, size_t len, int max_pixels, int *gh, int *gw);
/* smart_resize of the Qwen2-VL processor (factor 32) */
void qw_image_smart_resize(int h, int w, int min_pixels, int max_pixels, int *rh, int *rw);

/* scratch lent to the tower (device pointers and their sizes in bytes) */
typedef struct {
    void *x;   size_t x_bytes;     /* fp32 residual [N][1152] (and the output embeddings) */
    void *ln;  size_t ln_bytes;    /* bf16 [N][1152]: LayerNorm out / attention out */
    void *q;   size_t q_bytes;     /* bf16 [N][1152] each */
    void *k;   size_t k_bytes;
    void *v;   size_t v_bytes;     /* also the MLP hidden chunk and the pixels */
    void *w[2]; size_t w_bytes;    /* weight stream buffers (>= qw_vis_unit_bytes) */
    void *small; size_t small_bytes; /* positions / interpolation tables (40 B per patch) */
} qw_vis_scratch;

typedef struct qw_vision qw_vision;   /* struct qw_vision */
/* maps the weights; NULL (with a message) if the file is missing or malformed */
qw_vision *qw_vis_open(const char *path, int verbose);
size_t qw_vis_unit_bytes(const qw_vision *v);
/* largest number of patches the scratch can hold */
int  qw_vis_max_patches(const qw_vis_scratch *sc);
/* encodes one image; out_host: fp32 [n_tokens][2048].  Uses stream st (synchronizes at the end). */
int  qw_vis_encode(qw_vision *v, const qw_vis_scratch *sc, const qw_image *img, float *out_host, cudaStream_t st);
extern double qw_vis_t[2];    /* last encode: total s, of which waiting on weights s */

#endif
