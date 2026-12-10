#define _GNU_SOURCE
#include "rq_file.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int rq_open(rq_file_t *f, const char *path) {
    memset(f, 0, sizeof *f);
    f->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (f->fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(f->fd, &st) != 0) { perror(path); close(f->fd); return -1; }
    f->size = (size_t)st.st_size;
    if (f->size < sizeof(rq_header_t)) { fprintf(stderr, "%s: too small\n", path); close(f->fd); return -1; }
    f->base = mmap(NULL, f->size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->base == MAP_FAILED) { perror("mmap"); close(f->fd); return -1; }
    const rq_header_t *h = (const rq_header_t *)f->base;
    if (h->magic != RQ_MAGIC || h->version != RQ_VERSION) {
        fprintf(stderr, "%s: bad magic/version\n", path); rq_close(f); return -1;
    }
    if (h->file_size != f->size) {
        fprintf(stderr, "%s: size mismatch (header %llu, file %zu)\n", path,
                (unsigned long long)h->file_size, f->size);
        rq_close(f); return -1;
    }
    f->n = h->n_tensors;
    f->t = (const rq_tensor_t *)(f->base + sizeof(rq_header_t));
    if (sizeof(rq_header_t) + (size_t)f->n * sizeof(rq_tensor_t) > f->size) {
        fprintf(stderr, "%s: bad tensor table\n", path); rq_close(f); return -1;
    }
    for (uint32_t i = 0; i < f->n; i++) {
        const rq_tensor_t *t = &f->t[i];
        if (t->offset + t->nbytes > f->size || t->name[RQ_NAME_MAX - 1] != 0) {
            fprintf(stderr, "%s: tensor %u out of bounds\n", path, i); rq_close(f); return -1;
        }
    }
    return 0;
}

void rq_close(rq_file_t *f) {
    if (f->base && f->base != MAP_FAILED) munmap(f->base, f->size);
    if (f->fd > 0) close(f->fd);
    memset(f, 0, sizeof *f);
}

const rq_tensor_t *rq_find(const rq_file_t *f, const char *name) {
    for (uint32_t i = 0; i < f->n; i++)
        if (strcmp(f->t[i].name, name) == 0) return &f->t[i];
    return NULL;
}

const rq_tensor_t *rq_need(const rq_file_t *f, const char *name, int type) {
    const rq_tensor_t *t = rq_find(f, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); exit(1); }
    if (type >= 0 && (int)t->type != type) {
        fprintf(stderr, "tensor %s: type %u, expected %d\n", name, t->type, type); exit(1);
    }
    return t;
}

uint64_t rq_row_bytes(const rq_tensor_t *t) {
    uint64_t inner = t->shape[t->ndim - 1];
    return inner / rq_type_block_elems(t->type) * rq_type_block_bytes(t->type);
}
