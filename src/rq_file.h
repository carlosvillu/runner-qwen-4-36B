/* rq_file.h — read-only mmap access to RQ files (see rq_format.h). */
#ifndef RQ_FILE_H
#define RQ_FILE_H
#include <stddef.h>
#include <stdint.h>
#include "rq_format.h"

typedef struct {
    int          fd;
    uint8_t     *base;      /* mmap of the whole file (MAP_SHARED, PROT_READ) */
    size_t       size;
    uint32_t     n;
    const rq_tensor_t *t;   /* tensor table inside the mapping                */
} rq_file_t;

/* Opens and maps `path`, validates header/table. Returns 0 on success. */
int  rq_open(rq_file_t *f, const char *path);
void rq_close(rq_file_t *f);
/* Lookup by exact name; NULL if absent. */
const rq_tensor_t *rq_find(const rq_file_t *f, const char *name);
/* Like rq_find but aborts with a message if absent / type mismatch (type < 0 = any). */
const rq_tensor_t *rq_need(const rq_file_t *f, const char *name, int type);
static inline const void *rq_data(const rq_file_t *f, const rq_tensor_t *t) {
    return f->base + t->offset;
}
/* bytes of one row (innermost dim) of tensor t */
uint64_t rq_row_bytes(const rq_tensor_t *t);

#endif
