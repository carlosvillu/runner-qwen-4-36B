/*
 * quants.h — scalar reference (de)quantizers for the RQ block formats.
 *
 * The quantizers reproduce, bit for bit, the classic non-imatrix reference
 * K-quant / Q8_0 algorithms (same arithmetic, same evaluation order), so the
 * files we produce are byte-identical to what that reference would produce.
 *
 * IMPORTANT: quants.c must be compiled with -ffp-contract=off (no FMA
 * contraction); otherwise a*b+c may be fused and results differ in the last
 * ulp.  The Makefile does this; tests/test_quants.py verifies it.
 */
#ifndef RQ_QUANTS_H
#define RQ_QUANTS_H

#include <stddef.h>
#include <stdint.h>
#include "rq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------- fp16 / bf16 */
float    rq_fp16_to_fp32(uint16_t h);           /* exact                    */
uint16_t rq_fp32_to_fp16(float f);              /* round-to-nearest-even,
                                                   overflow -> inf, NaN -> 0x7e00 */
static inline float rq_bf16_to_fp32(uint16_t h) {
    union { uint32_t u; float f; } v; v.u = (uint32_t)h << 16; return v.f;
}

void rq_fp16_to_fp32_row(const uint16_t *x, float *y, int64_t n);
void rq_fp32_to_fp16_row(const float *x, uint16_t *y, int64_t n);
/* returns the number of non-finite (inf/NaN) inputs */
int64_t rq_bf16_to_fp32_row(const uint16_t *x, float *y, int64_t n);

/* ------------------------------------------------------------ quantize
 * k = number of floats, must be a multiple of the block size.             */
void rq_quantize_row_q8_0(const float *x, block_q8_0 *y, int64_t k);
void rq_quantize_row_q4_K(const float *x, block_q4_K *y, int64_t k);
void rq_quantize_row_q5_K(const float *x, block_q5_K *y, int64_t k);
void rq_quantize_row_q6_K(const float *x, block_q6_K *y, int64_t k);

/* ---------------------------------------------------------- dequantize */
void rq_dequantize_row_q8_0(const block_q8_0 *x, float *y, int64_t k);
void rq_dequantize_row_q4_K(const block_q4_K *x, float *y, int64_t k);
void rq_dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k);
void rq_dequantize_row_q6_K(const block_q6_K *x, float *y, int64_t k);

/* ------------------------------------------------------------ generic */
/* bytes needed for a row of n elements of type t (0 if n is not a multiple
 * of the block size or the type is unknown)                                */
size_t rq_row_size(uint32_t t, int64_t n);
const char *rq_type_name(uint32_t t);
/* quantize / dequantize one row of type t (quant types, F32, F16, BF16).
 * Return 0 on success, -1 on unsupported type / bad length.               */
int rq_quantize_row(uint32_t t, const float *x, void *y, int64_t k);
int rq_dequantize_row(uint32_t t, const void *x, float *y, int64_t k);

#ifdef __cplusplus
}
#endif
#endif /* RQ_QUANTS_H */
