/*
 * cpu_moe.h — routed-expert FFN on the CPU (Zen 4, AVX-512 VNNI).
 *
 * Expert e (weights in host RAM, ggml-compatible K-quant blocks, rq_format.h):
 *   gate_up : block_q4_K[1024][2048/256]   rows 0..511 = gate, 512..1023 = up
 *   down    : block_q5_K[2048][512/256]
 *   expert_e(x) = down @ ( silu(gate @ x) * (up @ x) )
 *
 * Activations are quantized on the fly to "Q8K" blocks (per 256 floats: one
 * fp32 scale d = amax/127, 256 int8 quants, and per-32 partial sums of the
 * quants pre-multiplied by d, used for the Q4_K/Q5_K min correction). The
 * dot products are int8 x uint8 with vpmaddubsw + vpdpwssd (AVX512-VNNI),
 * the sub-block scale being applied in the int16->int32 VNNI step.
 * Numerical error: dominated by the int8 quantization of x and of the
 * intermediate silu(g)*u vector (two roundings, ~0.2-0.4 % relative L2 vs an
 * fp32 computation with the same dequantized weights; see tests/cpu_moe).
 *
 * Threading: a persistent pool. Thread 0 is the CALLING thread (it does its
 * share of the work), threads 1..n-1 are pool workers pinned to
 * cpu i (i = 1..15; with the 7800X3D numbering cpu i and cpu i+8 are SMT
 * siblings of core i%8). With the default 8 threads every physical core gets
 * exactly one thread and the caller should run on cpu 0: cpu_moe_init()
 * pins the calling thread to cpu 0 unless CPU_MOE_NO_PIN_CALLER is given.
 * The run_* functions must always be called from the same single thread
 * (they are not re-entrant). Idle workers spin (pause) for `spin_us`
 * (default 20000 us) after their last job and then sleep on a futex; while
 * they spin the dispatch latency is ~0.2-1 us, after a futex sleep it is the
 * kernel wake-up latency (tens of us).
 *
 * The hot path (run_decode, and run_batch within the reserved capacity)
 * performs no allocation and no system call (except the futex wake when
 * workers went to sleep).
 */
#ifndef CPU_MOE_H
#define CPU_MOE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CPU_MOE_MAX_THREADS 16
#define CPU_MOE_MAX_DECODE  8      /* experts per decode call (top-8)     */

/* flags for cpu_moe_init_ex */
#define CPU_MOE_NO_PIN_CALLER 1u   /* do not pin the calling thread        */
#define CPU_MOE_NO_PIN        2u   /* do not pin anything                  */

/* n_threads: total threads including the caller, 1..16 (8 recommended).
 * Returns 0 on success. Calling init again re-initialises (shutdown first). */
int  cpu_moe_init(int n_threads);
int  cpu_moe_init_ex(int n_threads, unsigned flags);
void cpu_moe_shutdown(void);
int  cpu_moe_n_threads(void);
/* spin time of idle workers before falling back to futex sleep */
void cpu_moe_set_spin_us(int us);
/* pin the calling thread to one logical cpu; 0 on success */
int  cpu_moe_pin_current_thread(int cpu);
/* run an empty job on all threads (dispatch round-trip measurement) */
void cpu_moe_ping(void);
/* 0 = 512-bit (zmm) kernels (default), 1 = 256-bit (ymm) decode kernels */
void cpu_moe_set_ymm(int on);

/* Decode: out[2048] = sum_{i<n} weights[i] * expert_i(x[2048]).
 * gate_up_ptrs[i] -> block_q4_K[1024*8], down_ptrs[i] -> block_q5_K[2048*2]
 * 0 <= n <= 8. out is overwritten (n == 0 -> zeros). x and out may not
 * alias. */
void cpu_moe_run_decode(const void *const *gate_up_ptrs,
                        const void *const *down_ptrs,
                        const float *weights, int n,
                        const float *x, float *out);

/* Prefill / batched variant.
 *   x   : [n_tokens][2048] fp32 inputs
 *   out : [n_tokens][2048] fp32, overwritten:
 *         out[t] = sum over assignments (e, t, w) of w * expert_e(x[t])
 *         (tokens without assignment get zeros)
 *   n_experts : number of distinct experts in this call (any number)
 *   tok_off   : [n_experts+1] prefix offsets into tok_ids / tok_w
 *   tok_ids   : token index (0..n_tokens-1) of each assignment; a token must
 *               not appear twice in the same expert's list
 *   tok_w     : routing weight of each assignment
 * Experts with an empty list are skipped. Returns 0, or -1 on bad input /
 * allocation failure. Scratch grows on demand; call cpu_moe_reserve_batch()
 * once at startup to keep allocations off the hot path. */
int cpu_moe_run_batch(const void *const *gate_up_ptrs,
                      const void *const *down_ptrs,
                      int n_experts,
                      const int32_t *tok_off,
                      const int32_t *tok_ids,
                      const float *tok_w,
                      int n_tokens,
                      const float *x, float *out);
/* pre-allocate scratch for up to max_tokens tokens and max_assign
 * (token, expert) assignments per batch call (max_assign = 8*max_tokens for
 * the whole layer on the CPU). Returns 0 on success. */
int cpu_moe_reserve_batch(int max_tokens, int max_assign);

/* --------------------------------------------------- low level (tests) */
/* Q8K activation buffer for a K-vector (K multiple of 256):
 *   int8  qs[K]        quants; inside each 256-block the 8 sub-blocks of 32
 *                      are stored in the order 0,2,1,3,4,6,5,7 (so that a
 *                      64-byte load lines up with the nibble layout of 64
 *                      bytes of Q4_K/Q5_K qs)
 *   float d[K/256]     block scales (x ~= d*q)
 *   float bsf[K/32]    d * sum of the 32 quants of each sub-block (natural
 *                      order), for the min correction                     */
#define CPU_MOE_Q8K_BYTES(K) ((((size_t)(K)) + ((size_t)(K)) / 64 + ((size_t)(K)) / 8 + 63) & ~(size_t)63)
void cpu_moe_quantize_q8k(const float *x, void *dst, int K);   /* dst 64-B aligned */
void cpu_moe_dequantize_q8k(const void *src, float *x, int K); /* natural order */
/* y[r] = dot(row r of W, xq) for r < rows (single thread). W is Q4_K
 * (is_q5 = 0) or Q5_K (is_q5 = 1) with K columns. rows % 4 == 0 not needed. */
void cpu_moe_matvec(int is_q5, const void *W, int rows, int K,
                    const void *xq, float *y);
/* batch tile kernel: y[c*rows + r] = dot(row r, xq[c]) for c < ncols */
void cpu_moe_matmul(int is_q5, const void *W, int rows, int K,
                    const void *const *xq, int ncols, float *y);

#ifdef __cplusplus
}
#endif
#endif /* CPU_MOE_H */
