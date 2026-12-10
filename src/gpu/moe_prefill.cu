/*
 * moe_prefill.cu — grouped routed-MoE for prefill.  See moe_prefill.cuh.
 *
 * Pipeline (4 launches, one stream, grids sized from (T, n_experts) only):
 *  1. mpf_group (1 CTA): the A = 8T (token, slot) assignments a = 8t + k
 *     whose expert is GPU resident are counting-sorted by expert (per-warp
 *     histograms + prefix scans + stable scatter with __match_any: the
 *     assignments of an expert are in increasing a, deterministic).  Emits
 *     gidx[pos] = a (grouped order) and a work list: one item {gate_up and
 *     down pointers, start, m <= 16} per 16 grouped assignments of an expert,
 *     padded with m = 0 items up to the grid size min(A, n_experts) +
 *     ceil(A / 16) (the CTAs of those exit at once).
 *  2. mpf_gate_up: grid (16 / GU_CT, items).  A CTA computes, for the <= 16
 *     tokens of one item, GU_CT row tiles of 32 gate rows + the matching 32
 *     up rows (64 x 2048 each).  Stage = (tile, 256-column super-block): 64
 *     rows x 144 B of weights + the tokens' 256 qs + 64 B ds of that super-
 *     block, gathered with cp.async into a 3-deep ring that runs across the
 *     tiles.  Each 32-column sub-block is one int8 mma.m16n8k32 on the
 *     unpacked nibbles (= the exact int32 sum of the decode kernel's dp4a
 *     chain); each 64-column item is turned into fp32 with the decode
 *     kernel's expression (ItemKQ::dot) and the 32 items of a row are summed
 *     with the decode kernel's butterfly tree (xor 16, 8, 4, 2, 1 over the
 *     item index), evaluated in streaming order: super-blocks visited in
 *     bit-reversed order 0 4 2 6 1 5 3 7.  So gate / up are bit-identical to
 *     rq_moe_decode, and so are h = silu(g) * u and its q8 quantization
 *     (rq_q8_quantize_warp32), stored per grouped position (hq).
 *  3. mpf_down: grid (2048 / 256, items).  256 down rows x 512 x <= 16
 *     tokens per CTA, stages = (64-row tile, super-block) in a 3-deep ring,
 *     same technique (decode tree: xor 4 over the super-block, then 2, 1
 *     over the item).  Writes w[t][k] * y to the workspace Y[a][2048].
 *  4. mpf_reduce: out[t] = 0 + Y[8t + 0] + ... + Y[8t + 7] over the resident
 *     slots, the decode kernel's fixed slot order; then discards the Y lines
 *     from L2 (no write-back of the dead workspace).
 * Weights are loaded with an L2 evict-first policy and Y is stored with
 * evict-last, so Y mostly lives in L2 between the down and reduce kernels.
 * No float atomics anywhere: results are bitwise reproducible.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "../rq_format.h"
#include "gemv.cuh"
#include "moe_prefill.cuh"

namespace {

constexpr int H    = RQ_MOE_HIDDEN;           /* 2048 */
constexpr int I    = RQ_MOE_INTER;            /* 512  */
constexpr int TOPK = RQ_MOE_TOPK;             /* 8    */
constexpr int XQB  = H + H / 4;               /* q8 vector of x: 2560 B */
constexpr int HQB  = I + I / 4;               /* q8 vector of h: 640 B  */
constexpr int NTOK = 16;                      /* tokens per work item  */
constexpr unsigned FULL = 0xffffffffu;
constexpr uint32_t M4 = 0x0F0F0F0Fu;

/* ------------------------------------------------------------ group      */
constexpr int GRP_NT = 512;
constexpr int GRP_NW = GRP_NT / 32;

/* ------------------------------------------------------------ gate_up    */
constexpr int GU_NT     = 256;                /* 8 warps: 4 row groups x 2 n-tiles */
constexpr int GU_ROWS   = 64;                 /* 32 gate + 32 up       */
constexpr int GU_RB     = H / 256 * 144;      /* 1152 B per row        */
/* tuning knobs (bench: GU_CT 1/2/4/8 and DN_CROWS 128..1024 are within 3%) */
#ifndef MPF_GU_CT
#define MPF_GU_CT 2
#endif
constexpr int GU_CT     = MPF_GU_CT;          /* row tiles per CTA      */
constexpr int GU_NSTAGE = 3;                  /* cp.async ring depth    */
constexpr int GU_W_B    = GU_ROWS * 144;      /* 9216: one super-block of 64 rows */
constexpr int GU_AQ_LD  = 256 + 16;           /* per-token qs stride (bank spread) */
constexpr int GU_AD_LD  = 64 + 16;            /* per-token ds stride   */
constexpr int GU_STAGE_B = GU_W_B + NTOK * GU_AQ_LD + NTOK * GU_AD_LD;   /* 14848 */
constexpr int GU_SMEM   = GU_NSTAGE * GU_STAGE_B + GU_ROWS * (NTOK + 1) * 4;   /* 48896 */
constexpr int GU_TILES  = I / 32 / GU_CT;     /* CTAs per work item */

/* ------------------------------------------------------------ down       */
constexpr int DN_NT    = 256;
constexpr int DN_ROWS  = 64;
constexpr int DN_RB    = I / 256 * 176;       /* 352 B per row         */
#ifndef MPF_DN_CROWS
#define MPF_DN_CROWS 256
#endif
constexpr int DN_CROWS = MPF_DN_CROWS;        /* rows per CTA           */
constexpr int DN_STAGES = DN_CROWS / DN_ROWS * 2;
constexpr int DN_NSTAGE = 3;
constexpr int DN_STAGE_B = DN_ROWS * 176;     /* 11264: one super-block of 64 rows */
constexpr int DN_AQ_LD = I + 16;              /* 528 */
constexpr int DN_AD_LD = 128 + 16;            /* 144 */
constexpr int DN_SMEM  = DN_NSTAGE * DN_STAGE_B + NTOK * DN_AQ_LD + NTOK * DN_AD_LD;   /* 44544 */
constexpr int DN_TILES = H / DN_CROWS;

/* no rq_gemv_init-style opt-in is done: every kernel must fit the default
 * 48 KB (static + dynamic) shared-memory limit, and the tuning knobs must
 * tile the matrices exactly (no row tails are handled).                     */
static_assert((I / 32) % GU_CT == 0, "MPF_GU_CT must divide 16");
static_assert(DN_CROWS % DN_ROWS == 0 && H % DN_CROWS == 0, "MPF_DN_CROWS: multiple of 64 dividing 2048");
static_assert(GU_SMEM + NTOK * 4 <= 48 * 1024, "gate_up smem > 48 KB");
static_assert(DN_SMEM + NTOK * 8 <= 48 * 1024, "down smem > 48 KB");
static_assert(((GRP_NW * RQ_MOE_PREFILL_MAX_EXPERTS * 2 + 15) & ~15) + 13 * RQ_MOE_PREFILL_MAX_EXPERTS + 16 <= 48 * 1024,
              "group smem > 48 KB at the max expert count");
static_assert(TOPK * RQ_MOE_PREFILL_MAX_T <= 65535, "u16 histograms need 8 * T_max <= 65535");

/* ================================================================ helpers */
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
/* streamed weights: L2 evict-first, so they do not push out the reused data
 * (activations, h, the Y workspace)                                       */
__device__ __forceinline__ uint64_t policy_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp_async16_hint(void *smem, const void *gmem, uint64_t pol) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "l"(pol));
}
__device__ __forceinline__ void st_hint(float *p, float v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;\n" ::"l"(p), "f"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ float h2f(uint32_t h) {
    return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu)));
}
__device__ __forceinline__ uint32_t lds32(const uint8_t *p) { return *(const uint32_t *)p; }

/* int8 mma: C(16x8, s32) = A(16x32, s8, row) * B(32x8, s8, col) */
__device__ __forceinline__ void mma_s8(int c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

/* 6-bit scale / min of sub-block j (0..7), identical to gemv.cu           */
__device__ __forceinline__ void kq_scale_min(int j, const uint8_t *s, int &sc, int &m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}
/* scales of item j (sub-blocks 2j, 2j+1) of a K-quant super-block header h:
 * identical to ItemKQ::set_scales in gemv.cu                               */
struct KScales { float a0, a1, b0, b1; };
__device__ __forceinline__ KScales kq_scales(uint4 h, int j) {
    const float d = h2f(h.x), dmin = h2f(h.x >> 16);
    const uint32_t sw[3] = {h.y, h.z, h.w};
    const uint8_t *s = (const uint8_t *)sw;
    int sc, m;
    KScales r;
    kq_scale_min(2 * j, s, sc, m);
    r.a0 = d * (float)sc; r.b0 = dmin * (float)m;
    kq_scale_min(2 * j + 1, s, sc, m);
    r.a1 = d * (float)sc; r.b1 = dmin * (float)m;
    return r;
}
/* the per-item fp32 value: the exact expression of ItemKQ::dot (gemv.cu) */
__device__ __forceinline__ float kq_item(const KScales &k, const float4 ds, int s0, int s1) {
    const float a0 = k.a0, a1 = k.a1, b0 = k.b0, b1 = k.b1;
    return a0 * ds.x * (float)s0 + a1 * ds.z * (float)s1 - (b0 * ds.y + b1 * ds.w);
}

/* ================================================================ group  */
/* work item: <= NTOK grouped assignments of one expert.  Entries past the
 * item count have m = 0 (the consumer CTAs exit).  The expert pointers are
 * stored in the item so a CTA reaches its weights with one dependent load. */
struct __align__(32) Work {
    const uint8_t *gu, *dn;
    int start, m, pad0, pad1;
};
struct Ws {
    int *gidx;       /* [A] grouped position -> assignment a = 8t + k       */
    Work *work;      /* [W]                                                 */
    int8_t *hq;      /* [A][640] q8 h per grouped position                  */
    float *y;        /* [A][2048] w * y per assignment                      */
};
__host__ __device__ inline size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }
__host__ __device__ inline int max_work(int A, int n_exp) { return (A < n_exp ? A : n_exp) + (A + NTOK - 1) / NTOK; }
inline size_t ws_layout(int T, Ws *w, uint8_t *base) {
    const size_t A = (size_t)TOPK * T;
    const size_t W = (size_t)A + (A + NTOK - 1) / NTOK;   /* >= max_work for any n_exp */
    size_t o = 0;
    const size_t o_gidx = o; o += al256(4 * A);
    const size_t o_work = o; o += al256(sizeof(Work) * W);
    const size_t o_hq = o;   o += al256(HQB * A);
    const size_t o_y = o;    o += al256(4 * (size_t)H * A);
    if (w) {
        w->gidx = (int *)(base + o_gidx);
        w->work = (Work *)(base + o_work);
        w->hq = (int8_t *)(base + o_hq);
        w->y = (float *)(base + o_y);
    }
    return o;
}

__device__ __forceinline__ bool resident(const rq_expert_ptrs *table, size_t base, int e) {
    const rq_expert_ptrs p = table[base + e];
    return p.gate_up != nullptr && p.down != nullptr;
}

/* One CTA.  Dynamic smem: hist [GRP_NW][n_exp] u16, cnt/off/woff [n_exp]
 * int, res [n_exp] u8.                                                     */
__global__ void __launch_bounds__(GRP_NT) mpf_group(const rq_expert_ptrs *__restrict__ table, int layer, int n_exp,
                                                    const int *__restrict__ ids, int A, int n_work,
                                                    int *__restrict__ gidx, Work *__restrict__ work) {
    extern __shared__ __align__(16) uint8_t gsm[];
    unsigned short *hist = (unsigned short *)gsm;
    int *cnt = (int *)(gsm + ((GRP_NW * n_exp * 2 + 15) & ~15));
    int *off = cnt + n_exp;
    int *woff = off + n_exp;
    uint8_t *res = (uint8_t *)(woff + n_exp);
    __shared__ int s_total;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t tb = (size_t)layer * n_exp;

    for (int e = tid; e < n_exp; e += GRP_NT) res[e] = resident(table, tb, e) ? 1 : 0;
    for (int i = tid; i < GRP_NW * n_exp; i += GRP_NT) hist[i] = 0;
    __syncthreads();

    /* per-warp contiguous chunk of assignments */
    const int chunk = ((A + GRP_NW * 32 - 1) / (GRP_NW * 32)) * 32;
    const int a_beg = warp * chunk, a_end = min(A, a_beg + chunk);
    unsigned short *my = hist + warp * n_exp;
    for (int b = a_beg; b < a_end; b += 32) {
        const int a = b + lane;
        int e = -1;
        if (a < a_end) {
            const int x = ids[a];
            if (x >= 0 && x < n_exp && res[x]) e = x;
        }
        const unsigned peers = __match_any_sync(FULL, e);
        if (e >= 0 && lane == __ffs(peers) - 1) my[e] += (unsigned short)__popc(peers);
        __syncwarp();
    }
    __syncthreads();

    /* per expert: exclusive scan over warps (in place), total count */
    for (int e = tid; e < n_exp; e += GRP_NT) {
        int run = 0;
        for (int w = 0; w < GRP_NW; w++) {
            const int c = hist[w * n_exp + e];
            hist[w * n_exp + e] = (unsigned short)run;
            run += c;
        }
        cnt[e] = run;
    }
    __syncthreads();

    /* exclusive scans over experts of cnt and of the work-item counts (warp 0) */
    if (warp == 0) {
        const int per = (n_exp + 31) / 32;
        const int e0 = lane * per, e1 = min(n_exp, e0 + per);
        int sc = 0, sw = 0;
        for (int e = e0; e < e1; e++) { sc += cnt[e]; sw += (cnt[e] + NTOK - 1) / NTOK; }
        int ic = sc, iw = sw;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int c = __shfl_up_sync(FULL, ic, o), w = __shfl_up_sync(FULL, iw, o);
            if (lane >= o) { ic += c; iw += w; }
        }
        int rc = ic - sc, rw = iw - sw;
        for (int e = e0; e < e1; e++) {
            off[e] = rc; woff[e] = rw;
            rc += cnt[e]; rw += (cnt[e] + NTOK - 1) / NTOK;
        }
        if (lane == 31) s_total = iw;
    }
    __syncthreads();

    /* stable scatter */
    const unsigned lt = (1u << lane) - 1u;
    for (int b = a_beg; b < a_end; b += 32) {
        const int a = b + lane;
        int e = -1;
        if (a < a_end) {
            const int x = ids[a];
            if (x >= 0 && x < n_exp && res[x]) e = x;
        }
        const unsigned peers = __match_any_sync(FULL, e);
        int base = 0;
        if (e >= 0) base = off[e] + my[e];
        __syncwarp();
        if (e >= 0) {
            gidx[base + __popc(peers & lt)] = a;
            if (lane == __ffs(peers) - 1) my[e] += (unsigned short)__popc(peers);
        }
        __syncwarp();
    }
    /* work list (+ empty entries up to the grid size n_work) */
    for (int e = tid; e < n_exp; e += GRP_NT) {
        const int c = cnt[e];
        if (!c) continue;
        const rq_expert_ptrs pe = table[tb + e];
        for (int i = 0, s0 = 0; s0 < c; i++, s0 += NTOK) {
            Work wk;
            wk.gu = (const uint8_t *)pe.gate_up; wk.dn = (const uint8_t *)pe.down;
            wk.start = off[e] + s0; wk.m = min(NTOK, c - s0); wk.pad0 = wk.pad1 = 0;
            work[woff[e] + i] = wk;
        }
    }
    for (int i = s_total + tid; i < n_work; i += GRP_NT) {
        Work wk;
        wk.gu = wk.dn = nullptr; wk.start = wk.m = wk.pad0 = wk.pad1 = 0;
        work[i] = wk;
    }
}

/* ================================================================ gate_up */
/* CTA: GU_CT consecutive row tiles (tile rt = gate rows 32rt.. and up rows
 * 512 + 32rt..) x the <= 16 tokens of one work item.  Stage = (tile, super-
 * block): 64 rows x 144 B of weights + the 16 tokens' 256 qs + 64 B ds of
 * that super-block, streamed through a GU_NSTAGE cp.async ring that runs
 * continuously across the tiles of the CTA.                                */
__global__ void __launch_bounds__(GU_NT, 2) mpf_gate_up(const Work *__restrict__ work,
                                                       const int *__restrict__ gidx, const uint8_t *__restrict__ xq,
                                                       int8_t *__restrict__ hq) {
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int s_tok[NTOK];
    const Work wk = work[blockIdx.y];
    const int start = wk.start, m = wk.m;
    if (m == 0) return;
    const uint8_t *W = wk.gu;
    const uint64_t pol_w = policy_evict_first();
    const int rt0 = blockIdx.x * GU_CT;
    const int tid = threadIdx.x;
    if (tid < NTOK) s_tok[tid] = gidx[start + (tid < m ? tid : 0)] >> 3;
    __syncthreads();

    /* super-block visiting order: bit-reversed (streaming butterfly tree) */
    auto sb_of = [](int k) { return ((k & 1) << 2) | (k & 2) | ((k >> 2) & 1); };
    auto issue = [&](int k) {           /* global stage k = 8 * tile + kk */
        if (k < 8 * GU_CT) {
            uint8_t *st = sm + (k % GU_NSTAGE) * GU_STAGE_B;
            const int sb = sb_of(k & 7);
            const uint8_t *src = W + (size_t)(32 * (rt0 + (k >> 3))) * GU_RB + 144 * sb;
            for (int c = tid; c < GU_ROWS * 9 + NTOK * 20; c += GU_NT) {
                if (c < GU_ROWS * 9) {
                    const int i = c / 9, p = c - 9 * i;
                    cp_async16_hint(st + 144 * i + 16 * p, src + (size_t)(i < 32 ? i : I - 32 + i) * GU_RB + 16 * p, pol_w);
                } else {
                    const int cc = c - GU_ROWS * 9;
                    const int n = cc / 20, p = cc - 20 * n;
                    const uint8_t *x = xq + (size_t)s_tok[n] * XQB;
                    if (p < 16) cp_async16(st + GU_W_B + GU_AQ_LD * n + 16 * p, x + 256 * sb + 16 * p);
                    else cp_async16(st + GU_W_B + NTOK * GU_AQ_LD + GU_AD_LD * n + 16 * (p - 16), x + H + 64 * sb + 16 * (p - 16));
                }
            }
        }
        cp_async_commit();
    };

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int rg = warp & 3, nt = warp >> 2;
    const int rA = 16 * rg + g;              /* tile rows rA, rA + 8 */
    const int tokB = 8 * nt + g;             /* B column (token) of this thread */
    const int tokC = 8 * nt + 2 * q;         /* C columns tokC, tokC + 1 */
    float *gu = (float *)(sm + GU_NSTAGE * GU_STAGE_B);   /* [64 rows][GLD] */
    constexpr int GLD = NTOK + 1;

#pragma unroll
    for (int k = 0; k < GU_NSTAGE - 1; k++) issue(k);

#pragma unroll 1
    for (int tl = 0; tl < GU_CT; tl++) {
        float t0[4][4], t1[4][4], t2[4][4];  /* [item j][output] tree partials */
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            const int k = 8 * tl + kk;
            cp_async_wait<GU_NSTAGE - 2>();
            __syncthreads();
            issue(k + GU_NSTAGE - 1);
            const uint8_t *st = sm + (k % GU_NSTAGE) * GU_STAGE_B;
            const uint8_t *rowA = st + 144 * rA, *rowB = rowA + 8 * 144;
            const uint8_t *xb = st + GU_W_B + GU_AQ_LD * tokB;
            const uint8_t *dsb = st + GU_W_B + NTOK * GU_AQ_LD + GU_AD_LD * tokC;
            const uint4 hA = *(const uint4 *)rowA, hB = *(const uint4 *)rowB;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t wA0 = lds32(rowA + 16 + 32 * j + 4 * q), wA1 = lds32(rowA + 32 + 32 * j + 4 * q);
                const uint32_t wB0 = lds32(rowB + 16 + 32 * j + 4 * q), wB1 = lds32(rowB + 32 + 32 * j + 4 * q);
                const uint32_t alo[4] = {wA0 & M4, wB0 & M4, wA1 & M4, wB1 & M4};
                const uint32_t ahi[4] = {(wA0 >> 4) & M4, (wB0 >> 4) & M4, (wA1 >> 4) & M4, (wB1 >> 4) & M4};
                int clo[4], chi[4];
                mma_s8(clo, alo, lds32(xb + 64 * j + 4 * q), lds32(xb + 64 * j + 16 + 4 * q));
                mma_s8(chi, ahi, lds32(xb + 64 * j + 32 + 4 * q), lds32(xb + 64 * j + 48 + 4 * q));
                const KScales kA = kq_scales(hA, j), kB = kq_scales(hB, j);
                const float4 d0 = *(const float4 *)(dsb + 16 * j);
                const float4 d1 = *(const float4 *)(dsb + GU_AD_LD + 16 * j);
                float v[4];
                v[0] = kq_item(kA, d0, clo[0], chi[0]);
                v[1] = kq_item(kA, d1, clo[1], chi[1]);
                v[2] = kq_item(kB, d0, clo[2], chi[2]);
                v[3] = kq_item(kB, d1, clo[3], chi[3]);
                /* sb order 0 4 2 6 1 5 3 7: ((0+4)+(2+6)) + ((1+5)+(3+7)) */
#pragma unroll
                for (int o = 0; o < 4; o++) {
                    switch (kk) {
                    case 0: t0[j][o] = v[o]; break;
                    case 1: t0[j][o] = t0[j][o] + v[o]; break;
                    case 2: t1[j][o] = v[o]; break;
                    case 3: t1[j][o] = t1[j][o] + v[o]; t0[j][o] = t0[j][o] + t1[j][o]; break;
                    case 4: t1[j][o] = v[o]; break;
                    case 5: t1[j][o] = t1[j][o] + v[o]; break;
                    case 6: t2[j][o] = v[o]; break;
                    default: t2[j][o] = t2[j][o] + v[o]; t1[j][o] = t1[j][o] + t2[j][o];
                             t0[j][o] = t0[j][o] + t1[j][o]; break;
                    }
                }
            }
        }
        /* item tree (j0 + j2) + (j1 + j3); h = silu(g) * u; q8 (as decode) */
#pragma unroll
        for (int o = 0; o < 4; o++) {
            const float f = (t0[0][o] + t0[2][o]) + (t0[1][o] + t0[3][o]);
            gu[(rA + 8 * (o >> 1)) * GLD + tokC + (o & 1)] = f;
        }
        __syncthreads();
        const int rt = rt0 + tl;
        for (int n = warp; n < m; n += GU_NT / 32) {
            const float gv = gu[lane * GLD + n], uv = gu[(32 + lane) * GLD + n];
            const float a = gv / (1.0f + expf(-gv)) * uv;
            int8_t *qv = hq + (size_t)(start + n) * HQB;
            rq_q8_quantize_warp32(a, qv + 32 * rt, (float2 *)(qv + I) + rt);
        }
        /* gu is next written after >= 8 more barriers */
    }
    cp_async_wait<0>();
}

/* ================================================================ down   */
/* CTA: DN_CROWS consecutive rows (DN_CROWS / 64 tiles of 64 rows) x the
 * <= 16 tokens of one work item.  Stage = (tile, super-block): 64 rows x 176
 * B, streamed through a DN_NSTAGE ring; the h vectors are loaded once with
 * the first stage.  Outputs w * y are stored straight from the mma
 * fragments (each warp store = 4 full 32-byte sectors).                    */
__global__ void __launch_bounds__(DN_NT, 2) mpf_down(const Work *__restrict__ work,
                                                    const int *__restrict__ gidx, const float *__restrict__ wts,
                                                    const int8_t *__restrict__ hq, float *__restrict__ Y) {
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int s_a[NTOK];
    __shared__ float s_w[NTOK];
    const Work wk = work[blockIdx.y];
    const int start = wk.start, m = wk.m;
    if (m == 0) return;
    const uint8_t *W = wk.dn;
    const uint64_t pol_w = policy_evict_first(), pol_y = policy_evict_last();
    const int rbase = blockIdx.x * DN_CROWS;
    const int tid = threadIdx.x;
    if (tid < NTOK) {
        const int a = gidx[start + (tid < m ? tid : 0)];
        s_a[tid] = a;
        s_w[tid] = wts[a];
    }
    uint8_t *act = sm + DN_NSTAGE * DN_STAGE_B;
    auto issue = [&](int k) {
        uint8_t *st = sm + (k % DN_NSTAGE) * DN_STAGE_B;
        const int tile = k >> 1, sb = k & 1;
        const uint8_t *src = W + (size_t)(rbase + DN_ROWS * tile) * DN_RB + 176 * sb;
        for (int c = tid; c < DN_ROWS * 11; c += DN_NT) {
            const int i = c / 11, p = c - 11 * i;
            cp_async16_hint(st + 176 * i + 16 * p, src + (size_t)i * DN_RB + 16 * p, pol_w);
        }
        if (k == 0) {
            for (int c = tid; c < NTOK * 40; c += DN_NT) {
                const int n = c / 40, p = c - 40 * n;
                const int8_t *x = hq + (size_t)(start + (n < m ? n : 0)) * HQB;
                if (p < 32) cp_async16(act + DN_AQ_LD * n + 16 * p, x + 16 * p);
                else cp_async16(act + NTOK * DN_AQ_LD + DN_AD_LD * n + 16 * (p - 32), x + I + 16 * (p - 32));
            }
        }
        cp_async_commit();
    };
#pragma unroll
    for (int k = 0; k < DN_NSTAGE - 1; k++) issue(k);

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int rg = warp & 3, nt = warp >> 2;
    const int rA = 16 * rg + g;
    const int tokB = 8 * nt + g;
    const int tokC = 8 * nt + 2 * q;
    const uint8_t *xb = act + DN_AQ_LD * tokB;
    const uint8_t *dsb = act + NTOK * DN_AQ_LD + DN_AD_LD * tokC;
    const bool st0 = tokC < m, st1 = tokC + 1 < m;
    float *y0 = nullptr, *y1 = nullptr;      /* set once s_a is visible (first barrier) */

    float p0[4][4];
#pragma unroll 2
    for (int k = 0; k < DN_STAGES; k++) {
        cp_async_wait<DN_NSTAGE - 2>();
        __syncthreads();
        if (k == 0) {
            y0 = Y + (size_t)s_a[tokC] * H + rbase + rA;
            y1 = Y + (size_t)s_a[tokC + 1] * H + rbase + rA;
        }
        if (k + DN_NSTAGE - 1 < DN_STAGES) issue(k + DN_NSTAGE - 1);
        else cp_async_commit();
        const int sb = k & 1;
        const uint8_t *rowA = sm + (k % DN_NSTAGE) * DN_STAGE_B + 176 * rA, *rowB = rowA + 8 * 176;
        const uint4 hA = *(const uint4 *)rowA, hB = *(const uint4 *)rowB;
        const uint32_t qhA0 = lds32(rowA + 16 + 4 * q), qhA1 = lds32(rowA + 32 + 4 * q);
        const uint32_t qhB0 = lds32(rowB + 16 + 4 * q), qhB1 = lds32(rowB + 32 + 4 * q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t wA0 = lds32(rowA + 48 + 32 * j + 4 * q), wA1 = lds32(rowA + 64 + 32 * j + 4 * q);
            const uint32_t wB0 = lds32(rowB + 48 + 32 * j + 4 * q), wB1 = lds32(rowB + 64 + 32 * j + 4 * q);
            const int sl = 2 * j, sh = 2 * j + 1;
            const uint32_t alo[4] = {(wA0 & M4) | (((qhA0 >> sl) & 0x01010101u) << 4),
                                     (wB0 & M4) | (((qhB0 >> sl) & 0x01010101u) << 4),
                                     (wA1 & M4) | (((qhA1 >> sl) & 0x01010101u) << 4),
                                     (wB1 & M4) | (((qhB1 >> sl) & 0x01010101u) << 4)};
            const uint32_t ahi[4] = {((wA0 >> 4) & M4) | (((qhA0 >> sh) & 0x01010101u) << 4),
                                     ((wB0 >> 4) & M4) | (((qhB0 >> sh) & 0x01010101u) << 4),
                                     ((wA1 >> 4) & M4) | (((qhA1 >> sh) & 0x01010101u) << 4),
                                     ((wB1 >> 4) & M4) | (((qhB1 >> sh) & 0x01010101u) << 4)};
            const uint8_t *xs = xb + 256 * sb + 64 * j;
            int clo[4], chi[4];
            mma_s8(clo, alo, lds32(xs + 4 * q), lds32(xs + 16 + 4 * q));
            mma_s8(chi, ahi, lds32(xs + 32 + 4 * q), lds32(xs + 48 + 4 * q));
            const KScales kA = kq_scales(hA, j), kB = kq_scales(hB, j);
            const float4 d0 = *(const float4 *)(dsb + 16 * (4 * sb + j));
            const float4 d1 = *(const float4 *)(dsb + DN_AD_LD + 16 * (4 * sb + j));
            float v[4];
            v[0] = kq_item(kA, d0, clo[0], chi[0]);
            v[1] = kq_item(kA, d1, clo[1], chi[1]);
            v[2] = kq_item(kB, d0, clo[2], chi[2]);
            v[3] = kq_item(kB, d1, clo[3], chi[3]);
            /* decode tree: (sb0 + sb1) per item, then (j0 + j2) + (j1 + j3) */
#pragma unroll
            for (int o = 0; o < 4; o++) p0[j][o] = sb == 0 ? v[o] : p0[j][o] + v[o];
        }
        if (sb == 1) {
            const int ro = DN_ROWS * (k >> 1);
            float f[4];
#pragma unroll
            for (int o = 0; o < 4; o++) f[o] = (p0[0][o] + p0[2][o]) + (p0[1][o] + p0[3][o]);
            const float w0 = s_w[tokC], w1 = s_w[tokC + 1];
            if (st0) { st_hint(y0 + ro, w0 * f[0], pol_y); st_hint(y0 + ro + 8, w0 * f[2], pol_y); }
            if (st1) { st_hint(y1 + ro, w1 * f[1], pol_y); st_hint(y1 + ro + 8, w1 * f[3], pol_y); }
        }
    }
    cp_async_wait<0>();
}

/* ================================================================ reduce */
#ifndef MPF_DISCARD
#define MPF_DISCARD 1
#endif
constexpr int RD_NT = 256;
__global__ void __launch_bounds__(RD_NT) mpf_reduce(const rq_expert_ptrs *__restrict__ table, int layer, int n_exp,
                                                   const int *__restrict__ ids, const float *__restrict__ Y,
                                                   float *__restrict__ out) {
    __shared__ int s_ok[TOPK];
    const int t = blockIdx.x;
    if (threadIdx.x < TOPK) {
        const int x = ids[TOPK * t + threadIdx.x];
        s_ok[threadIdx.x] = x >= 0 && x < n_exp && resident(table, (size_t)layer * n_exp, x);
    }
    __syncthreads();
    for (int c = threadIdx.x; c < H / 4; c += RD_NT) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int k = 0; k < TOPK; k++) {
            if (!s_ok[k]) continue;
            const float4 v = __ldcs((const float4 *)(Y + (size_t)(TOPK * t + k) * H) + c);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        ((float4 *)(out + (size_t)t * H))[c] = s;
    }
#if MPF_DISCARD
    /* Y is dead now: drop its L2 lines without write-back */
    __syncthreads();
    for (int i = threadIdx.x; i < TOPK * (H / 32); i += RD_NT) {
        const int k = i / (H / 32);
        if (s_ok[k]) asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(Y + (size_t)(TOPK * t + k) * H + 32 * (i % (H / 32))) : "memory");
    }
#endif
}

} /* namespace */

/* ================================================================ API    */
extern "C" size_t rq_moe_prefill_ws_bytes(int T_max) {
    if (T_max < 1) T_max = 1;
    return ws_layout(T_max, nullptr, nullptr);
}

extern "C" int rq_moe_prefill(const rq_expert_ptrs *table, int layer, int n_experts, int T, const int *ids,
                              const float *w, const void *xq, float *out, void *ws, cudaStream_t s) {
    if (!table || !ids || !w || !xq || !out || !ws || layer < 0 || T < 1 || T > RQ_MOE_PREFILL_MAX_T ||
        n_experts < TOPK || n_experts > RQ_MOE_PREFILL_MAX_EXPERTS || ((uintptr_t)xq & 15) || ((uintptr_t)out & 15) ||
        ((uintptr_t)ws & 255))
        return -1;
    Ws p;
    ws_layout(T, &p, (uint8_t *)ws);
    const int A = TOPK * T;
    const int nw = max_work(A, n_experts);
    const size_t gsm = ((GRP_NW * n_experts * 2 + 15) & ~15) + 12 * (size_t)n_experts + n_experts;
    mpf_group<<<1, GRP_NT, gsm, s>>>(table, layer, n_experts, ids, A, nw, p.gidx, p.work);
    mpf_gate_up<<<dim3(GU_TILES, nw), GU_NT, GU_SMEM, s>>>(p.work, p.gidx,
                                                           (const uint8_t *)xq, p.hq);
    mpf_down<<<dim3(DN_TILES, nw), DN_NT, DN_SMEM, s>>>(p.work, p.gidx, w, p.hq, p.y);
    mpf_reduce<<<T, RD_NT, 0, s>>>(table, layer, n_experts, ids, p.y, out);
    return 0;
}
