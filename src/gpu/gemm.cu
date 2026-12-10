/*
 * gemm.cu — int8 tensor-core GEMM (Q8_0 weights x q8 activations) for the
 * dense prefill projections.  See gemm.cuh for the API.
 *
 * Design (RTX 4060 Ti, sm_89: 34 SMs, ~176 int8 dense TOPS, 288 GB/s):
 *  - mma.sync.m16n8k32.s8.s8.s32: M = weight rows, N = tokens, one k-step =
 *    one Q8_0 block of W and one q8 block of x.  Each k-block's int32 result
 *    is scaled in fp32 and accumulated (exact per-block like the dp4a path).
 *  - Scale epilogue in 2 FFMA per output element, no I2F: the mma C input is
 *    the int 0x4B400000 (= fp32 1.5*2^23), so the int32 result reinterpreted
 *    as fp32 is exactly 12582912 + c (|c| <= 520192 < 2^22).  Then
 *        tmp = fma(that, dw, -12582912*dw) = round(c * dw)  exactly as
 *              (float)c * dw, because 12582912*dw (fp16 dw: 11-bit mantissa
 *              times 3*2^22) is exact in fp32, so the fma adds two exact terms;
 *        acc = fma(tmp, dx, acc).
 *  - CTA tile BM rows x BN tokens (64x32 / 128x64 / 128x128, picked per
 *    launch by a fitted roofline cost model, see plan_cost), pipeline stage
 *    = 4 Q8_0 blocks (128 k).
 *    Weights: a row's stage segment is 136 bytes at 136*s from a 16-aligned
 *    row start (cols % 256 == 0), i.e. 8-aligned; it is fetched as a 144-byte
 *    16-aligned window (9 x 16 B cp.async) into a 144-byte smem row slot, the
 *    data starting at byte off = 8*(s&1).  A fragments are read straight from
 *    that raw block layout: blocks 0 and 2 of a stage have their quants at a
 *    2 mod 4 offset (two 32-bit LDS + funnel shift per register), blocks 1 and
 *    3 are 4-aligned.  Row slot = 36 words -> conflict-free (bank 4g + t).
 *    Activations: quants 128 B per token per stage with a 16-B chunk XOR
 *    swizzle (chunk ^ (token & 7)) -> conflict-free ldmatrix.x4 for the B
 *    fragments; the (d, d*sum) pairs are copied alongside (32 B per token).
 *  - cp.async multi-stage pipeline (ST stages), one __syncthreads per stage;
 *    all mma of a k-block are issued before its scale epilogue.
 *  - Split-K (launches with less than one wave of CTAs, e.g. 256x8192):
 *    partial tiles in a static 8 MB device workspace, the last-arriving
 *    split of a tile sums them in split order (deterministic) and resets the
 *    tile's arrival counter.  Consequence: two split-K launches must not run
 *    concurrently on different streams (the runner uses one stream).
 *  - Tails: rows / tokens past the end are zero-filled (cp.async src-size 0,
 *    no memory read: loading a clamped duplicate row instead made all those
 *    lanes hit one address and cost up to 2x) and guarded on store.
 *  - Multi-matrix launch: CTA ranges per matrix, CTA order (matrix, row tile,
 *    token tile) with the token tile fastest -> the CTAs that share a weight
 *    tile run together and the weights come from DRAM ~once.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>

#include "../rq_format.h"
#include "gemm.cuh"

#define BIAS_I  0x4B400000        /* fp32 12582912.0f                      */
#define BIAS_F  12582912.0f

struct GemmParams {
    const uint8_t *W[RQ_GEMV_MAX_MATS];
    float *y[RQ_GEMV_MAX_MATS];
    int rows[RQ_GEMV_MAX_MATS];
    int ldy[RQ_GEMV_MAX_MATS];
    int cta_end[RQ_GEMV_MAX_MATS];   /* exclusive prefix of CTA counts      */
    int tile0[RQ_GEMV_MAX_MATS];     /* global index of the matrix's first tile (split-K) */
    int nd, cols, T, ntiles, qstride;
    int splits;                      /* split-K factor (1 = none)           */
    const int8_t *xq;
    float *ws;                       /* split-K partials                    */
    unsigned *cnt;                   /* split-K arrival counters (self-resetting) */
};

/* split-K workspace: static device memory (no allocation at launch time) */
#define WS_FLOATS (2u << 20)          /* 8 MB of partial tiles                */
#define WS_TILES  4096
__device__ float g_gemm_ws[WS_FLOATS];
__device__ unsigned g_gemm_cnt[WS_TILES];

/* ================================================================ helpers */
__device__ __forceinline__ void cp16(void *smem, const void *gmem, int src_bytes) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t lds32(const uint8_t *p) { return *(const uint32_t *)p; }
__device__ __forceinline__ float lds_h(const uint8_t *p) {
    return __half2float(__ushort_as_half(*(const unsigned short *)p));
}
__device__ __forceinline__ void ldsm_x4(const uint8_t *p, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void mma_s8(int &d0, int &d1, int &d2, int &d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                       uint32_t a3, uint32_t b0, uint32_t b1, int c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c));
}

/* ================================================================= kernel */
/* KB = Q8_0 blocks per pipeline stage (2 or 4).  Per stage and row the weight
 * segment is SEG = 34*KB bytes at SEG*s from a 16-aligned row start, i.e. at
 * a 16-byte misalignment off(s) = (SEG*s) & 15 (KB=4: 0/8, KB=2: 0/4/8/12);
 * it is fetched as the 16-aligned window [start-off, ...) of W_SROW bytes. */
template <int BM, int BN, int WM, int WN, int ST, int KB, bool Q6 = false>
struct Cfg {
    static constexpr int NTH = WM * WN * 32;
    static constexpr int TM = BM / WM, TN = BN / WN;
    static constexpr int MT = TM / 16, NT = TN / 8;
    /* Q6: a stage of 128 k = two RQ_Q6_P blocks (52 B each) per row, 104 B at 104*s, fetched as a 112-B
     * window (28 words per row slot: banks -4g + t, conflict-free); every quant word is 4-aligned.   */
    static constexpr int SEG = Q6 ? 104 : 34 * KB;
    static constexpr int W_SROW = Q6 ? 112 : (KB == 4 ? 144 : 80);      /* 36 / 20 words: conflict-free A loads */
    static constexpr int WCH = W_SROW / 16;                 /* 16-B chunks per row and stage        */
    static constexpr int X_SROW = 32 * KB, XCH = 2 * KB;    /* quants per token per stage           */
    static constexpr int D_SROW = 8 * KB;                   /* (d, d*s) pairs per token per stage   */
    static constexpr int W_BYTES = BM * W_SROW, X_BYTES = BN * X_SROW, D_BYTES = BN * D_SROW;
    static constexpr int STAGE = W_BYTES + X_BYTES + D_BYTES;
    static constexpr int SMEM = ST * STAGE;
    static_assert(TM % 16 == 0 && TN % 16 == 0, "warp tile");
    static_assert(KB == 2 || KB == 4, "KB");
    static_assert(!Q6 || KB == 4, "Q6 needs 128-k stages");
    static_assert(16 * (WCH - 1) < SEG && SEG + (KB == 4 ? 8 : 12) <= W_SROW, "window");
};
/* swizzled 16-B chunk position of chunk c of token row n (conflict-free ldmatrix) */
template <int KB> __device__ __forceinline__ int xswz(int n, int c) {
    return KB == 4 ? (c ^ (n & 7)) : (c ^ ((n >> 1) & 3));
}

/* SPLIT: split-K variant (p.splits > 1).  A separate instantiation: the
 * mere presence of the split epilogue costs ~7% in the main loop.          */
template <int BM, int BN, int WM, int WN, int ST, int KB, bool SPLIT, bool Q6 = false>
__global__ void __launch_bounds__(WM * WN * 32) gemm_q8_kernel(const __grid_constant__ GemmParams p) {
    typedef Cfg<BM, BN, WM, WN, ST, KB, Q6> C;
    constexpr int NTH = C::NTH, MT = C::MT, NT = C::NT, WCH = C::WCH, XCH = C::XCH;
    extern __shared__ __align__(16) uint8_t smem[];

    int d = 0;
    while ((int)blockIdx.x >= p.cta_end[d]) d++;
    const int local = (int)blockIdx.x - (d ? p.cta_end[d - 1] : 0);
    const int splits = SPLIT ? p.splits : 1;
    const int ntl = local % p.ntiles, msp = local / p.ntiles;   /* CTA order: (row tile, split, token tile) */
    const int mt = msp / splits, sp = msp - (msp / splits) * splits;
    const int row0 = mt * BM, tok0 = ntl * BN;
    const int rows = p.rows[d], T = p.T, cols = p.cols;
    const size_t rb = Q6 ? (size_t)(cols >> 6) * 52 : (size_t)(cols >> 5) * 34;
    const uint8_t *W = p.W[d];
    const int8_t *xq = p.xq;
    const int qstride = p.qstride;
    const int nst_all = cols / (32 * KB);
    const int s_beg = (int)((long)nst_all * sp / splits), nst = (int)((long)nst_all * (sp + 1) / splits) - s_beg;
    const int tid = threadIdx.x;

    /* Loader: the (source offset, smem offset) of every 16-byte chunk this
     * thread copies are the same for all stages up to a per-stage shift, so
     * they are computed once (consecutive threads -> consecutive chunks of a
     * row / token: coalesced).                                             */
    constexpr int NW = (BM * WCH + NTH - 1) / NTH, NX = (BN * XCH + NTH - 1) / NTH;
    constexpr int ND = (BN * KB / 2 + NTH - 1) / NTH;
    uint32_t wg[NW], wsm[NW], xg[NX], xsm[NX], dg[ND], dsm[ND];
    bool wl[NW], wv[NW], xv[NX], dv[ND];
#pragma unroll
    for (int k = 0; k < NW; k++) {
        const int i = tid + k * NTH;
        const int r = i / WCH, c = i - WCH * (i / WCH);
        const int gr = min(row0 + r, rows - 1);
        wg[k] = (uint32_t)((size_t)gr * rb) + 16 * c;
        wsm[k] = r * C::W_SROW + 16 * c;
        wl[k] = c == WCH - 1;
        wv[k] = row0 + r < rows;
    }
#pragma unroll
    for (int k = 0; k < NX; k++) {
        const int i = tid + k * NTH;
        const int n = i / XCH, c = i % XCH;
        const int tk = min(tok0 + n, T - 1);
        xg[k] = (uint32_t)tk * qstride + 16 * c;
        xsm[k] = C::W_BYTES + n * C::X_SROW + 16 * xswz<KB>(n, c);
        xv[k] = tok0 + n < T;
    }
#pragma unroll
    for (int k = 0; k < ND; k++) {
        const int i = tid + k * NTH;
        const int n = i / (KB / 2), c = i % (KB / 2);
        const int tk = min(tok0 + n, T - 1);
        dg[k] = (uint32_t)tk * qstride + cols + 16 * c;
        dsm[k] = C::W_BYTES + C::X_BYTES + n * C::D_SROW + 16 * c;
        dv[k] = tok0 + n < T;
    }
    auto issue = [&](int s, int buf) {
        uint8_t *sb = smem + buf * C::STAGE;
        const int off = (C::SEG * s) & 15;
        const int last = off + C::SEG - 16 * (WCH - 1);   /* valid bytes of the last chunk */
        const uint8_t *wb = W + (size_t)C::SEG * s - off;
        const int8_t *xb = xq + 32 * KB * s, *db = xq + 8 * KB * s;
#pragma unroll
        for (int k = 0; k < NW; k++)
            if ((BM * WCH) % NTH == 0 || tid + k * NTH < BM * WCH)
                cp16(sb + wsm[k], wb + wg[k], wv[k] ? (wl[k] ? last : 16) : 0);
#pragma unroll
        for (int k = 0; k < NX; k++)
            if ((BN * XCH) % NTH == 0 || tid + k * NTH < BN * XCH) cp16(sb + xsm[k], xb + xg[k], xv[k] ? 16 : 0);
#pragma unroll
        for (int k = 0; k < ND; k++)
            if ((BN * KB / 2) % NTH == 0 || tid + k * NTH < BN * KB / 2) cp16(sb + dsm[k], db + dg[k], dv[k] ? 16 : 0);
    };

    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WN, wn = warp - (warp / WN) * WN;
    const int g = lane >> 2, t = lane & 3;
    const int bias = BIAS_I;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;

#pragma unroll
    for (int i = 0; i < ST - 1; i++) {
        if (i < nst) issue(s_beg + i, i);
        cp_commit();
    }

    /* per-lane constant parts of the smem addresses */
    const int xrow_ld = wn * C::TN + ((lane >> 4) << 3) + (lane & 7);  /* token row of this lane's ldmatrix address */
    const int xkh = (lane >> 3) & 1;                                    /* k half (16 B chunk) of that address      */
    const int dtok = wn * C::TN + 2 * t;
    const int wrow = wm * C::TM + g;

    for (int i = 0; i < nst; i++) {
        const int s = s_beg + i;   /* absolute stage (k offset), i: position in this CTA's pipeline */
        cp_wait<ST - 2>();
        __syncthreads();
        if (i + ST - 1 < nst) issue(s + ST - 1, (i + ST - 1) % ST);
        cp_commit();

        const int buf = i % ST;
        const uint8_t *sW = smem + buf * C::STAGE + ((C::SEG * s) & 15);
        const uint8_t *sX = smem + buf * C::STAGE + C::W_BYTES;
        const float *sD = (const float *)(sX + C::X_BYTES);

        /* activation scales of this stage: d of block jj of token (dtok + ni*8 + u) */
        float dxs[NT][2][KB];
#pragma unroll
        for (int ni = 0; ni < NT; ni++)
#pragma unroll
            for (int u = 0; u < 2; u++)
#pragma unroll
                for (int h = 0; h < KB / 2; h++) {
                    const float4 v = *(const float4 *)(sD + (dtok + ni * 8 + u) * (2 * KB) + 4 * h);
                    dxs[ni][u][2 * h] = v.x;
                    dxs[ni][u][2 * h + 1] = v.z;
                }

#pragma unroll
        for (int jj = 0; jj < KB; jj++) {
            uint32_t b[NT][2];
#pragma unroll
            for (int nj = 0; nj < NT / 2; nj++) {
                const int n = xrow_ld + nj * 16;
                ldsm_x4(sX + n * C::X_SROW + 16 * xswz<KB>(n, 2 * jj + xkh), b[2 * nj][0], b[2 * nj][1],
                        b[2 * nj + 1][0], b[2 * nj + 1][1]);
            }
            uint32_t a[MT][4];
            float dw[MT][2], nb[MT][2];
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
                const uint8_t *r0p = sW + (wrow + mi * 16) * C::W_SROW;
                const uint8_t *r1p = r0p + 8 * C::W_SROW;
                if (Q6) {
                    /* 32-k block jj = half h of Q6_P block jj/2: q = (ql >> 4h) & 15 | qh bits (2j, 2j+1) << 4,
                     * j = 2h (+1 for k >= 16); value q - 32 (exactly the Q8_0 expansion) */
                    const int base = 52 * (jj >> 1), h = jj & 1;
                    const uint8_t *rp[2] = {r0p, r1p};
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const uint32_t l0 = lds32(rp[u] + base + 4 + 4 * t), l1 = lds32(rp[u] + base + 20 + 4 * t);
                        const uint32_t hb = lds32(rp[u] + base + 36 + 4 * t);
                        const uint32_t q0 = ((l0 >> (4 * h)) & 0x0F0F0F0Fu) | (((hb >> (4 * h)) & 0x03030303u) << 4);
                        const uint32_t q1 = ((l1 >> (4 * h)) & 0x0F0F0F0Fu) | (((hb >> (4 * h + 2)) & 0x03030303u) << 4);
                        a[mi][u] = __vsubss4(q0, 0x20202020u);
                        a[mi][u + 2] = __vsubss4(q1, 0x20202020u);
                    }
                    dw[mi][0] = lds_h(r0p + base + 2 * h); dw[mi][1] = lds_h(r1p + base + 2 * h);
                    nb[mi][0] = dw[mi][0] * -BIAS_F; nb[mi][1] = dw[mi][1] * -BIAS_F;
                    continue;
                }
                const int q = 34 * jj + 2 + 4 * t;   /* quants of block jj, this lane's 4 k's */
                if (((34 * jj + 2) & 3) == 0) {      /* odd blocks: 4-aligned */
                    a[mi][0] = lds32(r0p + q); a[mi][2] = lds32(r0p + q + 16);
                    a[mi][1] = lds32(r1p + q); a[mi][3] = lds32(r1p + q + 16);
                } else {                             /* even blocks: 2 mod 4 */
                    a[mi][0] = __funnelshift_r(lds32(r0p + q - 2), lds32(r0p + q + 2), 16);
                    a[mi][2] = __funnelshift_r(lds32(r0p + q + 14), lds32(r0p + q + 18), 16);
                    a[mi][1] = __funnelshift_r(lds32(r1p + q - 2), lds32(r1p + q + 2), 16);
                    a[mi][3] = __funnelshift_r(lds32(r1p + q + 14), lds32(r1p + q + 18), 16);
                }
                dw[mi][0] = lds_h(r0p + 34 * jj); dw[mi][1] = lds_h(r1p + 34 * jj);
                nb[mi][0] = dw[mi][0] * -BIAS_F; nb[mi][1] = dw[mi][1] * -BIAS_F;
            }
            {
                /* all mma of this k-block first, then the scale epilogue: keeps
                 * MT*NT independent IMMA in flight (latency hiding with 2 warps
                 * per scheduler) */
                int cc[MT][NT][4];
#pragma unroll
                for (int mi = 0; mi < MT; mi++)
#pragma unroll
                    for (int ni = 0; ni < NT; ni++)
                        mma_s8(cc[mi][ni][0], cc[mi][ni][1], cc[mi][ni][2], cc[mi][ni][3], a[mi][0], a[mi][1],
                               a[mi][2], a[mi][3], b[ni][0], b[ni][1], bias);
#pragma unroll
                for (int mi = 0; mi < MT; mi++)
#pragma unroll
                    for (int ni = 0; ni < NT; ni++) {
                        const float x0 = dxs[ni][0][jj], x1 = dxs[ni][1][jj];
                        acc[mi][ni][0] = fmaf(fmaf(__int_as_float(cc[mi][ni][0]), dw[mi][0], nb[mi][0]), x0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(fmaf(__int_as_float(cc[mi][ni][1]), dw[mi][0], nb[mi][0]), x1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(fmaf(__int_as_float(cc[mi][ni][2]), dw[mi][1], nb[mi][1]), x0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(fmaf(__int_as_float(cc[mi][ni][3]), dw[mi][1], nb[mi][1]), x1, acc[mi][ni][3]);
                    }
            }
        }
    }
    cp_wait<0>();

    if (SPLIT) {
        /* split-K: every split stores its partial tile (thread-private layout,
         * coalesced); the last split to arrive sums the partials in split order
         * 0, 1, ... (deterministic, independent of the arrival order), writes y
         * and resets the tile's counter for the next launch.                 */
        constexpr int NACC = MT * NT * 4;
        const int tile = p.tile0[d] + mt * p.ntiles + ntl;
        float *part = p.ws + (size_t)tile * splits * (NACC * NTH);
        float *mine = part + (size_t)sp * (NACC * NTH);
#pragma unroll
        for (int mi = 0; mi < MT; mi++)
#pragma unroll
            for (int ni = 0; ni < NT; ni++)
#pragma unroll
                for (int e = 0; e < 4; e++) __stcg(mine + ((mi * NT + ni) * 4 + e) * NTH + tid, acc[mi][ni][e]);
        __threadfence();
        __syncthreads();
        __shared__ int s_last;
        if (tid == 0) s_last = atomicAdd(p.cnt + tile, 1u) == (unsigned)(splits - 1);
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        /* split-outer loop: NACC independent loads in flight per split */
        for (int q = 0; q < splits; q++) {
            const float *pq = part + (size_t)q * (NACC * NTH) + tid;
#pragma unroll
            for (int mi = 0; mi < MT; mi++)
#pragma unroll
                for (int ni = 0; ni < NT; ni++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const float v = __ldcg(pq + ((mi * NT + ni) * 4 + e) * NTH);
                        acc[mi][ni][e] = q ? acc[mi][ni][e] + v : v;
                    }
        }
        if (tid == 0) p.cnt[tile] = 0;
    }

    float *y = p.y[d];
    const int ldy = p.ldy[d];
#pragma unroll
    for (int mi = 0; mi < MT; mi++) {
        const int r = row0 + wrow + mi * 16;
#pragma unroll
        for (int ni = 0; ni < NT; ni++) {
            const int tk = tok0 + dtok + ni * 8;
            if (tk < T) {
                if (r < rows) y[(size_t)tk * ldy + r] = acc[mi][ni][0];
                if (r + 8 < rows) y[(size_t)tk * ldy + r + 8] = acc[mi][ni][2];
            }
            if (tk + 1 < T) {
                if (r < rows) y[(size_t)(tk + 1) * ldy + r] = acc[mi][ni][1];
                if (r + 8 < rows) y[(size_t)(tk + 1) * ldy + r + 8] = acc[mi][ni][3];
            }
        }
    }
}

/* ============================================================= host side */
/* tile configurations: BM, BN, warps_m, warps_n, stages, blocks per stage
 * (KB = 2 and a 256x128 tile with 64x64 warp tiles were benchmarked slower;
 *  only KB = 4 is instantiated).                                            */
#ifndef CFG0
#define CFG0  64,  32, 2, 2, 3, 4    /*  4 warps, warp tile 32x16           */
#endif
#define CFG1 128,  64, 4, 2, 3, 4    /*  8 warps, warp tile 32x32           */
#define CFG2 128, 128, 2, 4, 2, 4    /*  8 warps, warp tile 64x32           */
#define NCFG 3

static int g_gemm_init = 0;
static int gemm_cfg_override = -1;   /* env RQ_GEMM_CFG / rq_gemm_force_cfg */
extern "C" void rq_gemm_force_cfg(int cfg) { gemm_cfg_override = cfg; }

static int g_nsm = 34, g_occ[NCFG] = {1, 1, 1}, g_split_override = 0;
extern "C" void rq_gemm_force_split(int splits) { g_split_override = splits; }
static float *g_ws = 0;
static unsigned *g_cnt = 0;

template <int BM, int BN, int WM, int WN, int ST, int KB> static void gemm_occ(int i) {
    /* the Q6 variant has the same smem/threads (its W slot is smaller); occupancy taken from Q8_0 */
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, gemm_q8_kernel<BM, BN, WM, WN, ST, KB, false>,
                                                  Cfg<BM, BN, WM, WN, ST, KB>::NTH, Cfg<BM, BN, WM, WN, ST, KB>::SMEM);
    g_occ[i] = n > 0 ? n : 1;
}

template <int BM, int BN, int WM, int WN, int ST, int KB> static void gemm_set_attr() {
    cudaFuncSetAttribute(gemm_q8_kernel<BM, BN, WM, WN, ST, KB, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         Cfg<BM, BN, WM, WN, ST, KB>::SMEM);
    cudaFuncSetAttribute(gemm_q8_kernel<BM, BN, WM, WN, ST, KB, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         Cfg<BM, BN, WM, WN, ST, KB>::SMEM);
    cudaFuncSetAttribute(gemm_q8_kernel<BM, BN, WM, WN, ST, KB, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         Cfg<BM, BN, WM, WN, ST, KB, true>::SMEM);
    cudaFuncSetAttribute(gemm_q8_kernel<BM, BN, WM, WN, ST, KB, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         Cfg<BM, BN, WM, WN, ST, KB, true>::SMEM);
}

extern "C" int rq_gemm_init(void) {
    if (g_gemm_init) return 0;
    /* only this function's own calls decide success (an unrelated pending
     * error from earlier work must not make init fail, nor be swallowed into
     * a "done" state); init is retried on the next call if it failed.     */
    gemm_set_attr<CFG0>();
    gemm_set_attr<CFG1>();
    gemm_set_attr<CFG2>();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    if (cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || g_nsm < 1) return -1;
    gemm_occ<CFG0>(0); gemm_occ<CFG1>(1); gemm_occ<CFG2>(2);
    void *ws = 0, *cnt = 0;
    if (cudaGetSymbolAddress(&ws, g_gemm_ws) != cudaSuccess || cudaGetSymbolAddress(&cnt, g_gemm_cnt) != cudaSuccess)
        return -1;
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, gemm_q8_kernel<CFG1, false>) != cudaSuccess ||
        fa.maxDynamicSharedSizeBytes < Cfg<CFG1>::SMEM)   /* the opt-in did not take */
        return -1;
    g_ws = (float *)ws; g_cnt = (unsigned *)cnt;
    { const char *e = getenv("RQ_GEMM_SPLIT"); if (e) g_split_override = atoi(e); }
    { const char *e = getenv("RQ_GEMM_CFG"); if (e) gemm_cfg_override = atoi(e); }
    g_gemm_init = 1;
    return 0;
}

/* ---------------------------------------------------- launch planning
 * Split-K when the launch has less than one wave of CTAs: double the split
 * while the CTAs still fit in one wave, every split keeps >= 4 pipeline
 * stages (512 k) and the partials fit in the workspace.                   */
static const int cfg_bm[NCFG] = {64, 128, 128}, cfg_bn[NCFG] = {32, 64, 128};

static int plan_split(int cfg, int tiles, int nst) {
    const int slots = g_nsm * g_occ[cfg];
    int sp = 1;
    if (g_split_override > 0) sp = g_split_override;
    else
        while (sp < 8 && tiles * sp * 2 <= slots && nst / (sp * 2) >= 4) sp *= 2;
    if (sp > nst) sp = nst;
    if (sp > 1 && (tiles > WS_TILES || (size_t)tiles * sp * cfg_bm[cfg] * cfg_bn[cfg] > WS_FLOATS || !g_ws)) sp = 1;
    return sp;
}

/* Estimated time (us) of a launch with configuration cfg: a roofline of
 *   DRAM: weights + activations + outputs at 235 GB/s (effective), and
 *   compute: waves * (stages per CTA * t_stage + per-CTA overhead)
 * plus 1.82 us per split for split-K; the constants were fitted to the
 * bench_gpu_gemm "tune" sweep (9 shapes x 11 T x 3 configurations: the
 * choice is within 9% of the best configuration everywhere, 0.3% on
 * average).                                                                */
static double plan_cost(int cfg, const GemmParams &p, double bytes) {
    static const double t_stage[NCFG] = {1.4, 1.26, 2.3}, t_cta[NCFG] = {0.86, 4.1, 3.3};
    const int nst = p.cols / 128, ntl = (p.T + cfg_bn[cfg] - 1) / cfg_bn[cfg];
    int tiles = 0;
    for (int d = 0; d < p.nd; d++) tiles += (p.rows[d] + cfg_bm[cfg] - 1) / cfg_bm[cfg] * ntl;
    const int sp = plan_split(cfg, tiles, nst), slots = g_nsm * g_occ[cfg];
    const int waves = (tiles * sp + slots - 1) / slots;
    const double comp = waves * ((double)nst / sp * t_stage[cfg] + t_cta[cfg]);
    const double dram = bytes / 235e3;
    return (comp > dram ? comp : dram) + (sp > 1 ? 1.82 * sp : 0.0);
}

template <int BM, int BN, int WM, int WN, int ST, int KB, bool Q6>
static int gemm_launch(GemmParams &p, int cfg, cudaStream_t s) {
    typedef Cfg<BM, BN, WM, WN, ST, KB, Q6> C;
    static_assert(KB == 4, "plan_* assume 128-k stages");
    p.ntiles = (p.T + BN - 1) / BN;
    int tiles = 0;
    for (int d = 0; d < p.nd; d++) {
        p.tile0[d] = tiles;
        tiles += (p.rows[d] + BM - 1) / BM * p.ntiles;
    }
    const int sp = plan_split(cfg, tiles, p.cols / (32 * KB));
    p.splits = sp; p.ws = g_ws; p.cnt = g_cnt;
    int ctas = 0;
    for (int d = 0; d < p.nd; d++) {
        ctas += (p.rows[d] + BM - 1) / BM * p.ntiles * sp;
        p.cta_end[d] = ctas;
    }
    if (sp > 1) gemm_q8_kernel<BM, BN, WM, WN, ST, KB, true, Q6><<<ctas, C::NTH, C::SMEM, s>>>(p);
    else gemm_q8_kernel<BM, BN, WM, WN, ST, KB, false, Q6><<<ctas, C::NTH, C::SMEM, s>>>(p);
    return 0;
}

extern "C" int rq_gemm_q8_0_multi(const rq_gemv_mat *mats, int n_mats, int cols, int T, const void *xq,
                                  cudaStream_t s) {
    if (n_mats < 1 || n_mats > RQ_GEMV_MAX_MATS || T < 1 || cols <= 0 || cols % 256 || !xq) return -1;
    if (((uintptr_t)xq & 15) != 0) return -1;
    /* the kernel keeps per-thread source offsets in 32 bits */
    if ((size_t)T * rq_q8_bytes(cols) > RQ_GEMM_MAX_OFFSET) return -1;
    if (!g_gemm_init && rq_gemm_init()) return -1;
    GemmParams p;
    p.nd = n_mats; p.cols = cols; p.T = T; p.xq = (const int8_t *)xq; p.qstride = (int)rq_q8_bytes(cols);
    double bytes = (double)T * p.qstride;
    const int ty = mats[0].type;
    if (ty != RQ_Q8_0 && ty != RQ_Q6_P) return -1;
    const size_t rbytes = ty == RQ_Q6_P ? (size_t)cols / 64 * 52 : (size_t)cols / 32 * 34;
    for (int d = 0; d < n_mats; d++) {
        const rq_gemv_mat *m = &mats[d];
        if (m->type != ty || m->rows < 1 || !m->W || !m->y || ((uintptr_t)m->W & 15)) return -1;
        if ((size_t)m->rows * rbytes > RQ_GEMM_MAX_OFFSET) return -1;
        p.W[d] = (const uint8_t *)m->W;
        p.y[d] = m->y;
        p.rows[d] = m->rows;
        p.ldy[d] = m->ldy > 0 ? m->ldy : m->rows;
        bytes += (double)m->rows * rbytes + 4.0 * T * m->rows;
    }
    for (int d = n_mats; d < RQ_GEMV_MAX_MATS; d++) {
        p.W[d] = 0; p.y[d] = 0; p.rows[d] = 1; p.ldy[d] = 0; p.cta_end[d] = 0x7fffffff; p.tile0[d] = 0;
    }
    int cfg = 0;
    if (gemm_cfg_override >= 0 && gemm_cfg_override < NCFG) cfg = gemm_cfg_override;
    else {
        double best = plan_cost(0, p, bytes);
        for (int c = 1; c < NCFG; c++) {
            const double e = plan_cost(c, p, bytes);
            if (e < best) { best = e; cfg = c; }
        }
    }
    if (ty == RQ_Q6_P) switch (cfg) {
    case 0: return gemm_launch<CFG0, true>(p, 0, s);
    case 1: return gemm_launch<CFG1, true>(p, 1, s);
    default: return gemm_launch<CFG2, true>(p, 2, s);
    }
    switch (cfg) {
    case 0: return gemm_launch<CFG0, false>(p, 0, s);
    case 1: return gemm_launch<CFG1, false>(p, 1, s);
    default: return gemm_launch<CFG2, false>(p, 2, s);
    }
}

extern "C" int rq_gemm_q8_0(const void *W, int rows, int cols, int T, const void *xq, float *y, int ldy,
                            cudaStream_t s) {
    rq_gemv_mat m = {W, y, RQ_Q8_0, rows, ldy > 0 ? ldy : rows};
    return rq_gemm_q8_0_multi(&m, 1, cols, T, xq, s);
}
