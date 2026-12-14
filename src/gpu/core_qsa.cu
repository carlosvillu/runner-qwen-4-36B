/*
 * core_qsa.cu — QSA attention (spec 03): q/k norms + RoPE, fp16 KV append,
 * indexer (queries, raw-key tail, pooled compressed keys), group scoring,
 * top-512 group selection (radix select, ties -> lower group index),
 * flash-decoding for T = 1, and the prefill driver (tensor-core attention
 * lives in core_fa.cu).
 */
#include "core_common.cuh"
#include "core_qsa.cuh"

/* ======================================================= per-row prep
 * grid (22 or 23, T), 128 threads.  pos = (d_pos ? *d_pos : P) + t.
 *  bx 0..15  q head h:  RMS(1+q_norm) + RoPE -> q32[t][h][256] and/or q16
 *  bx 16,17  k head g:  RMS(1+k_norm) + RoPE -> K cache; v -> V cache
 *  bx 18..21 indexer q head e: RMS(1+iq_norm) + RoPE -> qi[t][e][128]
 *  bx 22     (decode only) indexer key: tail slot pos%4; pooled key when the
 *            group completes (pos%4 == 3).                                 */
static __device__ __forceinline__ void store_f16x2(uint16_t *dst, float a, float b) {
    *reinterpret_cast<__half2 *>(dst) = __floats2half2_rn(a, b);
}

/* q8 KV: the 128 threads hold elements 2d, 2d+1 of a 256-row; 16 threads = one 32-block (half warp) */
static __device__ __forceinline__ void kv8_store(float a, float b, uint16_t *base, uint16_t *sc, size_t row, int d) {
    float m = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(QW_FULL_MASK, m, o));
    const __half hs = __float2half_rn(m / 127.0f);
    const float s = __half2float(hs), inv = s > 0.0f ? 1.0f / s : 0.0f;
    const int qa = max(-127, min(127, __float2int_rn(a * inv))), qb = max(-127, min(127, __float2int_rn(b * inv)));
    reinterpret_cast<char2 *>(reinterpret_cast<int8_t *>(base) + row * 256)[d] = make_char2((char)qa, (char)qb);
    if ((d & 15) == 0) sc[row * 8 + (d >> 4)] = __half_as_ushort(hs);
}

static __global__ void __launch_bounds__(128) k_qsa_prep(QsaArgs A, const int32_t *d_pos, int P) {
    __shared__ float x[QW_ATT_HEAD_DIM];
    __shared__ float sm[4];
    const int bx = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = (d_pos ? *d_pos : P) + t;
    const int rd = A.st.rdelta ? *A.st.rdelta : 0;
    int rt = pos - rd, rh = rt, rw = rt;
    if (!d_pos && A.st.rpos3) {
        const int32_t *r = A.st.rpos3 + 3 * (size_t)(pos - A.st.rpos_p0);
        rt = r[0]; rh = r[1]; rw = r[2];
    }
    if (bx < 18) {
        /* 256-dim heads: q (0..15) or k (16, 17) */
        const bool isq = bx < 16;
        const float *src = isq ? A.qg + (size_t)t * A.ld + bx * 512 : A.k + (size_t)t * A.ld + (bx - 16) * 256;
        const float *nw = isq ? A.w.q_norm : A.w.k_norm;
        const float v0 = src[d], v1 = src[d + 128];
        const float ss = block_sum<4>(v0 * v0 + v1 * v1, sm);
        const float r = rsqrtf(ss / 256.0f + QW_RMS_EPS);
        x[d] = v0 * r * (1.0f + nw[d]);
        x[d + 128] = v1 * r * (1.0f + nw[d + 128]);
        __syncthreads();
        if (d < 32) qw_rope_pair_smem3(x, rt, rh, rw, d);
        __syncthreads();
        if (isq) {
            if (A.q32) {
                float *q = A.q32 + ((size_t)t * 16 + bx) * 256;
                q[d] = x[d];
                q[d + 128] = x[d + 128];
            }
            if (A.q16 && d < 128) {
                uint16_t *q = A.q16 + ((size_t)t * 16 + bx) * 256;
                store_f16x2(q + 2 * d, x[2 * d], x[2 * d + 1]);
            }
        } else {
            const int g = bx - 16;
            const float *vs = A.v + (size_t)t * A.ld + g * 256;
            if (A.st.ks) {
                const size_t row = (size_t)g * A.st.max_ctx + pos;
                kv8_store(x[2 * d], x[2 * d + 1], A.st.k, A.st.ks, row, d);
                kv8_store(vs[2 * d], vs[2 * d + 1], A.st.v, A.st.vs, row, d);
            } else {
                uint16_t *kc = A.st.k + ((size_t)g * A.st.max_ctx + pos) * 256;
                store_f16x2(kc + 2 * d, x[2 * d], x[2 * d + 1]);
                uint16_t *vc = A.st.v + ((size_t)g * A.st.max_ctx + pos) * 256;
                store_f16x2(vc + 2 * d, vs[2 * d], vs[2 * d + 1]);
            }
        }
    } else if (bx < 22) {
        const int e = bx - 18;
        const float v0 = A.iqk[(size_t)t * A.ld + e * 128 + d];
        const float ss = block_sum<4>(v0 * v0, sm);
        x[d] = v0 * rsqrtf(ss / 128.0f + QW_RMS_EPS) * (1.0f + A.w.iq_norm[d]);
        __syncthreads();
        if (d < 32) qw_rope_pair_smem3(x, rt, rh, rw, d);
        __syncthreads();
        A.qi[((size_t)t * 4 + e) * 128 + d] = x[d];
    } else {
        /* decode indexer key */
        const float kr = A.iqk[(size_t)t * A.ld + 512 + d];
        const int slot = pos & 3;
        A.st.tail[slot * 128 + d] = kr;
        if (slot == 3) {     /* block-uniform */
            const int G = pos >> 2;
            const float m = (((A.st.tail[d] + A.st.tail[128 + d]) + A.st.tail[256 + d]) + kr) / 4.0f;
            const float ss = block_sum<4>(m * m, sm);
            x[d] = m * rsqrtf(ss / 128.0f + QW_RMS_EPS) * (1.0f + A.w.ik_norm[d]);
            __syncthreads();
            if (d < 32) qw_rope_pair_smem(x, 4 * G - rd, d);   /* decode: the group start is text */
            __syncthreads();
            if (d < 64) store_f16x2(A.st.ik + (size_t)G * 128 + 2 * d, x[2 * d], x[2 * d + 1]);
        }
    }
}

/* prefill: pooled keys of the groups completed by this forward.
 * grid ceil(T/4)+1, 128 threads; group G = P/4 + blockIdx.x.               */
static __global__ void __launch_bounds__(128) k_qsa_pool(QsaArgs A, int P, int T) {
    __shared__ float x[128];
    __shared__ float sm[4];
    const int G = P / 4 + blockIdx.x, d = threadIdx.x;
    if (4 * G + 3 > P + T - 1) return;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int q = 4 * G + i;
        s += q >= P ? A.iqk[(size_t)(q - P) * A.ld + 512 + d] : A.st.tail[(q & 3) * 128 + d];
    }
    const float m = s / 4.0f;
    const float ss = block_sum<4>(m * m, sm);
    x[d] = m * rsqrtf(ss / 128.0f + QW_RMS_EPS) * (1.0f + A.w.ik_norm[d]);
    __syncthreads();
    if (A.st.rpos3) {
        const int32_t *r = A.st.rpos3 + 3 * (size_t)(4 * G - A.st.rpos_p0);
        if (d < 32) qw_rope_pair_smem3(x, r[0], r[1], r[2], d);
    } else {
        const int rd = A.st.rdelta ? *A.st.rdelta : 0;
        if (d < 32) qw_rope_pair_smem(x, 4 * G - rd, d);
    }
    __syncthreads();
    if (d < 64) store_f16x2(A.st.ik + (size_t)G * 128 + 2 * d, x[2 * d], x[2 * d + 1]);
}

/* prefill: raw keys of the (new) incomplete last group -> tail */
static __global__ void k_qsa_tail(QsaArgs A, int P, int T) {
    const int d = threadIdx.x;
    int q0 = 4 * ((P + T) / 4);
    if (q0 < P) q0 = P;
    for (int q = q0; q < P + T; q++) A.st.tail[(q & 3) * 128 + d] = A.iqk[(size_t)(q - P) * A.ld + 512 + d];
}

/* ======================================================= decode scores
 * score[G] = (((relu(d0)+relu(d1))+relu(d2))+relu(d3)) * fp32(1/sqrt(128)),
 * d_e = qi[e] . ik[G].  8 lanes per group (16 dims each), grid-stride.     */
#define QSA_ISCALE 0.088388346f
static __global__ void __launch_bounds__(256) k_qsa_score_dec(const uint16_t *__restrict__ ik, const float *__restrict__ qi,
                                                       const int32_t *d_pos, float *__restrict__ scores) {
    const int nc = (*d_pos + 1) >> 2;
    if (nc <= 512) return;
    const int lane = threadIdx.x & 31, sub = lane & 7;
    float q[4][16];
#pragma unroll
    for (int e = 0; e < 4; e++)
#pragma unroll
        for (int i = 0; i < 16; i++) q[e][i] = qi[e * 128 + sub * 16 + i];
    const int octet = lane >> 3;
    const int wglob = (blockIdx.x * 256 + threadIdx.x) >> 5, nwarps = gridDim.x * 8;
    for (int base = wglob * 4; base < nc; base += nwarps * 4) {   /* warp-uniform bound */
        const int G = base + octet;
        float dd[4] = {0.f, 0.f, 0.f, 0.f};
        if (G < nc) {
            const uint4 *p = reinterpret_cast<const uint4 *>(ik + (size_t)G * 128 + sub * 16);
            const uint4 u0 = p[0], u1 = p[1];
            const __half2 *h0 = reinterpret_cast<const __half2 *>(&u0), *h1 = reinterpret_cast<const __half2 *>(&u1);
            float kf[16];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 a = __half22float2(h0[i]), b = __half22float2(h1[i]);
                kf[2 * i] = a.x; kf[2 * i + 1] = a.y; kf[8 + 2 * i] = b.x; kf[8 + 2 * i + 1] = b.y;
            }
#pragma unroll
            for (int e = 0; e < 4; e++)
#pragma unroll
                for (int i = 0; i < 16; i++) dd[e] += q[e][i] * kf[i];
        }
#pragma unroll
        for (int e = 0; e < 4; e++)
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) dd[e] += __shfl_xor_sync(QW_FULL_MASK, dd[e], o);
        if (sub == 0 && G < nc)
            scores[G] = (((fmaxf(dd[0], 0.f) + fmaxf(dd[1], 0.f)) + fmaxf(dd[2], 0.f)) + fmaxf(dd[3], 0.f)) * QSA_ISCALE;
    }
}

/* ======================================================= radix top-k
 * Selects the k largest of s[0..n) (all >= 0, finite), ties -> lower index.
 * Block of RS_NT threads.  Output either as an ascending index list
 * (list != NULL, k entries) or as a bitmask (mask != NULL, bit i of word
 * i/32; words [0, ceil(n/32)) written).                                     */
#define RS_NT 1024
struct RadixSmem {
    unsigned hist[256];
    unsigned suffix[256];
    unsigned warp_cnt[2][RS_NT / 32];
    unsigned sel_digit, sel_kk;
};

static __device__ __forceinline__ unsigned score_key(float s) { return s > 0.0f ? __float_as_uint(s) : 0u; }

/* exclusive block scan of a 0/1 flag; returns the exclusive prefix, *total = sum */
static __device__ __forceinline__ unsigned block_scan_flag(bool f, unsigned *wc, unsigned *total) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const unsigned b = __ballot_sync(QW_FULL_MASK, f);
    const unsigned excl_w = __popc(b & ((1u << lane) - 1u));
    if (lane == 0) wc[wid] = __popc(b);
    __syncthreads();
    if (wid == 0) {
        unsigned v = wc[lane];   /* RS_NT/32 == 32 warps */
        unsigned inc = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned y = __shfl_up_sync(QW_FULL_MASK, inc, o);
            if (lane >= o) inc += y;
        }
        wc[lane] = inc - v;                       /* exclusive */
        if (lane == 31) wc[32] = inc;             /* total (wc has 33+ slots) */
    }
    __syncthreads();
    const unsigned r = wc[wid] + excl_w;
    *total = wc[32];
    __syncthreads();
    return r;
}

static __device__ void radix_topk(const float *__restrict__ s, int n, int k, RadixSmem &sm, unsigned *wc,
                           int *list, unsigned *mask) {
    const int tid = threadIdx.x;
    unsigned prefix = 0, pmask = 0, kk = (unsigned)k;
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) sm.hist[tid] = 0;
        __syncthreads();
        for (int base = 0; base < n; base += RS_NT) {
            const int i = base + tid;
            const unsigned u = i < n ? score_key(s[i]) : 0u;
            const bool act = i < n && (u & pmask) == prefix;
            const unsigned dig = act ? (u >> shift) & 255u : 256u;
            const unsigned m = __match_any_sync(QW_FULL_MASK, dig);   /* warp-aggregated atomics */
            if (act && (tid & 31) == __ffs(m) - 1) atomicAdd(&sm.hist[dig], (unsigned)__popc(m));
        }
        __syncthreads();
        /* suffix sums: suffix[b] = sum_{d > b} hist[d]  (inclusive scan from the top, then shift) */
        if (tid < 256) sm.suffix[tid] = sm.hist[tid];
        __syncthreads();
        for (int o = 1; o < 256; o <<= 1) {
            unsigned v = 0;
            if (tid < 256 && tid + o < 256) v = sm.suffix[tid + o];
            __syncthreads();
            if (tid < 256) sm.suffix[tid] += v;
            __syncthreads();
        }
        if (tid < 256) {
            const unsigned ge = sm.suffix[tid], gt = ge - sm.hist[tid];
            if (gt < kk && ge >= kk) { sm.sel_digit = tid; sm.sel_kk = kk - gt; }
        }
        __syncthreads();
        prefix |= sm.sel_digit << shift;
        pmask |= 255u << shift;
        kk = sm.sel_kk;
        __syncthreads();
    }
    /* thr = prefix; take all u > thr and the first kk with u == thr */
    unsigned eq_carry = 0, out_carry = 0;
    for (int base = 0; base < n; base += RS_NT) {
        const int i = base + tid;
        const unsigned u = i < n ? score_key(s[i]) : 0u;
        const bool gt = i < n && u > prefix, eq = i < n && u == prefix;
        unsigned eq_total;
        const unsigned eq_ex = block_scan_flag(eq, wc, &eq_total);
        const bool f = gt || (eq && eq_carry + eq_ex < kk);
        eq_carry += eq_total;
        if (list) {
            unsigned tot;
            const unsigned ex = block_scan_flag(f, wc, &tot);
            if (f) list[out_carry + ex] = i;
            out_carry += tot;
        } else {
            const unsigned b = __ballot_sync(QW_FULL_MASK, f);
            if ((tid & 31) == 0 && i < n) mask[i >> 5] = b;
        }
    }
}

static __global__ void __launch_bounds__(RS_NT) k_qsa_select_dec(const float *scores, const int32_t *d_pos, int *sel) {
    __shared__ RadixSmem sm;
    __shared__ unsigned wc[40];
    const int nc = (*d_pos + 1) >> 2;
    if (nc <= 512) return;
    radix_topk(scores, nc, 512, sm, wc, sel, nullptr);
}

/* prefill: one block per row r of the chunk; row t = t0 + r */
static __global__ void __launch_bounds__(RS_NT) k_qsa_select_pre(const float *scores, int ldsc, int P, int t0,
                                                          unsigned *mask, int ldm) {
    __shared__ RadixSmem sm;
    __shared__ unsigned wc[40];
    const int t = t0 + blockIdx.x;
    const int nc = (P + t + 1) >> 2;
    unsigned *mrow = mask + (size_t)t * ldm;
    if (nc <= 512) {   /* not expected (rows are chosen sparse) */
        for (int i = threadIdx.x; i < (nc + 31) / 32; i += RS_NT) mrow[i] = 0xffffffffu;
        return;
    }
    radix_topk(scores + (size_t)blockIdx.x * ldsc, nc, 512, sm, wc, nullptr, mrow);
}

/* ======================================================= prefill scores
 * scores[r][G] for rows t0..t0+R-1, G < Gn.  Block: 16 rows x 64 groups,
 * 256 threads; thread = (row rr = tid/16, groups gq + 16*i, i < 4).        */
static __global__ void __launch_bounds__(256) k_qsa_score_pre(const uint16_t *__restrict__ ik, const float *__restrict__ qi,
                                                       int t0, int R, int Gn, float *__restrict__ scores, int ldsc) {
    __shared__ float qa[16][4][33];
    __shared__ float kb[64][33];
    const int tid = threadIdx.x, rr = tid >> 4, gq = tid & 15;
    const int r0 = blockIdx.y * 16, g0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < 128; k0 += 32) {
        /* qa: 16 rows x 4 heads x 32 dims = 2048 floats */
        for (int i = tid; i < 2048; i += 256) {
            const int r = i >> 7, e = (i >> 5) & 3, kd = i & 31;
            const int row = r0 + r;
            qa[r][e][kd] = row < R ? qi[((size_t)(t0 + row) * 4 + e) * 128 + k0 + kd] : 0.0f;
        }
        for (int i = tid; i < 64 * 32; i += 256) {
            const int g = i >> 5, kd = i & 31;
            kb[g][kd] = g0 + g < Gn ? __half2float(__ushort_as_half(ik[(size_t)(g0 + g) * 128 + k0 + kd])) : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kd = 0; kd < 32; kd++) {
            float a[4], b[4];
#pragma unroll
            for (int e = 0; e < 4; e++) a[e] = qa[rr][e][kd];
#pragma unroll
            for (int i = 0; i < 4; i++) b[i] = kb[gq + 16 * i][kd];
#pragma unroll
            for (int e = 0; e < 4; e++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[e][i] += a[e] * b[i];
        }
        __syncthreads();
    }
    const int row = r0 + rr;
    if (row >= R) return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int g = g0 + gq + 16 * i;
        if (g < Gn)
            scores[(size_t)row * ldsc + g] =
                (((fmaxf(acc[0][i], 0.f) + fmaxf(acc[1][i], 0.f)) + fmaxf(acc[2][i], 0.f)) + fmaxf(acc[3][i], 0.f)) *
                QSA_ISCALE;
    }
}

/* ======================================================= flash-decoding
 * grid (QSA_NSPLIT, 2 kv heads), 256 threads, QSA_KCH keys per split.
 * Key slot i -> token:  dense (nc <= 512): i  (n = p+1)
 *                       sparse: i < 2048 ? 4*sel[i/4] + i%4 : 4nc + i - 2048  */
#define KROW 264   /* padded fp16 row (528 B): conflict-free 16 B reads across rows */
static __global__ void __launch_bounds__(256) k_qsa_attn_dec(const uint16_t *__restrict__ Kc, const uint16_t *__restrict__ Vc,
                                                      int max_ctx, const float *__restrict__ q32,
                                                      const int *__restrict__ sel, const int32_t *d_pos,
                                                      float *__restrict__ part_o, float *__restrict__ part_ml,
                                                      const uint16_t *__restrict__ Ksc, const uint16_t *__restrict__ Vsc) {
    __shared__ __align__(16) uint16_t Ks[QSA_KCH][KROW];
    __shared__ __align__(16) uint16_t Vs[QSA_KCH][256];
    __shared__ __align__(16) float qs[8][256];
    __shared__ float ps[8][QSA_KCH];
    const int split = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    const int p = *d_pos, nc = (p + 1) >> 2;
    const bool sparse = nc > 512;
    const int n = sparse ? 2048 + (p + 1 - 4 * nc) : p + 1;
    const int i0 = split * QSA_KCH;
    const int nk = min(QSA_KCH, n - i0);
    float *po = part_o + ((size_t)split * 16 + g * 8) * 256;
    float *pml = part_ml + ((size_t)split * 16 + g * 8) * 2;
    if (nk <= 0) {
        for (int i = tid; i < 8 * 256; i += 256) po[i] = 0.0f;
        if (tid < 8) { pml[2 * tid] = -INFINITY; pml[2 * tid + 1] = 0.0f; }
        return;
    }
    /* load K/V rows: QSA_KCH rows x 32 uint4 */
    if (Ksc) {   /* q8: 16 int8 chunks of 16 per row, dequantized into the same fp16 tiles */
        const int8_t *K8 = reinterpret_cast<const int8_t *>(Kc), *V8 = reinterpret_cast<const int8_t *>(Vc);
        for (int i = tid; i < QSA_KCH * 16; i += 256) {
            const int r = i >> 4, c = i & 15;
            uint4 k0 = make_uint4(0, 0, 0, 0), k1 = k0, v0 = k0, v1 = k0;
            if (r < nk) {
                const int slot = i0 + r;
                const int tok = !sparse ? slot : (slot < 2048 ? 4 * sel[slot >> 2] + (slot & 3) : 4 * nc + slot - 2048);
                const size_t row = (size_t)g * max_ctx + tok;
                kv8_dq16(reinterpret_cast<const uint4 *>(K8 + row * 256)[c], Ksc[row * 8 + (c >> 1)], k0, k1);
                kv8_dq16(reinterpret_cast<const uint4 *>(V8 + row * 256)[c], Vsc[row * 8 + (c >> 1)], v0, v1);
            }
            *reinterpret_cast<uint4 *>(&Ks[r][c * 16]) = k0; *reinterpret_cast<uint4 *>(&Ks[r][c * 16 + 8]) = k1;
            *reinterpret_cast<uint4 *>(&Vs[r][c * 16]) = v0; *reinterpret_cast<uint4 *>(&Vs[r][c * 16 + 8]) = v1;
        }
    } else {
    const uint16_t *Kg = Kc + (size_t)g * max_ctx * 256, *Vg = Vc + (size_t)g * max_ctx * 256;
    for (int i = tid; i < QSA_KCH * 32; i += 256) {
        const int r = i >> 5, c = i & 31;
        uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (r < nk) {
            const int slot = i0 + r;
            const int tok = !sparse ? slot : (slot < 2048 ? 4 * sel[slot >> 2] + (slot & 3) : 4 * nc + slot - 2048);
            kv = reinterpret_cast<const uint4 *>(Kg + (size_t)tok * 256)[c];
            vv = reinterpret_cast<const uint4 *>(Vg + (size_t)tok * 256)[c];
        }
        *reinterpret_cast<uint4 *>(&Ks[r][c * 8]) = kv;
        *reinterpret_cast<uint4 *>(&Vs[r][c * 8]) = vv;
    }
    }
    for (int i = tid; i < 8 * 256; i += 256) qs[i >> 8][i & 255] = q32[(size_t)(g * 8) * 256 + i];
    __syncthreads();
    /* logits: warp = head h, lane = key (QSA_KCH == 32) */
    const int h = tid >> 5, lane = tid & 31;
    float l = -INFINITY;
    if (lane < nk) {
        float a0 = 0.f, a1 = 0.f;
        const uint4 *kr = reinterpret_cast<const uint4 *>(&Ks[lane][0]);
        const float4 *qr = reinterpret_cast<const float4 *>(&qs[h][0]);
#pragma unroll 8
        for (int c = 0; c < 32; c++) {
            const uint4 u = kr[c];
            const __half2 *hh = reinterpret_cast<const __half2 *>(&u);
            const float4 qa = qr[2 * c], qb = qr[2 * c + 1];
            const float2 k0 = __half22float2(hh[0]), k1 = __half22float2(hh[1]), k2 = __half22float2(hh[2]),
                         k3 = __half22float2(hh[3]);
            a0 += qa.x * k0.x + qa.y * k0.y + qa.z * k1.x + qa.w * k1.y;
            a1 += qb.x * k2.x + qb.y * k2.y + qb.z * k3.x + qb.w * k3.y;
        }
        l = (a0 + a1) * 0.0625f;
    }
    const float m = warp_max(l);
    const float pexp = lane < nk ? expf(l - m) : 0.0f;
    const float lsum = warp_sum(pexp);
    ps[h][lane] = pexp;
    if (lane == 0) { pml[2 * h] = m; pml[2 * h + 1] = lsum; }
    __syncthreads();
    /* PV: thread = dim d, 8 heads */
    float acc[8] = {};
    for (int k = 0; k < nk; k++) {
        const float vk = __half2float(__ushort_as_half(Vs[k][tid]));
#pragma unroll
        for (int hh = 0; hh < 8; hh++) acc[hh] += ps[hh][k] * vk;
    }
#pragma unroll
    for (int hh = 0; hh < 8; hh++) po[hh * 256 + tid] = acc[hh];
}

/* combine + output gate: grid 16 heads, 256 threads (dim) */
static __global__ void __launch_bounds__(256) k_qsa_combine(const float *__restrict__ part_o, const float *__restrict__ part_ml,
                                                     const float *__restrict__ qg, float *__restrict__ og, void *ogq) {
    const int h = blockIdx.x, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < QSA_NSPLIT; s++) M = fmaxf(M, part_ml[((size_t)s * 16 + h) * 2]);
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < QSA_NSPLIT; s++) {
        const float ms = part_ml[((size_t)s * 16 + h) * 2];
        if (ms == -INFINITY) continue;
        const float wgt = expf(ms - M);
        L += part_ml[((size_t)s * 16 + h) * 2 + 1] * wgt;
        acc += part_o[((size_t)s * 16 + h) * 256 + d] * wgt;
    }
    const float y = (acc / L) * qw_sigmoid(qg[h * 512 + 256 + d]);
    og[h * 256 + d] = y;
    if (ogq) {
        float v1[1] = {y};
        q8_store<1>(v1, q8_qs(ogq, 4096, 0), q8_ds(ogq, 4096, 0), (h * 256 + d) >> 5);
    }
}

/* ======================================================= q8 of fp32 rows */
static __global__ void __launch_bounds__(256) k_q8_rows(const float *x, int n, void *xq) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x * 4; j < n; j += 1024) {   /* n % 1024 == 0 */
        const float4 v = *reinterpret_cast<const float4 *>(x + (size_t)t * n + j);
        float a[4] = {v.x, v.y, v.z, v.w};
        q8_store<4>(a, q8_qs(xq, n, t), q8_ds(xq, n, t), j >> 5);
    }
}

/* ======================================================= launchers */
extern "C" int qw_core_init_fa(void);
extern "C" int qw_core_init_qsa(void) { return qw_core_init_fa(); }

extern "C" size_t qw_qsa_decode_ws_bytes(int max_ctx) {
    size_t b = 0;
    b += 16 * 256 * 4;                    /* q32 */
    b += 4 * 128 * 4;                     /* qi  */
    b += 512 * 4;                         /* sel */
    b += (size_t)QSA_NSPLIT * 16 * 256 * 4;
    b += (size_t)QSA_NSPLIT * 16 * 2 * 4;
    b += ((size_t)max_ctx / 4 + 64) * 4;  /* scores */
    return b;
}

extern "C" int qw_qsa_decode(qw_qsa_weights w, qw_qsa_state st, const int32_t *d_pos, const float *qg,
                             const float *k, const float *v, const float *iqk, float *og, void *og_q8, void *ws,
                             cudaStream_t s) {
    if (!st.k || !st.v || !st.ik || !st.tail || st.max_ctx <= 0 || !d_pos || !qg || !k || !v || !iqk || !og || !ws)
        return -1;
    float *q32 = (float *)ws;
    float *qi = q32 + 16 * 256;
    int *sel = (int *)(qi + 4 * 128);
    float *part_o = (float *)(sel + 512);
    float *part_ml = part_o + (size_t)QSA_NSPLIT * 16 * 256;
    float *scores = part_ml + (size_t)QSA_NSPLIT * 16 * 2;
    QsaArgs A;
    A.w = w; A.st = st; A.qg = qg; A.k = k; A.v = v; A.iqk = iqk; A.ld = 0;
    A.q32 = q32; A.q16 = nullptr; A.qi = qi;
    k_qsa_prep<<<dim3(23, 1), 128, 0, s>>>(A, d_pos, 0);
    k_qsa_score_dec<<<68, 256, 0, s>>>(st.ik, qi, d_pos, scores);
    k_qsa_select_dec<<<1, RS_NT, 0, s>>>(scores, d_pos, sel);
    k_qsa_attn_dec<<<dim3(QSA_NSPLIT, 2), 256, 0, s>>>(st.k, st.v, st.max_ctx, q32, sel, d_pos, part_o, part_ml,
                                                        st.ks, st.vs);
    k_qsa_combine<<<16, 256, 0, s>>>(part_o, part_ml, qg, og, og_q8);
    return QW_CUDA_LAUNCH_CHECK();
}

/* prefill workspace: q16 [T][16][256] f16 | qi [T][4][128] f32 | mask [T][W] u32 | scores [R][Gtot] */
static size_t qsa_pre_fixed(int P, int T, int *W, int *Gtot) {
    const int G = (P + T + 3) / 4;
    *Gtot = G;
    *W = (G + 31) / 32;
    size_t b = (size_t)T * 16 * 256 * 2 + (size_t)T * 4 * 128 * 4 + (size_t)T * (*W) * 4;
    return (b + 255) & ~(size_t)255;
}
extern "C" size_t qw_qsa_prefill_ws_bytes(int P, int T) {
    int W, G;
    size_t b = qsa_pre_fixed(P, T, &W, &G);
    const int first = P + T - 1 >= 2051 ? 1 : 0;
    if (first) b += (size_t)16 * G * 4;   /* at least one 16-row score chunk */
    return b;
}

extern "C" int qw_qsa_prefill(qw_qsa_weights w, qw_qsa_state st, int P, int T, const float *qg, const float *k,
                              const float *v, const float *iqk, int ld, float *og, void *og_q8, void *ws,
                              size_t ws_bytes, cudaStream_t s) {
    if (!st.k || !st.v || !st.ik || !st.tail || P < 0 || T <= 0 || P + T > st.max_ctx || !qg || !k || !v || !iqk ||
        !og || !ws || ld < 1)
        return -1;
    if (ws_bytes < qw_qsa_prefill_ws_bytes(P, T)) return -1;
    int W, Gtot;
    const size_t fixed = qsa_pre_fixed(P, T, &W, &Gtot);
    uint16_t *q16 = (uint16_t *)ws;
    float *qi = (float *)(q16 + (size_t)T * 16 * 256);
    unsigned *mask = (unsigned *)(qi + (size_t)T * 4 * 128);
    float *scores = (float *)((char *)ws + fixed);
    QsaArgs A;
    A.w = w; A.st = st; A.qg = qg; A.k = k; A.v = v; A.iqk = iqk; A.ld = ld;
    A.q32 = nullptr; A.q16 = q16; A.qi = qi;
    k_qsa_prep<<<dim3(22, T), 128, 0, s>>>(A, nullptr, P);
    k_qsa_pool<<<T / 4 + 2, 128, 0, s>>>(A, P, T);
    k_qsa_tail<<<1, 128, 0, s>>>(A, P, T);
    /* sparse rows: p >= 2051 */
    const int tfirst = 2051 - P > 0 ? 2051 - P : 0;
    if (tfirst < T) {
        const size_t avail = (ws_bytes - fixed) / sizeof(float);
        int R = (int)(avail / (size_t)Gtot);
        R = (R / 16) * 16;
        if (R < 16) return -1;
        for (int t0 = tfirst; t0 < T; t0 += R) {
            const int rows = T - t0 < R ? T - t0 : R;
            const int Gn = (P + t0 + rows) / 4;            /* nc of the last row */
            k_qsa_score_pre<<<dim3((Gn + 63) / 64, (rows + 15) / 16), 256, 0, s>>>(st.ik, qi, t0, rows, Gn, scores, Gtot);
            k_qsa_select_pre<<<rows, RS_NT, 0, s>>>(scores, Gtot, P, t0, mask, W);
        }
    }
    if (qw_fa_prefill_launch(st, P, T, q16, mask, W, qg, ld, og, s)) return -1;
    if (og_q8) k_q8_rows<<<T, 256, 0, s>>>(og, 4096, og_q8);
    return QW_CUDA_LAUNCH_CHECK();
}
