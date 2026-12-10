/*
 * core.cu — init, positions, embedding, hyper-connections, PLE.
 */
#include "core_common.cuh"

/* defined in the other core_*.cu files */
extern "C" int qw_core_init_qsa(void);
extern "C" int qw_core_init_sample(void);
extern "C" int qw_core_init_dn(void);

extern "C" int qw_core_init(void) {
    if (qw_core_init_dn()) return -1;
    if (qw_core_init_qsa()) return -1;
    if (qw_core_init_sample()) return -1;
    return 0;
}

/* ------------------------------------------------------------ positions */
static __global__ void k_pos_advance(int32_t *p, int T) { *p += T; }

extern "C" int qw_pos_advance(int32_t *d_pos, int T, cudaStream_t s) {
    if (!d_pos) return -1;
    k_pos_advance<<<1, 1, 0, s>>>(d_pos, T);
    return QW_CUDA_LAUNCH_CHECK();
}

/* ------------------------------------------------------ Q8_0 row dequant
 * One block (256 threads) per row of 2048 = 64 blocks of 34 bytes.  Thread
 * i handles elements 8i..8i+7 (block i/4, quarter i%4).                     */
static __device__ __forceinline__ void dq_q8_8(const uint8_t *row, int tid, float (&v)[8]) {
    const uint8_t *b = row + (tid >> 2) * 34;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short *>(b)));
    const uint8_t *q = b + 2 + (tid & 3) * 8;
    /* 2-byte aligned: read as 4 shorts */
    const unsigned short *q16 = reinterpret_cast<const unsigned short *>(q);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        unsigned short w = q16[i];
        v[2 * i] = d * (float)(int8_t)(w & 0xff);
        v[2 * i + 1] = d * (float)(int8_t)(w >> 8);
    }
}

static __global__ void __launch_bounds__(256) k_embed(const uint8_t *table, const int32_t *ids, float *h) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const uint8_t *row = table + (size_t)ids[t] * (64 * 34);
    float v[8];
    dq_q8_8(row, tid, v);
    float *hr = h + (size_t)t * QW_HC_HIDDEN + tid * 8;
    const float4 a = make_float4(v[0], v[1], v[2], v[3]), b = make_float4(v[4], v[5], v[6], v[7]);
#pragma unroll
    for (int s = 0; s < 4; s++) {
        reinterpret_cast<float4 *>(hr + s * QW_HIDDEN)[0] = a;
        reinterpret_cast<float4 *>(hr + s * QW_HIDDEN)[1] = b;
    }
}

extern "C" int qw_embed_q8_0(const void *table, const int32_t *d_ids, int T, float *h, cudaStream_t s) {
    if (!table || !d_ids || !h || T <= 0) return -1;
    k_embed<<<T, 256, 0, s>>>((const uint8_t *)table, d_ids, h);
    return QW_CUDA_LAUNCH_CHECK();
}

static __global__ void __launch_bounds__(256) k_ple_dequant(const uint8_t *rows, float *E, void *Eq) {
    const int t = blockIdx.x, tid = threadIdx.x;
    float v[8];
    dq_q8_8(rows + (size_t)t * (64 * 34), tid, v);
    float *er = E + (size_t)t * QW_PLE_DIM + tid * 8;
    reinterpret_cast<float4 *>(er)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4 *>(er)[1] = make_float4(v[4], v[5], v[6], v[7]);
    if (Eq) q8_store<8>(v, q8_qs(Eq, QW_PLE_DIM, t), q8_ds(Eq, QW_PLE_DIM, t), tid >> 2);
}

extern "C" int qw_ple_dequant(int T, const void *rows_q8, float *E, void *E_q8, cudaStream_t s) {
    if (!rows_q8 || !E || T <= 0) return -1;
    k_ple_dequant<<<T, 256, 0, s>>>((const uint8_t *)rows_q8, E, E_q8);
    return QW_CUDA_LAUNCH_CHECK();
}

/* ------------------------------------------------------- hyper-connections
 * k_hc_norm: grid (4 streams, T), 256 threads, 8 channels per thread as two
 * float4 at j = (i*256 + tid)*4.                                            */
static __global__ void __launch_bounds__(256) k_hc_norm(float *__restrict__ h, const float *__restrict__ o,
                                                 const float *__restrict__ winj, const float *__restrict__ hcw,
                                                 const float *__restrict__ Winj, float *__restrict__ nx,
                                                 void *nxq, float *__restrict__ bpart, float *__restrict__ rs,
                                                 int T, int tpb) {
    __shared__ float sm[8 * 4];
    const int s = blockIdx.x, tid = threadIdx.x;
    float4 wn[2], wq[2][4];
    /* issue the weight loads (norm weight, Winj rows) up front: they no longer wait for the reduction,
     * and they stay in registers for the tpb tokens of this CTA */
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = s * QW_HIDDEN + (i * 256 + tid) * 4;
        wn[i] = __ldg(reinterpret_cast<const float4 *>(hcw + c));
        if (Winj) {
#pragma unroll
            for (int k = 0; k < 4; k++) wq[i][k] = __ldg(reinterpret_cast<const float4 *>(Winj + k * QW_HC_HIDDEN + c));
        }
    }
    const int t1 = min(T, (blockIdx.y + 1) * tpb);
    for (int t = blockIdx.y * tpb; t < t1; t++) {
    float *hr = h + (size_t)t * QW_HC_HIDDEN + s * QW_HIDDEN;
    float4 v[2];
    float ss = 0.0f;
    const float wi = o ? winj[t * 4 + s] : 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int j = (i * 256 + tid) * 4;
        v[i] = *reinterpret_cast<const float4 *>(hr + j);
        if (o) {
            const float4 ov = *reinterpret_cast<const float4 *>(o + (size_t)t * QW_HIDDEN + j);
            v[i].x += wi * ov.x; v[i].y += wi * ov.y; v[i].z += wi * ov.z; v[i].w += wi * ov.w;
            *reinterpret_cast<float4 *>(hr + j) = v[i];
        }
        ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
    ss = block_sum<8>(ss, sm);
    const float r = rsqrtf(ss / (float)QW_HIDDEN + QW_RMS_EPS);
    if (rs && tid == 0) rs[t * 4 + s] = r;
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int j = (i * 256 + tid) * 4, c = s * QW_HIDDEN + j;
        const float4 w = wn[i];
        float n[4] = {v[i].x * r * (1.0f + w.x), v[i].y * r * (1.0f + w.y),
                      v[i].z * r * (1.0f + w.z), v[i].w * r * (1.0f + w.w)};
        if (nx) *reinterpret_cast<float4 *>(nx + (size_t)t * QW_HC_HIDDEN + c) = make_float4(n[0], n[1], n[2], n[3]);
        if (nxq) q8_store<4>(n, q8_qs(nxq, QW_HC_HIDDEN, t), q8_ds(nxq, QW_HC_HIDDEN, t), c >> 5);
        if (Winj) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float4 wk = wq[i][k];
                p[k] += n[0] * wk.x + n[1] * wk.y + n[2] * wk.z + n[3] * wk.w;
            }
        }
    }
    if (Winj) {
        block_sum_n<8, 4>(p, sm);
        if (tid < 4) bpart[(t * 4 + s) * 4 + tid] = p[tid];
    }
    __syncthreads();   /* sm is reused by the next token's reductions */
    }
}

extern "C" int qw_hc_norm(int T, float *h, const float *o, const float *winj, const float *hc_w,
                          const float *Winj, float *nx, void *nx_q8, float *b_part, cudaStream_t s) {
    if (T <= 0 || !h || !hc_w || !nx || (o && !winj) || (Winj && !b_part)) return -1;
    k_hc_norm<<<dim3(4, T), 256, 0, s>>>(h, o, winj, hc_w, Winj, nx, nx_q8, b_part, NULL, T, 1);
    return QW_CUDA_LAUNCH_CHECK();
}
/* prefill: no fp32 nx (k_hc_mix_r rebuilds it from h and rs), 4 tokens per CTA */
extern "C" int qw_hc_norm_r(int T, float *h, const float *o, const float *winj, const float *hc_w,
                            const float *Winj, void *nx_q8, float *rs, float *b_part, cudaStream_t s) {
    if (T <= 0 || !h || !hc_w || !nx_q8 || !rs || (o && !winj) || (Winj && !b_part)) return -1;
    const int tpb = 4;
    k_hc_norm<<<dim3(4, (T + tpb - 1) / tpb), 256, 0, s>>>(h, o, winj, hc_w, Winj, NULL, nx_q8, b_part, rs, T, tpb);
    return QW_CUDA_LAUNCH_CHECK();
}

/* a = silu(d/4): grid T, 64 threads x float4 */
static __global__ void __launch_bounds__(64) k_hc_post_down(const float *d, float *a, void *aq) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float4 x = reinterpret_cast<const float4 *>(d + (size_t)t * QW_HC_RANK)[tid];
    float v[4] = {qw_silu(x.x / 4.0f), qw_silu(x.y / 4.0f), qw_silu(x.z / 4.0f), qw_silu(x.w / 4.0f)};
    reinterpret_cast<float4 *>(a + (size_t)t * QW_HC_RANK)[tid] = make_float4(v[0], v[1], v[2], v[3]);
    if (aq) q8_store<4>(v, q8_qs(aq, QW_HC_RANK, t), q8_ds(aq, QW_HC_RANK, t), tid >> 3);
}

extern "C" int qw_hc_post_down(int T, const float *d, float *a, void *a_q8, cudaStream_t s) {
    if (T <= 0 || !d || !a) return -1;
    k_hc_post_down<<<T, 64, 0, s>>>(d, a, a_q8);
    return QW_CUDA_LAUNCH_CHECK();
}

/* mix: grid (4, T), 128 threads x float4 -> 512 float4 = 2048 per row */
/* RECOMP: nx is not stored; it is rebuilt as h * rs * (1 + hcw), the k_hc_norm expression (bit-identical) */
template <bool RECOMP>
__device__ __forceinline__ float4 hc_nx4(const float *nr, const float *hcw, const float *rs, int t, int s, int j) {
    const float4 hv = *reinterpret_cast<const float4 *>(nr + s * QW_HIDDEN + j);
    if (!RECOMP) return hv;
    const float r = rs[t * 4 + s];
    const float4 w = __ldg(reinterpret_cast<const float4 *>(hcw + s * QW_HIDDEN + j));
    return make_float4(hv.x * r * (1.0f + w.x), hv.y * r * (1.0f + w.y), hv.z * r * (1.0f + w.z), hv.w * r * (1.0f + w.w));
}
template <bool PERM, bool RECOMP = false>
static __global__ void __launch_bounds__(128) k_hc_mix(const float *__restrict__ u, const float *__restrict__ nx,
                                                const float *__restrict__ bpart, int npart,
                                                float *__restrict__ mix, void *mixq, float *__restrict__ winj,
                                                const float *__restrict__ hcw = nullptr, const float *__restrict__ rs = nullptr) {
    const int t = blockIdx.y, j = (blockIdx.x * 128 + threadIdx.x) * 4;
    const float *ur = u + (size_t)t * QW_HC_HIDDEN, *nr = nx + (size_t)t * QW_HC_HIDDEN;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (PERM) {   /* u rows in (position, stream) order: u[4j + s] */
        float4 up[4];
#pragma unroll
        for (int i = 0; i < 4; i++) up[i] = *reinterpret_cast<const float4 *>(ur + 4 * (j + i));
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const float4 nn = hc_nx4<RECOMP>(nr, hcw, rs, t, s, j);
            const float uu[4] = {(&up[0].x)[s], (&up[1].x)[s], (&up[2].x)[s], (&up[3].x)[s]};
            acc[0] += qw_sigmoid(uu[0]) * nn.x;
            acc[1] += qw_sigmoid(uu[1]) * nn.y;
            acc[2] += qw_sigmoid(uu[2]) * nn.z;
            acc[3] += qw_sigmoid(uu[3]) * nn.w;
        }
    } else {
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const float4 uu = *reinterpret_cast<const float4 *>(ur + s * QW_HIDDEN + j);
        const float4 nn = hc_nx4<RECOMP>(nr, hcw, rs, t, s, j);
        acc[0] += qw_sigmoid(uu.x) * nn.x;
        acc[1] += qw_sigmoid(uu.y) * nn.y;
        acc[2] += qw_sigmoid(uu.z) * nn.z;
        acc[3] += qw_sigmoid(uu.w) * nn.w;
    }
    }
    float m[4] = {acc[0] / 4.0f, acc[1] / 4.0f, acc[2] / 4.0f, acc[3] / 4.0f};
    *reinterpret_cast<float4 *>(mix + (size_t)t * QW_HIDDEN + j) = make_float4(m[0], m[1], m[2], m[3]);
    if (mixq) q8_store<4>(m, q8_qs(mixq, QW_HIDDEN, t), q8_ds(mixq, QW_HIDDEN, t), j >> 5);
    if (winj && blockIdx.x == 0 && threadIdx.x < 4) {
        const int k = threadIdx.x;
        float b = 0.0f;
        for (int i = 0; i < npart; i++) b += bpart[(t * npart + i) * 4 + k];
        winj[t * 4 + k] = 2.0f * qw_sigmoid(b / 4.0f);
    }
}

extern "C" int qw_hc_mix(int T, const float *u, const float *nx, const float *b_part, int n_part,
                         float *mix, void *mix_q8, float *winj, cudaStream_t s) {
    if (T <= 0 || !u || !nx || !mix || (winj && (!b_part || n_part <= 0))) return -1;
    k_hc_mix<false><<<dim3(4, T), 128, 0, s>>>(u, nx, b_part, n_part, mix, mix_q8, winj);
    return QW_CUDA_LAUNCH_CHECK();
}
extern "C" int qw_hc_mix_perm(int T, const float *u, const float *nx, const float *b_part, int n_part,
                              float *mix, void *mix_q8, float *winj, cudaStream_t s) {
    if (T <= 0 || !u || !nx || !mix || (winj && (!b_part || n_part <= 0))) return -1;
    k_hc_mix<true><<<dim3(4, T), 128, 0, s>>>(u, nx, b_part, n_part, mix, mix_q8, winj);
    return QW_CUDA_LAUNCH_CHECK();
}

/* prefill: mix from u, h (post-inject) and the per-(token, stream) rms factors of qw_hc_norm_r */
extern "C" int qw_hc_mix_r(int T, int perm, const float *u, const float *h, const float *hc_w, const float *rs,
                           const float *b_part, int n_part, float *mix, void *mix_q8, float *winj, cudaStream_t s) {
    if (T <= 0 || !u || !h || !hc_w || !rs || !mix || (winj && (!b_part || n_part <= 0))) return -1;
    if (perm) k_hc_mix<true, true><<<dim3(4, T), 128, 0, s>>>(u, h, b_part, n_part, mix, mix_q8, winj, hc_w, rs);
    else k_hc_mix<false, true><<<dim3(4, T), 128, 0, s>>>(u, h, b_part, n_part, mix, mix_q8, winj, hc_w, rs);
    return QW_CUDA_LAUNCH_CHECK();
}

static __global__ void k_hc_inject(float *h, const float *o, const float *winj) {
    const int t = blockIdx.y, s = blockIdx.x, j = threadIdx.x * 4;
    const float w = winj[t * 4 + s];
    float4 *hp = reinterpret_cast<float4 *>(h + (size_t)t * QW_HC_HIDDEN + s * QW_HIDDEN + j);
    const float4 ov = *reinterpret_cast<const float4 *>(o + (size_t)t * QW_HIDDEN + j);
    float4 hv = *hp;
    hv.x += w * ov.x; hv.y += w * ov.y; hv.z += w * ov.z; hv.w += w * ov.w;
    *hp = hv;
}

extern "C" int qw_hc_inject(int T, float *h, const float *o, const float *winj, cudaStream_t s) {
    if (T <= 0 || !h || !o || !winj) return -1;
    k_hc_inject<<<dim3(4, T), 512, 0, s>>>(h, o, winj);
    return QW_CUDA_LAUNCH_CHECK();
}

/* ------------------------------------------------------------------- PLE
 * Phase A (per token t, stream s; 256 threads x 8 channels):
 *   [inject o_prev]  qn = GRMS(h), kn = GRMS(key), gate = signed_sqrt(kn.qn/sqrt(2048)),
 *   gv = sigmoid(gate) * value, gvn = GRMS(gv)
 * FUSED (decode, T == 1): conv with the ring + h update in the same kernel.
 * Otherwise writes h (injected), gv, gvn to the workspace for phase B.     */
static __device__ __forceinline__ int ring_slot(int q) { int r = q % 9; return r < 0 ? r + 9 : r; }

template <bool FUSED>
static __global__ void __launch_bounds__(256) k_ple_a(qw_ple_weights w, float *__restrict__ ring, const int32_t *d_pos,
                                               const float *__restrict__ key, const float *__restrict__ value,
                                               float *__restrict__ h, const float *__restrict__ o_prev,
                                               const float *__restrict__ winj, float *__restrict__ gv_ws,
                                               float *__restrict__ gvn_ws) {
    __shared__ float sm[8 * 2];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t rowoff = (size_t)t * QW_HC_HIDDEN + s * QW_HIDDEN;
    float hv[8], kv[8], val[8];
    const float wi = o_prev ? winj[t * 4 + s] : 0.0f;
    float sq[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int j = (i * 256 + tid) * 4;
        float4 a = *reinterpret_cast<const float4 *>(h + rowoff + j);
        if (o_prev) {
            const float4 ov = *reinterpret_cast<const float4 *>(o_prev + (size_t)t * QW_HIDDEN + j);
            a.x += wi * ov.x; a.y += wi * ov.y; a.z += wi * ov.z; a.w += wi * ov.w;
        }
        const float4 b = *reinterpret_cast<const float4 *>(key + rowoff + j);
        const float4 c = *reinterpret_cast<const float4 *>(value + (size_t)t * QW_HIDDEN + j);
        hv[4 * i] = a.x; hv[4 * i + 1] = a.y; hv[4 * i + 2] = a.z; hv[4 * i + 3] = a.w;
        kv[4 * i] = b.x; kv[4 * i + 1] = b.y; kv[4 * i + 2] = b.z; kv[4 * i + 3] = b.w;
        val[4 * i] = c.x; val[4 * i + 1] = c.y; val[4 * i + 2] = c.z; val[4 * i + 3] = c.w;
    }
#pragma unroll
    for (int e = 0; e < 8; e++) { sq[0] += hv[e] * hv[e]; sq[1] += kv[e] * kv[e]; }
    block_sum_n<8, 2>(sq, sm);
    const float rq = rsqrtf(sq[0] / (float)QW_HIDDEN + QW_RMS_EPS);
    const float rk = rsqrtf(sq[1] / (float)QW_HIDDEN + QW_RMS_EPS);
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = s * QW_HIDDEN + (i * 256 + tid) * 4;
        const float4 nq = *reinterpret_cast<const float4 *>(w.norm_query + c);
        const float4 nk = *reinterpret_cast<const float4 *>(w.norm_key + c);
        const float wq[4] = {nq.x, nq.y, nq.z, nq.w}, wk[4] = {nk.x, nk.y, nk.z, nk.w};
#pragma unroll
        for (int e = 0; e < 4; e++)
            dot += (kv[4 * i + e] * rk * (1.0f + wk[e])) * (hv[4 * i + e] * rq * (1.0f + wq[e]));
    }
    dot = block_sum<8>(dot, sm);
    float g = dot / 45.254833995939045f;
    const float sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
    const float sg = qw_sigmoid(g);
    float gv[8], ssc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) { gv[e] = sg * val[e]; ssc += gv[e] * gv[e]; }
    ssc = block_sum<8>(ssc, sm);
    const float rc = rsqrtf(ssc / (float)QW_HIDDEN + QW_RMS_EPS);
    int P = 0;
    if (FUSED) P = *d_pos;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = s * QW_HIDDEN + (i * 256 + tid) * 4;
        const float4 nc = *reinterpret_cast<const float4 *>(w.norm_conv + c);
        const float wc[4] = {nc.x, nc.y, nc.z, nc.w};
        float gvn[4];
#pragma unroll
        for (int e = 0; e < 4; e++) gvn[e] = gv[4 * i + e] * rc * (1.0f + wc[e]);
        if (FUSED) {
            /* taps: w0 -> P-9 (= slot P%9, overwritten below), w1 -> P-6, w2 -> P-3, w3 -> current */
            const float4 r0 = *reinterpret_cast<const float4 *>(ring + ring_slot(P - 9) * QW_HC_HIDDEN + c);
            const float4 r1 = *reinterpret_cast<const float4 *>(ring + ring_slot(P - 6) * QW_HC_HIDDEN + c);
            const float4 r2 = *reinterpret_cast<const float4 *>(ring + ring_slot(P - 3) * QW_HC_HIDDEN + c);
            const float a0[4] = {r0.x, r0.y, r0.z, r0.w}, a1[4] = {r1.x, r1.y, r1.z, r1.w},
                        a2[4] = {r2.x, r2.y, r2.z, r2.w};
            float out[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float4 cw = *reinterpret_cast<const float4 *>(w.conv_w + (size_t)(c + e) * 4);
                const float acc = cw.x * a0[e] + cw.y * a1[e] + cw.z * a2[e] + cw.w * gvn[e];
                out[e] = hv[4 * i + e] + (gv[4 * i + e] + qw_silu(acc));
            }
            *reinterpret_cast<float4 *>(ring + ring_slot(P) * QW_HC_HIDDEN + c) =
                make_float4(gvn[0], gvn[1], gvn[2], gvn[3]);
            *reinterpret_cast<float4 *>(h + rowoff + (i * 256 + tid) * 4) =
                make_float4(out[0], out[1], out[2], out[3]);
        } else {
            const size_t o = (size_t)t * QW_HC_HIDDEN + c;
            *reinterpret_cast<float4 *>(gvn_ws + o) = make_float4(gvn[0], gvn[1], gvn[2], gvn[3]);
            *reinterpret_cast<float4 *>(gv_ws + o) =
                make_float4(gv[4 * i], gv[4 * i + 1], gv[4 * i + 2], gv[4 * i + 3]);
            if (o_prev)
                *reinterpret_cast<float4 *>(h + o) =
                    make_float4(hv[4 * i], hv[4 * i + 1], hv[4 * i + 2], hv[4 * i + 3]);
        }
    }
}

/* phase B: one thread per (t, channel) */
static __global__ void __launch_bounds__(256) k_ple_b(const float *__restrict__ conv_w, const float *__restrict__ ring,
                                               int P, int T, const float *__restrict__ gv_ws,
                                               const float *__restrict__ gvn_ws, float *__restrict__ h) {
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const float4 cw = *reinterpret_cast<const float4 *>(conv_w + (size_t)c * 4);
    const float wk[4] = {cw.x, cw.y, cw.z, cw.w};
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int tt = t - 9 + 3 * k;
        const float x = tt >= 0 ? gvn_ws[(size_t)tt * QW_HC_HIDDEN + c] : ring[ring_slot(P + tt) * QW_HC_HIDDEN + c];
        acc += wk[k] * x;
    }
    const size_t o = (size_t)t * QW_HC_HIDDEN + c;
    h[o] = h[o] + (gv_ws[o] + qw_silu(acc));
}

/* phase C: ring update with the last min(T, 9) gvn columns */
static __global__ void __launch_bounds__(256) k_ple_c(float *ring, int P, int T, const float *gvn_ws) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    for (int t = T > 9 ? T - 9 : 0; t < T; t++)
        ring[ring_slot(P + t) * QW_HC_HIDDEN + c] = gvn_ws[(size_t)t * QW_HC_HIDDEN + c];
}

extern "C" int qw_ple_decode(qw_ple_weights w, float *ring, const int32_t *d_pos, const float *key,
                             const float *value, float *h, const float *o_prev, const float *winj_prev,
                             cudaStream_t s) {
    if (!ring || !d_pos || !key || !value || !h || (o_prev && !winj_prev)) return -1;
    k_ple_a<true><<<dim3(4, 1), 256, 0, s>>>(w, ring, d_pos, key, value, h, o_prev, winj_prev, nullptr, nullptr);
    return QW_CUDA_LAUNCH_CHECK();
}

extern "C" size_t qw_ple_prefill_ws_bytes(int T) { return (size_t)2 * T * QW_HC_HIDDEN * sizeof(float); }

extern "C" int qw_ple_prefill(qw_ple_weights w, float *ring, int P, int T, const float *key, const float *value,
                              float *h, const float *o_prev, const float *winj_prev, void *ws, cudaStream_t s) {
    if (!ring || T <= 0 || P < 0 || !key || !value || !h || !ws || (o_prev && !winj_prev)) return -1;
    float *gv = (float *)ws, *gvn = gv + (size_t)T * QW_HC_HIDDEN;
    k_ple_a<false><<<dim3(4, T), 256, 0, s>>>(w, ring, nullptr, key, value, h, o_prev, winj_prev, gv, gvn);
    k_ple_b<<<dim3(QW_HC_HIDDEN / 256, T), 256, 0, s>>>(w.conv_w, ring, P, T, gv, gvn, h);
    k_ple_c<<<QW_HC_HIDDEN / 256, 256, 0, s>>>(ring, P, T, gvn);
    return QW_CUDA_LAUNCH_CHECK();
}
