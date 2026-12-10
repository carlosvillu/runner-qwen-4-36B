/*
 * core_dn.cu — Gated DeltaNet (spec 02): causal conv + SiLU, l2norm, beta/g,
 * recurrent gated delta rule with the state in registers, gated RMSNorm.
 *
 * State layout S[j][dk][dv] fp32 (j = v head).  The recurrence of one head
 * for one token, per dv column (all fp32):
 *   S *= exp(g);  kv = S^T k;  delta = (v - kv) * beta;  S += k delta^T;  o = S^T q
 * Each thread owns one dv column (or a 1/SPLIT slice of it in dk), so kv and
 * o are per-thread dot products and the state never leaves registers while
 * the tokens of a prefill are scanned.
 */
#include "core_common.cuh"

#define DN_HK QW_LA_QK_HEADS   /* 16  */
#define DN_HV QW_LA_V_HEADS    /* 32  */
#define DN_D  QW_LA_HEAD_DIM   /* 128 */
#define DN_C  QW_LA_CONV_DIM   /* 8192 */
#define DN_QSCALE 0.088388346f /* fp32(128^-0.5) */

/* ================================================================ decode
 * grid 16 (qk head hk), 256 threads: thread = (vh = tid/128, d = tid%128),
 * v head j = 2hk + vh.  Threads 0..127 convolve q channel hk*128+d, threads
 * 128..255 k channel 2048+hk*128+d, every thread its v channel.  Each conv
 * channel is owned by exactly one thread (in-place state update is safe). */
static __global__ void __launch_bounds__(256) k_dn_decode(qw_dn_weights w, float *__restrict__ conv,
                                                   float *__restrict__ S, const float *__restrict__ qkv,
                                                   const float *__restrict__ z, const float *__restrict__ aa,
                                                   const float *__restrict__ bb, float *__restrict__ out,
                                                   void *outq) {
    __shared__ float qs[DN_D], ks[DN_D];
    __shared__ float sm[8 * 2];
    const int hk = blockIdx.x, tid = threadIdx.x, vh = tid >> 7, d = tid & 127, j = 2 * hk + vh;

    auto conv1 = [&](int c) -> float {
        const float4 st = reinterpret_cast<const float4 *>(conv)[c];
        const float4 cw = reinterpret_cast<const float4 *>(w.conv_w)[c];
        const float x = qkv[c];
        reinterpret_cast<float4 *>(conv)[c] = make_float4(st.y, st.z, st.w, x);
        return qw_silu(cw.x * st.y + cw.y * st.z + cw.z * st.w + cw.w * x);
    };
    const float yqk = conv1(vh * QW_LA_KEY_DIM + hk * DN_D + d);  /* q (vh 0) or k (vh 1) */
    const float yv = conv1(2 * QW_LA_KEY_DIM + j * DN_D + d);

    /* S column prefetch (independent of the above) */
    float *Sj = S + (size_t)j * DN_D * DN_D + d;
    float st[DN_D];
#pragma unroll
    for (int i = 0; i < DN_D; i++) st[i] = Sj[i * DN_D];

    float sq[2] = {vh == 0 ? yqk * yqk : 0.0f, vh == 1 ? yqk * yqk : 0.0f};
    block_sum_n<8, 2>(sq, sm);
    if (vh == 0) qs[d] = yqk * rsqrtf(sq[0] + 1e-6f) * DN_QSCALE;
    else         ks[d] = yqk * rsqrtf(sq[1] + 1e-6f);
    const float beta = qw_sigmoid(bb[j]);
    const float decay = expf(-expf(w.A_log[j]) * qw_softplus(aa[j] + w.dt_bias[j]));
    __syncthreads();

    float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
    for (int i = 0; i < DN_D; i += 4) {
        const float4 k4 = *reinterpret_cast<const float4 *>(ks + i);
        kv0 += st[i] * k4.x; kv1 += st[i + 1] * k4.y; kv2 += st[i + 2] * k4.z; kv3 += st[i + 3] * k4.w;
    }
    const float kv = ((kv0 + kv1) + (kv2 + kv3)) * decay;
    const float delta = (yv - kv) * beta;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
    for (int i = 0; i < DN_D; i += 4) {
        const float4 k4 = *reinterpret_cast<const float4 *>(ks + i);
        const float4 q4 = *reinterpret_cast<const float4 *>(qs + i);
        st[i] = st[i] * decay + k4.x * delta;         o0 += st[i] * q4.x;
        st[i + 1] = st[i + 1] * decay + k4.y * delta; o1 += st[i + 1] * q4.y;
        st[i + 2] = st[i + 2] * decay + k4.z * delta; o2 += st[i + 2] * q4.z;
        st[i + 3] = st[i + 3] * decay + k4.w * delta; o3 += st[i + 3] * q4.w;
    }
#pragma unroll
    for (int i = 0; i < DN_D; i++) Sj[i * DN_D] = st[i];
    const float o = (o0 + o1) + (o2 + o3);

    float ss[2] = {vh == 0 ? o * o : 0.0f, vh == 1 ? o * o : 0.0f};
    block_sum_n<8, 2>(ss, sm);
    const float r = rsqrtf((vh ? ss[1] : ss[0]) / (float)DN_D + QW_RMS_EPS);
    const float y = (o * r) * w.norm_w[d] * qw_sigmoid(z[j * DN_D + d]);
    out[j * DN_D + d] = y;
    if (outq) {
        float v1[1] = {y};
        q8_store<1>(v1, q8_qs(outq, QW_LA_VAL_DIM, 0), q8_ds(outq, QW_LA_VAL_DIM, 0), (j * DN_D + d) >> 5);
    }
}

extern "C" int qw_dn_decode(qw_dn_weights w, qw_dn_state st, const float *qkv, const float *z, const float *a,
                            const float *b, float *out, void *out_q8, cudaStream_t s) {
    if (!st.conv || !st.S || !qkv || !z || !a || !b || !out) return -1;
    k_dn_decode<<<DN_HK, 256, 0, s>>>(w, st.conv, st.S, qkv, z, a, b, out, out_q8);
    return QW_CUDA_LAUNCH_CHECK();
}

/* ================================================================ prefill
 * workspace layout (floats): qn [T][16][128] | kn [T][16][128] | v [T][32][128]
 *                            | beta [T][32] | decay [T][32]                 */
struct DnWs {
    float *qn, *kn, *v, *beta, *decay;
};
static DnWs dn_ws(void *ws, int T) {
    DnWs r;
    r.qn = (float *)ws;
    r.kn = r.qn + (size_t)T * QW_LA_KEY_DIM;
    r.v = r.kn + (size_t)T * QW_LA_KEY_DIM;
    r.beta = r.v + (size_t)T * QW_LA_VAL_DIM;
    r.decay = r.beta + (size_t)T * DN_HV;
    return r;
}
extern "C" size_t qw_dn_prefill_ws_bytes(int T) {
    return (size_t)T * (2 * QW_LA_KEY_DIM + QW_LA_VAL_DIM + 2 * DN_HV) * sizeof(float);
}

/* conv (taps from rows or from the old state) + SiLU for channel c, row t */
static __device__ __forceinline__ float dn_conv_row(const float *qkv, int ld, const float *conv, const float *conv_w,
                                             int c, int t) {
    const float4 cw = reinterpret_cast<const float4 *>(conv_w)[c];
    const float wk[4] = {cw.x, cw.y, cw.z, cw.w};
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tt = t - 3 + i;
        const float x = tt >= 0 ? qkv[(size_t)tt * ld + c] : conv[c * 4 + 4 + tt];
        acc += wk[i] * x;
    }
    return qw_silu(acc);
}

/* grid (48, T), 128 threads.  bx < 16: q/k head bx; else v head bx-16. */
static __global__ void __launch_bounds__(128) k_dn_prep(qw_dn_weights w, const float *__restrict__ conv,
                                                 const float *__restrict__ qkv, const float *__restrict__ aa,
                                                 const float *__restrict__ bb, int ld, DnWs ws) {
    __shared__ float sm[4 * 2];
    const int bx = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (bx < DN_HK) {
        const float q = dn_conv_row(qkv, ld, conv, w.conv_w, bx * DN_D + d, t);
        const float k = dn_conv_row(qkv, ld, conv, w.conv_w, QW_LA_KEY_DIM + bx * DN_D + d, t);
        float sq[2] = {q * q, k * k};
        block_sum_n<4, 2>(sq, sm);
        const size_t o = ((size_t)t * DN_HK + bx) * DN_D + d;
        ws.qn[o] = q * rsqrtf(sq[0] + 1e-6f) * DN_QSCALE;
        ws.kn[o] = k * rsqrtf(sq[1] + 1e-6f);
    } else {
        const int j = bx - DN_HK;
        ws.v[((size_t)t * DN_HV + j) * DN_D + d] =
            dn_conv_row(qkv, ld, conv, w.conv_w, 2 * QW_LA_KEY_DIM + j * DN_D + d, t);
        if (d == 0) {
            ws.beta[t * DN_HV + j] = qw_sigmoid(bb[(size_t)t * ld + j]);
            ws.decay[t * DN_HV + j] =
                expf(-expf(w.A_log[j]) * qw_softplus(aa[(size_t)t * ld + j] + w.dt_bias[j]));
        }
    }
}

/* new conv state = raw columns of positions P+T-4 .. P+T-1 */
struct DnSnap { float *S[2], *conv[2]; int t[2]; };   /* up to 2 snapshots (unused: NULL) */
static __global__ void __launch_bounds__(256) k_dn_conv_state(float *conv, const float *qkv, int ld, int T,
                                                               DnSnap sn) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const float4 old = reinterpret_cast<const float4 *>(conv)[c];
    const float o4[4] = {old.x, old.y, old.z, old.w};
#pragma unroll
    for (int q = 0; q < 2; q++)
    if (sn.conv[q]) {   /* state after tokens 0..t (snapshot for speculative rollback) */
        float *conv_mid = sn.conv[q];
        const int Tm = sn.t[q] + 1;
        float m[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int tt = Tm - 4 + i;
            m[i] = tt >= 0 ? qkv[(size_t)tt * ld + c] : o4[Tm + i];
        }
        reinterpret_cast<float4 *>(conv_mid)[c] = make_float4(m[0], m[1], m[2], m[3]);
    }
    float n[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tt = T - 4 + i;
        n[i] = tt >= 0 ? qkv[(size_t)tt * ld + c] : o4[T + i];
    }
    reinterpret_cast<float4 *>(conv)[c] = make_float4(n[0], n[1], n[2], n[3]);
}

/* Sequential scan.  grid 32 (v head j), 128*SPLIT threads.
 * thread: dv = tid / SPLIT, part = tid % SPLIT; owns dk = 4*(part + SPLIT*i) + e
 * (float4 chunks interleaved so the SPLIT parts of a warp read adjacent 16 B
 * of the k/q rows: conflict-free).  Tokens are staged CH at a time in smem
 * (double buffered with cp.async).                                          */
#define DN_CH 16
template <int SPLIT>
struct DnScanSmem {
    float k[2][DN_CH][DN_D];
    float q[2][DN_CH][DN_D];
    float v[2][DN_CH][DN_D];
    float beta[2][DN_CH];
    float decay[2][DN_CH];
};

static __device__ __forceinline__ void cp_async16(void *dst, const void *src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
static __device__ __forceinline__ void cp_async4(void *dst, const void *src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
static __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int SPLIT>
static __global__ void __launch_bounds__(128 * SPLIT) k_dn_scan(float *__restrict__ S, DnWs ws, int T,
                                                         float *__restrict__ out, DnSnap sn) {
    constexpr int NT = 128 * SPLIT;
    constexpr int NK = DN_D / SPLIT;      /* dk values per thread */
    constexpr int NC = NK / 4;            /* float4 chunks per thread */
    extern __shared__ __align__(16) unsigned char smraw[];
    DnScanSmem<SPLIT> &sm = *reinterpret_cast<DnScanSmem<SPLIT> *>(smraw);
    const int j = blockIdx.x, hk = j >> 1, tid = threadIdx.x;
    const int dv = tid / SPLIT, part = tid % SPLIT;

    auto stage = [&](int buf, int t0) {
        const int n = min(DN_CH, T - t0);
        /* k, q, v rows: n*128 floats each = n*32 float4 */
        for (int i = tid; i < n * 32; i += NT) {
            const int r = i >> 5, c4 = (i & 31) * 4;
            cp_async16(&sm.k[buf][r][c4], ws.kn + ((size_t)(t0 + r) * DN_HK + hk) * DN_D + c4);
            cp_async16(&sm.q[buf][r][c4], ws.qn + ((size_t)(t0 + r) * DN_HK + hk) * DN_D + c4);
            cp_async16(&sm.v[buf][r][c4], ws.v + ((size_t)(t0 + r) * DN_HV + j) * DN_D + c4);
        }
        if (tid < n) {
            cp_async4(&sm.beta[buf][tid], ws.beta + (size_t)(t0 + tid) * DN_HV + j);
            cp_async4(&sm.decay[buf][tid], ws.decay + (size_t)(t0 + tid) * DN_HV + j);
        }
        cp_async_commit();
    };

    stage(0, 0);
    float st[NK];
    float *Sj = S + (size_t)j * DN_D * DN_D + dv;
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) st[4 * c + e] = Sj[(4 * (part + SPLIT * c) + e) * DN_D];

    const int nchunks = (T + DN_CH - 1) / DN_CH;
    for (int ci = 0; ci < nchunks; ci++) {
        const int buf = ci & 1, t0 = ci * DN_CH;
        if (ci + 1 < nchunks) { stage(buf ^ 1, t0 + DN_CH); cp_async_wait<1>(); }
        else cp_async_wait<0>();
        __syncthreads();
        const int n = min(DN_CH, T - t0);
        for (int r = 0; r < n; r++) {
            const float *kr = sm.k[buf][r], *qr = sm.q[buf][r];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float4 k4 = *reinterpret_cast<const float4 *>(kr + 4 * (part + SPLIT * c));
                a0 += st[4 * c] * k4.x; a1 += st[4 * c + 1] * k4.y;
                a2 += st[4 * c + 2] * k4.z; a3 += st[4 * c + 3] * k4.w;
            }
            float kv = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int o = 1; o < SPLIT; o <<= 1) kv += __shfl_xor_sync(QW_FULL_MASK, kv, o);
            const float decay = sm.decay[buf][r];
            kv *= decay;
            const float delta = (sm.v[buf][r][dv] - kv) * sm.beta[buf][r];
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const int i = 4 * (part + SPLIT * c);
                const float4 k4 = *reinterpret_cast<const float4 *>(kr + i);
                const float4 q4 = *reinterpret_cast<const float4 *>(qr + i);
                st[4 * c] = st[4 * c] * decay + k4.x * delta;         o0 += st[4 * c] * q4.x;
                st[4 * c + 1] = st[4 * c + 1] * decay + k4.y * delta; o1 += st[4 * c + 1] * q4.y;
                st[4 * c + 2] = st[4 * c + 2] * decay + k4.z * delta; o2 += st[4 * c + 2] * q4.z;
                st[4 * c + 3] = st[4 * c + 3] * decay + k4.w * delta; o3 += st[4 * c + 3] * q4.w;
            }
            float o = (o0 + o1) + (o2 + o3);
#pragma unroll
            for (int s = 1; s < SPLIT; s <<= 1) o += __shfl_xor_sync(QW_FULL_MASK, o, s);
            if (part == 0) out[((size_t)(t0 + r) * DN_HV + j) * DN_D + dv] = o;
            float *S_mid = sn.S[0] && t0 + r == sn.t[0] ? sn.S[0] : sn.S[1] && t0 + r == sn.t[1] ? sn.S[1] : NULL;
            if (S_mid) {   /* snapshot after this token */
                float *Mj = S_mid + (size_t)j * DN_D * DN_D + dv;
#pragma unroll
                for (int c = 0; c < NC; c++)
#pragma unroll
                    for (int e = 0; e < 4; e++) Mj[(4 * (part + SPLIT * c) + e) * DN_D] = st[4 * c + e];
            }
        }
        __syncthreads();   /* buffer buf is refilled by the next iteration's stage */
    }
#pragma unroll
    for (int c = 0; c < NC; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) Sj[(4 * (part + SPLIT * c) + e) * DN_D] = st[4 * c + e];
}

/* gated RMSNorm in place on out[T][32][128]: warp per (t, j) row */
static __global__ void __launch_bounds__(256) k_dn_gnorm(float *__restrict__ out, const float *__restrict__ z, int ld,
                                                  const float *__restrict__ nw, int T, void *outq) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= T * DN_HV) return;   /* whole warp exits together */
    const int t = row / DN_HV, j = row % DN_HV;
    float *orow = out + (size_t)row * DN_D;
    const float4 o = reinterpret_cast<const float4 *>(orow)[lane];
    const float ss = warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
    const float r = rsqrtf(ss / (float)DN_D + QW_RMS_EPS);
    const float4 wv = reinterpret_cast<const float4 *>(nw)[lane];
    const float4 zz = *reinterpret_cast<const float4 *>(z + (size_t)t * ld + j * DN_D + lane * 4);
    float y[4] = {(o.x * r) * wv.x * qw_sigmoid(zz.x), (o.y * r) * wv.y * qw_sigmoid(zz.y),
                  (o.z * r) * wv.z * qw_sigmoid(zz.z), (o.w * r) * wv.w * qw_sigmoid(zz.w)};
    reinterpret_cast<float4 *>(orow)[lane] = make_float4(y[0], y[1], y[2], y[3]);
    if (outq) q8_store<4>(y, q8_qs(outq, QW_LA_VAL_DIM, t), q8_ds(outq, QW_LA_VAL_DIM, t), (j * DN_D + lane * 4) >> 5);
}

static int g_dn_split = 4;
extern "C" void qw_dn_set_split(int split) { g_dn_split = split; }   /* benchmarking hook */

template <int SPLIT>
static void launch_scan(float *S, DnWs w, int T, float *out, DnSnap sn, cudaStream_t s) {
    const size_t smem = sizeof(DnScanSmem<SPLIT>);   /* opt-in done by qw_core_init */
    k_dn_scan<SPLIT><<<DN_HV, 128 * SPLIT, smem, s>>>(S, w, T, out, sn);
}

extern "C" int qw_core_init_dn(void) {
    if (cudaFuncSetAttribute(k_dn_scan<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(DnScanSmem<1>)))
        return -1;
    if (cudaFuncSetAttribute(k_dn_scan<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(DnScanSmem<2>)))
        return -1;
    if (cudaFuncSetAttribute(k_dn_scan<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(DnScanSmem<4>)))
        return -1;
    return 0;
}

extern "C" int qw_dn_prefill(qw_dn_weights w, qw_dn_state st, int T, const float *qkv, const float *z,
                             const float *a, const float *b, int ld, float *out, void *out_q8, void *ws,
                             cudaStream_t s) {
    return qw_dn_prefill_snap(w, st, T, qkv, z, a, b, ld, out, out_q8, ws, NULL, NULL, 0, s);
}

extern "C" int qw_dn_prefill_snap(qw_dn_weights w, qw_dn_state st, int T, const float *qkv, const float *z,
                                  const float *a, const float *b, int ld, float *out, void *out_q8, void *ws,
                                  float *S_mid, float *conv_mid, int t_mid, cudaStream_t s) {
    return qw_dn_prefill_snap2(w, st, T, qkv, z, a, b, ld, out, out_q8, ws, S_mid, conv_mid, t_mid, NULL, NULL, 0, s);
}

extern "C" int qw_dn_prefill_snap2(qw_dn_weights w, qw_dn_state st, int T, const float *qkv, const float *z,
                                   const float *a, const float *b, int ld, float *out, void *out_q8, void *ws,
                                   float *S_mid, float *conv_mid, int t_mid,
                                   float *S_mid2, float *conv_mid2, int t_mid2, cudaStream_t s) {
    if (T <= 0 || !st.conv || !st.S || !qkv || !z || !a || !b || !out || !ws || ld < 1) return -1;
    if ((S_mid != NULL) != (conv_mid != NULL) || (S_mid && (t_mid < 0 || t_mid >= T))) return -1;
    if ((S_mid2 != NULL) != (conv_mid2 != NULL) || (S_mid2 && (t_mid2 < 0 || t_mid2 >= T || t_mid2 == t_mid))) return -1;
    DnSnap sn = {{S_mid, S_mid2}, {conv_mid, conv_mid2}, {t_mid, t_mid2}};
    DnWs W = dn_ws(ws, T);
    k_dn_prep<<<dim3(DN_HK + DN_HV, T), 128, 0, s>>>(w, st.conv, qkv, a, b, ld, W);
    k_dn_conv_state<<<DN_C / 256, 256, 0, s>>>(st.conv, qkv, ld, T, sn);
    switch (g_dn_split) {
    case 1: launch_scan<1>(st.S, W, T, out, sn, s); break;
    case 2: launch_scan<2>(st.S, W, T, out, sn, s); break;
    default: launch_scan<4>(st.S, W, T, out, sn, s); break;
    }
    k_dn_gnorm<<<(T * DN_HV + 7) / 8, 256, 0, s>>>(out, z, ld, w.norm_w, T, out_q8);
    return QW_CUDA_LAUNCH_CHECK();
}
