/*
 * core_sample.cu — top-K (K <= 64) and argmax over fp32 logits.
 * Order: value descending, ties -> lower index; NaN treated as -inf.
 * top-K: pass 1 = every block bitonic-sorts a slice of TK_N1 values in shared
 * memory and keeps its K best; further passes reduce the candidates the same
 * way until a single block holds them, which writes the final sorted list.
 */
#include "core_common.cuh"

#define TK_N1 4096        /* elements per block, pass 1 */
#define TK_N2 8192        /* elements per block, merge passes */
#define TK_THREADS 1024

static __device__ __forceinline__ bool tk_before(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

template <int N>
static __global__ void __launch_bounds__(TK_THREADS) k_topk_pass(const float *__restrict__ vin, const int32_t *__restrict__ iin,
                                                          int n, int K, float *__restrict__ vout,
                                                          int32_t *__restrict__ iout) {
    extern __shared__ __align__(16) unsigned char smraw[];
    float *sv = reinterpret_cast<float *>(smraw);
    int *si = reinterpret_cast<int *>(sv + N);
    const int base = blockIdx.x * N, tid = threadIdx.x;
    for (int i = tid; i < N; i += TK_THREADS) {
        const int g = base + i;
        float v = -INFINITY;
        int id = 0x7fffffff;
        if (g < n) {
            v = vin[g];
            if (v != v) v = -INFINITY;
            id = iin ? iin[g] : g;
        }
        sv[i] = v;
        si[i] = id;
    }
    __syncthreads();
    /* bitonic sort, "before" order first */
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N / 2; i += TK_THREADS) {
                const int a = 2 * i - (i & (j - 1)), b = a + j;   /* a has bit j clear */
                const bool up = (a & k) == 0;                     /* ascending in "before" order */
                const float va = sv[a], vb = sv[b];
                const int ia = si[a], ib = si[b];
                const bool swap = up ? tk_before(vb, ib, va, ia) : tk_before(va, ia, vb, ib);
                if (swap) { sv[a] = vb; sv[b] = va; si[a] = ib; si[b] = ia; }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < K; i += TK_THREADS) {
        vout[blockIdx.x * K + i] = sv[i];
        iout[blockIdx.x * K + i] = si[i];
    }
}

extern "C" int qw_core_init_sample(void) {
    if (cudaFuncSetAttribute(k_topk_pass<TK_N1>, cudaFuncAttributeMaxDynamicSharedMemorySize, TK_N1 * 8)) return -1;
    if (cudaFuncSetAttribute(k_topk_pass<TK_N2>, cudaFuncAttributeMaxDynamicSharedMemorySize, TK_N2 * 8)) return -1;
    return 0;
}

extern "C" size_t qw_topk_ws_bytes(int n) {
    const size_t nb = ((size_t)n + TK_N1 - 1) / TK_N1;
    return 2 * (nb * 64 * 8) + 1024;   /* two ping-pong candidate buffers */
}

extern "C" int qw_topk(const float *logits, int n, int K, float *vals, int32_t *ids, void *ws, cudaStream_t s) {
    if (!logits || n <= 0 || K <= 0 || K > 64 || K > n || !vals || !ids || !ws) return -1;
    const size_t nb1 = ((size_t)n + TK_N1 - 1) / TK_N1;
    float *v0 = (float *)ws;
    int32_t *i0 = (int32_t *)(v0 + nb1 * 64);
    float *v1 = (float *)(i0 + nb1 * 64);
    int32_t *i1 = (int32_t *)(v1 + nb1 * 64);
    int cnt = (int)nb1;
    if (nb1 == 1) {
        k_topk_pass<TK_N1><<<1, TK_THREADS, TK_N1 * 8, s>>>(logits, nullptr, n, K, vals, ids);
        return QW_CUDA_LAUNCH_CHECK();
    }
    k_topk_pass<TK_N1><<<cnt, TK_THREADS, TK_N1 * 8, s>>>(logits, nullptr, n, K, v0, i0);
    int m = cnt * K;
    for (;;) {
        const int nb = (m + TK_N2 - 1) / TK_N2;
        if (nb == 1) {
            k_topk_pass<TK_N2><<<1, TK_THREADS, TK_N2 * 8, s>>>(v0, i0, m, K, vals, ids);
            break;
        }
        k_topk_pass<TK_N2><<<nb, TK_THREADS, TK_N2 * 8, s>>>(v0, i0, m, K, v1, i1);
        float *tv = v0; v0 = v1; v1 = tv;
        int32_t *ti = i0; i0 = i1; i1 = ti;
        m = nb * K;
    }
    return QW_CUDA_LAUNCH_CHECK();
}

/* ------------------------------------------------------------- argmax */
#define AM_BLOCKS 136
static __device__ __forceinline__ void am_merge(float &v, int &i, float v2, int i2) {
    if (tk_before(v2, i2, v, i)) { v = v2; i = i2; }
}
static __device__ __forceinline__ void am_block(float &v, int &id) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(QW_FULL_MASK, v, o);
        const int i2 = __shfl_xor_sync(QW_FULL_MASK, id, o);
        am_merge(v, id, v2, i2);
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { sv[wid] = v; si[wid] = id; }
    __syncthreads();
    if (wid == 0) {
        v = lane < nw ? sv[lane] : -INFINITY;
        id = lane < nw ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(QW_FULL_MASK, v, o);
            const int i2 = __shfl_xor_sync(QW_FULL_MASK, id, o);
            am_merge(v, id, v2, i2);
        }
    }
}
static __global__ void __launch_bounds__(256) k_argmax1(const float *x, int n, float *bv, int *bi) {
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float y = x[i];
        if (y != y) y = -INFINITY;
        am_merge(v, id, y, i);
    }
    am_block(v, id);
    if (threadIdx.x == 0) { bv[blockIdx.x] = v; bi[blockIdx.x] = id; }
}
static __global__ void __launch_bounds__(256) k_argmax2(const float *bv, const int *bi, int nb, int32_t *out) {
    float v = -INFINITY;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < nb; i += 256) am_merge(v, id, bv[i], bi[i]);
    am_block(v, id);
    if (threadIdx.x == 0) *out = id == 0x7fffffff ? 0 : id;
}

/* argmax + its softmax probability: per-block (max, id, sum exp(x - max)), merged in fixed order */
struct AmP { float v; int id; float s; };
static __device__ __forceinline__ AmP amp_merge(AmP a, AmP b) {
    AmP r;
    const bool tb = b.v > a.v || (b.v == a.v && b.id < a.id);
    r.v = tb ? b.v : a.v; r.id = tb ? b.id : a.id;
    r.s = (a.s == 0.f ? 0.f : a.s * __expf(a.v - r.v)) + (b.s == 0.f ? 0.f : b.s * __expf(b.v - r.v));
    return r;
}
static __device__ AmP amp_block(AmP x) {
    __shared__ AmP sh[256];
    sh[threadIdx.x] = x;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] = amp_merge(sh[threadIdx.x], sh[threadIdx.x + o]);
        __syncthreads();
    }
    return sh[0];
}
static __global__ void __launch_bounds__(256) k_amp1(const float *x, int n, AmP *part) {
    AmP a = {-INFINITY, 0x7fffffff, 0.f};
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float y = x[i];
        if (y != y) continue;
        AmP b = {y, i, 1.f};
        a = amp_merge(a, b);
    }
    a = amp_block(a);
    if (threadIdx.x == 0) part[blockIdx.x] = a;
}
static __global__ void __launch_bounds__(256) k_amp2(const AmP *part, int nb, int32_t *id, float *prob) {
    AmP a = {-INFINITY, 0x7fffffff, 0.f};
    for (int i = threadIdx.x; i < nb; i += 256) a = amp_merge(a, part[i]);
    a = amp_block(a);
    if (threadIdx.x == 0) { *id = a.id == 0x7fffffff ? 0 : a.id; *prob = a.s > 0.f ? 1.f / a.s : 0.f; }
}
extern "C" int qw_argmax_prob(const float *logits, int n, int32_t *id, float *prob, void *ws, cudaStream_t s) {
    if (!logits || n <= 0 || !id || !prob || !ws) return -1;
    k_amp1<<<AM_BLOCKS, 256, 0, s>>>(logits, n, (AmP *)ws);
    k_amp2<<<1, 256, 0, s>>>((const AmP *)ws, AM_BLOCKS, id, prob);
    return QW_CUDA_LAUNCH_CHECK();
}

extern "C" int qw_argmax(const float *logits, int n, int32_t *id, void *ws, cudaStream_t s) {
    if (!logits || n <= 0 || !id || !ws) return -1;
    float *bv = (float *)ws;
    int *bi = (int *)(bv + AM_BLOCKS);
    k_argmax1<<<AM_BLOCKS, 256, 0, s>>>(logits, n, bv, bi);
    k_argmax2<<<1, 256, 0, s>>>(bv, bi, AM_BLOCKS, id);
    return QW_CUDA_LAUNCH_CHECK();
}
