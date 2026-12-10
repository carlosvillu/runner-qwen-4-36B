/*
 * core_fa.cu — prefill attention for the QSA layers on tensor cores
 * (mma.sync m16n8k16, fp16 inputs, fp32 accumulate, fp32 online softmax).
 *
 * Block = one kv head g and 16 consecutive query positions; its 128 "rows"
 * are (position, q head) pairs for the 8 q heads that share kv head g, so a
 * K/V tile is loaded once for 8 heads.  8 warps, warp w owns rows 16w..16w+15
 * = positions 2w, 2w+1 (thread rows: lane/4 -> pos 2w, lane/4+8 -> pos 2w+1,
 * both q head g*8 + lane/4).  K/V tiles of 32 keys.  Shared memory rows are
 * 512 B (256 halves) with a 16 B-chunk XOR swizzle (chunk ^ (row & 7)).
 *
 * Mask per (row at position p, key j): j <= p, and if nc(p) = (p+1)/4 > 512:
 * j >= 4 nc  or  group j/4 selected (bit j/4 of mask[t]).  Key tiles that no
 * row of the block can see are skipped.
 */
#include "core_common.cuh"
#include "core_qsa.cuh"

#define FA_POS 16
#define FA_ROWS 128
#define FA_KT 32
#define FA_THREADS 256
#define FA_SMEM ((FA_ROWS + 2 * FA_KT) * 512)

static __device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }

static __device__ __forceinline__ void cp16_zfill(unsigned dst, const void *src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
static __device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
static __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

static __device__ __forceinline__ void ldm_x4(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
static __device__ __forceinline__ void ldm_x4_t(unsigned addr, unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
static __device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ unsigned pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned *>(&h);
}
/* byte offset of (row, 16B chunk) in a swizzled 512 B-row tile */
static __device__ __forceinline__ unsigned swz(int row, int chunk) { return (unsigned)(row * 512 + ((chunk ^ (row & 7)) << 4)); }

static __global__ void __launch_bounds__(FA_THREADS, 1)
k_fa_prefill(const uint16_t *__restrict__ Kc, const uint16_t *__restrict__ Vc, int max_ctx, int P, int T,
             const uint16_t *__restrict__ q16, const unsigned *__restrict__ mask, int W,
             const float *__restrict__ qg, int ld, float *__restrict__ og,
             const uint16_t *__restrict__ Ksc, const uint16_t *__restrict__ Vsc) {
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char *Qs = smem, *Ks = smem + FA_ROWS * 512, *Vs = Ks + FA_KT * 512;
    const unsigned sQ = smem_u32(Qs), sK = smem_u32(Ks), sV = smem_u32(Vs);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int pb = gridDim.x - 1 - blockIdx.x;          /* heavy (late) blocks first */
    const int g = blockIdx.y;
    const int t0 = pb * FA_POS, pos0 = P + t0;
    const int kmax = min(pos0 + FA_POS - 1, P + T - 1);
    const uint16_t *Kg = Kc + (size_t)g * max_ctx * 256, *Vg = Vc + (size_t)g * max_ctx * 256;

    /* ---- Q tile (128 rows x 32 chunks) */
    for (int i = tid; i < FA_ROWS * 32; i += FA_THREADS) {
        const int r = i >> 5, c = i & 31, t = t0 + (r >> 3);
        const bool ok = t < T;
        const uint16_t *src = q16 + ((size_t)(ok ? t : 0) * 16 + g * 8 + (r & 7)) * 256 + c * 8;
        cp16_zfill(sQ + swz(r, c), src, ok);
    }
    cp_commit();

    /* ---- per-thread rows */
    const int hq = lane >> 2;                       /* q head within the group */
    const int tA = t0 + 2 * w, tB = tA + 1;
    const int pA = P + tA, pB = pA + 1;
    const bool vA = tA < T, vB = tB < T;
    const int ncA = (pA + 1) >> 2, ncB = (pB + 1) >> 2;
    const bool spA = ncA > 512, spB = ncB > 512;

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;
    const float sl2 = 0.0625f * 1.4426950408889634f;

    const int ntiles = (kmax + FA_KT) / FA_KT;
    for (int j = 0; j < ntiles; j++) {
        const int k0 = j * FA_KT;
        /* tile needed by any row of the block? */
        int need = 0;
        if (tid < FA_POS) {
            const int t = t0 + tid, p = P + t;
            if (t < T && k0 <= p) {
                const int nc = (p + 1) >> 2;
                if (nc <= 512 || k0 + FA_KT - 1 >= 4 * nc) need = 1;
                else need = ((mask[(size_t)t * W + (k0 >> 7)] >> ((k0 >> 2) & 31)) & 0xffu) != 0;
            }
        }
        if (!__syncthreads_or(need)) continue;
        /* ---- K, V tiles (32 rows x 32 chunks each) */
        if (Ksc) {   /* q8: dequantize into the swizzled fp16 tiles; empty groups keep cp_wait accounting */
            const int8_t *K8 = reinterpret_cast<const int8_t *>(Kc), *V8 = reinterpret_cast<const int8_t *>(Vc);
            for (int i = tid; i < FA_KT * 16; i += FA_THREADS) {
                const int r = i >> 4, c = i & 15, key = k0 + r;
                uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
                if (key <= kmax) {
                    const size_t row = (size_t)g * max_ctx + key;
                    kv8_dq16(reinterpret_cast<const uint4 *>(K8 + row * 256)[c], Ksc[row * 8 + (c >> 1)], a0, a1);
                    kv8_dq16(reinterpret_cast<const uint4 *>(V8 + row * 256)[c], Vsc[row * 8 + (c >> 1)], b0, b1);
                }
                *reinterpret_cast<uint4 *>(Ks + swz(r, 2 * c)) = a0; *reinterpret_cast<uint4 *>(Ks + swz(r, 2 * c + 1)) = a1;
                *reinterpret_cast<uint4 *>(Vs + swz(r, 2 * c)) = b0; *reinterpret_cast<uint4 *>(Vs + swz(r, 2 * c + 1)) = b1;
            }
            cp_commit(); cp_commit();
        } else {
        for (int i = tid; i < FA_KT * 32; i += FA_THREADS) {
            const int r = i >> 5, c = i & 31, key = k0 + r;
            const bool ok = key <= kmax;
            cp16_zfill(sK + swz(r, c), Kg + (size_t)(ok ? key : 0) * 256 + c * 8, ok);
        }
        cp_commit();
        for (int i = tid; i < FA_KT * 32; i += FA_THREADS) {
            const int r = i >> 5, c = i & 31, key = k0 + r;
            const bool ok = key <= kmax;
            cp16_zfill(sV + swz(r, c), Vg + (size_t)(ok ? key : 0) * 256 + c * 8, ok);
        }
        cp_commit();
        }
        cp_wait<1>();
        __syncthreads();

        /* ---- S = Q K^T  (16 rows x 32 keys per warp) */
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
        {
            const int qrow = w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int krow0 = (lane & 7) + (lane >> 4) * 8;
#pragma unroll
            for (int kk = 0; kk < 16; kk++) {
                unsigned a0, a1, a2, a3;
                ldm_x4(sQ + swz(qrow, kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
                for (int nb = 0; nb < 2; nb++) {
                    unsigned b0, b1, b2, b3;
                    ldm_x4(sK + swz(nb * 16 + krow0, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
                    mma16816(s[2 * nb], a0, a1, a2, a3, b0, b1);
                    mma16816(s[2 * nb + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        /* ---- mask + online softmax */
        unsigned bitsA = 0xffu, bitsB = 0xffu;
        if (spA && vA) bitsA = (mask[(size_t)tA * W + (k0 >> 7)] >> ((k0 >> 2) & 31)) & 0xffu;
        if (spB && vB) bitsB = (mask[(size_t)tB * W + (k0 >> 7)] >> ((k0 >> 2) & 31)) & 0xffu;
        float mxA = -INFINITY, mxB = -INFINITY;
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int key = k0 + 8 * i + 2 * (lane & 3) + (e & 1);
                const int kg = (key >> 2) - (k0 >> 2);
                bool ok;
                if (e < 2) ok = vA && key <= pA && (!spA || key >= 4 * ncA || ((bitsA >> kg) & 1u));
                else       ok = vB && key <= pB && (!spB || key >= 4 * ncB || ((bitsB >> kg) & 1u));
                const float x = ok ? s[i][e] * sl2 : -INFINITY;
                s[i][e] = x;
                if (e < 2) mxA = fmaxf(mxA, x); else mxB = fmaxf(mxB, x);
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(QW_FULL_MASK, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(QW_FULL_MASK, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(QW_FULL_MASK, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(QW_FULL_MASK, mxB, 2));
        const float nmA = fmaxf(mA, mxA), nmB = fmaxf(mB, mxB);
        const float refA = nmA == -INFINITY ? 0.0f : nmA, refB = nmB == -INFINITY ? 0.0f : nmB;
        const float alA = exp2f(mA - refA), alB = exp2f(mB - refB);
        mA = nmA; mB = nmB;
        float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            s[i][0] = exp2f(s[i][0] - refA); s[i][1] = exp2f(s[i][1] - refA);
            s[i][2] = exp2f(s[i][2] - refB); s[i][3] = exp2f(s[i][3] - refB);
            sumA += s[i][0] + s[i][1];
            sumB += s[i][2] + s[i][3];
        }
        lA = lA * alA + sumA;
        lB = lB * alB + sumB;
#pragma unroll
        for (int i = 0; i < 32; i++) { o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB; }

        cp_wait<0>();
        __syncthreads();
        /* ---- O += P V */
#pragma unroll
        for (int kk2 = 0; kk2 < 2; kk2++) {
            const unsigned a0 = pack_h2(s[2 * kk2][0], s[2 * kk2][1]);
            const unsigned a1 = pack_h2(s[2 * kk2][2], s[2 * kk2][3]);
            const unsigned a2 = pack_h2(s[2 * kk2 + 1][0], s[2 * kk2 + 1][1]);
            const unsigned a3 = pack_h2(s[2 * kk2 + 1][2], s[2 * kk2 + 1][3]);
            const int vrow = kk2 * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 16; dp++) {
                unsigned b0, b1, b2, b3;
                ldm_x4_t(sV + swz(vrow, dp * 2 + (lane >> 4)), b0, b1, b2, b3);
                mma16816(o[2 * dp], a0, a1, a2, a3, b0, b1);
                mma16816(o[2 * dp + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();   /* K/V buffers are reloaded by the next tile */
    }
    cp_wait<0>();

    /* ---- epilogue: normalise, gate, store */
    lA += __shfl_xor_sync(QW_FULL_MASK, lA, 1);
    lA += __shfl_xor_sync(QW_FULL_MASK, lA, 2);
    lB += __shfl_xor_sync(QW_FULL_MASK, lB, 1);
    lB += __shfl_xor_sync(QW_FULL_MASK, lB, 2);
    const int head = g * 8 + hq;
    if (vA) {
        const float inv = 1.0f / lA;
        const float *gate = qg + (size_t)tA * ld + head * 512 + 256;
        float *dst = og + (size_t)tA * 4096 + head * 256;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int d = 8 * i + 2 * (lane & 3);
            const float2 gg = *reinterpret_cast<const float2 *>(gate + d);
            *reinterpret_cast<float2 *>(dst + d) =
                make_float2(o[i][0] * inv * qw_sigmoid(gg.x), o[i][1] * inv * qw_sigmoid(gg.y));
        }
    }
    if (vB) {
        const float inv = 1.0f / lB;
        const float *gate = qg + (size_t)tB * ld + head * 512 + 256;
        float *dst = og + (size_t)tB * 4096 + head * 256;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int d = 8 * i + 2 * (lane & 3);
            const float2 gg = *reinterpret_cast<const float2 *>(gate + d);
            *reinterpret_cast<float2 *>(dst + d) =
                make_float2(o[i][2] * inv * qw_sigmoid(gg.x), o[i][3] * inv * qw_sigmoid(gg.y));
        }
    }
}

extern "C" int qw_core_init_fa(void) {
    return cudaFuncSetAttribute(k_fa_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM) == cudaSuccess
               ? 0 : -1;
}

int qw_fa_prefill_launch(qw_qsa_state st, int P, int T, const uint16_t *q16, const unsigned *mask, int W,
                         const float *qg, int ld, float *og, cudaStream_t s) {
    dim3 grid((T + FA_POS - 1) / FA_POS, 2);
    k_fa_prefill<<<grid, FA_THREADS, FA_SMEM, s>>>(st.k, st.v, st.max_ctx, P, T, q16, mask, W, qg, ld, og, st.ks, st.vs);
    return QW_CUDA_LAUNCH_CHECK();
}
