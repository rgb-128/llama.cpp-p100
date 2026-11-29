#pragma once

#include "common.cuh"
#ifdef GGML_USE_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif

// Shared device helpers of the sm_60 multi-token persistent kernels (p60-mega-t.cu, p60-fa.cu).
// Activations are fp16 in shared memory, groups of 4 stored as [x0, x2, x1, x3] so that a 32-bit weight word turns
// into half2 pairs (w0, w2), (w1, w3) that line up with a uint2 load of x. Products are HFMA2 (half2 FMA).

namespace p60mt {

constexpr int NT = 512, NW = NT / 32, TM = 6;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

// padded smem index: lanes reading at k strides of 64 elements land in different banks
__device__ __forceinline__ int px(int k) { return k + 4 * (k >> 6); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }

// copy bytes (multiple of 16) of a row into per-warp smem with 16 B loads
__device__ __forceinline__ void stage_row(uint8_t * dst, const uint8_t * src, int bytes, int lane) {
    for (int i = lane; i < bytes / 16; i += 32) {
        ((int4 *) dst)[i] = __ldg((const int4 *) src + i);
    }
    __syncwarp();
}

// 8 halves of padding per 64 elements instead of 4: every 32-element block starts 16 B aligned (uint4 loads of x in
// dot_q8h), and the 8 lanes of a 128-bit load phase still hit disjoint bank quads. Rows of this layout are D + D / 8 long.
__device__ __forceinline__ int px8(int k) { return k + 8 * (k >> 6); }
__device__ __forceinline__ int pp8(int k) { const int g = k & 3; return px8((k & ~3) | ((g & 1) << 1) | (g >> 1)); }

// position of element k in a pre-permuted fp16 row (then px padding)
__device__ __forceinline__ int pp(int k) { const int g = k & 3; return px((k & ~3) | ((g & 1) << 1) | (g >> 1)); }

// 4 pre-permuted halves (8 B aligned) -> float4 in element order
__device__ __forceinline__ float4 ld4h(const __half * p) {
    const uint2 v = *(const uint2 *) p;
    const float2 a = __half22float2(*(const half2 *) &v.x), b = __half22float2(*(const half2 *) &v.y);
    return make_float4(a.x, b.x, a.y, b.y);
}

__device__ __forceinline__ float h2sum(half2 a) { const float2 f = __half22float2(a); return f.x + f.y; }

// Each cooperative launch owns its grid synchronization state, including during graph replay.
__device__ __forceinline__ void tsync() {
    cooperative_groups::this_grid().sync();
}

// one q8_0 block (staged, 34 B, 2 B aligned) against the pre-permuted fp16 rows of T tokens (row stride `stride`,
// block xblk of x). int8 weights -> exact half2 pairs once; the half2 accumulator is flushed to fp32 every 8 products.
__device__ __forceinline__ void dot_q8h_T(const uint8_t * stage, int blk, int xblk, const __half * x16, int stride, int T, float acc[TM]) {
    const uint8_t * b = stage + 34 * blk;
    const float d = __half2float(*(const half *) b);
    const unsigned short * qs = (const unsigned short *) (b + 2);
    const half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)); // 1152 = 1024 + 128
    half2 w02[8], w13[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v = (qs[2 * i] | ((unsigned) qs[2 * i + 1] << 16)) ^ 0x80808080;
        const unsigned a02 = (v & 0x00FF00FF) | 0x64006400u, a13 = ((v >> 8) & 0x00FF00FF) | 0x64006400u;
        w02[i] = __hsub2(*(const half2 *) &a02, off);
        w13[i] = __hsub2(*(const half2 *) &a13, off);
    }
    const int xo = px(32 * xblk); // a 32-element block never crosses a 64-element padding boundary
#pragma unroll
    for (int t = 0; t < TM; t++) {
        if (t < T) {
            const __half * xb = x16 + t * stride + xo;
            float f = 0.f;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                half2 a = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 4 * h; i < 4 * h + 4; i++) {
                    const uint2 x = *(const uint2 *) (xb + 4 * i);
                    a = __hfma2(w02[i], *(const half2 *) &x.x, a);
                    a = __hfma2(w13[i], *(const half2 *) &x.y, a);
                }
                f += h2sum(a);
            }
            acc[t] += d * f;
        }
    }
}


// compile-time T version of dot_q8h_T for x in the px8 layout: no per-token branches, so the compiler interleaves the
// tokens' chains, and x comes in 16 B loads
template <int T>
__device__ __forceinline__ void dot_q8h(const uint8_t * stage, int blk, int xblk, const __half * x16, int stride, float acc[TM]) {
    const uint8_t * b = stage + 34 * blk;
    const float d = __half2float(*(const half *) b);
    const unsigned short * qs = (const unsigned short *) (b + 2);
    const half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    half2 w02[8], w13[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v = (qs[2 * i] | ((unsigned) qs[2 * i + 1] << 16)) ^ 0x80808080;
        const unsigned a02 = (v & 0x00FF00FF) | 0x64006400u, a13 = ((v >> 8) & 0x00FF00FF) | 0x64006400u;
        w02[i] = __hsub2(*(const half2 *) &a02, off);
        w13[i] = __hsub2(*(const half2 *) &a13, off);
    }
    const int xo = px8(32 * xblk);
#pragma unroll
    for (int t = 0; t < T; t++) {
        const uint4 * xb = (const uint4 *) (x16 + t * stride + xo);
        float f = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            half2 a0 = __float2half2_rn(0.f), a1 = a0; // two chains: half the dependency depth
#pragma unroll
            for (int j = 2 * h; j < 2 * h + 2; j++) {
                const uint4 x = xb[j];
                a0 = __hfma2(w02[2 * j],     *(const half2 *) &x.x, a0);
                a1 = __hfma2(w13[2 * j],     *(const half2 *) &x.y, a1);
                a0 = __hfma2(w02[2 * j + 1], *(const half2 *) &x.z, a0);
                a1 = __hfma2(w13[2 * j + 1], *(const half2 *) &x.w, a1);
            }
            f += h2sum(__hadd2(a0, a1));
        }
        acc[t] += d * f;
    }
}

// rms norm of T token rows (fp32, global) into pre-permuted fp16 rows (stride XS), one warp per token; a lane owns 64
// contiguous elements and issues all its loads up front. Optional fp32 sums of the 32-element sub-blocks.
template <int D, int XS>
__device__ __forceinline__ void norm_T(const float * x_in, const float * w, float eps, int T, __half * xs16, float * xsum) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    static_assert(D == 64 * 32, "one warp covers a 2048 row");
    if (warp < T) {
        const int t = warp, k0 = 64 * lane;
        float4 xv[16];
#pragma unroll
        for (int i = 0; i < 16; i++) xv[i] = *(const float4 *) (x_in + t * D + k0 + 4 * i);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) ss += dot4(xv[i], xv[i]);
        const float r = rsqrtf(wsum(ss) / D + eps);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float4 nw = __ldg((const float4 *) (w + k0 + 4 * i));
            const float v[4] = {xv[i].x * r * nw.x, xv[i].y * r * nw.y, xv[i].z * r * nw.z, xv[i].w * r * nw.w};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const __half h = __float2half(v[c]);
                xs16[t * XS + pp8(k0 + 4 * i + c)] = h;
                if (i < 8) s0 += __half2float(h); else s1 += __half2float(h);
            }
        }
        if (xsum) { xsum[t * 64 + 2 * lane] = s0; xsum[t * 64 + 2 * lane + 1] = s1; }
    }
    __syncthreads();
}

// Warp sums of the first T entries of acc[] at once: a butterfly that halves the vector at each of the first log2(S)
// levels (S = T rounded up to a power of 2), 9 shuffles for T = 5..8 instead of 5 T. Afterwards lane l holds the sum of
// token tok = l >> (5 - log2 S); the lanes with (l & (32 / S - 1)) == 0 are one writer per token (check tok < T).
template <int T>
__device__ __forceinline__ float wsum_multi(const float * acc, int lane, int & tok) {
    constexpr int S = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    constexpr int LS = S == 1 ? 0 : S == 2 ? 1 : S == 4 ? 2 : 3;
    float v[S];
#pragma unroll
    for (int k = 0; k < S; k++) v[k] = k < T ? acc[k] : 0.f;
#pragma unroll
    for (int lv = 0; lv < LS; lv++) {
        const int o = 16 >> lv, w = S >> lv;
        const bool hi = lane & o;
#pragma unroll
        for (int k = 0; k < w / 2; k++) {
            const float send = hi ? v[k] : v[k + w / 2];
            const float keep = hi ? v[k + w / 2] : v[k];
            v[k] = keep + __shfl_xor_sync(0xffffffff, send, o);
        }
    }
#pragma unroll
    for (int o = 16 >> LS; o > 0; o >>= 1) v[0] += __shfl_xor_sync(0xffffffff, v[0], o);
    tok = lane >> (5 - LS);
    return v[0];
}

template <int T>
__device__ __forceinline__ int wsum_multi_lane(int tok) {
    constexpr int S = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    return tok * (32 / S);
}

template <int T>
__device__ __forceinline__ bool wsum_multi_writer(int lane, int tok) {
    constexpr int S = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    return (lane & (32 / S - 1)) == 0 && tok < T;
}

} // namespace p60mt
