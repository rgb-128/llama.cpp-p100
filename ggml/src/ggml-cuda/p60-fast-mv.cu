#include "p60-fast-mv.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

static __device__ __forceinline__ float p60_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

static __device__ __forceinline__ float p60_wsum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Bit-exact int8 -> FP32 via IEEE-754 2^23 magic bias (avoids quarter-rate I2F on sm_60).
static __device__ __forceinline__ float p60_s8_magic(uint32_t v, int shift) {
    return __uint_as_float(0x4B000000u | (((v >> shift) & 0xffu) ^ 0x80u)) - 8388736.0f;
}

// Bit-exact 2-bit Q2_0 quant [0..3] -> {-1, 0, +1, +2} without I2F.
static __device__ __forceinline__ float p60_q2_magic(uint32_t v, int shift) {
    return __uint_as_float(0x4B000000u | ((v >> shift) & 0x03u)) - 8388609.0f;
}

static __device__ __forceinline__ float p60_u6_m32_magic(uint32_t v, int shift) {
    // 6-bit unsigned integer [0..63] minus 32 -> [-32..31] without I2F.
    return __uint_as_float(0x4B000000u | ((v >> shift) & 0x3fu)) - 8388640.0f;
}

static __device__ __forceinline__ float p60_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

static __device__ __forceinline__ void p60_unpack_q8_pair(
        const uint32_t * myw, int off_b, int q, float & d_out, float (&w)[8]) {
    const int iw_d = off_b >> 2;
    const int sh_d = (off_b & 2) << 3;
    d_out = __half2float(__ushort_as_half(static_cast<uint16_t>(myw[iw_d] >> sh_d)));
    const int off_q = off_b + 2 + (q << 3);
    const int iw    = off_q >> 2;
    uint32_t v0, v1;
    if ((off_q & 2) != 0) {
        const uint32_t w0 = myw[iw], w1 = myw[iw + 1], w2 = myw[iw + 2];
        v0 = __funnelshift_r(w0, w1, 16);
        v1 = __funnelshift_r(w1, w2, 16);
    } else {
        v0 = myw[iw];
        v1 = myw[iw + 1];
    }
    w[0] = p60_s8_magic(v0,  0); w[1] = p60_s8_magic(v0,  8);
    w[2] = p60_s8_magic(v0, 16); w[3] = p60_s8_magic(v0, 24);
    w[4] = p60_s8_magic(v1,  0); w[5] = p60_s8_magic(v1,  8);
    w[6] = p60_s8_magic(v1, 16); w[7] = p60_s8_magic(v1, 24);
}

static __device__ __forceinline__ float p60_dot8(const float (&w)[8], const float4 & xa, const float4 & xb) {
    float t = w[0] * xa.x;
    t = fmaf(w[1], xa.y, t);
    t = fmaf(w[2], xa.z, t);
    t = fmaf(w[3], xa.w, t);
    t = fmaf(w[4], xb.x, t);
    t = fmaf(w[5], xb.y, t);
    t = fmaf(w[6], xb.z, t);
    t = fmaf(w[7], xb.w, t);
    return t;
}

// ---------------------------------------------------------------------------
// 1) Q8_0 x F32 -> F32 (K % 256 == 0, KS=4 Split-K for narrow nrows <= 1024, NC=1..8)
//    Reads each 8-block (17 x uint4) weight chunk ONCE for all NC columns.
//    Zero dynamic SMEM for K > 2048 so occupancy stays 100% (8 blocks/SM) on hc_down 10240x320.
// ---------------------------------------------------------------------------
template <int KS, bool USE_SMEM_X, int NC>
static __global__ void __launch_bounds__(256) p60_mv_q8_0_k256_nc_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        const int nrows,
        const int K,
        const size_t row_bytes,
        const int64_t stride_x,
        const int64_t stride_y) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    extern __shared__ float xs[];
    __shared__ __align__(16) uint32_t sw[8][72];
    __shared__ float ks_red[8][NC];

    if constexpr (USE_SMEM_X && NC == 1) {
        const int k4 = K >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(X);
        float4 * xs4      = reinterpret_cast<float4 *>(xs);
        for (int i = threadIdx.x; i < k4; i += 256) {
            xs4[i] = __ldg(x4 + i);
        }
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int WPG = 8 / KS;
    const int grp  = warp / KS;
    const int ksid = warp % KS;
    const int row  = blockIdx.x * WPG + grp;
    if (row >= nrows) {
        return;
    }

    const uint8_t * wr = W + (size_t) row * row_bytes;
    float acc[NC];
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        acc[col] = 0.0f;
    }

    const int blk   = lane >> 2;
    const int q     = lane & 3;
    const int off_b = blk * 34;
    uint32_t * myw  = sw[warp];
    const int n8    = K >> 8;

    for (int c = ksid; c < n8; c += KS) {
        if (lane < 17) {
            reinterpret_cast<uint4 *>(myw)[lane] = __ldg(reinterpret_cast<const uint4 *>(wr + (size_t) c * 272) + lane);
        }
        __syncwarp();

        float d, w[8];
        p60_unpack_q8_pair(myw, off_b, q, d, w);

        const int xbase = (c << 8) + (blk << 5) + (q << 3);
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            const float4 xa = (USE_SMEM_X && NC == 1)
                ? *reinterpret_cast<const float4 *>(xs + xbase)
                : __ldg(reinterpret_cast<const float4 *>(X + (size_t) col * stride_x + xbase));
            const float4 xb = (USE_SMEM_X && NC == 1)
                ? *reinterpret_cast<const float4 *>(xs + xbase + 4)
                : __ldg(reinterpret_cast<const float4 *>(X + (size_t) col * stride_x + xbase + 4));
            acc[col] = fmaf(d, p60_dot8(w, xa, xb), acc[col]);
        }
        __syncwarp();
    }

#pragma unroll
    for (int col = 0; col < NC; ++col) {
        acc[col] = p60_wsum(acc[col]);
    }

    if constexpr (KS == 1) {
        if (lane == 0) {
#pragma unroll
            for (int col = 0; col < NC; ++col) {
                Y[(size_t) col * stride_y + row] = acc[col];
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int col = 0; col < NC; ++col) {
                ks_red[warp][col] = acc[col];
            }
        }
        __syncthreads();
        if (ksid == 0 && lane == 0) {
#pragma unroll
            for (int col = 0; col < NC; ++col) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < KS; ++k) {
                    s += ks_red[grp * KS + k][col];
                }
                Y[(size_t) col * stride_y + row] = s;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, X, Y, nrows, K, row_bytes, stride_x, stride_y);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// 2) Q8_0 x F32 -> F32 for K % 32 == 0, K % 256 != 0 (e.g. K=640 ffn_shexp), NC=1..8
//    Loads each 8-block weight chunk ONCE per row and dots across all NC columns.
// ---------------------------------------------------------------------------
template <int NC>
static __global__ void __launch_bounds__(256) p60_mv_q8_0_k32_nc_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        const int nrows,
        const int K,
        const size_t row_bytes,
        const int64_t stride_x,
        const int64_t stride_y) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ __align__(16) uint32_t sw[8][76];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= nrows) {
        return;
    }

    const int nb = K >> 5;
    const uint8_t * wr = W + (size_t) row * row_bytes;
    float acc[NC];
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        acc[col] = 0.0f;
    }

    const int blk   = lane >> 2;
    const int q     = lane & 3;
    uint32_t * myw  = sw[warp];

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int nblk   = min(nb - b0, 8);
        const int nbytes = nblk * 34;
        const bool active = (blk < nblk);

        const uint8_t * p = wr + (size_t) b0 * 34;
        const bool is_tail_end = (row == nrows - 1) && (b0 + nblk == nb);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const int align_off  = is_tail_end ? 0 : static_cast<int>(addr & 15u);
        if (!is_tail_end) {
            const uint4 * p16 = reinterpret_cast<const uint4 *>(addr & ~uintptr_t(15));
            const int nu4 = (align_off + nbytes + 15) >> 4;
            if (lane < nu4) {
                reinterpret_cast<uint4 *>(myw)[lane] = __ldg(p16 + lane);
            }
        } else {
            const int nh = nbytes >> 1;
            const uint16_t * p2 = reinterpret_cast<const uint16_t *>(p);
            uint16_t * dst2 = reinterpret_cast<uint16_t *>(myw);
            for (int i = lane; i < nh; i += 32) {
                dst2[i] = __ldg(p2 + i);
            }
        }
        __syncwarp();
        if (active) {
            float d, w[8];
            p60_unpack_q8_pair(myw, align_off + blk * 34, q, d, w);
            const int xbase = ((b0 + blk) << 5) + (q << 3);
#pragma unroll
            for (int col = 0; col < NC; ++col) {
                const float4 xa = __ldg(reinterpret_cast<const float4 *>(X + (size_t) col * stride_x + xbase));
                const float4 xb = __ldg(reinterpret_cast<const float4 *>(X + (size_t) col * stride_x + xbase + 4));
                acc[col] = fmaf(d, p60_dot8(w, xa, xb), acc[col]);
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int col = 0; col < NC; ++col) {
        const float v = p60_wsum(acc[col]);
        if (lane == 0) {
            Y[(size_t) col * stride_y + row] = v;
        }
    }
#else
    GGML_UNUSED_VARS(W, X, Y, nrows, K, row_bytes, stride_x, stride_y);
    NO_DEVICE_CODE;
#endif
}

// Specialized ultra-fast kernel for Q8_0 K=320 (qwen4exp hc_gate 320x10240), NC=1..8:
// 4 consecutive rows = 1360 bytes = 85 x uint4 (exact 16B aligned).
// Loads all 4 rows ONCE in 3 coalesced LDG.E.128 instructions and dots across all NC columns.
template <int NC>
static __global__ void __launch_bounds__(256) p60_mv_q8_0_k320_nc_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        const int nrows,
        const int64_t stride_x,
        const int64_t stride_y) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ __align__(16) float xs[NC][320];    // <= 10.24 KB at NC=8
    __shared__ __align__(16) uint32_t sw[8][340];  // 10.88 KB

#pragma unroll
    for (int col = 0; col < NC; ++col) {
        if (threadIdx.x < 80) {
            reinterpret_cast<float4 *>(xs[col])[threadIdx.x] =
                __ldg(reinterpret_cast<const float4 *>(X + (size_t) col * stride_x) + threadIdx.x);
        }
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 8 + warp) * 4;
    if (row0 >= nrows) {
        return;
    }

    uint32_t * myw = sw[warp];
    const bool full4 = (row0 + 4 <= nrows);
    if (full4) {
        const uint4 * src = reinterpret_cast<const uint4 *>(W + (size_t) row0 * 340);
        uint4 * dst       = reinterpret_cast<uint4 *>(myw);
        dst[lane]      = __ldg(src + lane);
        dst[lane + 32] = __ldg(src + lane + 32);
        if (lane < 21) {
            dst[lane + 64] = __ldg(src + lane + 64);
        }
    } else {
        const int nrem = nrows - row0;
        const int nh   = (nrem * 340) >> 1;
        const uint16_t * src = reinterpret_cast<const uint16_t *>(W + (size_t) row0 * 340);
        uint16_t * dst       = reinterpret_cast<uint16_t *>(myw);
        for (int i = lane; i < nh; i += 32) {
            dst[i] = __ldg(src + i);
        }
    }
    __syncwarp();

    const int blk0 = lane >> 2;
    const int q0   = lane & 3;
    const int xb0  = (blk0 << 5) + (q0 << 3);
    const int blk1 = 8 + (lane >> 2);
    const int xb1  = (blk1 << 5) + (q0 << 3);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (row0 + r < nrows) {
            const int rbase = r * 340;
            float d0, w0[8];
            p60_unpack_q8_pair(myw, rbase + blk0 * 34, q0, d0, w0);
            float d1 = 0.0f, w1[8] = {};
            if (lane < 8) {
                p60_unpack_q8_pair(myw, rbase + blk1 * 34, q0, d1, w1);
            }
#pragma unroll
            for (int col = 0; col < NC; ++col) {
                const float4 xa0  = *reinterpret_cast<const float4 *>(xs[col] + xb0);
                const float4 xb0v = *reinterpret_cast<const float4 *>(xs[col] + xb0 + 4);
                float s = d0 * p60_dot8(w0, xa0, xb0v);
                if (lane < 8) {
                    const float4 xa1  = *reinterpret_cast<const float4 *>(xs[col] + xb1);
                    const float4 xb1v = *reinterpret_cast<const float4 *>(xs[col] + xb1 + 4);
                    s = fmaf(d1, p60_dot8(w1, xa1, xb1v), s);
                }
                s = p60_wsum(s);
                if (lane == 0) {
                    Y[(size_t) col * stride_y + row0 + r] = s;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, X, Y, nrows, stride_x, stride_y);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// 3) Q6_K x F32 -> F32 (opt-in GGML_CUDA_P60_FAST_Q6K=1, ncols = 1)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void p60_q6_words(const uint8_t * s, int lane, uint32_t & w0, uint32_t & w1, int & sh) {
    sh = static_cast<int>(reinterpret_cast<uintptr_t>(s) & 3u);
    const uint32_t * a = reinterpret_cast<const uint32_t *>(s - sh);
    w0 = (lane == 0 && sh) ? (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(s))) << 16) : __ldg(a + lane);
    w1 = lane > 20 ? 0u
       : (lane == 20 && !sh) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(s + 208)))
       : __ldg(a + 32 + lane);
}

template <int R, int KS>
static __global__ void __launch_bounds__(256) p60_mv_q6_k_f32_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        float         * __restrict__ Y,
        const int nrows,
        const int K,
        const size_t row_bytes) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float ks_red[8][R];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int WPG = 8 / KS;
    const int grp  = warp / KS;
    const int ksid = warp % KS;
    const int row0 = (blockIdx.x * WPG + grp) * R;
    if (row0 >= nrows) {
        return;
    }

    const uint8_t * wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wr[r] = W + (size_t) min(row0 + r, nrows - 1) * row_bytes;
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    const int half_id  = lane >> 4;
    const int l16      = lane & 15;
    const int q_sub    = l16 >> 3;
    const int l8       = l16 & 7;
    const int qi       = 8 * half_id + l8;
    const int sb_idx   = 8 * half_id + (l16 >> 2);
    const int x_lo_off = half_id * 128 + q_sub * 32 + l8 * 4;
    const int x_hi_off = x_lo_off + 64;

    const int nsb = K >> 8;
    for (int sb = ksid; sb < nsb; sb += KS) {
        uint32_t w0[R], w1[R];
        int sh[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            p60_q6_words(wr[r] + (size_t) sb * sizeof(block_q6_K), lane, w0[r], w1[r], sh[r]);
        }

        const int base = sb << 8;
        const float4 xl = __ldg(reinterpret_cast<const float4 *>(X + base + x_lo_off));
        const float4 xh = __ldg(reinterpret_cast<const float4 *>(X + base + x_hi_off));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int f = sh[r] << 3;
            const uint32_t nx = __shfl_sync(0xffffffffu, lane == 0 ? w1[r] : w0[r], (lane + 1) & 31);
            const uint32_t vl = __funnelshift_r(w0[r], nx, f);
            const uint32_t h0 = __shfl_sync(0xffffffffu, w1[r], qi);
            const uint32_t h1 = __shfl_sync(0xffffffffu, w1[r], qi + 1);
            const uint32_t vh = __funnelshift_r(h0, h1, f) >> (2 * q_sub);

            const int sbo = sb_idx + sh[r];
            const uint32_t s0w = __shfl_sync(0xffffffffu, w1[r], 16 + (sbo >> 2));
            const uint32_t s1w = __shfl_sync(0xffffffffu, w1[r], 17 + (sbo >> 2));
            const float sc0 = static_cast<float>(static_cast<int8_t>(s0w >> ((sbo & 3) << 3)));
            const float sc1 = static_cast<float>(static_cast<int8_t>(s1w >> ((sbo & 3) << 3)));

            const uint32_t dw = __shfl_sync(0xffffffffu, w1[r], 20);
            const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(dw >> f)));

            const uint32_t q0 = (vl & 0x0f0f0f0fu) | ((vh & 0x03030303u) << 4);
            const uint32_t q1 = ((vl >> 4) & 0x0f0f0f0fu) | (((vh >> 4) & 0x03030303u) << 4);

            float t0 = p60_u6_m32_magic(q0, 0) * xl.x;
            t0 = fmaf(p60_u6_m32_magic(q0,  8), xl.y, t0);
            t0 = fmaf(p60_u6_m32_magic(q0, 16), xl.z, t0);
            t0 = fmaf(p60_u6_m32_magic(q0, 24), xl.w, t0);

            float t1 = p60_u6_m32_magic(q1, 0) * xh.x;
            t1 = fmaf(p60_u6_m32_magic(q1,  8), xh.y, t1);
            t1 = fmaf(p60_u6_m32_magic(q1, 16), xh.z, t1);
            t1 = fmaf(p60_u6_m32_magic(q1, 24), xh.w, t1);

            acc[r] = fmaf(d, fmaf(sc0, t0, sc1 * t1), acc[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = p60_wsum(acc[r]);
    }

    if constexpr (KS == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r < nrows) {
                    Y[row0 + r] = acc[r];
                }
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                ks_red[warp][r] = acc[r];
            }
        }
        __syncthreads();
        if (ksid == 0 && lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r < nrows) {
                    float s = 0.0f;
#pragma unroll
                    for (int k = 0; k < KS; ++k) {
                        s += ks_red[grp * KS + k][r];
                    }
                    Y[row0 + r] = s;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, X, Y, nrows, K, row_bytes);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// 4) Vectorized BF16 / F32 matvec for NC=1..8 (narrow nrows <= 64 & F32 warp nrows <= 2048)
//    Reads weights ONCE per row across all NC columns.
// ---------------------------------------------------------------------------
template <int NC>
static __global__ void __launch_bounds__(512) p60_mv_bf16_narrow_nc_kernel(
        const uint4  * __restrict__ W4,
        const float4 * __restrict__ X4,
        float        * __restrict__ Y,
        const int K8,
        const int stride_w8,
        const int64_t stride_x4,
        const int64_t stride_y) {
    __shared__ float red[16][NC];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint4 * wr = W4 + (size_t) row * stride_w8;

    float sum[NC];
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        sum[col] = 0.0f;
    }

    for (int i = tid; i < K8; i += 512) {
        const uint4 w = __ldg(wr + i);
        const float w0 = p60_bf16_to_f32(static_cast<uint16_t>(w.x));
        const float w1 = p60_bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
        const float w2 = p60_bf16_to_f32(static_cast<uint16_t>(w.y));
        const float w3 = p60_bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
        const float w4 = p60_bf16_to_f32(static_cast<uint16_t>(w.z));
        const float w5 = p60_bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
        const float w6 = p60_bf16_to_f32(static_cast<uint16_t>(w.w));
        const float w7 = p60_bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            const float4 xa = __ldg(X4 + (size_t) col * stride_x4 + 2 * i);
            const float4 xb = __ldg(X4 + (size_t) col * stride_x4 + 2 * i + 1);
            float s = sum[col];
            s = fmaf(w0, xa.x, s); s = fmaf(w1, xa.y, s);
            s = fmaf(w2, xa.z, s); s = fmaf(w3, xa.w, s);
            s = fmaf(w4, xb.x, s); s = fmaf(w5, xb.y, s);
            s = fmaf(w6, xb.z, s); s = fmaf(w7, xb.w, s);
            sum[col] = s;
        }
    }

#pragma unroll
    for (int col = 0; col < NC; ++col) {
        sum[col] = p60_wsum(sum[col]);
        if (lane == 0) {
            red[warp][col] = sum[col];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            float v = (lane < 16) ? red[lane][col] : 0.0f;
            v = p60_wsum(v);
            if (lane == 0) {
                Y[(size_t) col * stride_y + row] = v;
            }
        }
    }
}

template <int NC>
static __global__ void __launch_bounds__(512) p60_mv_f32_narrow_nc_kernel(
        const float4 * __restrict__ W4,
        const float4 * __restrict__ X4,
        float        * __restrict__ Y,
        const int K4,
        const int stride_w4,
        const int64_t stride_x4,
        const int64_t stride_y) {
    __shared__ float red[16][NC];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4 * wr = W4 + (size_t) row * stride_w4;

    float sum[NC];
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        sum[col] = 0.0f;
    }

    for (int i = tid; i < K4; i += 512) {
        const float4 w = __ldg(wr + i);
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            const float4 x = __ldg(X4 + (size_t) col * stride_x4 + i);
            float s = sum[col];
            s = fmaf(w.x, x.x, s); s = fmaf(w.y, x.y, s);
            s = fmaf(w.z, x.z, s); s = fmaf(w.w, x.w, s);
            sum[col] = s;
        }
    }

#pragma unroll
    for (int col = 0; col < NC; ++col) {
        sum[col] = p60_wsum(sum[col]);
        if (lane == 0) {
            red[warp][col] = sum[col];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            float v = (lane < 16) ? red[lane][col] : 0.0f;
            v = p60_wsum(v);
            if (lane == 0) {
                Y[(size_t) col * stride_y + row] = v;
            }
        }
    }
}

template <int NC>
static __global__ void __launch_bounds__(256) p60_mv_f32_warp_nc_kernel(
        const float4 * __restrict__ W4,
        const float4 * __restrict__ X4,
        float        * __restrict__ Y,
        const int nrows,
        const int K4,
        const int stride_w4,
        const int64_t stride_x4,
        const int64_t stride_y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= nrows) {
        return;
    }
    const float4 * wr = W4 + (size_t) row * stride_w4;
    float sum[NC];
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        sum[col] = 0.0f;
    }
    for (int i = lane; i < K4; i += 32) {
        const float4 w = __ldg(wr + i);
#pragma unroll
        for (int col = 0; col < NC; ++col) {
            const float4 x = __ldg(X4 + (size_t) col * stride_x4 + i);
            float s = sum[col];
            s = fmaf(w.x, x.x, s); s = fmaf(w.y, x.y, s);
            s = fmaf(w.z, x.z, s); s = fmaf(w.w, x.w, s);
            sum[col] = s;
        }
    }
#pragma unroll
    for (int col = 0; col < NC; ++col) {
        const float v = p60_wsum(sum[col]);
        if (lane == 0) {
            Y[(size_t) col * stride_y + row] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// 5) Small-K MUL_MAT_ID (K = 128 or 256) for Q2_0 and IQ4_NL on GP100 (sm_60)
//    4 lanes/row x 8 rows/warp = 32/32 active lanes (100% warp utilization vs 12.5% in mmvq!),
//    coalesced uint4 SMEM staging, direct FP32 SMEM input (zero quantize_row_q8_1 launch!).
//    Directly accelerates TP-sharded MoE down projections (e.g. q2_0/iq4_nl 128x2560, 256x2560).
// ---------------------------------------------------------------------------
template <int K>
static __global__ void __launch_bounds__(256) p60_mmid_smallk_q2_0_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        const int nrows,
        const int n_experts,
        const int nchannels_y,
        const size_t stride_e,
        const int64_t s11,
        const int64_t s12,
        const int64_t s1,
        const int64_t s2,
        const int64_t ids_stride) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int NB        = K / 64;     // 2 (K=128) or 4 (K=256)
    constexpr int ROW_BYTES = NB * 18;    // 36 (K=128) or 72 (K=256)
    constexpr int W8_U4     = (8 * ROW_BYTES) / 16; // 18 (K=128) or 36 (K=256)

    __shared__ __align__(16) float xs[K];
    __shared__ __align__(16) uint4 sw[8][W8_U4];

    const int ie  = blockIdx.y;
    const int tok = blockIdx.z;
    const int row_blk0 = blockIdx.x * 64;
    const int32_t e = ids[(size_t) tok * ids_stride + ie];
    float * y_out = Y + (size_t) tok * s2 + (size_t) ie * s1;

    if (e < 0 || e >= n_experts) {
        if (threadIdx.x < 64 && row_blk0 + threadIdx.x < nrows) {
            y_out[row_blk0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    const float * x_in = X + (size_t) tok * s12 + (size_t) (ie % nchannels_y) * s11;
    if (threadIdx.x < (K / 4)) {
        reinterpret_cast<float4 *>(xs)[threadIdx.x] = __ldg(reinterpret_cast<const float4 *>(x_in) + threadIdx.x);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = row_blk0 + warp * 8;
    if (row0 >= nrows) {
        return;
    }

    const uint8_t * w_exp = W + (size_t) e * stride_e;
    uint4 * myw4 = sw[warp];
    if (row0 + 8 <= nrows) {
        const uint4 * src4 = reinterpret_cast<const uint4 *>(w_exp + (size_t) row0 * ROW_BYTES);
        for (int i = lane; i < W8_U4; i += 32) {
            myw4[i] = __ldg(src4 + i);
        }
    } else {
        const int nrem = nrows - row0;
        const int nh   = (nrem * ROW_BYTES) >> 1;
        const uint16_t * src2 = reinterpret_cast<const uint16_t *>(w_exp + (size_t) row0 * ROW_BYTES);
        uint16_t * dst2       = reinterpret_cast<uint16_t *>(myw4);
        for (int i = lane; i < nh; i += 32) {
            dst2[i] = __ldg(src2 + i);
        }
    }
    __syncwarp();

    const int r_in_w = lane >> 2; // 0..7
    const int q4     = lane & 3;  // 0..3 (each lane processes 32 elems per 128-elem chunk)
    if (row0 + r_in_w >= nrows) {
        return;
    }

    const uint8_t * rb = reinterpret_cast<const uint8_t *>(myw4) + r_in_w * ROW_BYTES;
    float acc = 0.0f;
#pragma unroll
    for (int ch = 0; ch < (K / 128); ++ch) {
        const int blk    = ch * 2 + (q4 >> 1);
        const int half32 = q4 & 1;
        const uint8_t * b = rb + blk * 18;
        const float d     = __half2float(*reinterpret_cast<const half *>(b));
        const uint8_t * q = b + 2 + half32 * 8;
        const int xoff    = blk * 64 + half32 * 32;
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bv = q[j];
            const float4 xv = *reinterpret_cast<const float4 *>(xs + xoff + 4 * j);
            t = fmaf(p60_q2_magic(bv, 0), xv.x, t);
            t = fmaf(p60_q2_magic(bv, 2), xv.y, t);
            t = fmaf(p60_q2_magic(bv, 4), xv.z, t);
            t = fmaf(p60_q2_magic(bv, 6), xv.w, t);
        }
        acc = fmaf(d, t, acc);
    }

    acc = p60_wsum4(acc);
    if (q4 == 0) {
        y_out[row0 + r_in_w] = acc;
    }
#else
    GGML_UNUSED_VARS(W, X, ids, Y, nrows, n_experts, nchannels_y, stride_e, s11, s12, s1, s2, ids_stride);
    NO_DEVICE_CODE;
#endif
}

template <int K>
static __global__ void __launch_bounds__(256) p60_mmid_smallk_iq4_nl_kernel(
        const uint8_t * __restrict__ W,
        const float   * __restrict__ X,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        const int nrows,
        const int n_experts,
        const int nchannels_y,
        const size_t stride_e,
        const int64_t s11,
        const int64_t s12,
        const int64_t s1,
        const int64_t s2,
        const int64_t ids_stride) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int NB        = K / 32;     // 4 (K=128) or 8 (K=256)
    constexpr int ROW_BYTES = NB * 18;    // 72 (K=128) or 144 (K=256)
    constexpr int W8_U4     = (8 * ROW_BYTES) / 16; // 36 (K=128) or 72 (K=256)

    __shared__ __align__(16) float xs[K];
    __shared__ float lut[16];
    __shared__ __align__(16) uint4 sw[8][W8_U4];

    const int ie  = blockIdx.y;
    const int tok = blockIdx.z;
    const int row_blk0 = blockIdx.x * 64;
    const int32_t e = ids[(size_t) tok * ids_stride + ie];
    float * y_out = Y + (size_t) tok * s2 + (size_t) ie * s1;

    if (e < 0 || e >= n_experts) {
        if (threadIdx.x < 64 && row_blk0 + threadIdx.x < nrows) {
            y_out[row_blk0 + threadIdx.x] = 0.0f;
        }
        return;
    }

    if (threadIdx.x < 16) {
        lut[threadIdx.x] = static_cast<float>(kvalues_iq4nl[threadIdx.x]);
    }
    const float * x_in = X + (size_t) tok * s12 + (size_t) (ie % nchannels_y) * s11;
    if (threadIdx.x < (K / 4)) {
        reinterpret_cast<float4 *>(xs)[threadIdx.x] = __ldg(reinterpret_cast<const float4 *>(x_in) + threadIdx.x);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = row_blk0 + warp * 8;
    if (row0 >= nrows) {
        return;
    }

    const uint8_t * w_exp = W + (size_t) e * stride_e;
    uint4 * myw4 = sw[warp];
    if (row0 + 8 <= nrows) {
        const uint4 * src4 = reinterpret_cast<const uint4 *>(w_exp + (size_t) row0 * ROW_BYTES);
        for (int i = lane; i < W8_U4; i += 32) {
            myw4[i] = __ldg(src4 + i);
        }
    } else {
        const int nrem = nrows - row0;
        const int nh   = (nrem * ROW_BYTES) >> 1;
        const uint16_t * src2 = reinterpret_cast<const uint16_t *>(w_exp + (size_t) row0 * ROW_BYTES);
        uint16_t * dst2       = reinterpret_cast<uint16_t *>(myw4);
        for (int i = lane; i < nh; i += 32) {
            dst2[i] = __ldg(src2 + i);
        }
    }
    __syncwarp();

    const int r_in_w = lane >> 2; // 0..7
    const int q4     = lane & 3;  // 0..3 (1 full block_iq4_nl = 32 weights per chunk)
    if (row0 + r_in_w >= nrows) {
        return;
    }

    const uint8_t * rb = reinterpret_cast<const uint8_t *>(myw4) + r_in_w * ROW_BYTES;
    float acc = 0.0f;
#pragma unroll
    for (int ch = 0; ch < (K / 128); ++ch) {
        const int ib      = ch * 4 + q4;
        const uint8_t * b = rb + ib * 18;
        const float d     = __half2float(*reinterpret_cast<const half *>(b));
        const uint8_t * q = b + 2;
        const float * xp  = xs + ib * 32;
        float t = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t bv = q[j];
            t = fmaf(lut[bv & 0x0fu], xp[j],      t);
            t = fmaf(lut[bv >> 4],    xp[j + 16], t);
        }
        acc = fmaf(d, t, acc);
    }

    acc = p60_wsum4(acc);
    if (q4 == 0) {
        y_out[row0 + r_in_w] = acc;
    }
#else
    GGML_UNUSED_VARS(W, X, ids, Y, nrows, n_experts, nchannels_y, stride_e, s11, s12, s1, s2, ids_stride);
    NO_DEVICE_CODE;
#endif
}

static bool p60_fast_mv_enabled() {
    static const bool on = [] {
        const char * s = std::getenv("GGML_CUDA_P60_FAST_MV");
        return !s || std::atoi(s) != 0;
    }();
    return on;
}

static void p60_zero_pad_cols(ggml_tensor * dst, int64_t ncols_active, cudaStream_t stream) {
    if (ncols_active < dst->ne[1]) {
        const size_t pad_bytes = (size_t) (dst->ne[1] - ncols_active) * dst->nb[1];
        CUDA_CHECK(cudaMemsetAsync((char *) dst->data + (size_t) ncols_active * dst->nb[1], 0, pad_bytes, stream));
    }
}

} // namespace

bool ggml_cuda_p60_mv_q8_0_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    if (!p60_fast_mv_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_PASCAL || src0->type != GGML_TYPE_Q8_0 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ncols_active < 1 || ncols_active > 8 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            (src1->nb[1] & 15u) != 0 || (dst->nb[1] & 3u) != 0 ||
            ((uintptr_t) src0->data & 15u) != 0 || ((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (K < 32 || (K % 32) != 0 || K > 10240 || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }
    const size_t row_bytes = src0->nb[1];
    if (row_bytes != (size_t) (K / 32) * sizeof(block_q8_0)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const uint8_t * W = static_cast<const uint8_t *>(src0->data);
    const float   * X = static_cast<const float *>(src1->data);
    float         * Y = static_cast<float *>(dst->data);
    const int64_t stride_x = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t stride_y = (int64_t) (dst->nb[1]  / sizeof(float));

    // 1) Specialized K=320 path (qwen4exp hc_gate 320x10240) for NC=1..8.
    if (K == 320 && nrows >= 256) {
        const int nblk = (int) ((nrows + 31) / 32);
        switch (ncols_active) {
            case 1: p60_mv_q8_0_k320_nc_kernel<1><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 2: p60_mv_q8_0_k320_nc_kernel<2><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 3: p60_mv_q8_0_k320_nc_kernel<3><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 4: p60_mv_q8_0_k320_nc_kernel<4><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 5: p60_mv_q8_0_k320_nc_kernel<5><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 6: p60_mv_q8_0_k320_nc_kernel<6><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 7: p60_mv_q8_0_k320_nc_kernel<7><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            case 8: p60_mv_q8_0_k320_nc_kernel<8><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, stride_x, stride_y); break;
            default: return false;
        }
        CUDA_CHECK(cudaGetLastError());
        p60_zero_pad_cols(dst, ncols_active, stream);
        return true;
    }

    // 2) K % 256 == 0: narrow nrows <= 1024 && K >= 2048 (e.g. hc_down 10240x320, ffn_gate 2560x640)
    //    using KS=4 Split-K (NC=1..8). Large nrows > 1024 stay on mmvq-gp100 / mmvq-f16.
    if ((K % 256) == 0) {
        if (nrows <= 1024 && K >= 2048) {
            constexpr int KS = 4;
            const int nblk = (int) ((nrows + (8 / KS) - 1) / (8 / KS));
            const bool use_smem = (K <= 2048 && ncols_active == 1);
            const size_t smem_x = use_smem ? ((size_t) K * sizeof(float)) : 0;
            if (use_smem) {
                p60_mv_q8_0_k256_nc_kernel<KS, true, 1><<<nblk, 256, smem_x, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y);
            } else {
                switch (ncols_active) {
                    case 1: p60_mv_q8_0_k256_nc_kernel<KS, false, 1><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 2: p60_mv_q8_0_k256_nc_kernel<KS, false, 2><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 3: p60_mv_q8_0_k256_nc_kernel<KS, false, 3><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 4: p60_mv_q8_0_k256_nc_kernel<KS, false, 4><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 5: p60_mv_q8_0_k256_nc_kernel<KS, false, 5><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 6: p60_mv_q8_0_k256_nc_kernel<KS, false, 6><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 7: p60_mv_q8_0_k256_nc_kernel<KS, false, 7><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 8: p60_mv_q8_0_k256_nc_kernel<KS, false, 8><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    default: return false;
                }
            }
            CUDA_CHECK(cudaGetLastError());
            p60_zero_pad_cols(dst, ncols_active, stream);
            return true;
        }
        // Single-column wide Q8_0 (K=1024..2560):
        // SMEM-cached X avoids quantize_row_q8_1 launch and preserves direct-FP32 accuracy on K=2560
        // output heads (lifting Flash-Next MTP acceptance to 58-60%), while capping K<=2048 at 16384
        // rows so giant single-GPU LM heads (35B 248k, LFM2.5 65k) stream on mmvq/mmvq-gp100.
        if (ncols_active == 1 && nrows > 1024 && (K >= 2560 || nrows <= 16384) && K >= 1024 && K <= 2560) {
            constexpr int KS = 1;
            const int nblk = (int) ((nrows + 7) / 8);
            const size_t smem_x = (size_t) K * sizeof(float);
            p60_mv_q8_0_k256_nc_kernel<KS, true, 1><<<nblk, 256, smem_x, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y);
            CUDA_CHECK(cudaGetLastError());
            p60_zero_pad_cols(dst, ncols_active, stream);
            return true;
        }
        static const bool q8_wide = [] {
            const char * s = std::getenv("GGML_CUDA_P60_Q8_WIDE");
            return s && std::atoi(s) != 0;
        }();
        if (q8_wide && nrows > 1024 && K >= 1024) {
            constexpr int KS = 1;
            const int nblk = (int) ((nrows + 7) / 8);
            const bool use_smem = (K <= 2560 && ncols_active == 1);
            const size_t smem_x = use_smem ? ((size_t) K * sizeof(float)) : 0;
            if (use_smem) {
                p60_mv_q8_0_k256_nc_kernel<KS, true, 1><<<nblk, 256, smem_x, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y);
            } else {
                switch (ncols_active) {
                    case 1: p60_mv_q8_0_k256_nc_kernel<KS, false, 1><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 2: p60_mv_q8_0_k256_nc_kernel<KS, false, 2><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 3: p60_mv_q8_0_k256_nc_kernel<KS, false, 3><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 4: p60_mv_q8_0_k256_nc_kernel<KS, false, 4><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 5: p60_mv_q8_0_k256_nc_kernel<KS, false, 5><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 6: p60_mv_q8_0_k256_nc_kernel<KS, false, 6><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 7: p60_mv_q8_0_k256_nc_kernel<KS, false, 7><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    case 8: p60_mv_q8_0_k256_nc_kernel<KS, false, 8><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
                    default: return false;
                }
            }
            CUDA_CHECK(cudaGetLastError());
            p60_zero_pad_cols(dst, ncols_active, stream);
            return true;
        }
        return false;
    }

    // 3) General K % 32 == 0 where K % 256 != 0 (e.g. K=640 ffn_shexp), NC=1..8.
    if (K <= 4096) {
        const int nblk = (int) ((nrows + 7) / 8);
        switch (ncols_active) {
            case 1: p60_mv_q8_0_k32_nc_kernel<1><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 2: p60_mv_q8_0_k32_nc_kernel<2><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 3: p60_mv_q8_0_k32_nc_kernel<3><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 4: p60_mv_q8_0_k32_nc_kernel<4><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 5: p60_mv_q8_0_k32_nc_kernel<5><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 6: p60_mv_q8_0_k32_nc_kernel<6><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 7: p60_mv_q8_0_k32_nc_kernel<7><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            case 8: p60_mv_q8_0_k32_nc_kernel<8><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes, stride_x, stride_y); break;
            default: return false;
        }
        CUDA_CHECK(cudaGetLastError());
        p60_zero_pad_cols(dst, ncols_active, stream);
        return true;
    }

    return false;
}

bool ggml_cuda_p60_mv_q6_k_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    if (!p60_fast_mv_enabled()) {
        return false;
    }
    static const bool q6k_on = [] {
        const char * s = std::getenv("GGML_CUDA_P60_FAST_Q6K");
        return s && std::atoi(s) != 0;
    }();
    if (!q6k_on) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_PASCAL || src0->type != GGML_TYPE_Q6_K ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ncols_active != 1 || src1->ne[1] != 1 || dst->ne[1] != 1 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            ((uintptr_t) src0->data & 1u) != 0 || ((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (K < 256 || (K % 256) != 0 || K > 10240 || nrows <= 0 || nrows > INT_MAX) {
        return false;
    }
    const size_t row_bytes = src0->nb[1];
    if (row_bytes != (size_t) (K / 256) * sizeof(block_q6_K)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const uint8_t * W = static_cast<const uint8_t *>(src0->data);
    const float   * X = static_cast<const float *>(src1->data);
    float         * Y = static_cast<float *>(dst->data);

    if (nrows <= 1024 && K >= 2048) {
        constexpr int R = 1, KS = 4;
        const int nblk = (int) ((nrows + (8 / KS) * R - 1) / ((8 / KS) * R));
        p60_mv_q6_k_f32_kernel<R, KS><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes);
    } else if (nrows >= 2048) {
        constexpr int R = 2, KS = 1;
        const int nblk = (int) ((nrows + 8 * R - 1) / (8 * R));
        p60_mv_q6_k_f32_kernel<R, KS><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes);
    } else {
        constexpr int R = 1, KS = 1;
        const int nblk = (int) ((nrows + 8 * R - 1) / (8 * R));
        p60_mv_q6_k_f32_kernel<R, KS><<<nblk, 256, 0, stream>>>(W, X, Y, (int) nrows, (int) K, row_bytes);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_p60_mv_narrow_f_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    if (!p60_fast_mv_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_PASCAL || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ncols_active < 1 || ncols_active > 8 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            (src1->nb[1] & 15u) != 0 || (dst->nb[1] & 3u) != 0 ||
            ((uintptr_t) src0->data & 15u) != 0 || ((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (nrows <= 0 || K < 1024 || K > INT_MAX) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t stride_x4 = (int64_t) (src1->nb[1] / sizeof(float4));
    const int64_t stride_y  = (int64_t) (dst->nb[1]  / sizeof(float));

    if (nrows <= 64 && src0->type == GGML_TYPE_BF16 && (K % 8) == 0 && (src0->nb[1] % 16) == 0) {
        const int stride_w8 = (int) (src0->nb[1] / 16);
        const uint4  * W4 = static_cast<const uint4 *>(src0->data);
        const float4 * X4 = static_cast<const float4 *>(src1->data);
        float        * Y  = static_cast<float *>(dst->data);
        const int K8 = (int) (K / 8);
        switch (ncols_active) {
            case 1: p60_mv_bf16_narrow_nc_kernel<1><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 2: p60_mv_bf16_narrow_nc_kernel<2><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 3: p60_mv_bf16_narrow_nc_kernel<3><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 4: p60_mv_bf16_narrow_nc_kernel<4><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 5: p60_mv_bf16_narrow_nc_kernel<5><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 6: p60_mv_bf16_narrow_nc_kernel<6><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 7: p60_mv_bf16_narrow_nc_kernel<7><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            case 8: p60_mv_bf16_narrow_nc_kernel<8><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K8, stride_w8, stride_x4, stride_y); break;
            default: return false;
        }
        CUDA_CHECK(cudaGetLastError());
        p60_zero_pad_cols(dst, ncols_active, stream);
        return true;
    }
    if (src0->type == GGML_TYPE_F32 && (K % 4) == 0 && (src0->nb[1] % 16) == 0) {
        const int stride_w4 = (int) (src0->nb[1] / 16);
        const float4 * W4 = static_cast<const float4 *>(src0->data);
        const float4 * X4 = static_cast<const float4 *>(src1->data);
        float        * Y  = static_cast<float *>(dst->data);
        const int K4 = (int) (K / 4);
        if (nrows <= 64) {
            switch (ncols_active) {
                case 1: p60_mv_f32_narrow_nc_kernel<1><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 2: p60_mv_f32_narrow_nc_kernel<2><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 3: p60_mv_f32_narrow_nc_kernel<3><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 4: p60_mv_f32_narrow_nc_kernel<4><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 5: p60_mv_f32_narrow_nc_kernel<5><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 6: p60_mv_f32_narrow_nc_kernel<6><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 7: p60_mv_f32_narrow_nc_kernel<7><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                case 8: p60_mv_f32_narrow_nc_kernel<8><<<(unsigned) nrows, 512, 0, stream>>>(W4, X4, Y, K4, stride_w4, stride_x4, stride_y); break;
                default: return false;
            }
            CUDA_CHECK(cudaGetLastError());
            p60_zero_pad_cols(dst, ncols_active, stream);
            return true;
        }
        if (nrows <= 2048) {
            const int nblk = (int) ((nrows + 7) / 8);
            switch (ncols_active) {
                case 1: p60_mv_f32_warp_nc_kernel<1><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 2: p60_mv_f32_warp_nc_kernel<2><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 3: p60_mv_f32_warp_nc_kernel<3><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 4: p60_mv_f32_warp_nc_kernel<4><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 5: p60_mv_f32_warp_nc_kernel<5><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 6: p60_mv_f32_warp_nc_kernel<6><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 7: p60_mv_f32_warp_nc_kernel<7><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                case 8: p60_mv_f32_warp_nc_kernel<8><<<nblk, 256, 0, stream>>>(W4, X4, Y, (int) nrows, K4, stride_w4, stride_x4, stride_y); break;
                default: return false;
            }
            CUDA_CHECK(cudaGetLastError());
            p60_zero_pad_cols(dst, ncols_active, stream);
            return true;
        }
    }
    return false;
}

bool ggml_cuda_p60_mmid_smallk_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    if (!p60_fast_mv_enabled() || ids == nullptr) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_PASCAL ||
            (src0->type != GGML_TYPE_Q2_0 && src0->type != GGML_TYPE_IQ4_NL) ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            (src1->nb[1] & 15u) != 0 || (src1->nb[2] & 15u) != 0 ||
            ((uintptr_t) src0->data & 15u) != 0 || ((uintptr_t) src1->data & 15u) != 0 ||
            (src0->nb[2] & 15u) != 0) {
        return false;
    }
    const int64_t K           = src0->ne[0];
    const int64_t nrows       = src0->ne[1];
    const int64_t n_experts   = src0->ne[2];
    const int64_t n_exp_used  = dst->ne[1];
    const int64_t n_tokens    = dst->ne[2];
    const int64_t nchannels_y = src1->ne[1];
    if ((K != 128 && K != 256) || nrows <= 0 || nrows > INT_MAX || n_experts <= 0 ||
            n_exp_used <= 0 || n_tokens <= 0 || n_tokens > 8 || nchannels_y <= 0) {
        return false;
    }
    const size_t expected_row = (src0->type == GGML_TYPE_Q2_0)
        ? (size_t) (K / QK2_0) * sizeof(block_q2_0)
        : (size_t) (K / QK4_NL) * sizeof(block_iq4_nl);
    if (src0->nb[1] != expected_row) {
        return false;
    }

    const int nblk_rows = (int) ((nrows + 63) / 64);
    const dim3 grid(nblk_rows, (unsigned) n_exp_used, (unsigned) n_tokens);
    const int64_t s11        = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t s12        = (int64_t) (src1->nb[2] / sizeof(float));
    const int64_t s1         = (int64_t) (dst->nb[1]  / sizeof(float));
    const int64_t s2         = (int64_t) (dst->nb[2]  / sizeof(float));
    const int64_t ids_stride = (int64_t) (ids->nb[1]  / sizeof(int32_t));
    cudaStream_t stream = ctx.stream();

    const uint8_t * W = static_cast<const uint8_t *>(src0->data);
    const float   * X = static_cast<const float *>(src1->data);
    const int32_t * I = static_cast<const int32_t *>(ids->data);
    float         * Y = static_cast<float *>(dst->data);

    if (src0->type == GGML_TYPE_Q2_0) {
        if (K == 128) {
            p60_mmid_smallk_q2_0_kernel<128><<<grid, 256, 0, stream>>>(
                W, X, I, Y, (int) nrows, (int) n_experts, (int) nchannels_y, src0->nb[2], s11, s12, s1, s2, ids_stride);
        } else {
            p60_mmid_smallk_q2_0_kernel<256><<<grid, 256, 0, stream>>>(
                W, X, I, Y, (int) nrows, (int) n_experts, (int) nchannels_y, src0->nb[2], s11, s12, s1, s2, ids_stride);
        }
    } else {
        if (K == 128) {
            p60_mmid_smallk_iq4_nl_kernel<128><<<grid, 256, 0, stream>>>(
                W, X, I, Y, (int) nrows, (int) n_experts, (int) nchannels_y, src0->nb[2], s11, s12, s1, s2, ids_stride);
        } else {
            p60_mmid_smallk_iq4_nl_kernel<256><<<grid, 256, 0, stream>>>(
                W, X, I, Y, (int) nrows, (int) n_experts, (int) nchannels_y, src0->nb[2], s11, s12, s1, s2, ids_stride);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_p60_mv_q8_0_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, ncols_active);
    return false;
}

bool ggml_cuda_p60_mv_q6_k_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, ncols_active);
    return false;
}

bool ggml_cuda_p60_mv_narrow_f_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst, ncols_active);
    return false;
}

bool ggml_cuda_p60_mmid_smallk_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    return false;
}

#endif
