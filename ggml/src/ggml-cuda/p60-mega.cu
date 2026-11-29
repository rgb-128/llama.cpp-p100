#include "p60-mega.cuh"
#ifdef GGML_USE_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif

// Persistent single-token kernels for the Qwen3.5/3.6 MoE layer halves on sm_60, see p60-mega.cuh.
// One block of 512 threads per SM. Cooperative-grid phase boundaries are local to each kernel launch,
// so CUDA graph replay needs no host epoch. fp32 math throughout; weights are dequantized in registers.

namespace {

constexpr int NT = 512, NW = NT / 32;
constexpr int D = 2048;
// gated delta net
constexpr int HK = 16, HV = 32, SD = 128, QKV = 2 * HK * SD + HV * SD, VD = HV * SD;
constexpr int Q8_ROW_D = D / 32 * 34, Q8_ROW_V = VD / 32 * 34, CHUNK = 1088; // 32 q8_0 blocks
// MoE
constexpr int NE = 256, NU = 8, FF = 512;
constexpr int Q4K_ROW = D / 256 * 144, Q5K_ROW_D = D / 256 * 176, Q5K_ROW = FF / 256 * 176, Q6K_ROW = FF / 256 * 210, Q8_ROW_F = FF / 32 * 34;

// ---------------- common device helpers ----------------

// Cooperative-grid synchronization has per-launch state, including on CUDA graph replay.
// All threads in this cooperatively launched grid must reach every phase boundary.
__device__ __forceinline__ void grid_sync() {
    cooperative_groups::this_grid().sync();
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

// padded smem index for float4 reads at strides of 64 floats
__device__ __forceinline__ int px(int k) { return k + 4 * (k >> 6); }
// padded smem index for scalar reads at strides of 32 floats (one q8_0 block per lane)
__device__ __forceinline__ int py(int k) { return k + (k >> 5); }

// 4 bytes of u to floats without I2F (quarter rate on sm_60): 0x4B0000bb = 2^23 + bb
__device__ __forceinline__ float4 bytes_f(unsigned u, float bias) {
    return make_float4(__int_as_float(__byte_perm(u, 0x4B000000, 0x7540)) - bias, __int_as_float(__byte_perm(u, 0x4B000000, 0x7541)) - bias,
                       __int_as_float(__byte_perm(u, 0x4B000000, 0x7542)) - bias, __int_as_float(__byte_perm(u, 0x4B000000, 0x7543)) - bias);
}
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float silu_f(float v) { return v / (1.f + __expf(-v)); }

// one q8_0 block (34 B, 2 B aligned in smem) against x[32 * xblk ...] in py (PYL) or px layout
template <bool PYL>
__device__ __forceinline__ float dot_q8_staged(const uint8_t * stage, int blk, int xblk, const float * xs) {
    const uint8_t * b = stage + 34 * blk;
    const float d = __half2float(*(const half *) b);
    const unsigned short * q = (const unsigned short *) (b + 2);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v = (q[2 * i] | ((unsigned) q[2 * i + 1] << 16)) ^ 0x80808080;
        const int k = 32 * xblk + 4 * i;
        const float4 xv = PYL ? make_float4(xs[py(k)], xs[py(k + 1)], xs[py(k + 2)], xs[py(k + 3)])
                              : make_float4(xs[px(k)], xs[px(k + 1)], xs[px(k + 2)], xs[px(k + 3)]);
        a += dot4(bytes_f(v, 8388608.f + 128.f), xv);
    }
    return d * a;
}

// q8_0 rows as a stream of 1088 B chunks per warp (items u0, u0 + nwg, ... < uend; NCH chunks each). The next two
// chunks stay in registers while the current one is computed from smem. pre(u) runs when an item starts so that its
// epilogue loads are in flight during the math; done(u, sum, pre_result) runs when it ends.
template <int NCH, bool PYL, typename RowFn, typename PreFn, typename DoneFn>
__device__ __forceinline__ void q8_stream(int u0, int uend, int nwg, int lane, uint8_t * stage, const float * xv, RowFn rowp, PreFn pre, DoneFn done) {
    const int nitems = u0 < uend ? (uend - u0 + nwg - 1) / nwg : 0;
    const int nt = nitems * NCH;
    int4 b0[3], b1[3];
    auto ld = [&](int t, int4 * bb) {
        const int4 * p = (const int4 *) (rowp(u0 + (t / NCH) * nwg) + (t % NCH) * CHUNK);
        bb[0] = __ldg(p + lane);
        bb[1] = __ldg(p + 32 + lane);
        if (lane < 4) {
            bb[2] = __ldg(p + 64 + lane);
        }
    };
    if (nt > 0) ld(0, b0);
    if (nt > 1) ld(1, b1);
    float a = 0.f;
    decltype(pre(0)) pv = {};
    for (int t = 0; t < nt; t++) {
        if (t % NCH == 0) {
            pv = pre(u0 + (t / NCH) * nwg);
        }
        int4 * s = (int4 *) stage;
        s[lane] = b0[0];
        s[32 + lane] = b0[1];
        if (lane < 4) {
            s[64 + lane] = b0[2];
        }
        __syncwarp();
        b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
        if (t + 2 < nt) {
            ld(t + 2, b1);
        }
        a += dot_q8_staged<PYL>(stage, lane, 32 * (t % NCH) + lane, xv);
        __syncwarp();
        if (t % NCH == NCH - 1) {
            a = wsum(a);
            done(u0 + (t / NCH) * nwg, a, pv);
            a = 0.f;
        }
    }
}

// xs = rms_norm(x) * w for one 2048 vector, per block, px or py layout
template <bool PYL>
__device__ __forceinline__ void block_rms_norm(const float * x, const float * w, float eps, float * xs, float * red, float * scal) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float xv[D / NT], ss = 0.f;
#pragma unroll
    for (int j = 0; j < D / NT; j++) {
        xv[j] = x[threadIdx.x + j * NT];
        ss += xv[j] * xv[j];
    }
    ss = wsum(ss);
    if (lane == 0) {
        red[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float v = lane < NW ? red[lane] : 0.f;
        v = wsum(v);
        if (lane == 0) {
            scal[0] = rsqrtf(v / D + eps);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < D / NT; j++) {
        const int k = threadIdx.x + j * NT;
        xs[PYL ? py(k) : px(k)] = xv[j] * scal[0] * __ldg(w + k);
    }
    __syncthreads();
}

// ---------------- k-quant helpers ----------------

// 6-bit scale/min j (0..7) from the 12 scale bytes in words s0, s1, s2 (no dynamic register indexing)
__device__ __forceinline__ void scale_min_k4(int j, unsigned s0, unsigned s1, unsigned s2, int & d, int & m) {
    const int sh = 8 * (j & 3);
    const int b0 = (s0 >> sh) & 0xFF, b1 = (s1 >> sh) & 0xFF, b2 = (s2 >> sh) & 0xFF;
    if (j < 4) {
        d = b0 & 63; m = b1 & 63;
    } else {
        d = (b2 & 0xF) | ((b0 >> 6) << 4); m = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}

struct q4_ld { int4 h, qa, qb; };
// q4_K row of K = 2048, one warp: lane = superblock * 4 + 64-weight chunk
__device__ __forceinline__ q4_ld load_q4k(const char * row, int lane) {
    const char * b = row + (lane >> 2) * 144;
    const int q = lane & 3;
    return {__ldg((const int4 *) b), __ldg((const int4 *) (b + 16 + 32 * q)), __ldg((const int4 *) (b + 32 + 32 * q))};
}
__device__ __forceinline__ float dot_q4k(const q4_ld & L, const float * xs, int lane) {
    const int sb = lane >> 2, q = lane & 3;
    const half2 dm = __halves2half2(__ushort_as_half(L.h.x & 0xFFFF), __ushort_as_half(L.h.x >> 16));
    int s0, m0, s1, m1;
    scale_min_k4(2 * q, L.h.y, L.h.z, L.h.w, s0, m0);
    scale_min_k4(2 * q + 1, L.h.y, L.h.z, L.h.w, s1, m1);
    const int base = sb * 256 + 64 * q;
    const unsigned w[8] = {(unsigned) L.qa.x, (unsigned) L.qa.y, (unsigned) L.qa.z, (unsigned) L.qa.w,
                           (unsigned) L.qb.x, (unsigned) L.qb.y, (unsigned) L.qb.z, (unsigned) L.qb.w};
    float a0 = 0.f, a1 = 0.f, x0 = 0.f, x1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float4 lo = *(const float4 *) &xs[px(base + 4 * i)];
        const float4 hi = *(const float4 *) &xs[px(base + 32 + 4 * i)];
        a0 += dot4(bytes_f(w[i] & 0x0F0F0F0F, 8388608.f), lo);
        a1 += dot4(bytes_f((w[i] >> 4) & 0x0F0F0F0F, 8388608.f), hi);
        x0 += lo.x + lo.y + lo.z + lo.w;
        x1 += hi.x + hi.y + hi.z + hi.w;
    }
    return __low2float(dm) * (s0 * a0 + s1 * a1) - __high2float(dm) * (m0 * x0 + m1 * x1);
}

// q5_K superblock, 64-weight chunk q against act (px layout), base = element index of the chunk
struct q5_ld { int4 h, ha, hb, qa, qb; };
__device__ __forceinline__ q5_ld load_q5k_blk(const char * b, int q) {
    return {__ldg((const int4 *) b), __ldg((const int4 *) (b + 16)), __ldg((const int4 *) (b + 32)),
            __ldg((const int4 *) (b + 48 + 32 * q)), __ldg((const int4 *) (b + 64 + 32 * q))};
}
__device__ __forceinline__ float dot_q5k_ld(const q5_ld & L, int q, const float * act, int base) {
    const half2 dm = __halves2half2(__ushort_as_half(L.h.x & 0xFFFF), __ushort_as_half(L.h.x >> 16));
    int s0, m0, s1, m1;
    scale_min_k4(2 * q, L.h.y, L.h.z, L.h.w, s0, m0);
    scale_min_k4(2 * q + 1, L.h.y, L.h.z, L.h.w, s1, m1);
    const unsigned w[8]  = {(unsigned) L.qa.x, (unsigned) L.qa.y, (unsigned) L.qa.z, (unsigned) L.qa.w,
                            (unsigned) L.qb.x, (unsigned) L.qb.y, (unsigned) L.qb.z, (unsigned) L.qb.w};
    const unsigned hh[8] = {(unsigned) L.ha.x, (unsigned) L.ha.y, (unsigned) L.ha.z, (unsigned) L.ha.w,
                            (unsigned) L.hb.x, (unsigned) L.hb.y, (unsigned) L.hb.z, (unsigned) L.hb.w};
    const unsigned bl = 2 * q, bh = 2 * q + 1;
    float a0 = 0.f, a1 = 0.f, x0 = 0.f, x1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float4 lo = *(const float4 *) &act[px(base + 4 * i)];
        const float4 hi = *(const float4 *) &act[px(base + 32 + 4 * i)];
        a0 += dot4(bytes_f((w[i] & 0x0F0F0F0F) | (((hh[i] >> bl) & 0x01010101) << 4), 8388608.f), lo);
        a1 += dot4(bytes_f(((w[i] >> 4) & 0x0F0F0F0F) | (((hh[i] >> bh) & 0x01010101) << 4), 8388608.f), hi);
        x0 += lo.x + lo.y + lo.z + lo.w;
        x1 += hi.x + hi.y + hi.z + hi.w;
    }
    return __low2float(dm) * (s0 * a0 + s1 * a1) - __high2float(dm) * (m0 * x0 + m1 * x1);
}
__device__ __forceinline__ q5_ld load_q5k_row(const char * row, int lane) {
    return load_q5k_blk(row + (lane >> 2) * 176, lane & 3);
}
__device__ __forceinline__ float dot_q5k_row(const q5_ld & L, const float * xs, int lane) {
    const int sb = lane >> 2, q = lane & 3;
    return dot_q5k_ld(L, q, xs, sb * 256 + 64 * q);
}

// q6_K superblock (210 B, 2 B aligned), 64-weight chunk q against act (px layout)
struct q6_ld { unsigned ql[17], qh[9], sc[2]; unsigned short d; unsigned sh; };
__device__ __forceinline__ q6_ld load_q6k_blk(const char * b, int q) {
    const int n = q >> 1, part = q & 1;
    const unsigned * ql = (const unsigned *) ((uintptr_t) (b + 64 * n) & ~(uintptr_t) 3);
    const unsigned * qh = (const unsigned *) ((uintptr_t) (b + 128 + 32 * n) & ~(uintptr_t) 3);
    const unsigned * sc = (const unsigned *) ((uintptr_t) (b + 192 + 8 * n + 4 * part) & ~(uintptr_t) 3);
    const bool mis = ((uintptr_t) b) & 2;
    q6_ld L;
#pragma unroll
    for (int k = 0; k < 16; k++) L.ql[k] = __ldg(ql + k);
    L.ql[16] = mis ? __ldg(ql + 16) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++) L.qh[k] = __ldg(qh + k);
    L.qh[8] = mis ? __ldg(qh + 8) : 0u;
    L.sc[0] = __ldg(sc);
    L.sc[1] = mis ? __ldg(sc + 1) : 0u;
    L.d  = __ldg((const unsigned short *) (b + 208));
    L.sh = mis ? 16u : 0u;
    return L;
}
__device__ __forceinline__ float dot_q6k_ld(const q6_ld & L, int q, const float * act, int base) {
    const int ns = 4 * (q & 1);
    const unsigned scw = __funnelshift_r(L.sc[0], L.sc[1], L.sh);
    const float d = __half2float(__ushort_as_half(L.d));
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v1 = __funnelshift_r(L.ql[i],     L.ql[i + 1], L.sh);
        const unsigned v2 = __funnelshift_r(L.ql[i + 8], L.ql[i + 9], L.sh);
        const unsigned vh = __funnelshift_r(L.qh[i],     L.qh[i + 1], L.sh);
        const unsigned q1 = ((v1 >> ns) & 0x0F0F0F0Fu) | (((vh >> ns)       & 0x03030303u) << 4);
        const unsigned q2 = ((v2 >> ns) & 0x0F0F0F0Fu) | (((vh >> (ns + 2)) & 0x03030303u) << 4);
        const float4 lo = *(const float4 *) &act[px(base + 4 * i)];
        const float4 hi = *(const float4 *) &act[px(base + 32 + 4 * i)];
        a[i >> 2]       += dot4(bytes_f(q1, 8388608.f + 32.f), lo);
        a[2 + (i >> 2)] += dot4(bytes_f(q2, 8388608.f + 32.f), hi);
    }
    return d * ((float) (int8_t) (scw)       * a[0] +
                (float) (int8_t) (scw >> 8)  * a[1] +
                (float) (int8_t) (scw >> 16) * a[2] +
                (float) (int8_t) (scw >> 24) * a[3]);
}

// ---------------- gated delta net half ----------------

struct gdn_params {
    ggml_cuda_p60_mega_gdn_args a;
    float * qkvc; // [QKV] conv + silu output
    float * zv;   // [VD]
    float * gb;   // [2][HV] log decay | beta
    float * o;    // [VD] recurrence output
};

struct conv_pre { float4 w; float s0, s1, s2; };

__global__ void __launch_bounds__(NT, 1) p60_mega_gdn_kernel(const gdn_params P) {
    __shared__ __align__(16) float   xs[D + D / 32];   // normed x, py layout
    __shared__ __align__(16) float   on[VD + VD / 32]; // gated-normed recurrence output, py layout
    __shared__ __align__(16) uint8_t stage[NW][CHUNK];
    __shared__ float red[NW], scal[1];
    const ggml_cuda_p60_mega_gdn_args & A = P.a;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;

    block_rms_norm<true>(A.x_in, A.attn_norm, A.eps_norm, xs, red, scal);

    // phase 1: alpha, beta (f32 rows), qkv rows with the causal conv + silu + conv-state update, z rows
    constexpr int NAB = 2 * HV, N1 = NAB + QKV + VD;
    if (gw < NAB) {
        const int h = gw % HV;
        const float * w = (gw < HV ? A.alpha : A.beta) + (size_t) h * D;
        float a = 0.f;
#pragma unroll 4
        for (int i = 0; i < D / 128; i++) {
            const int k = 128 * i + 4 * lane;
            a += dot4(__ldg((const float4 *) (w + 128 * i) + lane), make_float4(xs[py(k)], xs[py(k + 1)], xs[py(k + 2)], xs[py(k + 3)]));
        }
        a = wsum(a);
        if (lane == 0) {
            if (gw < HV) {
                const float xb = a + __ldg(A.dt + h);
                P.gb[h] = (xb > 20.0f ? xb : logf(1.0f + expf(xb))) * __ldg(A.a + h);
            } else {
                P.gb[HV + h] = 1.0f / (1.0f + expf(-a));
            }
        }
    }
    const float * cs_in = A.cs_base + (int64_t) A.cs_ids[0] * A.cs_row;
    q8_stream<2, true>(gw < NAB ? gw + nwg : gw, N1, nwg, lane, stage[warp], xs,
        [&](int u) { const int r = u - NAB; return r < QKV ? A.qkv + (size_t) r * Q8_ROW_D : A.z + (size_t) (r - QKV) * Q8_ROW_D; },
        [&](int u) {
            const int r = u - NAB;
            conv_pre p = {};
            if (lane == 0 && r < QKV) {
                p.w  = __ldg((const float4 *) (A.conv + 4 * r));
                p.s0 = cs_in[3 * r]; p.s1 = cs_in[3 * r + 1]; p.s2 = cs_in[3 * r + 2];
            }
            return p;
        },
        [&](int u, float a, const conv_pre & p) {
            const int r = u - NAB;
            if (lane != 0) {
                return;
            }
            if (r < QKV) {
                // conv over [s0, s1, s2, x], state <- [s1, s2, x]
                const float c = p.w.x * p.s0 + p.w.y * p.s1 + p.w.z * p.s2 + p.w.w * a;
                A.cs_out[3 * r] = p.s1; A.cs_out[3 * r + 1] = p.s2; A.cs_out[3 * r + 2] = a;
                P.qkvc[r] = silu_f(c);
            } else {
                P.zv[r - QKV] = a;
            }
        });
    grid_sync();

    // phase 2: recurrence, one warp per (v head, state column); lane holds rows i = lane + 32 r
    // 2-stage prefetch of ss_in[u + nwg] hides HBM2 read latency across the 125 MB/tok state stream.
    const float * ss_in = A.ss_base + (int64_t) A.ss_ids[0] * A.ss_row;
    if (gw < HV * SD) {
        float s_cur[4];
        {
            const int h0 = gw / SD, col0 = gw % SD;
            const size_t off0 = (size_t) h0 * SD * SD + (size_t) col0 * SD;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                s_cur[r] = ss_in[off0 + 32 * r + lane];
            }
        }
        for (int u = gw; u < HV * SD; u += nwg) {
            const int h = u / SD, col = u % SD, kh = h % HK;
            const size_t off = (size_t) h * SD * SD + (size_t) col * SD;
            float q[4], k[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                q[r] = __ldcg(P.qkvc + kh * SD + 32 * r + lane);
                k[r] = __ldcg(P.qkvc + HK * SD + kh * SD + 32 * r + lane);
            }
            const float vcol = __ldcg(P.qkvc + 2 * HK * SD + h * SD + col);
            const float g = expf(__ldcg(P.gb + h)), beta = __ldcg(P.gb + HV + h);
            float s_nxt[4];
            if (u + nwg < HV * SD) {
                const int un = u + nwg;
                const size_t offn = (size_t) (un / SD) * SD * SD + (size_t) (un % SD) * SD;
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    s_nxt[r] = ss_in[offn + 32 * r + lane];
                }
            }
            const float iq = rsqrtf(wsum(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / SD + A.eps_l2) * A.scale_l2;
            const float ik = rsqrtf(wsum(k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3]) / SD + A.eps_l2) * A.scale_l2;
            float kv = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                q[r] *= iq; k[r] *= ik;
                kv += s_cur[r] * k[r];
            }
            kv = wsum(kv);
            const float delta = (vcol - g * kv) * beta;
            float at = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const float sv = g * s_cur[r] + k[r] * delta;
                at += sv * q[r];
                A.ss_out[off + 32 * r + lane] = sv;
                s_cur[r] = s_nxt[r];
            }
            at = wsum(at);
            if (lane == 0) {
                P.o[h * SD + col] = at * rsqrtf((float) SD);
            }
        }
    }
    grid_sync();

    // phase 3: gated norm (per block, 8 elements per thread, 16 threads per head), ssm_out rows + residual
    {
        const int e = 8 * threadIdx.x, i0 = e % SD;
        const float4 o0 = __ldcg((const float4 *) (P.o + e)),  o1 = __ldcg((const float4 *) (P.o + e + 4));
        const float4 z0 = __ldcg((const float4 *) (P.zv + e)), z1 = __ldcg((const float4 *) (P.zv + e + 4));
        const float4 n0 = __ldg((const float4 *) (A.snorm + i0)), n1 = __ldg((const float4 *) (A.snorm + i0 + 4));
        float ssq = dot4(o0, o0) + dot4(o1, o1);
#pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            ssq += __shfl_xor_sync(0xffffffff, ssq, m);
        }
        const float inv = rsqrtf(ssq / SD + A.eps_gn);
        const float ov[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
        const float zz[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
        const float nn[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            on[py(e + j)] = ov[j] * inv * nn[j] * silu_f(zz[j]);
        }
    }
    __syncthreads();
    q8_stream<4, true>(gw, D, nwg, lane, stage[warp], on,
        [&](int r) { return A.out + (size_t) r * Q8_ROW_V; },
        [&](int r) { return lane == 0 ? A.x_in[r] : 0.f; },
        [&](int r, float a, float x0) { if (lane == 0) A.x_out[r] = x0 + a; });
}

// ---------------- MoE half ----------------

struct moe_params {
    ggml_cuda_p60_mega_moe_args a;
    float * logits; // [NE + 1]: router, shared-expert gate
    float * shgu;   // [2 * FF]
    float * egu;    // [NU][2 * FF]
    float * shout;  // [D]
};

struct moe_res_pre { float x, sh; };

template <bool GU5, bool DN6>
__global__ void __launch_bounds__(NT, 1) p60_mega_moe_kernel(const moe_params P) {
    __shared__ __align__(16) float   xs[D + D / 16];             // normed x, px layout
    __shared__ __align__(16) float   act[NU * FF + NU * FF / 16]; // expert swiglu (px); first FF: shared swiglu
    __shared__ __align__(16) uint8_t stage[NW][CHUNK];
    __shared__ float red[NW], scal[2], red_lg[NE], selw[NU];
    __shared__ unsigned long long red_key[64];
    __shared__ int sel[NU];
    const ggml_cuda_p60_mega_moe_args & A = P.a;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;

    block_rms_norm<false>(A.x_in, A.norm, A.eps, xs, red, scal);

    // phase 1: router + shared gate input (f32 rows), shared gate/up (q8_0)
    if (gw <= NE) {
        const float * w = gw < NE ? A.router + (size_t) gw * D : A.sgate;
        float a = 0.f;
#pragma unroll 4
        for (int i = 0; i < D / 128; i++) {
            a += dot4(__ldg((const float4 *) (w + 128 * i) + lane), *(const float4 *) &xs[px(128 * i + 4 * lane)]);
        }
        a = wsum(a);
        if (lane == 0) {
            P.logits[gw] = a;
        }
    }
    q8_stream<2, false>(gw <= NE ? gw + nwg : gw, NE + 1 + 2 * FF, nwg, lane, stage[warp], xs,
        [&](int u) { const int r = u - NE - 1; return r < FF ? A.sg + (size_t) r * Q8_ROW_D : A.su + (size_t) (r - FF) * Q8_ROW_D; },
        [&](int) { return 0; },
        [&](int u, float a, int) { if (lane == 0) P.shgu[u - NE - 1] = a; });
    grid_sync();

    // phase 2 prologue (per block): top-8 of the router (weights renormalized over the top 8, so the softmax
    // denominator cancels); sort key = order-preserving logit bits, then 255 - index (ties to the lower index).
    // Each of 8 warps bitonic-sorts its 32 keys and keeps its top 8, then the 64 candidates are ranked.
    if (threadIdx.x == NE) {
        scal[1] = 1.f / (1.f + __expf(-__ldcg(P.logits + NE)));
    }
    if (threadIdx.x < NE) {
        const float v = __ldcg(P.logits + threadIdx.x);
        const unsigned uu = __float_as_uint(v);
        const unsigned o = uu ^ ((unsigned) ((int) uu >> 31) | 0x80000000u);
        unsigned long long k = ((unsigned long long) o << 8) | (255 - threadIdx.x);
        red_lg[threadIdx.x] = v;
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
            for (int stride = size / 2; stride > 0; stride >>= 1) {
                const unsigned long long ot = __shfl_xor_sync(0xffffffff, k, stride);
                const bool keep_max = ((lane & stride) == 0) == ((lane & size) == 0);
                k = keep_max ? (ot > k ? ot : k) : (ot < k ? ot : k);
            }
        }
        if (lane < NU) {
            red_key[warp * NU + lane] = k;
        }
    }
    {
        float gv = 0.f, uv = 0.f;
        if (threadIdx.x < FF) {
            gv = __ldcg(P.shgu + threadIdx.x);
            uv = __ldcg(P.shgu + FF + threadIdx.x);
        }
        __syncthreads();
        if (threadIdx.x < FF) {
            act[px(threadIdx.x)] = silu_f(gv) * uv;
        }
    }
    if (threadIdx.x < 64) {
        const unsigned long long k = red_key[threadIdx.x];
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < 64; j++) {
            rank += red_key[j] > k;
        }
        if (rank < NU) {
            const int idx = 255 - (int) (k & 0xFF);
            sel[rank] = idx;
            selw[rank] = red_lg[idx];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float e = lane < NU ? __expf(selw[lane] - selw[0]) : 0.f;
        const float sum = wsum(e);
        __syncwarp();
        if (lane < NU) {
            selw[lane] = e / sum;
        }
    }
    __syncthreads();

    // phase 2: shared down (pairs of q8_0 rows, K = 512, 2-stage prefetched), then expert gate/up (q4_K or q5_K, prefetched)
    constexpr int NSD = D / 2, N2 = NSD + NU * 2 * FF;
    int u = gw;
    if (u < NSD) {
        auto ld_sd = [&](int uu, int4 (&buf)[3]) {
            const int4 * p = (const int4 *) (A.sd + (size_t) (2 * uu) * Q8_ROW_F);
            buf[0] = __ldg(p + lane);
            buf[1] = __ldg(p + 32 + lane);
            if (lane < 4) {
                buf[2] = __ldg(p + 64 + lane);
            }
        };
        int4 sd_cur[3], sd_nxt[3];
        ld_sd(u, sd_cur);
        for (; u < NSD; u += nwg) {
            if (u + nwg < NSD) {
                ld_sd(u + nwg, sd_nxt);
            }
            int4 * stg = (int4 *) stage[warp];
            stg[lane] = sd_cur[0];
            stg[32 + lane] = sd_cur[1];
            if (lane < 4) {
                stg[64 + lane] = sd_cur[2];
            }
            __syncwarp();
            const int sub = lane >> 4, blk = lane & 15;
            float a = dot_q8_staged<false>(stage[warp] + sub * Q8_ROW_F, blk, blk, act);
            __syncwarp();
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                a += __shfl_xor_sync(0xffffffff, a, o);
            }
            if (blk == 0) {
                P.shout[2 * u + sub] = a;
            }
            sd_cur[0] = sd_nxt[0]; sd_cur[1] = sd_nxt[1]; sd_cur[2] = sd_nxt[2];
        }
    }
    constexpr int GU_ROW = GU5 ? Q5K_ROW_D : Q4K_ROW;
    auto gu_row = [&](int uu) {
        const int r = uu - NSD, e = r / (2 * FF), j = r % (2 * FF);
        return (j < FF ? A.gate : A.up) + ((size_t) sel[e] * FF + (j % FF)) * GU_ROW;
    };
    if (u < N2) {
        if constexpr (!GU5) {
            q4_ld cur = load_q4k(gu_row(u), lane);
            for (; u < N2; u += nwg) {
                q4_ld nxt;
                if (u + nwg < N2) {
                    nxt = load_q4k(gu_row(u + nwg), lane);
                }
                const float a = wsum(dot_q4k(cur, xs, lane));
                if (lane == 0) {
                    P.egu[u - NSD] = a;
                }
                cur = nxt;
            }
        } else {
            q5_ld cur = load_q5k_row(gu_row(u), lane);
            for (; u < N2; u += nwg) {
                q5_ld nxt;
                if (u + nwg < N2) {
                    nxt = load_q5k_row(gu_row(u + nwg), lane);
                }
                const float a = wsum(dot_q5k_row(cur, xs, lane));
                if (lane == 0) {
                    P.egu[u - NSD] = a;
                }
                cur = nxt;
            }
        }
    }
    grid_sync();

    // phase 3: expert swiglu (per block), expert down (q5_K or q6_K, prefetched across experts) + weighted sum + shared expert + residual
    {
        float gv[NU * FF / NT], uv[NU * FF / NT];
#pragma unroll
        for (int j = 0; j < NU * FF / NT; j++) {
            const int k = threadIdx.x + j * NT, e = k / FF, i = k % FF;
            gv[j] = __ldcg(P.egu + e * 2 * FF + i);
            uv[j] = __ldcg(P.egu + e * 2 * FF + FF + i);
        }
#pragma unroll
        for (int j = 0; j < NU * FF / NT; j++) {
            act[px(threadIdx.x + j * NT)] = silu_f(gv[j]) * uv[j];
        }
    }
    __syncthreads();
    for (int r = gw; r < D; r += nwg) {
        // lane = (expert in the half) * 8 + superblock * 4 + 64-weight chunk
        const int eg = lane >> 3, sb = (lane >> 2) & 1, q = lane & 3;
        float x0 = 0.f, sh = 0.f;
        if (lane == 0) {
            x0 = A.x_in[r];
            sh = __ldcg(P.shout + r);
        }
        const int e0 = eg, e1 = eg + 4;
        float a = 0.f;
        if constexpr (!DN6) {
            const q5_ld L0 = load_q5k_blk(A.down + ((size_t) sel[e0] * D + r) * Q5K_ROW + sb * 176, q);
            const q5_ld L1 = load_q5k_blk(A.down + ((size_t) sel[e1] * D + r) * Q5K_ROW + sb * 176, q);
            a  = selw[e0] * dot_q5k_ld(L0, q, act, e0 * FF + sb * 256 + 64 * q);
            a += selw[e1] * dot_q5k_ld(L1, q, act, e1 * FF + sb * 256 + 64 * q);
        } else {
            const q6_ld L0 = load_q6k_blk(A.down + ((size_t) sel[e0] * D + r) * Q6K_ROW + sb * 210, q);
            const q6_ld L1 = load_q6k_blk(A.down + ((size_t) sel[e1] * D + r) * Q6K_ROW + sb * 210, q);
            a  = selw[e0] * dot_q6k_ld(L0, q, act, e0 * FF + sb * 256 + 64 * q);
            a += selw[e1] * dot_q6k_ld(L1, q, act, e1 * FF + sb * 256 + 64 * q);
        }
        a = wsum(a);
        if (lane == 0) {
            A.x_out[r] = x0 + (a + scal[1] * sh);
        }
    }
}

template <typename KP>
void mega_launch(ggml_backend_cuda_context & ctx, void (*kernel)(const KP), KP & kp) {
    const int nblk = ggml_cuda_info().devices[ctx.device].nsm;
    void * args[] = { &kp };
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaLaunchCooperativeKernel((const void *) kernel, dim3(nblk), dim3(NT), args, 0, ctx.stream()));
}

} // namespace

void ggml_cuda_p60_mega_gdn(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_gdn_args & args) {
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), QKV + VD + 2 * HV + VD);
    gdn_params kp = {};
    kp.a    = args;
    kp.qkvc = scratch.get();
    kp.zv   = kp.qkvc + QKV;
    kp.gb   = kp.zv + VD;
    kp.o    = kp.gb + 2 * HV;
    mega_launch(ctx, p60_mega_gdn_kernel, kp);
}

void ggml_cuda_p60_mega_moe(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args) {
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), 260 + 2 * FF + NU * 2 * FF + D);
    moe_params kp = {};
    kp.a      = args;
    kp.logits = scratch.get();
    kp.shgu   = kp.logits + 260;
    kp.egu    = kp.shgu + 2 * FF;
    kp.shout  = kp.egu + NU * 2 * FF;
    if (args.gate_type == GGML_TYPE_Q5_K) {
        mega_launch(ctx, p60_mega_moe_kernel<true, true>, kp);
    } else if (args.down_type == GGML_TYPE_Q6_K) {
        mega_launch(ctx, p60_mega_moe_kernel<false, true>, kp);
    } else {
        mega_launch(ctx, p60_mega_moe_kernel<false, false>, kp);
    }
}
