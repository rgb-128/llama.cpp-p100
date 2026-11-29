#include "p60-mega.cuh"
#include "p60-mt.cuh"

#include <cstdio>

// Persistent multi-token (T = 2..6, MTP verify) kernels for the Qwen3.5/3.6 MoE layer halves on sm_60, plus the gated
// delta net half with recurrent-state snapshots (n_rs_seq > 0, also at T = 1). See p60-mega.cuh.
// Activations are fp16 in shared memory, groups of 4 stored as [x0, x2, x1, x3] so that a 32-bit weight word turns
// into half2 pairs (w0, w2), (w1, w3) that line up with a uint2 load of x. Products are HFMA2 (half2 FMA) with
// short half2 accumulation chains flushed to fp32; everything else is fp32.

namespace {
namespace mt {
using namespace p60mt;
} // namespace mt

// ================= MoE half =================
namespace moe {
using namespace mt;

constexpr int P3_ROW_COST = 4;
constexpr int D = 2048, NE = 256, NU = 8, FF = 512;
constexpr int Q4K_ROW = D / 256 * 144, Q5K_ROW = FF / 256 * 176, Q8_ROW_D = D / 32 * 34, Q8_ROW_F = FF / 32 * 34, HALF = 1088;
constexpr int Q5K_ROW_D = D / 256 * 176, Q6K_ROW = FF / 256 * 210; // q5_K gate / up rows, q6_K down rows (some layers)
constexpr int XS = D + D / 16;       // padded row length (px) of a token's x
constexpr int AS = FF + FF / 16;     // padded row length (px) of a swiglu vector
constexpr int MAXU = TM * NU;        // union size bound

struct Layer {
    const float * norm; const float * router; const float * sgate;
    const uint8_t * gate; const uint8_t * up; const uint8_t * down; const uint8_t * sg; const uint8_t * su; const uint8_t * sd;
};
struct Params {
    Layer L;
    const float * x_in; // [T][D]
    float * x_out;      // [T][D]
    float eps;
    float * logits;     // [TM][NE + 1]
    float * shgu;       // [TM][2 FF]
    float * egu;        // [MAXU][TM][2 FF]
    float * shout;      // [TM][D]
    float * ypart;      // [TM][NU][D]
};

__device__ __forceinline__ half2 nib2h(unsigned v) { // two nibbles at bits 0-3 and 16-19 -> half2 of their values
    return __hsub2(*(const half2 *) &(const unsigned &) (v | 0x64006400u), __halves2half2(__ushort_as_half(0x6400), __ushort_as_half(0x6400)));
}
__device__ __forceinline__ void scale_min_k4(int j, unsigned s0, unsigned s1, unsigned s2, int & d, int & m) {
    const int sh = 8 * (j & 3);
    const int b0 = (s0 >> sh) & 0xFF, b1 = (s1 >> sh) & 0xFF, b2 = (s2 >> sh) & 0xFF;
    // branchless: lanes of one warp take both cases (j = 2q, 2q+1 with q = lane & 3), a branch would diverge
    const bool lo = j < 4;
    d = lo ? (b0 & 63) : ((b2 & 0xF) | ((b0 >> 6) << 4));
    m = lo ? (b1 & 63) : ((b2 >> 4) | ((b1 >> 6) << 4));
}

struct q4_ld { int4 h, qa, qb; };
[[maybe_unused]] __device__ __forceinline__ q4_ld load_q4k(const uint8_t * row, int lane) {
    const uint8_t * b = row + (lane >> 2) * 144;
    const int q = lane & 3;
    return {__ldg((const int4 *) b), __ldg((const int4 *) (b + 16 + 32 * q)), __ldg((const int4 *) (b + 32 + 32 * q))};
}
struct q5_ld { int4 h, ha, hb, qa, qb; };
__device__ __forceinline__ q5_ld load_q5k(const uint8_t * b, int q) {
    return {__ldg((const int4 *) b), __ldg((const int4 *) (b + 16)), __ldg((const int4 *) (b + 32)), __ldg((const int4 *) (b + 48 + 32 * q)), __ldg((const int4 *) (b + 64 + 32 * q))};
}

// ---- per-token dots: weights converted once per lane, then a real loop over only the tokens that use the row ----
// (unrolled 6-token loops get predicated: every row paid for all 6 tokens, ~1.6 are used on average)
struct w64 { half2 l02[8], l13[8], h02[8], h13[8]; float dl, dh, ml, mh; };
__device__ __forceinline__ void prep_q4k(const q4_ld & L, int q, w64 & w) {
    int s0, m0, s1, m1;
    scale_min_k4(2 * q, L.h.y, L.h.z, L.h.w, s0, m0);
    scale_min_k4(2 * q + 1, L.h.y, L.h.z, L.h.w, s1, m1);
    const unsigned v[8] = {(unsigned) L.qa.x, (unsigned) L.qa.y, (unsigned) L.qa.z, (unsigned) L.qa.w, (unsigned) L.qb.x, (unsigned) L.qb.y, (unsigned) L.qb.z, (unsigned) L.qb.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        w.l02[i] = nib2h(v[i] & 0x000F000F); w.l13[i] = nib2h((v[i] >> 8) & 0x000F000F);
        w.h02[i] = nib2h((v[i] >> 4) & 0x000F000F); w.h13[i] = nib2h((v[i] >> 12) & 0x000F000F);
    }
    const float d = __half2float(__ushort_as_half(L.h.x & 0xFFFF)), dmin = __half2float(__ushort_as_half(L.h.x >> 16));
    w.dl = d * s0; w.dh = d * s1; w.ml = dmin * m0; w.mh = dmin * m1;
}
__device__ __forceinline__ void prep_q5k(const q5_ld & L, int q, w64 & w) {
    int s0, m0, s1, m1;
    scale_min_k4(2 * q, L.h.y, L.h.z, L.h.w, s0, m0);
    scale_min_k4(2 * q + 1, L.h.y, L.h.z, L.h.w, s1, m1);
    const unsigned v[8]  = {(unsigned) L.qa.x, (unsigned) L.qa.y, (unsigned) L.qa.z, (unsigned) L.qa.w, (unsigned) L.qb.x, (unsigned) L.qb.y, (unsigned) L.qb.z, (unsigned) L.qb.w};
    const unsigned hh[8] = {(unsigned) L.ha.x, (unsigned) L.ha.y, (unsigned) L.ha.z, (unsigned) L.ha.w, (unsigned) L.hb.x, (unsigned) L.hb.y, (unsigned) L.hb.z, (unsigned) L.hb.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned lo5 = (v[i] & 0x0F0F0F0F) | (((hh[i] >> (2 * q)) & 0x01010101) << 4);
        const unsigned hi5 = ((v[i] >> 4) & 0x0F0F0F0F) | (((hh[i] >> (2 * q + 1)) & 0x01010101) << 4);
        w.l02[i] = nib2h(lo5 & 0x001F001F); w.l13[i] = nib2h((lo5 >> 8) & 0x001F001F);
        w.h02[i] = nib2h(hi5 & 0x001F001F); w.h13[i] = nib2h((hi5 >> 8) & 0x001F001F);
    }
    const float d = __half2float(__ushort_as_half(L.h.x & 0xFFFF)), dmin = __half2float(__ushort_as_half(L.h.x >> 16));
    w.dl = d * s0; w.dh = d * s1; w.ml = dmin * m0; w.mh = dmin * m1;
}
// one token: x16 = its pre-permuted fp16 row (px layout), base = element index of the 64-weight chunk, sl/sh = fp32
// sums of the chunk's two 32-element sub-blocks
__device__ __forceinline__ float dot1(const w64 & w, const __half * x16, int base, float sl, float sh) {
    half2 al = __float2half2_rn(0.f), ah = al;
    // base is a multiple of 64, so the 64-element chunk has one px() padding offset: one pointer, immediate offsets
    const __half * xb = x16 + px(base);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint2 lo = *(const uint2 *) (xb + 4 * i), hi = *(const uint2 *) (xb + 32 + 4 * i);
        al = __hfma2(w.l02[i], *(const half2 *) &lo.x, al); al = __hfma2(w.l13[i], *(const half2 *) &lo.y, al);
        ah = __hfma2(w.h02[i], *(const half2 *) &hi.x, ah); ah = __hfma2(w.h13[i], *(const half2 *) &hi.y, ah);
    }
    return w.dl * h2sum(al) + w.dh * h2sum(ah) - (w.ml * sl + w.mh * sh);
}

// ---- q6_K (down rows of some layers): 210 B superblocks, so the second superblock of a 420 B row is only 2 B aligned.
// Lane chunk q of a superblock = 64 weights: half n = q / 2 of the superblock, part q % 2: part 0 = low nibbles of
// ql[64 n ..] with qh bits 0-1 / 2-3, part 1 = high nibbles with bits 4-5 / 6-7; 4 int8 scales per lane (16 weights each).
struct q6_ld { unsigned ql[17], qh[9], sc[2]; unsigned short d; };
__device__ __forceinline__ q6_ld load_q6k(const uint8_t * b, int q) {
    const int n = q >> 1, part = q & 1;
    const unsigned * ql = (const unsigned *) ((uintptr_t) (b + 64 * n) & ~(uintptr_t) 3);
    const unsigned * qh = (const unsigned *) ((uintptr_t) (b + 128 + 32 * n) & ~(uintptr_t) 3);
    const unsigned * sc = (const unsigned *) ((uintptr_t) (b + 192 + 8 * n + 4 * part) & ~(uintptr_t) 3);
    const bool mis = ((uintptr_t) b) & 2; // the same for all fields of the superblock
    q6_ld L;
#pragma unroll
    for (int k = 0; k < 16; k++) L.ql[k] = __ldg(ql + k);
    L.ql[16] = mis ? __ldg(ql + 16) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++) L.qh[k] = __ldg(qh + k);
    L.qh[8] = mis ? __ldg(qh + 8) : 0u;
    L.sc[0] = __ldg(sc);
    L.sc[1] = mis ? __ldg(sc + 1) : 0u;
    L.d = __ldg((const unsigned short *) (b + 208));
    return L;
}
struct w66 { half2 l02[8], l13[8], h02[8], h13[8]; float s[4]; };
__device__ __forceinline__ half2 q6h2(unsigned v) { // two 6-bit values at bits 0-5 and 16-21 -> half2 of (value - 32)
    return __hsub2(*(const half2 *) &(const unsigned &) (v | 0x64006400u), __halves2half2(__ushort_as_half(0x6420), __ushort_as_half(0x6420)));
}
__device__ __forceinline__ void prep_q6k(const q6_ld & L, const uint8_t * b, int q, w66 & w) {
    const int part = q & 1;
    const unsigned sh = (((uintptr_t) b) & 2) * 8;
    const int ns = 4 * part;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned v1 = __funnelshift_r(L.ql[i], L.ql[i + 1], sh), v2 = __funnelshift_r(L.ql[i + 8], L.ql[i + 9], sh);
        const unsigned vh = __funnelshift_r(L.qh[i], L.qh[i + 1], sh);
        const unsigned lo1 = (v1 >> ns) & 0x0F0F0F0F, lo2 = (v2 >> ns) & 0x0F0F0F0F;
        const unsigned q1 = lo1 | (((vh >> ns) & 0x03030303) << 4), q2 = lo2 | (((vh >> (ns + 2)) & 0x03030303) << 4);
        w.l02[i] = q6h2(q1 & 0x00FF00FF); w.l13[i] = q6h2((q1 >> 8) & 0x00FF00FF);
        w.h02[i] = q6h2(q2 & 0x00FF00FF); w.h13[i] = q6h2((q2 >> 8) & 0x00FF00FF);
    }
    const unsigned scw = __funnelshift_r(L.sc[0], L.sc[1], sh);
    const float d = __half2float(__ushort_as_half(L.d));
#pragma unroll
    for (int k = 0; k < 4; k++) w.s[k] = d * (float) (int8_t) (scw >> (8 * k));
}
// one token against a q6_K lane chunk: weights 0..31 of the chunk at element base.., 32..63 at base + 32..
__device__ __forceinline__ float dot6(const w66 & w, const __half * x16, int base) {
    half2 a[4];
#pragma unroll
    for (int k = 0; k < 4; k++) a[k] = __float2half2_rn(0.f);
    const __half * xb = x16 + px(base);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint2 lo = *(const uint2 *) (xb + 4 * i), hi = *(const uint2 *) (xb + 32 + 4 * i);
        a[i >> 2]       = __hfma2(w.l02[i], *(const half2 *) &lo.x, a[i >> 2]);
        a[i >> 2]       = __hfma2(w.l13[i], *(const half2 *) &lo.y, a[i >> 2]);
        a[2 + (i >> 2)] = __hfma2(w.h02[i], *(const half2 *) &hi.x, a[2 + (i >> 2)]);
        a[2 + (i >> 2)] = __hfma2(w.h13[i], *(const half2 *) &hi.y, a[2 + (i >> 2)]);
    }
    return w.s[0] * h2sum(a[0]) + w.s[1] * h2sum(a[1]) + w.s[2] * h2sum(a[2]) + w.s[3] * h2sum(a[3]);
}


// GU5: gate / up rows are q5_K (else q4_K); DN6: down rows are q6_K (else q5_K)
template <int TT, bool GU5, bool DN6>
__global__ void __launch_bounds__(NT, 1) moe_t_kernel(const Params P) {
    // region A: P0-P2 xs16 [TM][XS]; P3 act16 [2 experts * TM][AS] + shared act16 [TM][AS]
    __shared__ __align__(16) __half regA[TM * XS];
    __shared__ __align__(16) uint8_t stage[NW][Q4K_ROW]; // 1152 B: one q4_K row, or a q8_0 half row
    __shared__ float sgv[TM], selw[TM][NU];
    __shared__ int sel[TM][NU];
    __shared__ int ulist[MAXU], umaskl[MAXU], wcnt[NW + 1], nU;
    __shared__ float xsum[TM * 64], asum[2 * TM * 16];
    __shared__ unsigned char upos[NE], kof[MAXU][TM]; // expert -> union slot; (union slot, token) -> top-8 position
    const Layer & W = P.L;
    constexpr int T = TT;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;
    __half * xs16 = regA;

    // ---- P0: rms norm of each token -> xs16 (pre-permuted fp16) + fp32 sub-block sums. One warp per token; a lane
    // owns 64 contiguous elements, all loads issued up front (a load-use loop would pay an L2 round trip per step) ----
    if (warp < T) {
        const int t = warp, k0 = 64 * lane;
        float4 xv[16];
#pragma unroll
        for (int i = 0; i < 16; i++) xv[i] = *(const float4 *) (P.x_in + t * D + k0 + 4 * i);
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) ss += dot4(xv[i], xv[i]);
        const float r = rsqrtf(wsum(ss) / D + P.eps);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float4 nw = __ldg((const float4 *) (W.norm + k0 + 4 * i));
            const float v[4] = {xv[i].x * r * nw.x, xv[i].y * r * nw.y, xv[i].z * r * nw.z, xv[i].w * r * nw.w};
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const __half h = __float2half(v[c]);
                xs16[t * XS + pp(k0 + 4 * i + c)] = h;
                if (i < 8) s0 += __half2float(h); else s1 += __half2float(h);
            }
        }
        xsum[t * 64 + 2 * lane] = s0;
        xsum[t * 64 + 2 * lane + 1] = s1;
    }
    __syncthreads();

    // ---- P1: router + shared gate (f32 rows), shared gate/up (q8_0 rows) ----
    if (gw <= NE) {
        float acc[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) acc[t] = 0.f;
        const float * w = gw < NE ? W.router + (size_t) gw * D : W.sgate;
#pragma unroll 4
        for (int i = 0; i < D / 128; i++) {
            const float4 v = __ldg((const float4 *) (w + 128 * i) + lane);
#pragma unroll
            for (int t = 0; t < TM; t++) if (t < T) acc[t] += dot4(v, ld4h(xs16 + t * XS + px(128 * i + 4 * lane)));
        }
        { int t; const float a = wsum_multi<T>(acc, lane, t); if (wsum_multi_writer<T>(lane, t)) P.logits[t * (NE + 1) + gw] = a; }
    }
    {
        // shared gate/up rows as a stream of 1088 B chunks (2 per row), the next 2 chunks in registers: staging a row
        // half by half with nothing in flight cost ~24 us for 2.2 MB
        const int u0 = gw <= NE ? gw + nwg : gw, NS = NE + 1 + 2 * FF;
        const int nt = u0 < NS ? 2 * ((NS - u0 + nwg - 1) / nwg) : 0;
        auto rowp = [&](int u) { const int r = u - NE - 1; return r < FF ? W.sg + (size_t) r * Q8_ROW_D : W.su + (size_t) (r - FF) * Q8_ROW_D; };
        auto ld = [&](int t_, int4 * bb) {
            const int4 * p = (const int4 *) (rowp(u0 + (t_ >> 1) * nwg) + (t_ & 1) * HALF);
            bb[0] = __ldg(p + lane); bb[1] = __ldg(p + 32 + lane); if (lane < 4) bb[2] = __ldg(p + 64 + lane);
        };
        int4 b0[3], b1[3];
        if (nt > 0) ld(0, b0);
        if (nt > 1) ld(1, b1);
        float acc[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) acc[t] = 0.f;
        for (int c = 0; c < nt; c++) {
            int4 * st = (int4 *) stage[warp];
            st[lane] = b0[0]; st[32 + lane] = b0[1]; if (lane < 4) st[64 + lane] = b0[2];
            __syncwarp();
            b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
            if (c + 2 < nt) ld(c + 2, b1);
            dot_q8h_T(stage[warp], lane, 32 * (c & 1) + lane, xs16, XS, T, acc);
            __syncwarp();
            if (c & 1) {
                const int r = u0 + (c >> 1) * nwg - NE - 1;
                { int t; const float a = wsum_multi<T>(acc, lane, t); if (wsum_multi_writer<T>(lane, t)) P.shgu[t * 2 * FF + r] = a; }
#pragma unroll
                for (int t = 0; t < TM; t++) acc[t] = 0.f;
            }
        }
    }
    tsync();

    // ---- P2 prologue: top-8 per token (warp t), shared-gate sigmoid, union of experts ----
    if (warp < T) {
        const int t = warp;
        float v[8];
        for (int i = 0; i < 8; i++) v[i] = __ldcg(P.logits + t * (NE + 1) + lane + 32 * i);
        float top0 = 0.f;
        for (int k = 0; k < NU; k++) {
            float bv = -INFINITY; int bi = 0x7fffffff;
            for (int i = 0; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffff, bv, o);
                const int oi = __shfl_xor_sync(0xffffffff, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (k == 0) top0 = bv;
            if (lane == 0) { sel[t][k] = bi; selw[t][k] = __expf(bv - top0); }
#pragma unroll
            for (int i = 0; i < 8; i++) if (bi == lane + 32 * i) v[i] = -INFINITY; // static index: v stays in registers
        }
        __syncwarp();
        if (lane == 0) {
            float s = 0.f;
            for (int k = 0; k < NU; k++) s += selw[t][k];
            for (int k = 0; k < NU; k++) selw[t][k] /= s;
            sgv[t] = 1.f / (1.f + __expf(-__ldcg(P.logits + t * (NE + 1) + NE))); // shared-expert gate
        }
    }
    __syncthreads();
    unsigned um = 0, ub = 0;
    if (warp < NE / 32) {
        // token mask of expert threadIdx.x: compare against the T x 8 selections (no bitmap, no atomics)
        for (int t = 0; t < T; t++)
#pragma unroll
            for (int k = 0; k < NU; k++) um |= (sel[t][k] == (int) threadIdx.x) ? 1u << t : 0u;
        ub = __ballot_sync(0xffffffff, um != 0);
        if (lane == 0) wcnt[warp] = __popc(ub);
    }
    __syncthreads();
    if (warp < NE / 32) {
        int off = 0;
        for (int w = 0; w < warp; w++) off += wcnt[w];
        if (um) { const int pos = off + __popc(ub & ((1u << lane) - 1)); ulist[pos] = threadIdx.x; umaskl[pos] = um; upos[threadIdx.x] = pos; }
        if (threadIdx.x == NE - 1) { int s = 0; for (int w = 0; w < NE / 32; w++) s += wcnt[w]; nU = s; }
    }
    __syncthreads();
    if (threadIdx.x < T * NU) { const int t = threadIdx.x / NU, k = threadIdx.x % NU; kof[upos[sel[t][k]]][t] = k; } // slot of (u, t)
    __syncthreads();
    const int U = nU;

    // ---- P2: expert gate/up rows of the union: rows streamed with coalesced 16 B loads, next 2 rows in registers ----
    if constexpr (!GU5) {
        const int N2 = U * 2 * FF;
        auto q4row = [&](int v) {
            const int u = v / (2 * FF), j = v % (2 * FF);
            return (j < FF ? W.gate : W.up) + ((size_t) ulist[u] * FF + (j % FF)) * Q4K_ROW;
        };
        int4 b0[3], b1[3];
        auto ld = [&](int v, int4 * bb) {
            const int4 * p = (const int4 *) q4row(v);
            bb[0] = __ldg(p + lane); bb[1] = __ldg(p + 32 + lane); if (lane < 8) bb[2] = __ldg(p + 64 + lane);
        };
        int v = gw;
        if (v < N2) ld(v, b0);
        if (v + nwg < N2) ld(v + nwg, b1);
        for (; v < N2; v += nwg) {
            int4 * st = (int4 *) stage[warp];
            st[lane] = b0[0]; st[32 + lane] = b0[1]; if (lane < 8) st[64 + lane] = b0[2];
            __syncwarp();
            b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
            if (v + 2 * nwg < N2) ld(v + 2 * nwg, b1);
            const uint8_t * sb = stage[warp] + (lane >> 2) * 144;
            const q4_ld cur = {*(const int4 *) sb, *(const int4 *) (sb + 16 + 32 * (lane & 3)), *(const int4 *) (sb + 32 + 32 * (lane & 3))};
            __syncwarp();
            const int u = v / (2 * FF), j = v % (2 * FF);
            w64 w;
            prep_q4k(cur, lane & 3, w);
            const int base = (lane >> 2) * 256 + 64 * (lane & 3), j0 = base >> 5;
            for (unsigned m = umaskl[u]; m; m &= m - 1) { // warp-uniform loop over the tokens of this expert
                const int t = __ffs(m) - 1;
                const float a = wsum(dot1(w, xs16 + t * XS, base, xsum[t * 64 + j0], xsum[t * 64 + j0 + 1]));
                if (lane == 0) P.egu[((size_t) u * TM + t) * 2 * FF + j] = a;
            }
        }
    } else {
        // q5_K rows (1408 B) do not fit the staging buffer: lane (superblock, quarter) loads its 64 weights directly,
        // the next row's loads in flight during this row's math
        const int N2 = U * 2 * FF;
        const int sbk = lane >> 2, q = lane & 3;
        auto q5row = [&](int v) {
            const int u = v / (2 * FF), j = v % (2 * FF);
            return load_q5k((j < FF ? W.gate : W.up) + ((size_t) ulist[u] * FF + (j % FF)) * Q5K_ROW_D + sbk * 176, q);
        };
        int v = gw;
        q5_ld Lc;
        if (v < N2) Lc = q5row(v);
        for (; v < N2; v += nwg) {
            q5_ld Ln;
            if (v + nwg < N2) Ln = q5row(v + nwg);
            const int u = v / (2 * FF), j = v % (2 * FF);
            w64 w;
            prep_q5k(Lc, q, w);
            Lc = Ln;
            const int base = sbk * 256 + 64 * q, j0 = base >> 5;
            for (unsigned m = umaskl[u]; m; m &= m - 1) {
                const int t = __ffs(m) - 1;
                const float a = wsum(dot1(w, xs16 + t * XS, base, xsum[t * 64 + j0], xsum[t * 64 + j0 + 1]));
                if (lane == 0) P.egu[((size_t) u * TM + t) * 2 * FF + j] = a;
            }
        }
    }
    tsync();

    // ---- P3: expert down rows in contiguous per-block ranges (<= 2 experts per block), shared down rows ----
    {
        const int N3 = U * D;
        // block ranges split by cost, not rows: a row of union expert u costs 1 + (tokens routed to u) dot products.
        // Equal-row ranges left a 40 us arrival spread at T = 6. A block's share (total / grid) is always below the cheapest
        // expert's 2 * D units (U + 8 T < 112), so a range spans at most 2 experts. Ranges are aligned to 4 rows: a warp's
        // group of 4 rows never spans two experts, so its token mask is uniform.
        long long C = 0;
        for (int u = 0; u < U; u++) C += (long long) D * (P3_ROW_COST + 2 * __popc(umaskl[u]));
        auto row_at = [&](long long c) {
            long long acc = 0;
            for (int u = 0; u < U; u++) {
                const int w = P3_ROW_COST + 2 * __popc(umaskl[u]);
                if (c < acc + (long long) D * w) return (u * D + (int) ((c - acc) / w)) & ~3;
                acc += (long long) D * w;
            }
            return U * D;
        };
        const int r0 = row_at(C * blockIdx.x / gridDim.x);
        const int r1 = blockIdx.x + 1 == gridDim.x ? N3 : row_at(C * (blockIdx.x + 1) / gridDim.x);
        const int ulo = r0 / D, uhi = r1 > r0 ? (r1 - 1) / D : ulo;
        __half * act16 = regA;                      // [2][TM][AS]
        __half * ash16 = regA + 2 * TM * AS;        // [TM][AS]
        // swiglu into fp16 (pre-permuted): warps 0..11 = (expert slot, token) pairs, a lane owns 16 contiguous elements
        // (two lanes per 32-element sub-block); warps 12..15 = shared expert, tokens w-12 and w-8. Loads issued up front.
        if (warp < 2 * TM) {
            const int s_ = warp, uu = ulo + s_ / TM, t = s_ % TM;
            if (uu <= uhi && uu < U && (umaskl[uu] & (1 << t))) {
                const float * gu = P.egu + ((size_t) uu * TM + t) * 2 * FF + 16 * lane;
                float4 g4[4], u4[4];
#pragma unroll
                for (int i = 0; i < 4; i++) { g4[i] = __ldcg((const float4 *) gu + i); u4[i] = __ldcg((const float4 *) (gu + FF) + i); }
                float sum = 0.f;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float g[4] = {g4[i].x, g4[i].y, g4[i].z, g4[i].w}, u_[4] = {u4[i].x, u4[i].y, u4[i].z, u4[i].w};
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        const __half h = __float2half(silu(g[c]) * u_[c]);
                        act16[s_ * AS + pp(16 * lane + 4 * i + c)] = h;
                        sum += __half2float(h);
                    }
                }
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                if ((lane & 1) == 0) asum[s_ * 16 + (lane >> 1)] = sum;
            }
        } else {
            for (int t = warp - 2 * TM; t < T; t += NW - 2 * TM) {
                const float * gu = P.shgu + t * 2 * FF + 16 * lane;
                float4 g4[4], u4[4];
#pragma unroll
                for (int i = 0; i < 4; i++) { g4[i] = __ldcg((const float4 *) gu + i); u4[i] = __ldcg((const float4 *) (gu + FF) + i); }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float g[4] = {g4[i].x, g4[i].y, g4[i].z, g4[i].w}, u_[4] = {u4[i].x, u4[i].y, u4[i].z, u4[i].w};
#pragma unroll
                    for (int c = 0; c < 4; c++) ash16[t * AS + pp(16 * lane + 4 * i + c)] = __float2half(silu(g[c]) * u_[c]);
                }
            }
        }
        __syncthreads();
        // groups of 4 rows per warp: lane = row in group * 8 + superblock * 4 + chunk
        const int sb = (lane >> 2) & 1, q = lane & 3, ri = lane >> 3;
        if constexpr (!DN6) {
            auto q5at = [&](int g) { return load_q5k(W.down + ((size_t) ulist[g / D] * D + g % D + ri) * Q5K_ROW + sb * 176, q); };
            int g0 = r0 + 4 * warp;
            q5_ld Lc;
            if (g0 < r1) Lc = q5at(g0);
            for (; g0 < r1; g0 += 4 * NW) {
                q5_ld Ln;
                if (g0 + 4 * NW < r1) Ln = q5at(g0 + 4 * NW); // next group's loads in flight during this group's math
                const int u = g0 / D, r = g0 % D + ri;
                w64 w;
                prep_q5k(Lc, q, w);
                Lc = Ln;
                const int base = sb * 256 + 64 * q, j0 = base >> 5;
                const __half * a16 = act16 + (u - ulo) * TM * AS;
                const float * as = asum + (u - ulo) * TM * 16;
                for (unsigned m = umaskl[u]; m; m &= m - 1) {
                    const int t = __ffs(m) - 1;
                    float a = dot1(w, a16 + t * AS, base, as[t * 16 + j0], as[t * 16 + j0 + 1]);
                    a += __shfl_xor_sync(0xffffffff, a, 4); a += __shfl_xor_sync(0xffffffff, a, 2); a += __shfl_xor_sync(0xffffffff, a, 1);
                    if ((lane & 7) == 0) {
                        const int k = kof[u][t];
                        P.ypart[((size_t) t * NU + k) * D + r] = selw[t][k] * a;
                    }
                }
            }
        } else {
            auto q6b = [&](int g) { return W.down + ((size_t) ulist[g / D] * D + g % D + ri) * Q6K_ROW + sb * 210; };
            for (int g0 = r0 + 4 * warp; g0 < r1; g0 += 4 * NW) {
                const uint8_t * bq = q6b(g0);
                const q6_ld L = load_q6k(bq, q);
                const int u = g0 / D, r = g0 % D + ri;
                w66 w;
                prep_q6k(L, bq, q, w);
                const int base = sb * 256 + 64 * q;
                const __half * a16 = act16 + (u - ulo) * TM * AS;
                for (unsigned m = umaskl[u]; m; m &= m - 1) {
                    const int t = __ffs(m) - 1;
                    float a = dot6(w, a16 + t * AS, base);
                    a += __shfl_xor_sync(0xffffffff, a, 4); a += __shfl_xor_sync(0xffffffff, a, 2); a += __shfl_xor_sync(0xffffffff, a, 1);
                    if ((lane & 7) == 0) {
                        const int k = kof[u][t];
                        P.ypart[((size_t) t * NU + k) * D + r] = selw[t][k] * a;
                    }
                }
            }
        }
        // shared down: pairs of q8_0 rows (K = 512) for all tokens
        for (int u = gw; u < D / 2; u += nwg) {
            stage_row(stage[warp], W.sd + (size_t) 2 * u * Q8_ROW_F, 2 * Q8_ROW_F, lane);
            const int sub = lane >> 4, blk = lane & 15;
            float acc[TM];
#pragma unroll
            for (int t = 0; t < TM; t++) acc[t] = 0.f;
            dot_q8h_T(stage[warp] + sub * Q8_ROW_F, blk, blk, ash16, AS, T, acc);
            __syncwarp();
#pragma unroll
            for (int t = 0; t < TM; t++) {
                float a = acc[t];
                for (int o = 8; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
                if (t < T && blk == 0) P.shout[t * D + 2 * u + sub] = a;
            }
        }
    }
    tsync();

    // ---- P4: combine ----
    for (int idx = blockIdx.x * NT + threadIdx.x; idx < T * D; idx += gridDim.x * NT) {
        const int t = idx / D, r = idx % D;
        float y = 0.f;
#pragma unroll
        for (int k = 0; k < NU; k++) y += __ldcg(P.ypart + ((size_t) t * NU + k) * D + r);
        P.x_out[idx] = P.x_in[idx] + (y + sgv[t] * __ldcg(P.shout + idx));
    }
    __syncthreads();
}

} // namespace moe

// ================= gated delta net half =================
namespace gdn {
using namespace mt;

constexpr int D = 2048;
constexpr int HK = 16, HV = 32, SD = 128, QKV = 2 * HK * SD + HV * SD, VD = HV * SD;
constexpr int Q8_ROW_D = D / 32 * 34, Q8_ROW_V = VD / 32 * 34, HALF = 1088;
constexpr int XS = D + D / 8;                          // padded fp16 row, px8 layout (also one K half of ssm_out's input)

struct Layer {
    const float * norm; const uint8_t * qkv; const uint8_t * z; const float * alpha; const float * beta;
    const float * dt; const float * a; const float * conv; const float * snorm; const uint8_t * out;
};
struct Params {
    Layer L;
    const float * x_in; float * x_out;
    float eps_norm, eps_l2, scale_l2, eps_gn;
    int KS;                                 // snapshot slots (n_rs_seq + 1)
    const float * cs_base; const int32_t * cs_ids; int64_t cs_row; // conv state [QKV][3] read from row cs_ids[0]
    const float * ss_base; const int32_t * ss_ids; int64_t ss_row; // recurrent state [HV][SD][SD], row ss_ids[0]
    float * cs_snap; int64_t cs_slot;       // snapshot slot s at cs_snap + s * cs_slot
    float * ss_snap; int64_t ss_slot;
    float * qkvc; float * zv; float * gb; float * o; float * y;
};

template <int T>
__global__ void __launch_bounds__(NT, 1) gdn_t_kernel(const Params P) {
    __shared__ __align__(16) __half xs16[TM * XS];     // G0-G1: normed x; G3: gated-normed half of o
    __shared__ __align__(16) uint8_t stage[NW][HALF];
    const Layer & W = P.L;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;
    const float * cs_in = P.cs_base + (int64_t) P.cs_ids[0] * P.cs_row;
    const float * ss_in = P.ss_base + (int64_t) P.ss_ids[0] * P.ss_row;

    norm_T<D, XS>(P.x_in, W.norm, P.eps_norm, T, xs16, nullptr);

    // ---- G1: alpha / beta rows (f32), then qkv + z rows (q8_0 stream) ----
    constexpr int NAB = 2 * HV, N1 = NAB + QKV + VD;
    if (gw < NAB) {
        const int h = gw % HV;
        const float * w = (gw < HV ? W.alpha : W.beta) + (size_t) h * D;
        float acc[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) acc[t] = 0.f;
#pragma unroll 4
        for (int i = 0; i < D / 128; i++) {
            const float4 v = __ldg((const float4 *) (w + 128 * i) + lane);
#pragma unroll
            for (int t = 0; t < TM; t++) if (t < T) acc[t] += dot4(v, ld4h(xs16 + t * XS + px8(128 * i + 4 * lane)));
        }
        int t;
        const float a = wsum_multi<T>(acc, lane, t);
        if (wsum_multi_writer<T>(lane, t)) {
            if (gw < HV) { const float xb = a + __ldg(W.dt + h); P.gb[(t * 2 + 0) * HV + h] = (xb > 20.f ? xb : logf(1.f + expf(xb))) * __ldg(W.a + h); }
            else P.gb[(t * 2 + 1) * HV + h] = 1.f / (1.f + expf(-a));
        }
    }
    {
        const int u0 = gw < NAB ? gw + nwg : gw;
        const int nt = u0 < N1 ? 2 * ((N1 - u0 + nwg - 1) / nwg) : 0;
        auto rowp = [&](int u) { const int r = u - NAB; return r < QKV ? W.qkv + (size_t) r * Q8_ROW_D : W.z + (size_t) (r - QKV) * Q8_ROW_D; };
        auto ld = [&](int c, int4 * bb) {
            const int4 * p = (const int4 *) (rowp(u0 + (c >> 1) * nwg) + (c & 1) * HALF);
            bb[0] = __ldg(p + lane); bb[1] = __ldg(p + 32 + lane); if (lane < 4) bb[2] = __ldg(p + 64 + lane);
        };
        int4 b0[3], b1[3];
        if (nt > 0) ld(0, b0);
        if (nt > 1) ld(1, b1);
        float acc[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) acc[t] = 0.f;
        float cw[4] = {0, 0, 0, 0}, cs[3] = {0, 0, 0};
        for (int c = 0; c < nt; c++) {
            const int r = u0 + (c >> 1) * nwg - NAB;
            if ((c & 1) == 0 && r < QKV) { // epilogue inputs issued at row start (same address in all lanes: one load)
                const float4 w4 = __ldg((const float4 *) (W.conv + 4 * r));
                cw[0] = w4.x; cw[1] = w4.y; cw[2] = w4.z; cw[3] = w4.w;
                cs[0] = cs_in[3 * r]; cs[1] = cs_in[3 * r + 1]; cs[2] = cs_in[3 * r + 2];
            }
            int4 * st = (int4 *) stage[warp];
            st[lane] = b0[0]; st[32 + lane] = b0[1]; if (lane < 4) st[64 + lane] = b0[2];
            __syncwarp();
            b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
            if (c + 2 < nt) ld(c + 2, b1);
            dot_q8h<T>(stage[warp], lane, 32 * (c & 1) + lane, xs16, XS, acc);
            __syncwarp();
            if (c & 1) {
                int tk;
                const float v = wsum_multi<T>(acc, lane, tk);
#pragma unroll
                for (int t = 0; t < TM; t++) acc[t] = 0.f;
                if (r < QKV) {
                    // conv window in = [s0 s1 s2 a0 .. aT-1] spread over lanes (lane q holds in[q]), then
                    // lane t < T computes token t's conv output and lanes 0..3*KS-1 write one snapshot value each
                    float my = 0.f;
#pragma unroll
                    for (int q = 0; q < 3; q++) if (lane == q) my = cs[q];
                    const float at = __shfl_sync(0xffffffff, v, wsum_multi_lane<T>(min(max(lane - 3, 0), T - 1)));
                    if (lane >= 3 && lane < 3 + T) my = at;
                    const float i0 = __shfl_sync(0xffffffff, my, lane), i1 = __shfl_sync(0xffffffff, my, lane + 1);
                    const float i2 = __shfl_sync(0xffffffff, my, lane + 2), i3 = __shfl_sync(0xffffffff, my, lane + 3);
                    if (lane < T) P.qkvc[(size_t) lane * QKV + r] = silu(cw[0] * i0 + cw[1] * i1 + cw[2] * i2 + cw[3] * i3);
                    const int slot = lane / 3, m = lane % 3;              // slot = KS - j, window start max(0, T - slot)
                    const float sv = __shfl_sync(0xffffffff, my, max(0, T - slot) + m);
                    if (lane < 3 * P.KS) P.cs_snap[slot * P.cs_slot + 3 * r + m] = sv;
                } else if (wsum_multi_writer<T>(lane, tk)) {
                    P.zv[(size_t) tk * VD + r - QKV] = v;
                }
            }
        }
    }
    tsync();

    // ---- G2: recurrence over the T tokens per (v head, column); lane holds state rows i = lane + 32 r ----
    for (int u = gw; u < HV * SD; u += nwg) {
        const int h = u / SD, col = u % SD, kh = h % HK;
        const size_t off = (size_t) h * SD * SD + (size_t) col * SD;
        float s[4];
#pragma unroll
        for (int r = 0; r < 4; r++) s[r] = ss_in[off + 32 * r + lane];
        // all tokens' inputs issued up front (a load-use chain per token would pay T L2 round trips)
        float q[TM][4], k[TM][4], vv[TM], gg[TM], be[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < T) {
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    q[t][r] = __ldcg(P.qkvc + (size_t) t * QKV + kh * SD + 32 * r + lane);
                    k[t][r] = __ldcg(P.qkvc + (size_t) t * QKV + HK * SD + kh * SD + 32 * r + lane);
                }
                vv[t] = __ldcg(P.qkvc + (size_t) t * QKV + 2 * HK * SD + h * SD + col);
                gg[t] = __ldcg(P.gb + (t * 2 + 0) * HV + h);
                be[t] = __ldcg(P.gb + (t * 2 + 1) * HV + h);
            }
        }
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < T) {
                const float iq = rsqrtf(wsum(q[t][0] * q[t][0] + q[t][1] * q[t][1] + q[t][2] * q[t][2] + q[t][3] * q[t][3]) / SD + P.eps_l2) * P.scale_l2;
                const float ik = rsqrtf(wsum(k[t][0] * k[t][0] + k[t][1] * k[t][1] + k[t][2] * k[t][2] + k[t][3] * k[t][3]) / SD + P.eps_l2) * P.scale_l2;
                const float g = expf(gg[t]);
                float kv = 0.f;
#pragma unroll
                for (int r = 0; r < 4; r++) kv += s[r] * k[t][r] * ik;
                kv = wsum(kv);
                const float delta = (vv[t] - g * kv) * be[t];
                float at = 0.f;
#pragma unroll
                for (int r = 0; r < 4; r++) { s[r] = g * s[r] + k[t][r] * ik * delta; at += s[r] * q[t][r] * iq; }
                at = wsum(at);
                if (lane == 0) P.o[(size_t) t * VD + h * SD + col] = at * rsqrtf((float) SD);
                const int slot = T - 1 - t;
                if (slot < P.KS) {
#pragma unroll
                    for (int r = 0; r < 4; r++) P.ss_snap[slot * P.ss_slot + off + 32 * r + lane] = s[r];
                }
            }
        }
    }
    tsync();

    // ---- G3: blocks split into two K halves; gated norm of the half's 16 heads per token, then ssm_out rows ----
    {
        const int half = blockIdx.x & 1, nbh = gridDim.x >> 1, bh = blockIdx.x >> 1;
        __half * on16 = xs16; // [TM][XS], element e of the half = head (16 * half + e / 128), lane i = e % 128
        for (int p = warp; p < T * 16; p += NW) {
            const int t = p / 16, h = 16 * half + p % 16;
            float v[4], z[4], ssq = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) {
                v[r] = __ldcg(P.o + (size_t) t * VD + h * SD + 32 * r + lane);
                z[r] = __ldcg(P.zv + (size_t) t * VD + h * SD + 32 * r + lane);
                ssq += v[r] * v[r];
            }
            const float inv = rsqrtf(wsum(ssq) / SD + P.eps_gn);
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int i = 32 * r + lane;
                on16[t * XS + pp8((p % 16) * SD + i)] = __float2half(v[r] * inv * __ldg(W.snorm + i) * silu(z[r]));
            }
        }
        __syncthreads();
        const int gwh = warp * nbh + bh, nwh = NW * nbh;
        const int nt = gwh < D ? 2 * ((D - gwh + nwh - 1) / nwh) : 0;
        auto ld = [&](int c, int4 * bb) {
            const int4 * p = (const int4 *) (W.out + (size_t) (gwh + (c >> 1) * nwh) * Q8_ROW_V + half * 2 * HALF + (c & 1) * HALF);
            bb[0] = __ldg(p + lane); bb[1] = __ldg(p + 32 + lane); if (lane < 4) bb[2] = __ldg(p + 64 + lane);
        };
        int4 b0[3], b1[3];
        if (nt > 0) ld(0, b0);
        if (nt > 1) ld(1, b1);
        float acc[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) acc[t] = 0.f;
        for (int c = 0; c < nt; c++) {
            int4 * st = (int4 *) stage[warp];
            st[lane] = b0[0]; st[32 + lane] = b0[1]; if (lane < 4) st[64 + lane] = b0[2];
            __syncwarp();
            b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
            if (c + 2 < nt) ld(c + 2, b1);
            dot_q8h<T>(stage[warp], lane, 32 * (c & 1) + lane, on16, XS, acc);
            __syncwarp();
            if (c & 1) {
                const int r = gwh + (c >> 1) * nwh;
                { int t; const float a = wsum_multi<T>(acc, lane, t); if (wsum_multi_writer<T>(lane, t)) P.y[((size_t) half * TM + t) * D + r] = a; }
#pragma unroll
                for (int t = 0; t < TM; t++) acc[t] = 0.f;
            }
        }
    }
    tsync();
    // ---- G4: combine ----
    for (int i = blockIdx.x * NT + threadIdx.x; i < T * D; i += gridDim.x * NT) {
        const int t = i / D, r = i % D;
        P.x_out[i] = P.x_in[i] + (__ldcg(P.y + (size_t) t * D + r) + __ldcg(P.y + ((size_t) TM + t) * D + r));
    }
}

} // namespace gdn

// ================= dense q8_0 matvec, 2..6 columns (K = 2048) =================
// For the MTP verify: the output layer (248k rows) and the attention projections. Persistent grid of one block per SM;
// each block keeps the T columns of x in shared memory as fp16 scaled by a power of 2 (max |x| in [16, 32), as the
// single-column mmvq-p60 path does), each warp streams whole rows in 1088 B chunks with the next two in registers.
namespace q8t {
using namespace mt;

constexpr int K = 2048, XS = K + K / 8, HALF = 1088; // px8 layout

template <int T>
__global__ void __launch_bounds__(NT, 1) q8_0_t_kernel(const uint8_t * __restrict__ W, const int64_t nb01, const int nrows,
        const float * __restrict__ x, const int64_t s11, float * __restrict__ dst, const int64_t s1) {
    __shared__ __align__(16) __half xs16[TM * XS];
    __shared__ __align__(16) uint8_t stage[NW][HALF];
    __shared__ float inv[TM];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp < T) {
        const int t = warp, k0 = 64 * lane;
        float4 xv[16];
#pragma unroll
        for (int i = 0; i < 16; i++) xv[i] = __ldg((const float4 *) (x + t * s11 + k0 + 4 * i));
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) m = fmaxf(m, fmaxf(fmaxf(fabsf(xv[i].x), fabsf(xv[i].y)), fmaxf(fabsf(xv[i].z), fabsf(xv[i].w))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        int e = 0;
        frexpf(m, &e);
        const float sc = m > 0.f ? ldexpf(1.f, 5 - e) : 1.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float v[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
            for (int c = 0; c < 4; c++) xs16[t * XS + pp8(k0 + 4 * i + c)] = __float2half(v[c] * sc);
        }
        if (lane == 0) inv[t] = 1.f / sc;
    }
    __syncthreads();
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;
    const int nt = gw < nrows ? 2 * ((nrows - gw + nwg - 1) / nwg) : 0;
    auto ld = [&](int c, int4 * bb) {
        const int4 * p = (const int4 *) (W + (int64_t) (gw + (c >> 1) * nwg) * nb01 + (c & 1) * HALF);
        bb[0] = __ldg(p + lane); bb[1] = __ldg(p + 32 + lane); if (lane < 4) bb[2] = __ldg(p + 64 + lane);
    };
    int4 b0[3], b1[3];
    if (nt > 0) ld(0, b0);
    if (nt > 1) ld(1, b1);
    float acc[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) acc[t] = 0.f;
    for (int c = 0; c < nt; c++) {
        int4 * st = (int4 *) stage[warp];
        st[lane] = b0[0]; st[32 + lane] = b0[1]; if (lane < 4) st[64 + lane] = b0[2];
        __syncwarp();
        b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
        if (c + 2 < nt) ld(c + 2, b1);
        dot_q8h<T>(stage[warp], lane, 32 * (c & 1) + lane, xs16, XS, acc);
        __syncwarp();
        if (c & 1) {
            const int r = gw + (c >> 1) * nwg;
            int t;
            const float a = wsum_multi<T>(acc, lane, t);
#pragma unroll
            for (int k = 0; k < TM; k++) acc[k] = 0.f;
            if (wsum_multi_writer<T>(lane, t)) dst[t * s1 + r] = a * inv[t];
        }
    }
}

} // namespace q8t



template <typename KP>
void mega_launch(ggml_backend_cuda_context & ctx, const void * kernel, KP & kp) {
    const int nblk = ggml_cuda_info().devices[ctx.device].nsm;
    void * args[] = { &kp };
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(nblk), dim3(mt::NT), args, 0, ctx.stream()));
}

} // namespace

void ggml_cuda_p60_mega_moe_t(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args, int n_tokens) {
    using namespace moe;
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= TM);
    const size_t n_logits = (TM * (NE + 1) + 3) & ~3, // float4 alignment of what follows
                  n_shgu = TM * 2 * FF, n_egu = (size_t) MAXU * TM * 2 * FF, n_shout = TM * D;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_logits + n_shgu + n_egu + n_shout + (size_t) TM * NU * D);
    Params kp = {};
    kp.L = { args.norm, args.router, args.sgate, (const uint8_t *) args.gate, (const uint8_t *) args.up, (const uint8_t *) args.down,
             (const uint8_t *) args.sg, (const uint8_t *) args.su, (const uint8_t *) args.sd };
    kp.x_in   = args.x_in;
    kp.x_out  = args.x_out;
    kp.eps    = args.eps;
    kp.logits = scratch.get();
    kp.shgu   = kp.logits + n_logits;
    kp.egu    = kp.shgu + n_shgu;
    kp.shout  = kp.egu + n_egu;
    kp.ypart  = kp.shout + n_shout;
#define P60_MOE_T_KERNELS(GU5, DN6) { (const void *) moe_t_kernel<1, GU5, DN6>, (const void *) moe_t_kernel<2, GU5, DN6>, \
        (const void *) moe_t_kernel<3, GU5, DN6>, (const void *) moe_t_kernel<4, GU5, DN6>, (const void *) moe_t_kernel<5, GU5, DN6>, \
        (const void *) moe_t_kernel<6, GU5, DN6> }
    static const void * const kern[3][TM] = { P60_MOE_T_KERNELS(false, false), P60_MOE_T_KERNELS(false, true), P60_MOE_T_KERNELS(true, true) };
#undef P60_MOE_T_KERNELS
    const bool gu5 = args.gate_type == GGML_TYPE_Q5_K, dn6 = args.down_type == GGML_TYPE_Q6_K;
    GGML_ASSERT((args.gate_type == GGML_TYPE_Q4_K || gu5) && (args.down_type == GGML_TYPE_Q5_K || dn6) && (!gu5 || dn6));
    mega_launch(ctx, kern[gu5 ? 2 : dn6 ? 1 : 0][n_tokens - 1], kp);
    // GGML_CUDA_P60_MEGAT_DUMP=layer (99 = all): token 0's l_out of that layer (debug), file per token count
    static const int dump_il = getenv("GGML_CUDA_P60_MEGAT_DUMP") ? atoi(getenv("GGML_CUDA_P60_MEGAT_DUMP")) : -1;
    if (args.il == dump_il || dump_il == 99) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        std::vector<float> h(D);
        CUDA_CHECK(cudaMemcpy(h.data(), args.x_out, D*sizeof(float), cudaMemcpyDeviceToHost));
        char fn[64]; snprintf(fn, sizeof(fn), "megat_moe_%d_T%d.bin", args.il, n_tokens);
        FILE * f = fopen(fn, "wb"); fwrite(h.data(), sizeof(float), D, f); fclose(f);
    }
}

void ggml_cuda_p60_mega_gdn_t(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_gdn_args & args, int n_tokens, int n_snap,
        int64_t cs_slot, int64_t ss_slot) {
    using namespace gdn;
    GGML_ASSERT(n_tokens >= 1 && n_tokens <= TM && n_snap >= 1 && n_snap <= TM);
    const size_t n_qkvc = (size_t) TM * QKV, n_zv = (size_t) TM * VD, n_gb = TM * 2 * HV, n_o = (size_t) TM * VD;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_qkvc + n_zv + n_gb + n_o + 2 * TM * D);
    Params kp = {};
    kp.L = { args.attn_norm, (const uint8_t *) args.qkv, (const uint8_t *) args.z, args.alpha, args.beta, args.dt, args.a, args.conv,
             args.snorm, (const uint8_t *) args.out };
    kp.x_in     = args.x_in;
    kp.x_out    = args.x_out;
    kp.eps_norm = args.eps_norm;
    kp.eps_l2   = args.eps_l2;
    kp.scale_l2 = args.scale_l2;
    kp.eps_gn   = args.eps_gn;
    kp.KS       = n_snap;
    kp.cs_base  = args.cs_base; kp.cs_ids = args.cs_ids; kp.cs_row = args.cs_row;
    kp.ss_base  = args.ss_base; kp.ss_ids = args.ss_ids; kp.ss_row = args.ss_row;
    kp.cs_snap  = args.cs_out;  kp.cs_slot = cs_slot;
    kp.ss_snap  = args.ss_out;  kp.ss_slot = ss_slot;
    kp.qkvc = scratch.get();
    kp.zv   = kp.qkvc + n_qkvc;
    kp.gb   = kp.zv + n_zv;
    kp.o    = kp.gb + n_gb;
    kp.y    = kp.o + n_o;
    static const void * const kern[TM] = { (const void *) gdn_t_kernel<1>, (const void *) gdn_t_kernel<2>, (const void *) gdn_t_kernel<3>,
                                           (const void *) gdn_t_kernel<4>, (const void *) gdn_t_kernel<5>, (const void *) gdn_t_kernel<6> };
    mega_launch(ctx, kern[n_tokens - 1], kp);
    // GGML_CUDA_P60_MEGAT_DUMP=layer: token 0's intermediates of that layer (debug), file per token count
    static const int dump_il = getenv("GGML_CUDA_P60_MEGAT_DUMP") ? atoi(getenv("GGML_CUDA_P60_MEGAT_DUMP")) : -1;
    if (args.il == dump_il) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        char fn[64]; snprintf(fn, sizeof(fn), "megat_gdn_%d_T%d.bin", args.il, n_tokens);
        FILE * f = fopen(fn, "wb");
        std::vector<float> h;
        auto put = [&](const char * name, const float * src, int n) {
            h.resize(n);
            CUDA_CHECK(cudaMemcpy(h.data(), src, n*sizeof(float), cudaMemcpyDeviceToHost));
            fprintf(f, "%s\t%d\n", name, n);
            fwrite(h.data(), sizeof(float), n, f);
        };
        put("qkvc", kp.qkvc, QKV); put("zv", kp.zv, VD); put("gb", kp.gb, 2 * HV); put("o", kp.o, VD);
        put("y0", kp.y, D); put("y1", kp.y + (size_t) TM * D, D); put("x_out", args.x_out, D);
        fclose(f);
    }
}

bool ggml_cuda_p60_mul_mat_q8_0_t(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using namespace q8t;
    static const bool enabled = (getenv("GGML_CUDA_P60_MEGA") == nullptr || atoi(getenv("GGML_CUDA_P60_MEGA")) != 0) &&
        (getenv("GGML_CUDA_P60_Q8T") == nullptr || atoi(getenv("GGML_CUDA_P60_Q8T")) != 0);
    const int64_t T = src1->ne[1];
    if (!enabled || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src0->ne[0] != K || T < (ggml_cuda_p60_invar() ? 1 : 2) || T > TM || dst->ne[1] != T || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
            ((uintptr_t) src1->data) % 16 != 0 || src0->nb[1] % 16 != 0 || ((uintptr_t) src0->data) % 16 != 0 ||
            dst->nb[0] != sizeof(float) || src0->ne[1] > INT_MAX) {
        return false;
    }
    const int nblk = ggml_cuda_info().devices[ctx.device].nsm;
    static void (* const kern[TM])(const uint8_t *, int64_t, int, const float *, int64_t, float *, int64_t) = {
        q8_0_t_kernel<1>, q8_0_t_kernel<2>, q8_0_t_kernel<3>, q8_0_t_kernel<4>, q8_0_t_kernel<5>, q8_0_t_kernel<6> };
    kern[T - 1]<<<nblk, mt::NT, 0, ctx.stream()>>>((const uint8_t *) src0->data, src0->nb[1], (int) src0->ne[1],
        (const float *) src1->data, src1->nb[1] / sizeof(float), (float *) dst->data, dst->nb[1] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}
