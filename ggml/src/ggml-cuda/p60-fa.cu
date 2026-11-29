#include "p60-mega.cuh"
#include "p60-mt.cuh"

// Flash attention for 2..6 query tokens (MTP verify) on sm_60, head size 256, GQA 8, f16 K/V (Qwen3.5/3.6 attention
// layers). The stock tile kernel handles these with 4-token column blocks, so the K/V cache is read twice and every
// fp16 product is converted to fp32 on its own (quarter rate on sm_60): at 28k context 6 tokens cost ~5x one token.
// Here one block owns one KV head and a contiguous range of KV positions for all T x 8 query rows, so K/V are read
// once. Q.K and P.V are HFMA2 chains of 32 products flushed to fp32; softmax state and the output accumulators are
// fp32. A second kernel merges the per-range partial results.

namespace {
namespace fa {

constexpr int D = 256, G = 8, TILE = 32, NTH = G * 32, KS = D + 8; // KS: padded smem row (halves)
constexpr int TM = 6, MAXSPLIT = 64;

struct Params {
    const float * Q; int64_t q_t, q_h;          // floats: token, head strides
    const half  * K; int64_t k_p, k_h;          // halves: position, head strides
    const half  * V; int64_t v_p, v_h;
    const half  * mask; int64_t m_t;            // halves: token stride (row of positions)
    int L, chunk, nsplit;
    float scale;
    float * part;                               // [nsplit][kvh][T][G][D]
    float2 * ml;                                // [nsplit][kvh][T][G] (max, sum)
};

template <int T>
__global__ void __launch_bounds__(NTH, 1) fa_t_kernel(const Params P) {
    __shared__ __align__(16) half qs[T * G][D];
    __shared__ __align__(16) half kv[TILE][KS];
    __shared__ __align__(16) half ps[T * G][TILE];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5; // warp w = query head within the group
    const int split = blockIdx.x, kvh = blockIdx.y;
    const int p0 = split * P.chunk, p1 = min(P.L, p0 + P.chunk);

    for (int i = threadIdx.x; i < T * G * D / 2; i += NTH) {
        const int r = i / (D / 2), d = 2 * (i % (D / 2)), t = r / G, j = r % G;
        const float2 q = *(const float2 *) (P.Q + t * P.q_t + (kvh * G + j) * P.q_h + d);
        *(half2 *) &qs[r][d] = __floats2half2_rn(q.x, q.y);
    }
    const half * Kh = P.K + kvh * P.k_h;
    const half * Vh = P.V + kvh * P.v_h;

    float m[T], l[T], acc[T][8];
#pragma unroll
    for (int t = 0; t < T; t++) {
        m[t] = -INFINITY; l[t] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    }
    // tile loads: 32 rows x 32 uint4, thread i takes chunks i, i + 256, i + 512, i + 768
    auto ld_tile = [&](const half * base, int64_t stride, int p, uint4 * reg) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int idx = threadIdx.x + NTH * c, row = idx / 32, col = idx % 32;
            reg[c] = p + row < p1 ? __ldg((const uint4 *) (base + (int64_t) (p + row) * stride) + col) : make_uint4(0, 0, 0, 0);
        }
    };
    auto st_tile = [&](const uint4 * reg) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int idx = threadIdx.x + NTH * c, row = idx / 32, col = idx % 32;
            *(uint4 *) &kv[row][8 * col] = reg[c];
        }
    };
    uint4 kreg[4], vreg[4];
    if (p0 < p1) ld_tile(Kh, P.k_p, p0, kreg);
    for (int p = p0; p < p1; p += TILE) {
        __syncthreads(); // previous tile's P.V done with kv
        st_tile(kreg);
        ld_tile(Vh, P.v_p, p, vreg);
        __syncthreads();
        // ---- scores: lane = position, warp w: rows (t, w) ----
        float s[T];
        {
            float f[T];
            half2 a[T];
#pragma unroll
            for (int t = 0; t < T; t++) { f[t] = 0.f; a[t] = __float2half2_rn(0.f); }
#pragma unroll 4
            for (int d = 0; d < D; d += 8) {
                const uint4 k4 = *(const uint4 *) &kv[lane][d];
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const uint4 q4 = *(const uint4 *) &qs[t * G + w][d];
                    a[t] = __hfma2(*(const half2 *) &k4.x, *(const half2 *) &q4.x, a[t]);
                    a[t] = __hfma2(*(const half2 *) &k4.y, *(const half2 *) &q4.y, a[t]);
                    a[t] = __hfma2(*(const half2 *) &k4.z, *(const half2 *) &q4.z, a[t]);
                    a[t] = __hfma2(*(const half2 *) &k4.w, *(const half2 *) &q4.w, a[t]);
                }
                if ((d & 31) == 24) { // flush every 32 elements
#pragma unroll
                    for (int t = 0; t < T; t++) { const float2 v = __half22float2(a[t]); f[t] += v.x + v.y; a[t] = __float2half2_rn(0.f); }
                }
            }
            const int pos = p + lane;
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float mk = pos < p1 ? __half2float(P.mask[t * P.m_t + pos]) : -INFINITY;
                s[t] = f[t] * P.scale + mk;
            }
        }
        // ---- online softmax per row (state replicated in all lanes) ----
        float alpha[T];
#pragma unroll
        for (int t = 0; t < T; t++) {
            float mt = s[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, o));
            const float mn = fmaxf(m[t], mt);
            const float pr = mn == -INFINITY ? 0.f : __expf(s[t] - mn);
            alpha[t] = mn == -INFINITY ? 1.f : __expf(m[t] - mn);
            float sum = pr;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
            l[t] = l[t] * alpha[t] + sum;
            m[t] = mn;
            ps[t * G + w][lane] = __float2half(pr);
        }
        __syncthreads(); // K reads done, probabilities visible
        st_tile(vreg);
        if (p + TILE < p1) ld_tile(Kh, P.k_p, p + TILE, kreg);
        __syncthreads();
        // ---- P.V: lane owns d = 8 lane .. 8 lane + 7 ----
        {
            half2 a[T][4];
#pragma unroll
            for (int t = 0; t < T; t++)
#pragma unroll
                for (int i = 0; i < 4; i++) a[t][i] = __float2half2_rn(0.f);
#pragma unroll 8
            for (int j = 0; j < TILE; j++) {
                const uint4 v4 = *(const uint4 *) &kv[j][8 * lane];
#pragma unroll
                for (int t = 0; t < T; t++) {
                    const half2 pp = __half2half2(ps[t * G + w][j]);
                    a[t][0] = __hfma2(*(const half2 *) &v4.x, pp, a[t][0]);
                    a[t][1] = __hfma2(*(const half2 *) &v4.y, pp, a[t][1]);
                    a[t][2] = __hfma2(*(const half2 *) &v4.z, pp, a[t][2]);
                    a[t][3] = __hfma2(*(const half2 *) &v4.w, pp, a[t][3]);
                }
            }
#pragma unroll
            for (int t = 0; t < T; t++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 v = __half22float2(a[t][i]);
                    acc[t][2 * i]     = acc[t][2 * i]     * alpha[t] + v.x;
                    acc[t][2 * i + 1] = acc[t][2 * i + 1] * alpha[t] + v.y;
                }
        }
    }
    const int nkvh = gridDim.y;
#pragma unroll
    for (int t = 0; t < T; t++) {
        const int64_t row = (((int64_t) split * nkvh + kvh) * T + t) * G + w;
        float4 * o = (float4 *) (P.part + row * D + 8 * lane);
        o[0] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        o[1] = make_float4(acc[t][4], acc[t][5], acc[t][6], acc[t][7]);
        if (lane == 0) P.ml[row] = make_float2(m[t], l[t]);
    }
}

// one block per (token, query head): merge the ranges, normalize, write dst [D][heads][tokens]
__global__ void __launch_bounds__(D) fa_combine(const float * part, const float2 * ml, int nsplit, int nkvh, int T,
        float * dst, int64_t d_h, int64_t d_t) {
    const int t = blockIdx.x / (nkvh * G), h = blockIdx.x % (nkvh * G), kvh = h / G, j = h % G;
    __shared__ float wgt[MAXSPLIT];
    __shared__ float inv;
    if (threadIdx.x < 32) {
        float M = -INFINITY;
        for (int s = threadIdx.x; s < nsplit; s += 32) M = fmaxf(M, ml[(((int64_t) s * nkvh + kvh) * T + t) * G + j].x);
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
        float S = 0.f;
        for (int s = threadIdx.x; s < nsplit; s += 32) {
            const float2 v = ml[(((int64_t) s * nkvh + kvh) * T + t) * G + j];
            const float e = v.x == -INFINITY ? 0.f : __expf(v.x - M);
            wgt[s] = e;
            S += e * v.y;
        }
        for (int o = 16; o > 0; o >>= 1) S += __shfl_xor_sync(0xffffffff, S, o);
        if (threadIdx.x == 0) inv = S > 0.f ? 1.f / S : 0.f;
    }
    __syncthreads();
    float y = 0.f;
    for (int s = 0; s < nsplit; s++) y += wgt[s] * part[((((int64_t) s * nkvh + kvh) * T + t) * G + j) * D + threadIdx.x];
    dst[t * d_t + h * d_h + threadIdx.x] = y * inv;
}


// ---- prompt processing (T > 6): blocks of 4 query tokens x 8 heads = 32 rows of one KV head, KV in tiles of 32 keys.
// S = Q K^T: warp w owns rows 4w..4w+3, lane = key; Q k-pairs come as shared-memory broadcasts, K k-pairs one 32-bit
// load per lane; HFMA2 over 16 k-pairs, then fp32. Online softmax in fp32 per row (warp max / sum over the keys).
// O += P V: warp w owns the same 4 rows, lane owns 8 of the 256 output values; P and V as key pairs (half2), HFMA2
// over the 16 key pairs of the tile, then O = O * alpha + that in fp32. Key tiles masked for every row are skipped.
constexpr int PQ = 4, PR = PQ * G, PK = 32, PKP = PK / 2, DP = D / 2;

__global__ void __launch_bounds__(256, 1) fa_pf_kernel(const Params P, int T, float * dst, int64_t d_h, int64_t d_t) {
    __shared__ __align__(16) half2 QP[DP][PR];          // 16 KB
    __shared__ __align__(16) half2 KV[DP * PK];         // 16 KB: KP[DP][PK] for S, then VP[PKP][D]
    __shared__ __align__(16) half2 PP[PKP][PR];         // 2 KB
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x;
    const int t0 = blockIdx.x * PQ, kvh = blockIdx.y;
    half2 (*KP)[PK] = (half2 (*)[PK]) KV;
    half2 (*VP)[D]  = (half2 (*)[D]) KV;

    // Q rows: row = tq * G + j -> token t0 + tq, head kvh * G + j
    {
        const int row = tid >> 3, part = tid & 7, tq = row / G, j = row % G, t = t0 + tq;
        const float * src = P.Q + (int64_t) t * P.q_t + (int64_t) (kvh * G + j) * P.q_h + 32 * part;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float2 v = t < T ? *(const float2 *) (src + 2 * i) : make_float2(0.f, 0.f);
            QP[16 * part + i][row] = __floats2half2_rn(v.x, v.y);
        }
    }
    const half * Kh = P.K + kvh * P.k_h;
    const half * Vh = P.V + kvh * P.v_h;

    float m[4], l[4], o[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        m[i] = -INFINITY; l[i] = 0.f;
#pragma unroll
        for (int d = 0; d < 8; d++) o[i][d] = 0.f;
    }
    __syncthreads();

    // register prefetch: K of tile kk_tile during the previous tile's P V, V of a tile during its S
    uint4 kreg[4], vreg[4];
    int kreg_tile = -1;
    auto load_k = [&](int k0) {
        const uint4 * src = (const uint4 *) (Kh + (int64_t) (k0 + lane) * P.k_p + 32 * w);
#pragma unroll
        for (int c = 0; c < 4; c++) kreg[c] = k0 + lane < P.L ? __ldg(src + c) : make_uint4(0, 0, 0, 0);
        kreg_tile = k0;
    };
    auto load_v = [&](int k0) {
        const int kp = tid >> 4, dc = (tid & 15) * 16, ka = k0 + 2 * kp, kb = ka + 1;
        vreg[0] = vreg[1] = vreg[2] = vreg[3] = make_uint4(0, 0, 0, 0);
        if (ka < P.L) { const uint4 * pa = (const uint4 *) (Vh + (int64_t) ka * P.v_p + dc); vreg[0] = __ldg(pa); vreg[1] = __ldg(pa + 1); }
        if (kb < P.L) { const uint4 * pb = (const uint4 *) (Vh + (int64_t) kb * P.v_p + dc); vreg[2] = __ldg(pb); vreg[3] = __ldg(pb + 1); }
    };
    load_k(0);

    for (int k0 = 0; k0 < P.L; k0 += PK) {
        // mask of this lane's key for the warp's 4 rows; skip the tile if every row of the block masks every key
        const int key = k0 + lane;
        float mk[4];
        bool any = false;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int t = t0 + (4 * w + i) / G;
            mk[i] = (t < T && key < P.L) ? __half2float(P.mask[(int64_t) t * P.m_t + key]) : -INFINITY;
            any |= mk[i] != -INFINITY;
        }
        if (!__syncthreads_or(any)) {
            continue;
        }
        if (kreg_tile != k0) {
            load_k(k0);
        }
        {
            const half2 * kh = (const half2 *) kreg;
#pragma unroll
            for (int i = 0; i < 16; i++) KP[16 * w + i][lane] = kh[i];
        }
        load_v(k0); // in flight during S
        __syncthreads();
        // S for rows 4w..4w+3, key lane
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int c = 0; c < DP; c += 16) {
            half2 h[4][4]; // 4 independent chains per row (a single chain per row stalled on HFMA2 latency)
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int u = 0; u < 4; u++) h[i][u] = __float2half2_rn(0.f);
#pragma unroll
            for (int kp = c; kp < c + 16; kp++) {
                const uint4 q4 = *(const uint4 *) &QP[kp][4 * w];
                const half2 kk = KP[kp][lane];
                const int u = kp & 3;
                h[0][u] = __hfma2(*(const half2 *) &q4.x, kk, h[0][u]);
                h[1][u] = __hfma2(*(const half2 *) &q4.y, kk, h[1][u]);
                h[2][u] = __hfma2(*(const half2 *) &q4.z, kk, h[2][u]);
                h[3][u] = __hfma2(*(const half2 *) &q4.w, kk, h[3][u]);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __half22float2(__hadd2(__hadd2(h[i][0], h[i][1]), __hadd2(h[i][2], h[i][3])));
                sc[i] += f.x + f.y;
            }
        }
        // online softmax per row, P as key pairs
        float alpha[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float sv = sc[i] * P.scale + mk[i];
            float mx = sv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            const float mn = fmaxf(m[i], mx);
            const float p = mn == -INFINITY ? 0.f : __expf(sv - mn);
            alpha[i] = mn == -INFINITY ? 1.f : __expf(m[i] - mn);
            float sum = p;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
            l[i] = l[i] * alpha[i] + sum;
            m[i] = mn;
            const float pn = __shfl_down_sync(0xffffffff, p, 1);
            if ((lane & 1) == 0) PP[lane >> 1][4 * w + i] = __floats2half2_rn(p, pn);
        }
        __syncthreads(); // KP reads done
        {
            const int kp = tid >> 4, dc = (tid & 15) * 16;
            const half * ha0 = (const half *) &vreg[0], * ha1 = (const half *) &vreg[1], * hb0 = (const half *) &vreg[2], * hb1 = (const half *) &vreg[3];
            half2 out[16];
#pragma unroll
            for (int e = 0; e < 8; e++) { out[e] = __halves2half2(ha0[e], hb0[e]); out[8 + e] = __halves2half2(ha1[e], hb1[e]); }
#pragma unroll
            for (int e = 0; e < 16; e += 4) *(uint4 *) &VP[kp][dc + e] = *(const uint4 *) &out[e];
        }
        if (k0 + PK < P.L) {
            load_k(k0 + PK); // in flight during P V
        }
        __syncthreads();
        // O += P V for rows 4w..4w+3, d = 8 lane .. 8 lane + 7
        {
            half2 h[4][8];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int d = 0; d < 8; d++) h[i][d] = __float2half2_rn(0.f);
#pragma unroll 4
            for (int kp = 0; kp < PKP; kp++) {
                const uint4 p4 = *(const uint4 *) &PP[kp][4 * w];
                const uint4 v0 = *(const uint4 *) &VP[kp][8 * lane], v1 = *(const uint4 *) &VP[kp][8 * lane + 4];
                const half2 * ph = (const half2 *) &p4, * vh0 = (const half2 *) &v0, * vh1 = (const half2 *) &v1;
#pragma unroll
                for (int i = 0; i < 4; i++) {
#pragma unroll
                    for (int d = 0; d < 4; d++) {
                        h[i][d]     = __hfma2(ph[i], vh0[d], h[i][d]);
                        h[i][4 + d] = __hfma2(ph[i], vh1[d], h[i][4 + d]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int d = 0; d < 8; d++) { const float2 f = __half22float2(h[i][d]); o[i][d] = o[i][d] * alpha[i] + (f.x + f.y); }
        }
        __syncthreads(); // VP / PP reads done before the next tile
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = 4 * w + i, t = t0 + row / G, j = row % G;
        if (t < T) {
            const float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;
            float * out = dst + (int64_t) t * d_t + (int64_t) (kvh * G + j) * d_h + 8 * lane;
            *(float4 *) out       = make_float4(o[i][0] * inv, o[i][1] * inv, o[i][2] * inv, o[i][3] * inv);
            *(float4 *) (out + 4) = make_float4(o[i][4] * inv, o[i][5] * inv, o[i][6] * inv, o[i][7] * inv);
        }
    }
}

// KV ranges of whole tiles: about one block per SM in total
static int fa_splits(int nsm, int nkvh, int L, int & chunk) {
    const int ntile = (L + TILE - 1) / TILE;
    int nsplit = std::max(1, std::min({ nsm / nkvh, ntile, MAXSPLIT }));
    chunk = ((ntile + nsplit - 1) / nsplit) * TILE;
    return (L + chunk - 1) / chunk;
}

static void fa_launch(int T, dim3 grid, const Params & p, cudaStream_t st) {
    switch (T) {
        case 1: fa_t_kernel<1><<<grid, NTH, 0, st>>>(p); break;
        case 2: fa_t_kernel<2><<<grid, NTH, 0, st>>>(p); break;
        case 3: fa_t_kernel<3><<<grid, NTH, 0, st>>>(p); break;
        case 4: fa_t_kernel<4><<<grid, NTH, 0, st>>>(p); break;
        case 5: fa_t_kernel<5><<<grid, NTH, 0, st>>>(p); break;
        case 6: fa_t_kernel<6><<<grid, NTH, 0, st>>>(p); break;
    }
}

} // namespace fa
} // namespace

bool ggml_cuda_p60_flash_attn_t(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace fa;
    static const bool enabled = (getenv("GGML_CUDA_P60_MEGA") == nullptr || atoi(getenv("GGML_CUDA_P60_MEGA")) != 0) &&
        (getenv("GGML_CUDA_P60_FA") == nullptr || atoi(getenv("GGML_CUDA_P60_FA")) != 0);
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    if (!enabled || ggml_cuda_info().devices[ctx.device].cc != 600 || dst->src[4] != nullptr ||
            dst->src[6] != nullptr || dst->src[7] != nullptr || mask == nullptr) {
        return false;
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int64_t T = Q->ne[1];
    static const bool pf = getenv("GGML_CUDA_P60_FA_PF") == nullptr || atoi(getenv("GGML_CUDA_P60_FA_PF")) != 0;
    if (max_bias != 0.0f || softcap != 0.0f || T < 2 || (T > TM && !pf) || Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D ||
            Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 ||
            dst->type != GGML_TYPE_F32 || Q->ne[2] != G * K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != K->ne[1] ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] < K->ne[1] ||
            mask->ne[1] < T || dst->ne[0] != D || dst->ne[1] != Q->ne[2] || dst->ne[2] != T ||
            Q->nb[0] != sizeof(float) || Q->nb[1] % 8 != 0 || Q->nb[2] % 8 != 0 || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) ||
            K->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[1] % 16 != 0 || V->nb[2] % 16 != 0 ||
            ((uintptr_t) K->data) % 16 != 0 || ((uintptr_t) V->data) % 16 != 0 || ((uintptr_t) Q->data) % 8 != 0 ||
            dst->nb[0] != sizeof(float) || mask->nb[0] != sizeof(half)) {
        return false;
    }
    const int nkvh = (int) K->ne[2];
    const int L    = (int) K->ne[1];
    if (T > TM) {
        if (((uintptr_t) dst->data) % 16 != 0 || dst->nb[1] % 16 != 0 || dst->nb[2] % 16 != 0) {
            return false;
        }
        Params p = {};
        p.Q = (const float *) Q->data; p.q_t = Q->nb[1] / sizeof(float); p.q_h = Q->nb[2] / sizeof(float);
        p.K = (const half *) K->data;  p.k_p = K->nb[1] / sizeof(half);  p.k_h = K->nb[2] / sizeof(half);
        p.V = (const half *) V->data;  p.v_p = V->nb[1] / sizeof(half);  p.v_h = V->nb[2] / sizeof(half);
        p.mask = (const half *) mask->data; p.m_t = mask->nb[1] / sizeof(half);
        p.L = L; p.scale = scale;
        fa_pf_kernel<<<dim3((T + PQ - 1) / PQ, nkvh), 256, 0, ctx.stream()>>>(p, (int) T, (float *) dst->data,
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    int chunk;
    const int nsplit = fa_splits(ggml_cuda_info().devices[ctx.device].nsm, nkvh, L, chunk);

    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) nsplit * nkvh * T * G * D);
    ggml_cuda_pool_alloc<float2> ml(ctx.pool(), (size_t) nsplit * nkvh * T * G);
    Params p = {};
    p.Q = (const float *) Q->data; p.q_t = Q->nb[1] / sizeof(float); p.q_h = Q->nb[2] / sizeof(float);
    p.K = (const half *) K->data;  p.k_p = K->nb[1] / sizeof(half);  p.k_h = K->nb[2] / sizeof(half);
    p.V = (const half *) V->data;  p.v_p = V->nb[1] / sizeof(half);  p.v_h = V->nb[2] / sizeof(half);
    p.mask = (const half *) mask->data; p.m_t = mask->nb[1] / sizeof(half);
    p.L = L; p.chunk = chunk; p.nsplit = nsplit; p.scale = scale;
    p.part = part.get(); p.ml = ml.get();
    const dim3 grid(nsplit, nkvh);
    cudaStream_t st = ctx.stream();
    fa_launch((int) T, grid, p, st);
    fa_combine<<<T * nkvh * G, D, 0, st>>>(p.part, p.ml, nsplit, nkvh, (int) T, (float *) dst->data,
        dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ================= attention half =================
namespace {
namespace at {
using namespace p60mt;

constexpr int D = 2048, NQ = 16, NKV = 2, HD = 256, QF = NQ * 2 * HD, KVN = NKV * HD, O = NQ * HD;
constexpr int XS = D + D / 8, HALF = 1088, Q8_ROW_D = D / 32 * 34, Q8_ROW_O = O / 32 * 34;
constexpr int NROW1 = QF + 2 * KVN; // q (+gate), k, v rows

struct PreParams {
    ggml_cuda_p60_mega_attn_args a;
    float theta_scale;
    float * qf;   // [T][8192] q / gate projection
    float * kvn;  // [T][1024] k then v projection
    float * q;    // [T][16][256] normed, rotated q
};

struct PostParams {
    const float * part; const float2 * ml; int nsplit;
    const float * qf;           // gate
    const uint8_t * wo;
    const float * x_in; float * x_out;
    float * o;                  // [T][4096] gated attention output
    float * y;                  // [2][T][2048] output projection halves
};

// rotation angle of pair p (0 .. n_dims/2 - 1) of token t, as ggml's rope_multi with ext_factor = 0
__device__ __forceinline__ void rope_cs(const ggml_cuda_p60_mega_attn_args & A, float theta_scale, int T, int t, int p, float & c, float & s) {
    const int sect_dims = A.sections[0] + A.sections[1] + A.sections[2] + A.sections[3];
    const int sec_w = A.sections[0] + A.sections[1];
    const int sector = p % sect_dims;
    int comp;
    if (A.imrope) {
        if      (sector % 3 == 1 && sector < 3 * A.sections[1]) comp = 1;
        else if (sector % 3 == 2 && sector < 3 * A.sections[2]) comp = 2;
        else if (sector % 3 == 0 && sector < 3 * A.sections[0]) comp = 0;
        else                                                    comp = 3;
    } else {
        if      (sector < A.sections[0])                   comp = 0;
        else if (sector < sec_w)                           comp = 1;
        else if (sector < sec_w + A.sections[2])           comp = 2;
        else                                               comp = 3;
    }
    const float theta = A.freq_scale * (A.pos[t + T * comp] * powf(theta_scale, (float) p));
    c = cosf(theta) * A.attn_factor;
    s = sinf(theta) * A.attn_factor;
}

template <int T>
__global__ void __launch_bounds__(NT, 1) attn_pre_kernel(const PreParams P) {
    __shared__ __align__(16) __half xs16[TM * XS];      // P0-P1: normed x; P2: per-warp fp32 head rows
    __shared__ __align__(16) uint8_t stage[NW][HALF];
    const ggml_cuda_p60_mega_attn_args & A = P.a;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;

    norm_T<D, XS>(A.x_in, A.attn_norm, A.eps_norm, T, xs16, nullptr);

    // ---- P1: q (+gate), k, v rows streamed in 1088 B chunks, next two chunks in registers ----
    {
        const int nt = gw < NROW1 ? 2 * ((NROW1 - gw + nwg - 1) / nwg) : 0;
        auto rowp = [&](int r) {
            return (const uint8_t *) (r < QF ? A.wq + (size_t) r * Q8_ROW_D : r < QF + KVN ? A.wk + (size_t) (r - QF) * Q8_ROW_D
                                                                                            : A.wv + (size_t) (r - QF - KVN) * Q8_ROW_D);
        };
        auto ld = [&](int c, int4 * bb) {
            const int4 * p = (const int4 *) (rowp(gw + (c >> 1) * nwg) + (c & 1) * HALF);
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
                const float v = wsum_multi<T>(acc, lane, t);
#pragma unroll
                for (int k = 0; k < TM; k++) acc[k] = 0.f;
                if (wsum_multi_writer<T>(lane, t)) {
                    if (r < QF) P.qf[t * QF + r] = v;
                    else        P.kvn[t * 2 * KVN + r - QF] = v;
                }
            }
        }
    }
    tsync();

    // ---- P2: per (token, head): q / k RMS norm + rotation, k / v cache rows; one warp per unit ----
    float * hrow = (float *) xs16 + warp * HD;
    const int nunit = T * (NQ + 2 * NKV);
    for (int u = gw; u < nunit; u += nwg) {
        const int t = u / (NQ + 2 * NKV), h = u % (NQ + 2 * NKV);
        float v[8];
        if (h < NQ + NKV) {
            const float * src = h < NQ ? P.qf + t * QF + h * 2 * HD : P.kvn + t * 2 * KVN + (h - NQ) * HD;
            const float * nw  = h < NQ ? A.q_norm : A.k_norm;
            const float  eps  = h < NQ ? A.eps_q : A.eps_k;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) { v[i] = __ldcg(src + 8 * lane + i); ss += v[i] * v[i]; }
            const float inv = rsqrtf(wsum(ss) / HD + eps);
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = v[i] * inv * __ldg(nw + 8 * lane + i);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; i++) hrow[8 * lane + i] = v[i];
            __syncwarp();
            const int nh = A.n_dims / 2;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int d = 8 * lane + i;
                if (d < A.n_dims) {
                    const int p = d < nh ? d : d - nh;
                    float c, s;
                    rope_cs(A, P.theta_scale, T, t, p, c, s);
                    const float x0 = hrow[p], x1 = hrow[p + nh];
                    v[i] = d < nh ? x0 * c - x1 * s : x0 * s + x1 * c;
                }
            }
            if (h < NQ) {
#pragma unroll
                for (int i = 0; i < 8; i++) P.q[(t * NQ + h) * HD + 8 * lane + i] = v[i];
            } else {
                half * dst = A.k_cache + A.k_idx[t] * A.k_row + (h - NQ) * HD + 8 * lane;
#pragma unroll
                for (int i = 0; i < 8; i++) dst[i] = __float2half(v[i]);
            }
        } else {
            const int kh = h - NQ - NKV;
            const float * src = P.kvn + t * 2 * KVN + KVN + kh * HD + 8 * lane;
            half * dst = A.v_cache + A.v_idx[t] * A.v_row + kh * HD + 8 * lane;
#pragma unroll
            for (int i = 0; i < 8; i++) dst[i] = __float2half(__ldcg(src + i));
        }
    }
}

template <int T>
__global__ void __launch_bounds__(NT, 1) attn_post_kernel(const PostParams P) {
    __shared__ __align__(16) __half xs16[TM * XS];      // one K half of the gated output, all tokens
    __shared__ __align__(16) uint8_t stage[NW][HALF];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int gw = warp * gridDim.x + blockIdx.x, nwg = NW * gridDim.x;
    constexpr int G = fa::G;

    // ---- C1: merge the KV ranges per (token, head), normalize, sigmoid gate ----
    for (int u = gw; u < T * NQ; u += nwg) {
        const int t = u / NQ, h = u % NQ, kvh = h / G, j = h % G;
        auto mli = [&](int s) { return (((int64_t) s * NKV + kvh) * T + t) * G + j; };
        float M = -INFINITY;
        for (int s = lane; s < P.nsplit; s += 32) M = fmaxf(M, __ldcg(&P.ml[mli(s)].x));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
        float S = 0.f, y[8];
#pragma unroll
        for (int i = 0; i < 8; i++) y[i] = 0.f;
        for (int s = 0; s < P.nsplit; s++) {
            const float2 ml = __ldcg(&P.ml[mli(s)]);
            const float w = ml.x == -INFINITY ? 0.f : __expf(ml.x - M);
            S += w * ml.y;
            const float4 * pr = (const float4 *) (P.part + mli(s) * HD + 8 * lane);
            const float4 a = __ldcg(pr), b = __ldcg(pr + 1);
            y[0] += w * a.x; y[1] += w * a.y; y[2] += w * a.z; y[3] += w * a.w;
            y[4] += w * b.x; y[5] += w * b.y; y[6] += w * b.z; y[7] += w * b.w;
        }
        const float inv = S > 0.f ? 1.f / S : 0.f;
        const float * g = P.qf + t * QF + h * 2 * HD + HD + 8 * lane;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float gv = __ldcg(g + i);
            P.o[t * O + h * HD + 8 * lane + i] = (y[i] * inv) * (1.f / (1.f + expf(-gv)));
        }
    }
    tsync();

    // ---- C2: output projection, blocks split in two K halves (2048 of the 4096 inputs each) -> partial sums ----
    {
        const int half_ = blockIdx.x & 1, nbh = gridDim.x >> 1, bh = blockIdx.x >> 1;
        if (warp < T) {
            const int t = warp;
            const float * src = P.o + t * O + half_ * D + 64 * lane;
            float4 xv[16];
#pragma unroll
            for (int i = 0; i < 16; i++) xv[i] = __ldcg((const float4 *) (src + 4 * i));
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float vv[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
                for (int c = 0; c < 4; c++) xs16[t * XS + pp8(64 * lane + 4 * i + c)] = __float2half(vv[c]);
            }
        }
        __syncthreads();
        const int gwh = warp * nbh + bh, nwh = NW * nbh;
        const int nt = gwh < D ? 2 * ((D - gwh + nwh - 1) / nwh) : 0;
        auto ld = [&](int c, int4 * bb) {
            const int4 * p = (const int4 *) (P.wo + (size_t) (gwh + (c >> 1) * nwh) * Q8_ROW_O + half_ * 2 * HALF + (c & 1) * HALF);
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
                const int r = gwh + (c >> 1) * nwh;
                int t;
                const float a = wsum_multi<T>(acc, lane, t);
#pragma unroll
                for (int k = 0; k < TM; k++) acc[k] = 0.f;
                if (wsum_multi_writer<T>(lane, t)) P.y[((size_t) half_ * TM + t) * D + r] = a;
            }
        }
    }
    tsync();

    // ---- C3: residual ----
    for (int i = blockIdx.x * NT + threadIdx.x; i < T * D; i += gridDim.x * NT) {
        const int t = i / D, r = i % D;
        P.x_out[i] = P.x_in[i] + (__ldcg(P.y + (size_t) t * D + r) + __ldcg(P.y + ((size_t) TM + t) * D + r));
    }
}


template <typename KP>
void attn_coop(ggml_backend_cuda_context & ctx, const void * kernel, KP & kp) {
    const int nblk = ggml_cuda_info().devices[ctx.device].nsm;
    void * args[] = { &kp };
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(nblk), dim3(NT), args, 0, ctx.stream()));
}

} // namespace at
} // namespace

void ggml_cuda_p60_mega_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_attn_args & args, int n_tokens) {
    using namespace at;
    const int T = n_tokens;
    GGML_ASSERT(T >= 1 && T <= TM);
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    GGML_ASSERT(nsm % 2 == 0); // the output projection pairs blocks into two K halves
    int chunk;
    const int nsplit = fa::fa_splits(nsm, NKV, args.n_kv, chunk);
    const size_t n_qf = (size_t) TM * QF, n_kvn = (size_t) TM * 2 * KVN, n_q = (size_t) TM * O, n_o = (size_t) TM * O,
                 n_y = (size_t) 2 * TM * D, n_part = (size_t) nsplit * NKV * T * fa::G * HD;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_qf + n_kvn + n_q + n_o + n_y + n_part);
    ggml_cuda_pool_alloc<float2> ml(ctx.pool(), (size_t) nsplit * NKV * T * fa::G);
    float * qf = scratch.get(), * kvn = qf + n_qf, * q = kvn + n_kvn, * o = q + n_q, * y = o + n_o, * part = y + n_y;

    PreParams pre = {};
    pre.a = args;
    pre.theta_scale = powf(args.freq_base, -2.0f / args.n_dims);
    pre.qf = qf; pre.kvn = kvn; pre.q = q;
    static const void * const kpre[TM] = { (const void *) attn_pre_kernel<1>, (const void *) attn_pre_kernel<2>, (const void *) attn_pre_kernel<3>,
                                           (const void *) attn_pre_kernel<4>, (const void *) attn_pre_kernel<5>, (const void *) attn_pre_kernel<6> };
    attn_coop(ctx, kpre[T - 1], pre);

    fa::Params fp = {};
    fp.Q = q; fp.q_t = NQ * HD; fp.q_h = HD;
    fp.K = args.k_attn; fp.k_p = args.k_row; fp.k_h = HD;
    fp.V = args.v_attn; fp.v_p = args.v_row; fp.v_h = HD;
    fp.mask = args.mask; fp.m_t = args.mask_row;
    fp.L = args.n_kv; fp.chunk = chunk; fp.nsplit = nsplit; fp.scale = args.scale;
    fp.part = part; fp.ml = ml.get();
    fa::fa_launch(T, dim3(nsplit, NKV), fp, ctx.stream());

    PostParams post = {};
    post.part = part; post.ml = ml.get(); post.nsplit = nsplit;
    post.qf = qf; post.wo = (const uint8_t *) args.wo;
    post.x_in = args.x_in; post.x_out = args.x_out;
    post.o = o; post.y = y;
    static const void * const kpost[TM] = { (const void *) attn_post_kernel<1>, (const void *) attn_post_kernel<2>, (const void *) attn_post_kernel<3>,
                                            (const void *) attn_post_kernel<4>, (const void *) attn_post_kernel<5>, (const void *) attn_post_kernel<6> };
    attn_coop(ctx, kpost[T - 1], post);
    CUDA_CHECK(cudaGetLastError());
}
