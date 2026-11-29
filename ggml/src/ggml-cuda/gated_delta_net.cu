#include <cstdint>
#include <unordered_map>
#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

// Columns handled per block. Each block re-reads the whole k and q vector for the token, so with
// the original 4 warps a 128-wide state was read by 32 separate blocks. Widening the block cuts
// that redundancy (and the L1 traffic behind it) without changing any column's arithmetic.
#ifndef P100_GDN_NWARPS
#define P100_GDN_NWARPS 4
#endif

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int CPW = 1>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * P100_GDN_NWARPS, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const int32_t * s_idx,
                                     int64_t       s_row,
                                     const gdn_replay_args rep,
                                     const float * beta_pre,
                                     float *       beta_sig) {
    static_assert(CPW == 1 || (!KDA && !replay), "CPW > 1 is only for non-KDA non-replay paths");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    // each warp owns CPW columns, using warp-level primitives to reduce across rows
    const int      lane     = threadIdx.x;
    const int      col      = (blockIdx.z * blockDim.y + threadIdx.y) * CPW;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    if (s_idx != nullptr) {
        // gathered in place: this sequence's state row in the cache (ggml_cuda_try_gdn_state_gather)
        curr_state += (int64_t) s_idx[sequence] * s_row + h_idx * S_v * S_v + col * S_v;
    } else {
        curr_state += state_in_offset + col * S_v;
    }
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shards[CPW][rows_per_lane];
    float       (&s_shard)[rows_per_lane] = s_shards[0];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int c = 0; c < CPW; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * warp_size + lane;
            s_shards[c][r] = curr_state[c * S_v + i];
        }
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * warp_size + lane];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * warp_size + lane] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * warp_size + lane] = s_shard[r];
            }
        }
    }

    // Snapshot of the running state into the caller's rolling slots, shared by both variants.
    auto snapshot = [&](const int t) {
        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * slot = state + target_slot * state_slot_stride;
#pragma unroll
                for (int c = 0; c < CPW; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * warp_size + lane;
                        slot[(col + c) * S_v + i] = s_shards[c][r];
                    }
                }
            }
        }
    };

    if constexpr (!KDA) {
        // Software-pipelined. attn[col] for token t and kv[col] for token t+1 both read only the
        // state *after* token t, so they are independent and can share one butterfly: the float2
        // reduction runs the two shuffle chains interleaved, paying one chain's latency instead of
        // two. That latency is the loop's critical path -- n_tokens iterations of
        // load -> reduce -> update -> reduce -- so collapsing two chains into one is the win.
        // With CPW > 1, each warp handles CPW columns sharing k_reg, q_reg, g_val, beta_val.
        if (n_tokens > 0) {
            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
            float g_raw    = 0.0f;
            float g_val    = 0.0f;
            float beta_val = 0.0f;
            float v_val[CPW];
            float kv_col[CPW];

            const float * q_t = q    + iq3 * sq3      + iq1   * sq1 + lane;
            const float * k_t = k    + iq3 * sq3      + iq1   * sq1 + lane;
            const float * v_t = v    + sequence * sv3 + h_idx * sv1 + col;
            const float * g_t = g    + sequence * sb3 + h_idx * sb1;
            const float * b_t = (beta_sig != nullptr ? beta_pre : beta) + sequence * sb3 + h_idx * sb1;
            float *       b_sig_t = beta_sig != nullptr ? (beta_sig + sequence * sb3 + h_idx * sb1) : nullptr;

            // load the token the pointers currently address, then step to the next one
            auto load_token = [&]() {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_reg[r] = k_t[r * warp_size];
                    q_reg[r] = q_t[r * warp_size];
                }

                g_raw = *g_t;
                g_val = expf(g_raw);
                if (b_sig_t != nullptr) {
                    // Identical expression to op_sigmoid in unary.cu for bit-identical results.
                    beta_val = 1.0f / (1.0f + expf(-(*b_t)));
                    if (lane == 0 && threadIdx.y == 0 && blockIdx.z == 0) {
                        *b_sig_t = beta_val;
                    }
                    b_sig_t += sb2;
                } else {
                    beta_val = *b_t;
                }
#pragma unroll
                for (int c = 0; c < CPW; c++) {
                    v_val[c] = v_t[c];
                }

                q_t += sq2;
                k_t += sq2;
                v_t += sv2;
                g_t += sb2;
                b_t += sb2;
            };

            load_token();
#pragma unroll
            for (int c = 0; c < CPW; c++) {
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shards[c][r] * k_reg[r];
                }
                kv_col[c] = warp_reduce_sum<warp_size>(kv_shard);
            }

            for (int t = 0; t < n_tokens; t++) {
                if constexpr (replay) {
                    if (rep.st[0] != nullptr) {
                        // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                        const bool first = blockIdx.z == 0 && threadIdx.y == 0;
                        if (first && h_idx < neqk1_magic.z) {
                            float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                            for (int r = 0; r < rows_per_lane; r++) {
                                dk[r * warp_size + lane] = k_reg[r];
                            }
                        }
                        if (lane == 0) {
                            rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_val[0];
                        }
                        if (first && lane == 0) {
                            rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_raw;
                            rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                        }
                    }
                }

                float attn_partial[CPW];
#pragma unroll
                for (int c = 0; c < CPW; c++) {
                    const float delta_col = (v_val[c] - g_val * kv_col[c]) * beta_val;
                    float ap = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shards[c][r] = g_val * s_shards[c][r] + k_reg[r] * delta_col;
                        ap            += s_shards[c][r] * q_reg[r];
                    }
                    attn_partial[c] = ap;
                }

                const bool has_next = (t + 1 < n_tokens);
                if (has_next) {
                    load_token();
                }

#pragma unroll
                for (int c = 0; c < CPW; c++) {
                    float kv_next = 0.0f;
                    if (has_next) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; r++) {
                            kv_next += s_shards[c][r] * k_reg[r];
                        }
                    }
                    const float2 red = warp_reduce_sum<warp_size>(make_float2(attn_partial[c], kv_next));
                    kv_col[c] = red.y;
                    if (lane == 0) {
                        attn_data[col + c] = red.x * scale;
                    }
                }

                attn_data += S_v * H;

                snapshot(t);
            }
        }
    } else {
        for (int t = 0; t < n_tokens; t++) {
            const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
            const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

            const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
            const float * beta_t = beta + gb_offset;
            const float * g_t    = g    + gb_offset * S_v;

            float beta_val;
            if (beta_sig != nullptr) {
                beta_val = 1.0f / (1.0f + expf(-beta_pre[gb_offset]));
                if (lane == 0 && threadIdx.y == 0 && blockIdx.z == 0) {
                    beta_sig[gb_offset] = beta_val;
                }
            } else {
                beta_val = *beta_t;
            }

            // Cache k and q in registers
            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * warp_size + lane;
                k_reg[r] = k_t[i];
                q_reg[r] = q_t[i];
            }

            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * warp_size + lane]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<warp_size>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<warp_size>(attn_partial);

            if (lane == 0) {
                attn_data[col] = attn_col * scale;
            }

            attn_data += S_v * H;

            snapshot(t);
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int c = 0; c < CPW; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i                = r * warp_size + lane;
                state[(col + c) * S_v + i] = s_shards[c][r];
            }
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * s_idx, int64_t s_row, const gdn_replay_args & rep,
        const float * beta_pre_d, float * beta_sig_d, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    int cpw = 1;
    if constexpr (!KDA && !replay) {
        static const int cpw_env = [] {
            const char * s = getenv("GGML_CUDA_GDN_CPW");
            return s ? atoi(s) : 4;
        }();
        if (n_tokens > 1 && (cpw_env == 2 || cpw_env == 4) && S_v >= 32 && S_v >= cpw_env * P100_GDN_NWARPS &&
                (S_v % (cpw_env * P100_GDN_NWARPS)) == 0) {
            cpw = cpw_env;
        }
    }
    const int num_warps = P100_GDN_NWARPS < (S_v / cpw) ? P100_GDN_NWARPS : (int) (S_v / cpw);
    dim3      grid_dims(H, n_seqs, ((S_v / cpw) + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
#define GDN_KLAUNCH(SV, C) \
    ggml_cuda_kernel_launch(gated_delta_net_cuda<SV, KDA, keep_rs_t, replay, C>, launch_params, \
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, \
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, s_idx, s_row, rep, beta_pre_d, beta_sig_d)

    switch (S_v) {
        case 16:
            GDN_KLAUNCH(16, 1);
            break;
        case 32:
            if constexpr (!KDA && !replay) {
                if (cpw == 4) { GDN_KLAUNCH(32, 4); break; }
                if (cpw == 2) { GDN_KLAUNCH(32, 2); break; }
            }
            GDN_KLAUNCH(32, 1);
            break;
        case 64:
            if constexpr (!KDA && !replay) {
                if (cpw == 4) { GDN_KLAUNCH(64, 4); break; }
                if (cpw == 2) { GDN_KLAUNCH(64, 2); break; }
            }
            GDN_KLAUNCH(64, 1);
            break;
        case 128:
            if constexpr (!KDA && !replay) {
                if (cpw == 4) { GDN_KLAUNCH(128, 4); break; }
                if (cpw == 2) { GDN_KLAUNCH(128, 2); break; }
            }
            GDN_KLAUNCH(128, 1);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
#undef GDN_KLAUNCH
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

struct ggml_cuda_gdn_gather {
    const float *   base;
    const int32_t * idx;
    int64_t         row; // floats between cache rows
};
static thread_local std::unordered_map<const ggml_tensor *, ggml_cuda_gdn_gather> gdn_gathers;
static constexpr int64_t GDN_GATHER_INDEX_CAPACITY = 4096;
static __device__ int32_t gdn_gather_indices[GDN_GATHER_INDEX_CAPACITY];
static thread_local int64_t gdn_gather_index_cursor = 0;

void ggml_cuda_gdn_gather_reset() {
    gdn_gathers.clear();
    gdn_gather_index_cursor = 0;
}

bool ggml_cuda_gdn_gather_register(const ggml_tensor * gdn, const float * base, const int32_t * idx, int64_t row,
                                   int64_t n, cudaStream_t stream) {
    if (n > GDN_GATHER_INDEX_CAPACITY - gdn_gather_index_cursor) {
        return false;
    }
    static thread_local void * device_ptrs[GGML_CUDA_MAX_DEVICES] = {};
    const int device = ggml_cuda_get_device();
    if (device_ptrs[device] == nullptr) {
        CUDA_CHECK(cudaGetSymbolAddress(&device_ptrs[device], gdn_gather_indices));
    }
    int32_t * dst_slot = (int32_t *) device_ptrs[device] + gdn_gather_index_cursor;
    // The allocator may reuse src[1] before the consumer reads its indices.
    CUDA_CHECK(cudaMemcpyAsync(dst_slot, idx, n * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    gdn_gather_index_cursor += n;
    gdn_gathers[gdn] = { base, dst_slot, row };
    return true;
}

bool ggml_cuda_gdn_gather_lookup(const ggml_tensor * consumer, const float ** base, const int32_t ** idx, int64_t * row) {
    auto it = gdn_gathers.find(consumer);
    if (it == gdn_gathers.end()) {
        return false;
    }
    *base = it->second.base;
    *idx  = it->second.idx;
    *row  = it->second.row;
    return true;
}

// gdn-chunked.cu: chunked prefill form and an fp64 reference, both opt-in by env
struct ggml_cuda_gdn_alt_args {
    const float * q; const float * k; const float * v; const float * g; const float * beta;
    const float * curr_state; float * dst; float * state;
    int64_t H, n_tokens, n_seqs, neqk1, rq3;
    int64_t sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3;
    float scale; int64_t state_slot_stride; int K; const int32_t * s_idx; int64_t s_row;
};
bool ggml_cuda_gdn_alt(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_alt_args & a);

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        bool fuse_beta_sigmoid = false) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    const int32_t * s_idx = nullptr;
    int64_t         s_row = 0;
    {
        auto it = gdn_gathers.find(dst);
        if (it != gdn_gathers.end()) {
            s_d   = it->second.base;
            s_idx = it->second.idx;
            s_row = it->second.row;
        }
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    const float * beta_pre_d = nullptr;
    float *       beta_sig_d = nullptr;
    if (fuse_beta_sigmoid) {
        GGML_ASSERT(src_beta->src[0] != nullptr);
        GGML_ASSERT(ggml_are_same_shape(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_are_same_stride(src_beta, src_beta->src[0]));
        GGML_ASSERT(ggml_is_contiguous(src_beta->src[0]));
        beta_pre_d = (const float *) src_beta->src[0]->data;
        beta_sig_d = (float *) src_beta->data;
        GGML_ASSERT(beta_pre_d != nullptr && beta_sig_d != nullptr);
    }

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, s_idx, s_row, REP, beta_pre_d, beta_sig_d, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (!fuse_beta_sigmoid && !src_pend && s_idx == nullptr) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!fuse_beta_sigmoid && src_pend && !rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (!fuse_beta_sigmoid && S_v == 128 && !src_pend) {
            const ggml_cuda_gdn_alt_args a = { q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                H, n_tokens, n_seqs, neqk1, rq3, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                scale, state_slot_stride, K, s_idx, s_row };
            if (ggml_cuda_gdn_alt(ctx, a)) {
                return;
            }
        }
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                        const ggml_cuda_gated_delta_net_fused_cache * cache,
                                        bool fuse_beta_sigmoid) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, cache, fuse_beta_sigmoid);
}
