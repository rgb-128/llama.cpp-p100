#pragma once

// Subgraph matchers for persistent single-token / multi-token Qwen3.5/3.6 MoE layer halves on sm_60.
// Derived from MIT-licensed llama-cpp-pascal-patches (sbendhiba).
//
// Each half of a Qwen3.5/3.6 MoE layer starts at the RMS_NORM of its input and ends at the residual ADD.
// The matchers identify every node in that range by op and weight name and fail on anything else, so
// other graphs (different hidden sizes, quant types, indexed bias, etc.) keep the normal path.

#include "convert.cuh"
#include "fill.cuh"
#include "p60-mega.cuh"
#include "scale.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

static bool p60_is_weight(const ggml_tensor * t, int il, const char * suffix) {
    char buf[128];
    snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return t != nullptr && strcmp(t->name, buf) == 0;
}

static bool p60_is_node(const ggml_tensor * t, const char * base, int il) {
    char buf[128];
    snprintf(buf, sizeof(buf), "%s-%d", base, il);
    return t != nullptr && strcmp(t->name, buf) == 0;
}

static const ggml_tensor * p60_view_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// the tensors computed in nodes [beg, end] are not graph outputs and not read by later nodes, except keep
static bool p60_range_private(const ggml_cgraph * g, int beg, int end, const ggml_tensor * keep) {
    for (int k = beg; k <= end; k++) {
        const ggml_tensor * t = g->nodes[k];
        if (t != keep && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    const int lim = g->n_nodes;
    for (int k = end + 1; k < lim; k++) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * src = g->nodes[k]->src[j];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * r = p60_view_root(src);
            if (r == keep || p60_view_root(keep) == r) {
                continue;
            }
            for (int m = beg; m <= end; m++) {
                if (g->nodes[m] == r || g->nodes[m] == src) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool p60_f32_vec(const ggml_tensor * t, int64_t n) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_nelements(t) == n && ggml_is_contiguous(t);
}

static bool p60_mat(const ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2 = 1) {
    return t != nullptr && t->type == type && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 && t->ne[3] == 1 &&
        ggml_is_contiguous(t) && ((uintptr_t) t->data) % 16 == 0;
}

// GGML_CUDA_P60_MEGA_DEBUG=1: log why a match attempt failed
static int p60_mega_fail(int line, const ggml_tensor * t, const ggml_tensor * at = nullptr) {
    static const bool dbg = getenv("GGML_CUDA_P60_MEGA_DEBUG") != nullptr;
    static std::map<int, int> n;
    if (dbg && t->ne[1] <= 6 && n[line]++ < 12) {
        fprintf(stderr, "p60-mega: no match at line %d (%s %s) at %s %s src0 %s src1 %s\n", line, ggml_op_desc(t), t->name,
            at ? ggml_op_desc(at) : "-", at ? at->name : "-", at && at->src[0] ? at->src[0]->name : "-", at && at->src[1] ? at->src[1]->name : "-");
    }
    return 0;
}
#define P60_MEGA_FAIL return p60_mega_fail(__LINE__, g->nodes[i], cur_t)

static const ggml_tensor * p60_gdn_gather(const ggml_tensor * t, int64_t width) {
    while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE)) {
        if (t->view_offs != 0 || !ggml_is_contiguous(t) || ggml_nelements(t) != width) {
            return nullptr;
        }
        t = t->src[0];
    }
    if (!t || t->op != GGML_OP_GET_ROWS || !t->src[0] || !t->src[1] ||
            !p60_f32_vec(t, width) || t->ne[0] != width ||
            t->src[0]->type != GGML_TYPE_F32 || t->src[0]->ne[0] != width ||
            t->src[0]->nb[0] != sizeof(float) || t->src[0]->nb[1] != width*sizeof(float) ||
            t->src[0]->ne[2] != 1 || t->src[0]->ne[3] != 1 ||
            t->src[1]->type != GGML_TYPE_I32 || ggml_nelements(t->src[1]) != 1 || !ggml_is_contiguous(t->src[1])) {
        return nullptr;
    }
    return t;
}

static int p60_try_mega_gdn(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, bool dry = false) {
    if (!ggml_cuda_info().devices[ctx->device].supports_cooperative_launch) {
        return 0;
    }
    static const bool enable_gdn = getenv("GGML_CUDA_P60_GDN_HALF") == nullptr ||
        atoi(getenv("GGML_CUDA_P60_GDN_HALF")) != 0;
    if (!enable_gdn || ctx->curr_stream_no != 0) {
        return 0;
    }
    const ggml_tensor * norm = g->nodes[i];
    const ggml_tensor * cur_t = nullptr;
    if (i + 2 >= g->n_nodes) {
        return 0;
    }
    const ggml_tensor * nmul = g->nodes[i + 1];
    if (nmul->op != GGML_OP_MUL || nmul->src[0] != norm || nmul->src[1] == nullptr) {
        return 0;
    }
    int il = -1;
    if (sscanf(nmul->src[1]->name, "blk.%d.attn_norm.weight", &il) != 1 || !p60_is_weight(nmul->src[1], il, "attn_norm.weight")) {
        return 0;
    }
    int e = -1;
    for (int k = i + 2; k < g->n_nodes && k < i + 120; k++) {
        if (g->nodes[k]->op == GGML_OP_ADD && p60_is_node(g->nodes[k], "attn_residual", il)) {
            e = k;
            break;
        }
    }
    if (e < 0) {
        P60_MEGA_FAIL;
    }
    const ggml_tensor * conv_node = nullptr, * gdn_node = nullptr;
    for (int k = i + 2; k < e; ++k) {
        const auto * t = g->nodes[k];
        if (t->op == GGML_OP_SSM_CONV) {
            if (conv_node) P60_MEGA_FAIL;
            conv_node = t;
        } else if (t->op == GGML_OP_GATED_DELTA_NET) {
            if (gdn_node) P60_MEGA_FAIL;
            gdn_node = t;
        }
    }
    if (!conv_node || !gdn_node || !conv_node->src[0] || !gdn_node->src[5]) P60_MEGA_FAIL;
    const auto * ci_bound = conv_node->src[0];
    const int64_t tokens = norm->src[0]->ne[1];
    if (tokens < 1 || tokens > 6 || ci_bound->op != GGML_OP_CONCAT ||
            !p60_is_node(ci_bound, "conv_input", il) || ci_bound->op_params[0] != 0 ||
            ci_bound->type != GGML_TYPE_F32 || !ggml_is_contiguous(ci_bound) ||
            ci_bound->ne[0] != tokens+3 || ci_bound->ne[1] != 8192 || ci_bound->ne[2] != 1 || ci_bound->ne[3] != 1 ||
            !ci_bound->src[0] || !ci_bound->src[1] || ci_bound->src[0]->ne[0] != 3 ||
            ci_bound->src[0]->ne[1] != 8192 || ci_bound->src[1]->ne[0] != tokens || ci_bound->src[1]->ne[1] != 8192) {
        P60_MEGA_FAIL;
    }
    const ggml_tensor * cs_bound = p60_gdn_gather(ci_bound->src[0], 3*8192);
    const ggml_tensor * ss_bound = p60_gdn_gather(gdn_node->src[5], 128*128*32);
    if (!cs_bound || !ss_bound || cs_bound == ss_bound) P60_MEGA_FAIL;
    for (int k = 0; k < 6; ++k) {
        const auto * t = gdn_node->src[k];
        if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[3] != 1) P60_MEGA_FAIL;
    }
    for (int k = 0; k < 3; ++k) {
        const auto * t = gdn_node->src[k];
        const bool heads_ok = k == 2 ? t->ne[1] == 32 : (t->ne[1] == 16 || t->ne[1] == 32);
        if (t->ne[0] != 128 || !heads_ok || t->ne[2] != tokens) P60_MEGA_FAIL;
    }
    for (int k = 3; k < 5; ++k) {
        const auto * t = gdn_node->src[k];
        if (t->ne[0] != 1 || t->ne[1] != 32 || t->ne[2] != tokens) P60_MEGA_FAIL;
    }
    const auto * state = gdn_node->src[5];
    if (state->ne[0] != 128 || state->ne[1] != 128 || state->ne[2] != 32) P60_MEGA_FAIL;
    ggml_cuda_p60_mega_gdn_args a = {};
    const ggml_tensor * qkv = nullptr, * z = nullptr, * out = nullptr, * alpha = nullptr, * beta = nullptr;
    const ggml_tensor * dt = nullptr, * ssa = nullptr, * conv = nullptr, * snorm = nullptr, * cs_get = nullptr, * ss_get = nullptr;
    const ggml_tensor * cs_cpy = nullptr, * ss_cpy = nullptr, * gdn = nullptr;
    const ggml_tensor * cs_snap[6];
    int n_cs_snap = 0;
    float eps_l2 = -1.0f, scale_l2 = -1.0f, eps_gn = -1.0f;
    ggml_tensor * prerun[8];
    int n_prerun = 0;
    for (int k = i + 2; k < e; k++) {
        ggml_tensor * t = g->nodes[k];
        cur_t = t;
        switch (t->op) {
            case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: case GGML_OP_NONE:
            case GGML_OP_CONCAT:
                break;
            case GGML_OP_MUL_MAT:
                if      (p60_is_weight(t->src[0], il, "attn_qkv.weight"))  { qkv   = t->src[0]; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "attn_gate.weight")) { z     = t->src[0]; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "ssm_alpha.weight")) { alpha = t->src[0]; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "ssm_beta.weight"))  { beta  = t->src[0]; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "ssm_out.weight"))   { out   = t->src[0]; }
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_GET_ROWS:
                if (ggml_nelements(t) == 0) {
                    break;
                }
                if (t == cs_bound && !cs_get) {
                    cs_get = t;
                } else if (t == ss_bound && !ss_get) {
                    ss_get = t;
                } else {
                    P60_MEGA_FAIL;
                }
                break;
            case GGML_OP_CPY:
                if (ggml_nelements(t) == 0) {
                    break;
                }
                if (p60_is_node(t->src[0], "conv_state_last", il)) {
                    cs_cpy = t;
                } else if (t->src[0]->op == GGML_OP_VIEW && p60_is_node(t->src[0]->view_src, "conv_input", il) &&
                        t->src[0]->ne[0] == 3 && t->src[0]->ne[1] == 8192 &&
                        ggml_nelements(t) == 3*8192 && cs_cpy == nullptr) {
                    cs_cpy = t;
                } else if (p60_is_node(t->src[0], "new_state", il)) {
                    ss_cpy = t;
                } else if (t->src[0]->op == GGML_OP_VIEW && p60_is_node(t->src[0]->view_src, "conv_input", il) && n_cs_snap < 6) {
                    cs_snap[n_cs_snap++] = t;
                } else if (t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src != nullptr &&
                        t->src[0]->view_src->op == GGML_OP_GATED_DELTA_NET && ss_cpy == nullptr) {
                    ss_cpy = t;
                } else {
                    P60_MEGA_FAIL;
                }
                break;
            case GGML_OP_SCALE: {
                float sc, bias;
                memcpy(&sc, (const float *) t->op_params + 0, sizeof(float));
                memcpy(&bias, (const float *) t->op_params + 1, sizeof(float));
                if (t->src[0]->op == GGML_OP_RMS_NORM) {
                    if (bias != 0.0f || (scale_l2 >= 0.0f && scale_l2 != sc)) P60_MEGA_FAIL;
                    scale_l2 = sc;
                } else if (t->view_src != nullptr && n_prerun < 8 && sc == 0.0f && bias == 0.0f &&
                        (p60_view_root(t) == p60_view_root(cs_bound->src[0]) ||
                         p60_view_root(t) == p60_view_root(ss_bound->src[0]))) {
                    if (ggml_nelements(t) > 0) {
                        prerun[n_prerun++] = t;
                    }
                } else {
                    P60_MEGA_FAIL;
                }
                break;
            }
            case GGML_OP_FILL: {
                float value;
                memcpy(&value, (const float *) t->op_params + 0, sizeof(float));
                if (value != 0.0f || t->view_src == nullptr || n_prerun >= 8 ||
                        (p60_view_root(t) != p60_view_root(cs_bound->src[0]) &&
                         p60_view_root(t) != p60_view_root(ss_bound->src[0]))) {
                    P60_MEGA_FAIL;
                }
                if (ggml_nelements(t) > 0) {
                    prerun[n_prerun++] = t;
                }
                break;
            }
            case GGML_OP_RMS_NORM: {
                float eps;
                memcpy(&eps, t->op_params, sizeof(float));
                if (p60_is_node(t->src[0], "q_conv", il) || p60_is_node(t->src[0], "k_conv", il)) {
                    if (eps_l2 >= 0.0f && eps_l2 != eps) P60_MEGA_FAIL;
                    eps_l2 = eps;
                } else if (p60_is_node(t->src[0], "attn_output", il)) {
                    eps_gn = eps;
                } else {
                    P60_MEGA_FAIL;
                }
                break;
            }
            case GGML_OP_SSM_CONV:
                conv = t->src[1];
                break;
            case GGML_OP_UNARY: {
                const ggml_unary_op u = ggml_get_unary_op(t);
                if (u != GGML_UNARY_OP_SILU && u != GGML_UNARY_OP_SOFTPLUS && u != GGML_UNARY_OP_SIGMOID) P60_MEGA_FAIL;
                break;
            }
            case GGML_OP_ADD:
                if (!p60_is_weight(t->src[1], il, "ssm_dt.bias")) P60_MEGA_FAIL;
                dt = t->src[1];
                break;
            case GGML_OP_MUL:
                if      (p60_is_weight(t->src[1], il, "ssm_a"))            ssa   = t->src[1];
                else if (p60_is_weight(t->src[1], il, "ssm_norm.weight"))  snorm = t->src[1];
                else if (t->src[1]->op != GGML_OP_UNARY)                   P60_MEGA_FAIL;
                break;
            case GGML_OP_GATED_DELTA_NET:
                gdn = t;
                break;
            default:
                P60_MEGA_FAIL;
        }
    }
    const ggml_tensor * add = g->nodes[e];
    if (!qkv || !z || !out || !alpha || !beta || !dt || !ssa || !conv || !snorm || !cs_get || !ss_get || !ss_cpy || !gdn ||
            (cs_cpy == nullptr) == (n_cs_snap == 0) || eps_l2 < 0.0f || scale_l2 < 0.0f || eps_gn < 0.0f || add->src[1] != norm->src[0]) {
        P60_MEGA_FAIL;
    }
    const int64_t T = gdn->src[0]->ne[2];
    static const bool megat = getenv("GGML_CUDA_P60_MEGAT") == nullptr || atoi(getenv("GGML_CUDA_P60_MEGAT")) != 0;
    if (T > 1 && !megat) {
        P60_MEGA_FAIL;
    }
    const int64_t K = (gdn->ne[1] - T) / 128;
    int32_t op_k;
    memcpy(&op_k, gdn->op_params, sizeof(op_k));
    if (op_k != K) P60_MEGA_FAIL;
    constexpr int64_t SSN = 128*128*32;
    if (T < 1 || T > 6 || K < 1 || K > 6 || gdn->ne[1] != T + 128*K || norm->src[0]->ne[1] != T) {
        P60_MEGA_FAIL;
    }
    int64_t cs_slot = 0, ss_slot = 0;
    if (n_cs_snap > 0) {
        const ggml_tensor * ci = cs_snap[0]->src[0]->view_src;
        if (n_cs_snap != K || K < 2 || ci->op != GGML_OP_CONCAT || ci->ne[0] != T + 3 || ci->ne[1] != 8192 || ci->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(ci)) {
            P60_MEGA_FAIL;
        }
        const char * lo = (const char *) cs_snap[0]->data, * hi = lo;
        for (int k = 1; k < n_cs_snap; k++) {
            lo = std::min(lo, (const char *) cs_snap[k]->data);
            hi = std::max(hi, (const char *) cs_snap[k]->data);
        }
        const int64_t step = (hi - lo) / (K - 1);
        if (step <= 0 || (hi - lo) % (K - 1) != 0 || step % sizeof(float) != 0) {
            P60_MEGA_FAIL;
        }
        int seen = 0;
        for (int k = 0; k < n_cs_snap; k++) {
            const ggml_tensor * c = cs_snap[k], * v = c->src[0];
            const int64_t d = (const char *) c->data - lo, slot = d / step;
            if (d % step != 0 || slot >= K || (seen & (1 << slot)) || v->ne[0] != 3 || v->ne[1] != 8192 || v->ne[2] != 1 || v->nb[1] != ci->nb[1] ||
                    v->view_offs != std::max<int64_t>(0, T - slot) * sizeof(float) || ggml_nelements(c) != 3*8192 || !ggml_is_contiguous(c)) {
                P60_MEGA_FAIL;
            }
            seen |= 1 << slot;
        }
        cs_slot = step / sizeof(float);
        cs_cpy  = nullptr;
        const ggml_tensor * sv = ss_cpy->src[0], * sd = ss_cpy->src[1];
        if (sv->view_src != gdn || sv->ne[0] != SSN || sv->ne[1] != 1 || sv->ne[2] != std::min(T, K) || sv->nb[2] != SSN*sizeof(float) ||
                sv->view_offs != (size_t) 4096*T*sizeof(float) || sd->ne[0] != SSN || sd->nb[2] % sizeof(float) != 0 ||
                ss_cpy->type != GGML_TYPE_F32 || sd->nb[0] != sizeof(float)) {
            P60_MEGA_FAIL;
        }
        ss_slot = sd->nb[2] / sizeof(float);
    } else if (K != 1 || ggml_nelements(cs_cpy) != 3*8192 || ggml_nelements(ss_cpy) != SSN || !ggml_is_contiguous(cs_cpy) ||
            !ggml_is_contiguous(ss_cpy) || cs_cpy->src[0]->view_offs != (size_t) T*sizeof(float) ||
            (p60_view_root(ss_cpy->src[0]) != gdn ||
             (T > 1 && ss_cpy->src[0]->view_offs != (size_t) 4096*T*sizeof(float)))) {
        P60_MEGA_FAIL;
    }
    if (gdn->src[0]->ne[3] != 1 || gdn->ne[0] != 4096 ||
            !p60_mat(qkv, GGML_TYPE_Q8_0, 2048, 8192) || !p60_mat(z, GGML_TYPE_Q8_0, 2048, 4096) || !p60_mat(out, GGML_TYPE_Q8_0, 4096, 2048) ||
            !p60_mat(alpha, GGML_TYPE_F32, 2048, 32) || !p60_mat(beta, GGML_TYPE_F32, 2048, 32) || !p60_mat(conv, GGML_TYPE_F32, 4, 8192) ||
            !p60_f32_vec(dt, 32) || !p60_f32_vec(ssa, 32) || !p60_f32_vec(snorm, 128) || !p60_f32_vec(nmul->src[1], 2048) ||
            !p60_f32_vec(norm->src[0], 2048*T) || !p60_f32_vec(add, 2048*T) ||
            cs_get->src[0]->nb[1] != 3*8192*sizeof(float) || ss_get->src[0]->nb[1] != SSN*sizeof(float) ||
            cs_get->src[1]->type != GGML_TYPE_I32 || ss_get->src[1]->type != GGML_TYPE_I32 ||
            !p60_range_private(g, i, e, add)) {
        P60_MEGA_FAIL;
    }
    if (p60_view_root(ss_cpy->src[1]) != p60_view_root(ss_get->src[0])) P60_MEGA_FAIL;
    if (cs_cpy && p60_view_root(cs_cpy->src[1]) != p60_view_root(cs_get->src[0])) P60_MEGA_FAIL;
    for (int k = 0; k < n_cs_snap; ++k) {
        if (cs_snap[k]->type != GGML_TYPE_F32 || cs_snap[k]->src[0]->view_src != ci_bound ||
                p60_view_root(cs_snap[k]->src[1]) != p60_view_root(cs_get->src[0])) P60_MEGA_FAIL;
    }
    if (dry) {
        return e - i;
    }
    static const bool trace = getenv("GGML_CUDA_P60_MEGA_DEBUG") != nullptr;
    if (trace) fprintf(stderr, "p60-gdn-match device=%d layer=%d T=%lld K=%lld\n", ctx->device, il, (long long) T, (long long) K);
    memcpy(&a.eps_norm, norm->op_params, sizeof(float));
    a.x_in = (const float *) norm->src[0]->data;  a.x_out = (float *) add->data; a.il = il;
    a.attn_norm = (const float *) nmul->src[1]->data;
    a.qkv = (const char *) qkv->data; a.z = (const char *) z->data; a.out = (const char *) out->data;
    a.alpha = (const float *) alpha->data; a.beta = (const float *) beta->data;
    a.dt = (const float *) dt->data; a.a = (const float *) ssa->data; a.conv = (const float *) conv->data; a.snorm = (const float *) snorm->data;
    a.eps_l2 = eps_l2; a.scale_l2 = scale_l2; a.eps_gn = eps_gn;
    a.cs_base = (const float *) cs_get->src[0]->data; a.cs_ids = (const int32_t *) cs_get->src[1]->data; a.cs_row = cs_get->src[0]->nb[1] / sizeof(float);
    a.cs_out = cs_cpy ? (float *) cs_cpy->data : (float *) std::min_element(cs_snap, cs_snap + n_cs_snap,
        [](const ggml_tensor * x, const ggml_tensor * y) { return (const char *) x->data < (const char *) y->data; })[0]->data;
    a.ss_base = (const float *) ss_get->src[0]->data; a.ss_ids = (const int32_t *) ss_get->src[1]->data; a.ss_row = ss_get->src[0]->nb[1] / sizeof(float);
    a.ss_out = (float *) ss_cpy->data;
    for (int k = 0; k < n_prerun; k++) {
        if (prerun[k]->op == GGML_OP_SCALE) {
            ggml_cuda_op_scale(*ctx, prerun[k]);
        } else if (prerun[k]->op == GGML_OP_FILL) {
            ggml_cuda_op_fill(*ctx, prerun[k]);
        }
    }
    if (cs_cpy && T == 1 && !ggml_cuda_p60_invar()) {
        ggml_cuda_p60_mega_gdn(*ctx, a);
    } else {
        ggml_cuda_p60_mega_gdn_t(*ctx, a, (int) T, (int) K, cs_slot, ss_slot);
    }
    return e - i;
}

// f32 copy of a small bf16 weight (the MTP head's router and shared-expert gate), made once per device; bf16 -> f32 is exact
static const float * p60_f32_weight(ggml_backend_cuda_context * ctx, const ggml_tensor * t) {
    if (t->type == GGML_TYPE_F32) {
        return (const float *) t->data;
    }
    static std::mutex mtx;
    static std::map<std::pair<int, const void *>, float *> cache;
    std::lock_guard<std::mutex> lock(mtx);
    float *& p = cache[{ ctx->device, t->data }];
    if (p == nullptr) {
        CUDA_CHECK(cudaMalloc(&p, ggml_nelements(t) * sizeof(float)));
        ggml_get_to_fp32_cuda(t->type)(t->data, p, ggml_nelements(t), ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }
    return p;
}

static bool p60_mat_f32ish(const ggml_tensor * t, int64_t ne0, int64_t ne1) {
    return t != nullptr && (p60_mat(t, GGML_TYPE_F32, ne0, ne1) || p60_mat(t, GGML_TYPE_BF16, ne0, ne1));
}

static int p60_try_mega_moe(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, bool dry = false) {
    if (!ggml_cuda_info().devices[ctx->device].supports_cooperative_launch) {
        return 0;
    }
    const ggml_tensor * norm = g->nodes[i];
    const ggml_tensor * cur_t = nullptr;
    if (i + 2 >= g->n_nodes) {
        return 0;
    }
    const ggml_tensor * nmul = g->nodes[i + 1];
    if (nmul->op != GGML_OP_MUL || nmul->src[0] != norm || nmul->src[1] == nullptr) {
        return 0;
    }
    int il = -1;
    if (sscanf(nmul->src[1]->name, "blk.%d.post_attention_norm.weight", &il) != 1 || !p60_is_weight(nmul->src[1], il, "post_attention_norm.weight")) {
        return 0;
    }
    int e = -1;
    for (int k = i + 2; k < g->n_nodes && k < i + 100; k++) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_ADD && t->src[1] == norm->src[0] && (p60_is_node(t, "l_out", il) || p60_is_node(t, "mtp_post_ffn", il))) {
            e = k;
            break;
        }
    }
    if (e < 0) {
        P60_MEGA_FAIL;
    }
    const ggml_tensor * router = nullptr, * sgate = nullptr, * gate = nullptr, * up = nullptr, * down = nullptr;
    const ggml_tensor * sg = nullptr, * su = nullptr, * sd = nullptr, * ids = nullptr;
    int n_softmax = 0, n_div = 0;
    float clamp_min = -INFINITY;
    const int64_t T = norm->src[0]->ne[1];
    static const bool megat = getenv("GGML_CUDA_P60_MEGAT") == nullptr || atoi(getenv("GGML_CUDA_P60_MEGAT")) != 0;
    if (T > 1 && !megat) {
        P60_MEGA_FAIL;
    }
    for (int k = i + 2; k < e; k++) {
        const ggml_tensor * t = g->nodes[k];
        cur_t = t;
        switch (t->op) {
            case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: case GGML_OP_NONE:
            case GGML_OP_ARGSORT: case GGML_OP_GET_ROWS: case GGML_OP_SUM_ROWS: case GGML_OP_GLU:
            case GGML_OP_ADD: case GGML_OP_MUL:
                break;
            case GGML_OP_CLAMP:
                clamp_min = ggml_get_op_params_f32(t, 0);
                break;
            case GGML_OP_DIV:
                n_div++;
                break;
            case GGML_OP_SOFT_MAX: {
                float scale, max_bias;
                memcpy(&scale, (const float *) t->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) t->op_params + 1, sizeof(float));
                if (t->src[1] != nullptr || scale != 1.0f || max_bias != 0.0f) P60_MEGA_FAIL;
                n_softmax++;
                break;
            }
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(t) != GGML_UNARY_OP_SIGMOID) P60_MEGA_FAIL;
                break;
            case GGML_OP_MUL_MAT:
                if      (p60_is_weight(t->src[0], il, "ffn_gate_inp.weight"))       router = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_gate_inp_shexp.weight")) sgate  = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_gate_shexp.weight"))     sg     = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_up_shexp.weight"))       su     = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_down_shexp.weight"))     sd     = t->src[0];
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_MUL_MAT_ID:
                if      (p60_is_weight(t->src[0], il, "ffn_gate_exps.weight")) gate = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_up_exps.weight"))   up   = t->src[0];
                else if (p60_is_weight(t->src[0], il, "ffn_down_exps.weight")) down = t->src[0];
                else P60_MEGA_FAIL;
                ids = t->src[2];
                if (t->src[1]->ne[2] != T) P60_MEGA_FAIL;
                break;
            default:
                P60_MEGA_FAIL;
        }
    }
    const ggml_tensor * add = g->nodes[e];
    if (!router || !sgate || !gate || !up || !down || !sg || !su || !sd || !ids || n_softmax != 1 || n_div != 1 ||
            T < 1 || T > 6 || ids->ne[0] != 8 || ids->ne[1] != T ||
            !p60_mat_f32ish(router, 2048, 256) || !p60_mat_f32ish(sgate, 2048, 1) ||
            !gate || !up || gate->type != up->type || (gate->type == GGML_TYPE_Q5_K && down->type != GGML_TYPE_Q6_K) ||
            !(p60_mat(gate, GGML_TYPE_Q4_K, 2048, 512, 256) || p60_mat(gate, GGML_TYPE_Q5_K, 2048, 512, 256)) ||
            !(p60_mat(up, GGML_TYPE_Q4_K, 2048, 512, 256) || p60_mat(up, GGML_TYPE_Q5_K, 2048, 512, 256)) ||
            !(p60_mat(down, GGML_TYPE_Q5_K, 512, 2048, 256) || p60_mat(down, GGML_TYPE_Q6_K, 512, 2048, 256)) ||
            !p60_mat(sg, GGML_TYPE_Q8_0, 2048, 512) || !p60_mat(su, GGML_TYPE_Q8_0, 2048, 512) || !p60_mat(sd, GGML_TYPE_Q8_0, 512, 2048) ||
            !p60_f32_vec(nmul->src[1], 2048) || !p60_f32_vec(norm->src[0], 2048*T) || !p60_f32_vec(add, 2048*T) ||
            !p60_range_private(g, i, e, add)) {
        P60_MEGA_FAIL;
    }
    if (dry) {
        return e - i;
    }
    ggml_cuda_p60_mega_moe_args a = {};
    a.x_in = (const float *) norm->src[0]->data; a.x_out = (float *) add->data;
    a.norm = (const float *) nmul->src[1]->data;
    memcpy(&a.eps, norm->op_params, sizeof(float));
    a.router = p60_f32_weight(ctx, router); a.sgate = p60_f32_weight(ctx, sgate);
    a.gate = (const char *) gate->data; a.up = (const char *) up->data; a.down = (const char *) down->data;
    a.sg = (const char *) sg->data; a.su = (const char *) su->data; a.sd = (const char *) sd->data;
    a.gate_type = gate->type; a.down_type = down->type;
    a.clamp = clamp_min;
    a.il = il;
    if (T == 1 && !ggml_cuda_p60_invar()) {
        ggml_cuda_p60_mega_moe(*ctx, a);
    } else {
        ggml_cuda_p60_mega_moe_t(*ctx, a, (int) T);
    }
    return e - i;
}

// full-attention half: attn_norm ... attn_residual, 1..6 tokens (p60-fa.cu)
static int p60_try_mega_attn(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, bool dry = false) {
    if (!ggml_cuda_info().devices[ctx->device].supports_cooperative_launch) {
        return 0;
    }
    const ggml_tensor * norm = g->nodes[i];
    const ggml_tensor * cur_t = nullptr;
    if (i + 2 >= g->n_nodes) {
        return 0;
    }
    const ggml_tensor * nmul = g->nodes[i + 1];
    if (nmul->op != GGML_OP_MUL || nmul->src[0] != norm || nmul->src[1] == nullptr) {
        return 0;
    }
    int il = -1;
    if (sscanf(nmul->src[1]->name, "blk.%d.attn_norm.weight", &il) != 1 || !p60_is_weight(nmul->src[1], il, "attn_norm.weight")) {
        return 0;
    }
    int e = -1;
    for (int k = i + 2; k < g->n_nodes && k < i + 60; k++) {
        if (g->nodes[k]->op == GGML_OP_ADD && (p60_is_node(g->nodes[k], "attn_residual", il) || p60_is_node(g->nodes[k], "mtp_attn_residual", il))) {
            e = k;
            break;
        }
    }
    if (e < 0) {
        return 0;
    }
    const ggml_tensor * qmm = nullptr, * kmm = nullptr, * vmm = nullptr, * omm = nullptr, * qn = nullptr, * kn = nullptr;
    const ggml_tensor * qrope = nullptr, * krope = nullptr, * ksr = nullptr, * vsr = nullptr, * fa = nullptr, * gmul = nullptr;
    const ggml_tensor * omm_out = nullptr, * res_in = nullptr;
    float eps_q = -1.0f, eps_k = -1.0f;
    for (int k = i + 2; k < e; k++) {
        const ggml_tensor * t = g->nodes[k];
        cur_t = t;
        switch (t->op) {
            case GGML_OP_RESHAPE: case GGML_OP_VIEW: case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: case GGML_OP_NONE:
            case GGML_OP_CONT:
                break;
            case GGML_OP_MUL_MAT:
                if      (p60_is_weight(t->src[0], il, "attn_q.weight"))      { qmm = t; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "attn_k.weight"))      { kmm = t; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "attn_v.weight"))      { vmm = t; if (t->src[1] != nmul) P60_MEGA_FAIL; }
                else if (p60_is_weight(t->src[0], il, "attn_output.weight")) { omm = t; }
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_RMS_NORM: {
                if (k + 1 >= e || g->nodes[k + 1]->op != GGML_OP_MUL || g->nodes[k + 1]->src[0] != t) P60_MEGA_FAIL;
                float eps;
                memcpy(&eps, t->op_params, sizeof(float));
                const ggml_tensor * w = g->nodes[k + 1]->src[1];
                if      (p60_is_weight(w, il, "attn_q_norm.weight")) eps_q = eps;
                else if (p60_is_weight(w, il, "attn_k_norm.weight")) eps_k = eps;
                else P60_MEGA_FAIL;
                break;
            }
            case GGML_OP_MUL:
                if      (p60_is_weight(t->src[1], il, "attn_q_norm.weight")) qn = t;
                else if (p60_is_weight(t->src[1], il, "attn_k_norm.weight")) kn = t;
                else if (t->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(t->src[1]) == GGML_UNARY_OP_SIGMOID) gmul = t;
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_ROPE:
                if      (qn && t->src[0] == qn) qrope = t;
                else if (kn && t->src[0] == kn) krope = t;
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_SET_ROWS:
                if      (krope && p60_view_root(t->src[0]) == krope) ksr = t;
                else if (vmm && p60_view_root(t->src[0]) == vmm)     vsr = t;
                else P60_MEGA_FAIL;
                break;
            case GGML_OP_FLASH_ATTN_EXT:
                fa = t;
                break;
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(t) != GGML_UNARY_OP_SIGMOID) P60_MEGA_FAIL;
                break;
            case GGML_OP_GET_ROWS:
                // Final layer (il == n_layer - 1) crops attn_output and residual via out_ids.
                // For single-token decode (T == 1, 1 output row), row 0 is the only valid index so
                // GET_ROWS is an exact identity copy.
                if (norm->src[0]->ne[1] == 1 && t->type == GGML_TYPE_F32 && t->ne[1] == 1 &&
                        t->src[1] && t->src[1]->type == GGML_TYPE_I32 && ggml_nelements(t->src[1]) == 1) {
                    if      (omm && t->src[0] == omm && !omm_out)       omm_out = t;
                    else if (t->src[0] == norm->src[0] && !res_in)      res_in  = t;
                    else P60_MEGA_FAIL;
                } else {
                    P60_MEGA_FAIL;
                }
                break;
            default:
                P60_MEGA_FAIL;
        }
    }
    const ggml_tensor * add = g->nodes[e];
    const int64_t T = norm->src[0]->ne[1];
    static const bool megat = getenv("GGML_CUDA_P60_MEGAT") == nullptr || atoi(getenv("GGML_CUDA_P60_MEGAT")) != 0;
    if (T > 1 && !megat) {
        P60_MEGA_FAIL;
    }
    if (!qmm || !kmm || !vmm || !omm || !qn || !kn || !qrope || !krope || !ksr || !vsr || !fa || !gmul || eps_q < 0.0f || eps_k < 0.0f ||
            T < 1 || T > 6 || (omm_out != nullptr) != (res_in != nullptr) ||
            add->src[1] != (res_in ? res_in : norm->src[0]) || add->src[0] != (omm_out ? omm_out : omm) || omm->src[1] != gmul) {
        P60_MEGA_FAIL;
    }
    const int32_t * rp = (const int32_t *) qrope->op_params;
    float ext_factor;
    memcpy(&ext_factor, rp + 7, sizeof(float));
    const int mode = rp[2];
    if (memcmp(qrope->op_params, krope->op_params, 16 * sizeof(int32_t)) != 0 || (mode != GGML_ROPE_TYPE_IMROPE && mode != GGML_ROPE_TYPE_MROPE) ||
            rp[15] != 0 || ext_factor != 0.0f || qrope->src[2] != nullptr || krope->src[2] != nullptr || qrope->src[1] != krope->src[1] ||
            qrope->src[1]->type != GGML_TYPE_I32 || ggml_nelements(qrope->src[1]) != 4*T || rp[1] <= 0 || rp[1] > 256 || rp[1] % 2 != 0 ||
            qrope->ne[0] != 256 || qrope->ne[1] != 16 || qrope->ne[2] != T || krope->ne[0] != 256 || krope->ne[1] != 2 || krope->ne[2] != T ||
            !ggml_is_contiguous(qrope) || !ggml_is_contiguous(krope)) {
        P60_MEGA_FAIL;
    }
    const ggml_tensor * kc = ksr->src[2] ? ksr->src[2] : p60_view_root(ksr), * vc = vsr->src[2] ? vsr->src[2] : p60_view_root(vsr);
    if (ksr->type != GGML_TYPE_F16 || vsr->type != GGML_TYPE_F16 || ksr->ne[0] != 512 || vsr->ne[0] != 512 ||
            ksr->src[1]->type != GGML_TYPE_I64 || vsr->src[1]->type != GGML_TYPE_I64 || ggml_nelements(ksr->src[1]) != T ||
            ggml_nelements(vsr->src[1]) != T || !ggml_is_contiguous(ksr->src[1]) || !ggml_is_contiguous(vsr->src[1]) ||
            ksr->src[0]->ne[0] != 512 || ksr->src[0]->ne[1] != T || vsr->src[0]->ne[0] != 512 || vsr->src[0]->ne[1] != T ||
            ksr->nb[0] != 2 || vsr->nb[0] != 2 || ksr->nb[1] % 16 != 0 || vsr->nb[1] % 16 != 0) {
        P60_MEGA_FAIL;
    }
    const ggml_tensor * Qf = fa->src[0], * Kf = fa->src[1], * Vf = fa->src[2], * mask = fa->src[3];
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) fa->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) fa->op_params + 2, sizeof(float));
    if (p60_view_root(Qf) != qrope || Kf->type != GGML_TYPE_F16 || Vf->type != GGML_TYPE_F16 || mask == nullptr || mask->type != GGML_TYPE_F16 ||
            fa->src[4] != nullptr || fa->src[6] != nullptr || fa->src[7] != nullptr || max_bias != 0.0f || softcap != 0.0f ||
            Kf->data < ksr->data || Vf->data < vsr->data || p60_view_root(Kf) != p60_view_root(ksr) || p60_view_root(Vf) != p60_view_root(vsr) ||
            Kf->ne[0] != 256 || Kf->ne[2] != 2 || Vf->ne[0] != 256 || Vf->ne[2] != 2 || Kf->ne[1] != Vf->ne[1] ||
            Kf->nb[1] != ksr->nb[1] || Vf->nb[1] != vsr->nb[1] || Kf->nb[2] != 512 || Vf->nb[2] != 512 ||
            mask->ne[0] < Kf->ne[1] || mask->ne[1] < T || mask->nb[0] != 2 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            ((uintptr_t) Kf->data) % 16 != 0 || ((uintptr_t) Vf->data) % 16 != 0 || p60_view_root(gmul->src[0]) != fa) {
        P60_MEGA_FAIL;
    }
    GGML_UNUSED(kc); GGML_UNUSED(vc);
    if (!p60_mat(qmm->src[0], GGML_TYPE_Q8_0, 2048, 8192) || !p60_mat(kmm->src[0], GGML_TYPE_Q8_0, 2048, 512) ||
            !p60_mat(vmm->src[0], GGML_TYPE_Q8_0, 2048, 512) || !p60_mat(omm->src[0], GGML_TYPE_Q8_0, 4096, 2048) ||
            !p60_f32_vec(nmul->src[1], 2048) || !p60_f32_vec(qn->src[1], 256) || !p60_f32_vec(kn->src[1], 256) ||
            !p60_f32_vec(norm->src[0], 2048*T) || !p60_f32_vec(add, 2048*T) || !p60_range_private(g, i, e, add)) {
        P60_MEGA_FAIL;
    }
    if (dry) {
        return e - i;
    }
    ggml_cuda_p60_mega_attn_args a = {};
    a.x_in = (const float *) norm->src[0]->data; a.x_out = (float *) add->data;
    a.attn_norm = (const float *) nmul->src[1]->data;
    memcpy(&a.eps_norm, norm->op_params, sizeof(float));
    a.wq = (const char *) qmm->src[0]->data; a.wk = (const char *) kmm->src[0]->data;
    a.wv = (const char *) vmm->src[0]->data; a.wo = (const char *) omm->src[0]->data;
    a.q_norm = (const float *) qn->src[1]->data; a.k_norm = (const float *) kn->src[1]->data;
    a.eps_q = eps_q; a.eps_k = eps_k;
    a.pos = (const int32_t *) qrope->src[1]->data;
    a.n_dims = rp[1];
    memcpy(a.sections, rp + 11, 4 * sizeof(int32_t));
    a.imrope = mode == GGML_ROPE_TYPE_IMROPE;
    memcpy(&a.freq_base,   rp + 5, sizeof(float));
    memcpy(&a.freq_scale,  rp + 6, sizeof(float));
    memcpy(&a.attn_factor, rp + 8, sizeof(float));
    a.k_cache = (half *) ksr->data; a.k_row = ksr->nb[1] / 2; a.k_idx = (const int64_t *) ksr->src[1]->data;
    a.v_cache = (half *) vsr->data; a.v_row = vsr->nb[1] / 2; a.v_idx = (const int64_t *) vsr->src[1]->data;
    a.k_attn = (const half *) Kf->data; a.v_attn = (const half *) Vf->data;
    a.n_kv = (int) Kf->ne[1];
    a.mask = (const half *) mask->data; a.mask_row = mask->nb[1] / 2;
    a.scale = scale;
    ggml_cuda_p60_mega_attn(*ctx, a, (int) T);
    return e - i;
}

#undef P60_MEGA_FAIL
