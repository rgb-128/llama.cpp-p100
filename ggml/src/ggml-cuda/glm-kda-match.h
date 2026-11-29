#pragma once

// Bit-identical pattern matcher for GLM-5.3-Flash (glm5next) KDA decode glue chains:
//   GATE    (bit0): ADD(g1, ssm_dt_b) -> MUL(., A) -> SCALE -> SIGMOID -> SCALE -> CONT(permute)  (6 -> 1)
//   OUTGATE (bit1): SIGMOID(g2) -> MUL(o, .) -> CONT                                              (3 -> 1)
//
// Adapted from poisonxa16/pxa (MIT License).
// GGML_CUDA_FUSE_GLM_KDA: unset/1/3 = both (default ON), 0 = off, 2 = outgate only.

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define GGML_GLM_KDA_HD __host__ __device__
#else
#define GGML_GLM_KDA_HD
#endif

static inline int ggml_cuda_glm_kda_fuse_mask_env(void) {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_FUSE_GLM_KDA");
        if (!e || !*e) {
            return 3;
        }
        const int v = atoi(e);
        if (v <= 0) {
            return 0;
        }
        return v == 1 ? 3 : (v & 3);
    }();
    return m;
}

static inline bool ggml_cuda_glm_kda_is_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static inline int ggml_cuda_glm_kda_next_real(const ggml_cgraph * g, int j) {
    for (int k = j + 1; k < g->n_nodes; ++k) {
        if (!ggml_cuda_glm_kda_is_noop(g->nodes[k])) {
            return k;
        }
    }
    return -1;
}

static inline bool ggml_cuda_glm_kda_f32c(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static inline bool ggml_cuda_glm_kda_consumers_scan(
        const ggml_cgraph * g, int i, const ggml_tensor * t,
        const ggml_tensor * const * allowed, int n_allowed) {
    for (int j = i + 1; j < g->n_nodes; ++j) {
        const ggml_tensor * n = g->nodes[j];
        bool ok = false;
        for (int a = 0; a < n_allowed; ++a) {
            ok = ok || allowed[a] == n;
        }
        if (ok) {
            continue;
        }
        if (n->view_src == t) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] == t) {
                return false;
            }
        }
    }
    return true;
}

struct ggml_cuda_glm_kda_gate_match {
    int last;
    const ggml_tensor * add, * mul, * s1, * sig, * s2, * cont;
    const float * g, * dtb, * A;
    float * dst;
    int64_t n0;
    int64_t hd, nh;
    int64_t ne[4];
    int64_t nb[4];
    int64_t offs;
    int64_t n;
    float s1_scale, s1_bias, s2_scale, s2_bias;
};

struct ggml_cuda_glm_kda_outgate_match {
    int last;
    const ggml_tensor * sig, * mul, * cont;
    const float * o, * g;
    float * dst;
    int64_t n;
};

GGML_GLM_KDA_HD static inline int64_t ggml_cuda_glm_kda_gate_src_index(const ggml_cuda_glm_kda_gate_match & m, int64_t k) {
    int64_t r = k;
    const int64_t i0 = r % m.ne[0]; r /= m.ne[0];
    const int64_t i1 = r % m.ne[1]; r /= m.ne[1];
    const int64_t i2 = r % m.ne[2]; r /= m.ne[2];
    const int64_t i3 = r;
    return m.offs + i0*m.nb[0] + i1*m.nb[1] + i2*m.nb[2] + i3*m.nb[3];
}

static inline bool ggml_cuda_glm_kda_match_gate(const ggml_cgraph * g, int i, ggml_cuda_glm_kda_gate_match & m) {
    const ggml_tensor * add = g->nodes[i];
    if (add->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * a0 = add->src[0];
    const ggml_tensor * a1 = add->src[1];
    if (!ggml_cuda_glm_kda_f32c(add) || !ggml_cuda_glm_kda_f32c(a0) || !ggml_cuda_glm_kda_f32c(a1)) {
        return false;
    }
    if (!ggml_are_same_shape(a0, add) || a1->ne[0] != add->ne[0] || ggml_nrows(a1) != 1) {
        return false;
    }

    const int jm = ggml_cuda_glm_kda_next_real(g, i);
    if (jm < 0) {
        return false;
    }
    const ggml_tensor * mul = g->nodes[jm];
    if (mul->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * m0 = mul->src[0];
    const ggml_tensor * m1 = mul->src[1];
    if (!ggml_cuda_glm_kda_f32c(mul) || !ggml_cuda_glm_kda_f32c(m0) || !ggml_cuda_glm_kda_f32c(m1)) {
        return false;
    }
    const bool m0_view = m0 != add;
    if (m0_view && !(m0->view_src == add && m0->view_offs == 0 && m0->op == GGML_OP_RESHAPE)) {
        return false;
    }
    if (ggml_nelements(m0) != ggml_nelements(add) || !ggml_are_same_shape(m0, mul)) {
        return false;
    }
    if (m1->ne[0] != 1 || m1->ne[1] != mul->ne[1] || m1->ne[2] != 1 || m1->ne[3] != 1) {
        return false;
    }
    if (mul->ne[0]*mul->ne[1] != add->ne[0]) {
        return false;
    }

    const int j1 = ggml_cuda_glm_kda_next_real(g, jm);
    if (j1 < 0 || g->nodes[j1]->op != GGML_OP_SCALE || g->nodes[j1]->src[0] != mul) {
        return false;
    }
    const ggml_tensor * s1 = g->nodes[j1];
    const int j2 = ggml_cuda_glm_kda_next_real(g, j1);
    if (j2 < 0 || g->nodes[j2]->op != GGML_OP_UNARY || ggml_get_unary_op(g->nodes[j2]) != GGML_UNARY_OP_SIGMOID ||
        g->nodes[j2]->src[0] != s1) {
        return false;
    }
    const ggml_tensor * sig = g->nodes[j2];
    const int j3 = ggml_cuda_glm_kda_next_real(g, j2);
    if (j3 < 0 || g->nodes[j3]->op != GGML_OP_SCALE || g->nodes[j3]->src[0] != sig) {
        return false;
    }
    const ggml_tensor * s2 = g->nodes[j3];
    if (!ggml_cuda_glm_kda_f32c(s1) || !ggml_cuda_glm_kda_f32c(sig) || !ggml_cuda_glm_kda_f32c(s2)) {
        return false;
    }
    if (ggml_nelements(s1) != ggml_nelements(mul) || ggml_nelements(sig) != ggml_nelements(mul) ||
        ggml_nelements(s2) != ggml_nelements(mul)) {
        return false;
    }

    const int jc = ggml_cuda_glm_kda_next_real(g, j3);
    if (jc < 0 || g->nodes[jc]->op != GGML_OP_CONT) {
        return false;
    }
    const ggml_tensor * cont = g->nodes[jc];
    const ggml_tensor * v = cont->src[0];
    if (!ggml_cuda_glm_kda_f32c(cont) || !v || v->type != GGML_TYPE_F32) {
        return false;
    }
    if (!(v == s2 || v->view_src == s2)) {
        return false;
    }
    if (ggml_nelements(cont) != ggml_nelements(s2) || !ggml_are_same_shape(v, cont)) {
        return false;
    }
    const size_t offs_b = v == s2 ? 0 : v->view_offs;
    if (offs_b % sizeof(float)) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (v->nb[d] % sizeof(float)) {
            return false;
        }
    }

    const ggml_tensor * skipped[] = { add, m0_view ? m0 : nullptr, mul, s1, sig, s2 };
    for (const ggml_tensor * t : skipped) {
        if (t && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    {
        const ggml_tensor * allowed[16];
        int na = 0;
        if (m0_view) {
            allowed[na++] = m0;
        }
        allowed[na++] = mul;
        allowed[na++] = s1;
        allowed[na++] = sig;
        allowed[na++] = s2;
        allowed[na++] = cont;
        for (int k = j3 + 1; k < jc && na < 16; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (n->view_src == s2 && ggml_cuda_glm_kda_is_noop(n)) {
                allowed[na++] = n;
            }
        }
        for (const ggml_tensor * t : skipped) {
            if (t && !ggml_cuda_glm_kda_consumers_scan(g, i, t, allowed, na)) {
                return false;
            }
        }
        for (int k = j3 + 1; k < jc; ++k) {
            const ggml_tensor * n = g->nodes[k];
            if (n->view_src == s2 && !ggml_cuda_glm_kda_consumers_scan(g, i, n, allowed, na)) {
                return false;
            }
        }
    }

    m.last = jc;
    m.add = add; m.mul = mul; m.s1 = s1; m.sig = sig; m.s2 = s2; m.cont = cont;
    m.g = (const float *) a0->data; m.dtb = (const float *) a1->data; m.A = (const float *) m1->data;
    m.dst = (float *) cont->data;
    m.n0 = add->ne[0]; m.hd = mul->ne[0]; m.nh = mul->ne[1];
    for (int d = 0; d < 4; ++d) {
        m.ne[d] = cont->ne[d];
        m.nb[d] = (int64_t) (v->nb[d] / sizeof(float));
    }
    m.offs = (int64_t) (offs_b / sizeof(float));
    m.n = ggml_nelements(cont);
    memcpy(&m.s1_scale, (const float *) s1->op_params + 0, sizeof(float));
    memcpy(&m.s1_bias,  (const float *) s1->op_params + 1, sizeof(float));
    memcpy(&m.s2_scale, (const float *) s2->op_params + 0, sizeof(float));
    memcpy(&m.s2_bias,  (const float *) s2->op_params + 1, sizeof(float));

    const int64_t n_chain = ggml_nelements(add);
    int64_t lo = m.offs, hi = m.offs;
    for (int d = 0; d < 4; ++d) {
        const int64_t span = (m.ne[d] - 1)*m.nb[d];
        if (span < 0) {
            lo += span;
        } else {
            hi += span;
        }
    }
    if (lo < 0 || hi >= n_chain) {
        return false;
    }
    return true;
}

static inline bool ggml_cuda_glm_kda_match_outgate(const ggml_cgraph * g, int i, ggml_cuda_glm_kda_outgate_match & m) {
    const ggml_tensor * sig = g->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (!ggml_cuda_glm_kda_f32c(sig) || !ggml_cuda_glm_kda_f32c(sig->src[0]) ||
        ggml_nelements(sig->src[0]) != ggml_nelements(sig)) {
        return false;
    }
    const int jm = ggml_cuda_glm_kda_next_real(g, i);
    if (jm < 0 || g->nodes[jm]->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * mul = g->nodes[jm];
    const ggml_tensor * o = mul->src[1] == sig ? mul->src[0] : (mul->src[0] == sig ? mul->src[1] : nullptr);
    if (!o || o == sig) {
        return false;
    }
    if (!ggml_cuda_glm_kda_f32c(mul) || !ggml_cuda_glm_kda_f32c(o)) {
        return false;
    }
    if (!ggml_are_same_shape(o, mul) || !ggml_are_same_shape(sig, mul)) {
        return false;
    }
    const int jc = ggml_cuda_glm_kda_next_real(g, jm);
    if (jc < 0 || g->nodes[jc]->op != GGML_OP_CONT || g->nodes[jc]->src[0] != mul) {
        return false;
    }
    const ggml_tensor * cont = g->nodes[jc];
    if (!ggml_cuda_glm_kda_f32c(cont) || ggml_nelements(cont) != ggml_nelements(mul)) {
        return false;
    }
    if ((sig->flags | mul->flags) & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    const ggml_tensor * a_sig[] = { mul };
    const ggml_tensor * a_mul[] = { cont };
    if (!ggml_cuda_glm_kda_consumers_scan(g, i, sig, a_sig, 1) ||
        !ggml_cuda_glm_kda_consumers_scan(g, jm, mul, a_mul, 1)) {
        return false;
    }
    m.last = jc;
    m.sig = sig; m.mul = mul; m.cont = cont;
    m.o = (const float *) o->data; m.g = (const float *) sig->src[0]->data;
    m.dst = (float *) cont->data;
    m.n = ggml_nelements(cont);
    return true;
}
