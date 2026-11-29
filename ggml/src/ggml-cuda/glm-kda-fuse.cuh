#pragma once

// Bit-identical GLM-5.3-Flash (glm5next) KDA decode glue fusion kernels.
// Adapted from poisonxa16/pxa (MIT License).
//   bit0 GATE    : ADD(g1, dt_b) -> MUL(., A) -> SCALE -> SIGMOID -> SCALE -> CONT(permute)  (6 launches -> 1)
//   bit1 OUTGATE : SIGMOID(g2) -> MUL(o, .) -> CONT                                          (3 launches -> 1)
// Every intermediate operation uses explicit IEEE rounding (__fadd_rn, __fmul_rn, __fmaf_rn)
// matching the per-node kernels bit-for-bit.

#include "common.cuh"
#include "glm-kda-match.h"

static __global__ void k_ggml_cuda_glm_kda_gate(const ggml_cuda_glm_kda_gate_match m) {
    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= m.n) {
        return;
    }
    const int64_t e = ggml_cuda_glm_kda_gate_src_index(m, k);
    float v = __fadd_rn(m.g[e], m.dtb[e % m.n0]);
    v = __fmul_rn(v, m.A[(e / m.hd) % m.nh]);
    v = __fmaf_rn(m.s1_scale, v, m.s1_bias);
    v = 1.0f / (1.0f + expf(-v));
    v = __fmaf_rn(m.s2_scale, v, m.s2_bias);
    m.dst[k] = v;
}

struct ggml_cuda_glm_kda_gate_fd {
    uint3 ne0, ne1, ne2, n0, hd, nh;
};

static __global__ void k_ggml_cuda_glm_kda_gate_i32(
        const ggml_cuda_glm_kda_gate_match m,
        const ggml_cuda_glm_kda_gate_fd fd) {
    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= m.n) {
        return;
    }
    uint2 q = fast_div_modulo((uint32_t) k, fd.ne0); const uint32_t i0 = q.y;
    q = fast_div_modulo(q.x, fd.ne1);                const uint32_t i1 = q.y;
    q = fast_div_modulo(q.x, fd.ne2);                const uint32_t i2 = q.y, i3 = q.x;
    const uint32_t e = (uint32_t) (m.offs + (int64_t) i0*m.nb[0] + (int64_t) i1*m.nb[1] +
                                   (int64_t) i2*m.nb[2] + (int64_t) i3*m.nb[3]);
    float v = __fadd_rn(m.g[e], m.dtb[fastmodulo(e, fd.n0)]);
    v = __fmul_rn(v, m.A[fastmodulo(fastdiv(e, fd.hd), fd.nh)]);
    v = __fmaf_rn(m.s1_scale, v, m.s1_bias);
    v = 1.0f / (1.0f + expf(-v));
    v = __fmaf_rn(m.s2_scale, v, m.s2_bias);
    m.dst[k] = v;
}

static __global__ void k_ggml_cuda_glm_kda_outgate(
        const float * __restrict__ o,
        const float * __restrict__ g,
        float * dst,
        const int64_t n) {
    const int64_t k = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= n) {
        return;
    }
    const float s = 1.0f / (1.0f + expf(-g[k]));
    dst[k] = __fmul_rn(o[k], s);
}

static inline bool ggml_cuda_glm_kda_on_dev(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    const ggml_tensor * b = t->view_src ? t->view_src : t;
    if (!b->buffer || !ggml_backend_buffer_is_cuda(b->buffer)) {
        return false;
    }
    return ((const ggml_backend_cuda_buffer_context *) b->buffer->context)->device == ctx.device;
}

static inline bool ggml_cuda_glm_kda_span_ok(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i0, int i1) {
    for (int k = i0; k <= i1; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (!ggml_cuda_glm_kda_is_noop(n) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (!ggml_cuda_glm_kda_on_dev(ctx, n)) {
            return false;
        }
    }
    return true;
}

static inline bool ggml_cuda_glm_kda_disjoint(const ggml_tensor * d, const ggml_tensor * s) {
    const ggml_tensor * db = d->view_src ? d->view_src : d;
    const ggml_tensor * sb = s->view_src ? s->view_src : s;
    if (!d->data || !s->data || db->buffer != sb->buffer) {
        return true;
    }
    const char * d0 = (const char *) d->data;
    const char * d1 = d0 + ggml_nbytes(d);
    const char * s0 = (const char *) s->data;
    const char * s1 = s0 + ggml_nbytes(s);
    return d1 <= s0 || s1 <= d0;
}

static inline bool ggml_cuda_glm_kda_no_shifted_overlap(const ggml_tensor * d, const ggml_tensor * s) {
    if (d->data == s->data) {
        return true;
    }
    return ggml_cuda_glm_kda_disjoint(d, s);
}

// Returns relative node skip delta (m.last - i > 0) when fused, or 0 if not matched.
static int ggml_cuda_try_glm_kda_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const int mask = ggml_cuda_glm_kda_fuse_mask_env();
    if (mask == 0) {
        return 0;
    }
    const ggml_tensor * head = cgraph->nodes[i];
    if ((mask & 1) && head->op == GGML_OP_ADD) {
        ggml_cuda_glm_kda_gate_match m;
        if (!ggml_cuda_glm_kda_match_gate(cgraph, i, m)) {
            return 0;
        }
        if (!ggml_cuda_glm_kda_span_ok(ctx, cgraph, i, m.last) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.add->src[0]) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.add->src[1]) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.mul->src[1]) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.cont)) {
            return 0;
        }
        if (!ggml_cuda_glm_kda_disjoint(m.cont, m.add->src[0]) ||
            !ggml_cuda_glm_kda_disjoint(m.cont, m.add->src[1]) ||
            !ggml_cuda_glm_kda_disjoint(m.cont, m.mul->src[1])) {
            return 0;
        }
        const int64_t blocks = (m.n + 255) / 256;
        if (m.n <= INT32_MAX && ggml_nelements(m.add) <= INT32_MAX &&
            m.ne[0] > 0 && m.ne[1] > 0 && m.ne[2] > 0 && m.n0 > 0 && m.hd > 0 && m.nh > 0) {
            const ggml_cuda_glm_kda_gate_fd fd = {
                init_fastdiv_values((uint32_t) m.ne[0]), init_fastdiv_values((uint32_t) m.ne[1]),
                init_fastdiv_values((uint32_t) m.ne[2]), init_fastdiv_values((uint32_t) m.n0),
                init_fastdiv_values((uint32_t) m.hd),    init_fastdiv_values((uint32_t) m.nh)
            };
            k_ggml_cuda_glm_kda_gate_i32<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(m, fd);
        } else {
            k_ggml_cuda_glm_kda_gate<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(m);
        }
        CUDA_CHECK(cudaGetLastError());
        return m.last - i;
    }
    if ((mask & 2) && head->op == GGML_OP_UNARY && ggml_get_unary_op(head) == GGML_UNARY_OP_SIGMOID) {
        ggml_cuda_glm_kda_outgate_match m;
        if (!ggml_cuda_glm_kda_match_outgate(cgraph, i, m)) {
            return 0;
        }
        const ggml_tensor * o = m.mul->src[0] == m.sig ? m.mul->src[1] : m.mul->src[0];
        if (!ggml_cuda_glm_kda_span_ok(ctx, cgraph, i, m.last) ||
            !ggml_cuda_glm_kda_on_dev(ctx, o) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.sig->src[0]) ||
            !ggml_cuda_glm_kda_on_dev(ctx, m.cont)) {
            return 0;
        }
        if (!ggml_cuda_glm_kda_no_shifted_overlap(m.cont, o) ||
            !ggml_cuda_glm_kda_no_shifted_overlap(m.cont, m.sig->src[0])) {
            return 0;
        }
        const int64_t blocks = (m.n + 255) / 256;
        k_ggml_cuda_glm_kda_outgate<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(m.o, m.g, m.dst, m.n);
        CUDA_CHECK(cudaGetLastError());
        return m.last - i;
    }
    return 0;
}
