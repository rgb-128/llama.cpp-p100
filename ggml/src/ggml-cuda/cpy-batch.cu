#include "cpy-batch.cuh"

#define CPY_BATCH_MAX 8

struct cpy_batch_args {
    const char * src[CPY_BATCH_MAX];
    char *       dst[CPY_BATCH_MAX];
    int64_t ne0, ne1, ne2, ne3;
    int64_t snb0, snb1, snb2, snb3;
};

template <int NE0>
static __global__ void k_cpy_batch_rows_f32(const cpy_batch_args a, const int nrows, const int ne0_rt) {
    const int row = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const char * src_base = a.src[0];
    char *       dst_base = a.dst[0];
    const int    ky       = (int) blockIdx.y;
#pragma unroll
    for (int k = 1; k < CPY_BATCH_MAX; ++k) {
        if (ky == k) {
            src_base = a.src[k];
            dst_base = a.dst[k];
        }
    }
    const int     cols = NE0 > 0 ? NE0 : ne0_rt;
    const float * s    = (const float *) (src_base + (int64_t) row * a.snb1);
    float *       d    = (float *) dst_base + (int64_t) row * cols;
    if constexpr (NE0 > 0) {
#pragma unroll
        for (int c = 0; c < NE0; ++c) {
            d[c] = s[c];
        }
    } else {
        for (int c = 0; c < ne0_rt; ++c) {
            d[c] = s[c];
        }
    }
}

static __global__ void k_cpy_batch_f32(const cpy_batch_args a, const int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int k = blockIdx.y;
    const int64_t i0 = idx % a.ne0;
    int64_t r = idx / a.ne0;
    const int64_t i1 = r % a.ne1; r /= a.ne1;
    const int64_t i2 = r % a.ne2;
    const int64_t i3 = r / a.ne2;
    const float v = *(const float *) (a.src[k] + i0*a.snb0 + i1*a.snb1 + i2*a.snb2 + i3*a.snb3);
    ((float *) a.dst[k])[idx] = v; // contiguous destination, in the source's element order (ggml_cpy)
}

int ggml_cuda_try_cpy_batch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * s = getenv("GGML_CUDA_CPY_BATCH");
        return !s || atoi(s) != 0;
    }();
    const ggml_tensor * c0 = cgraph->nodes[i];
    if (!enabled || c0->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * s0 = c0->src[0];
    const ggml_tensor * d0 = c0->src[1];
    if (s0->type != GGML_TYPE_F32 || d0->type != GGML_TYPE_F32 || s0->view_src == nullptr || d0->view_src == nullptr ||
            (c0->flags & GGML_TENSOR_FLAG_OUTPUT) || s0->view_src == d0->view_src) {
        return 0;
    }
    cpy_batch_args a = {};
    int n = 0;
    int last = i;
    for (int j = i; j < cgraph->n_nodes && n < CPY_BATCH_MAX; ++j) {
        const ggml_tensor * c = cgraph->nodes[j];
        if (j > i && (c->op == GGML_OP_VIEW || c->op == GGML_OP_RESHAPE || c->op == GGML_OP_NONE)) {
            continue; // views between the copies
        }
        if (c->op != GGML_OP_CPY || (c->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            break;
        }
        const ggml_tensor * s = c->src[0];
        const ggml_tensor * d = c->src[1];
        if (s->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 || s->view_src != s0->view_src || d->view_src != d0->view_src ||
                !ggml_are_same_shape(s, s0) || !ggml_are_same_shape(d, d0) || !ggml_is_contiguous(d) ||
                ggml_nelements(d) != ggml_nelements(s) ||
                memcmp(s->nb, s0->nb, sizeof(s->nb)) != 0 || memcmp(d->nb, d0->nb, sizeof(d->nb)) != 0) {
            break;
        }
        a.src[n] = (const char *) s->data;
        a.dst[n] = (char *) d->data;
        ++n;
        last = j;
    }
    if (n < 2) {
        return 0;
    }
    a.ne0 = s0->ne[0]; a.ne1 = s0->ne[1]; a.ne2 = s0->ne[2]; a.ne3 = s0->ne[3];
    a.snb0 = s0->nb[0]; a.snb1 = s0->nb[1]; a.snb2 = s0->nb[2]; a.snb3 = s0->nb[3];
    const int64_t ne = ggml_nelements(s0);
    // Fast per-row path when dim0 is contiguous and higher dims are dense wrt dim1 stride
    // (avoids 3x 64-bit runtime divisions per element).
    const bool src_rows = a.snb0 == (int64_t) sizeof(float) && a.snb2 == a.ne1 * a.snb1 && a.snb3 == a.ne2 * a.snb2;
    const int64_t nrows64 = (src_rows && a.ne0 > 0 && ne % a.ne0 == 0) ? (ne / a.ne0) : 0;
    if (nrows64 > 0 && nrows64 <= INT_MAX) {
        const dim3 rgrid((unsigned) ((nrows64 + 255) / 256), n);
        const int  nr = (int) nrows64;
        switch (a.ne0) {
            case 1: k_cpy_batch_rows_f32<1><<<rgrid, 256, 0, ctx.stream()>>>(a, nr, 0); break;
            case 2: k_cpy_batch_rows_f32<2><<<rgrid, 256, 0, ctx.stream()>>>(a, nr, 0); break;
            case 3: k_cpy_batch_rows_f32<3><<<rgrid, 256, 0, ctx.stream()>>>(a, nr, 0); break;
            case 4: k_cpy_batch_rows_f32<4><<<rgrid, 256, 0, ctx.stream()>>>(a, nr, 0); break;
            default: k_cpy_batch_rows_f32<0><<<rgrid, 256, 0, ctx.stream()>>>(a, nr, (int) a.ne0); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return last - i;
    }
    const dim3 grid((unsigned) ((ne + 255)/256), n);
    k_cpy_batch_f32<<<grid, 256, 0, ctx.stream()>>>(a, ne);
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}
