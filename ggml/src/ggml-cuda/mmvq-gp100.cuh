#pragma once

#include "common.cuh"

// GP100 (sm_60) subnormal-fp16 matrix-vector path for Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL.
// See mmvq-gp100.cu (derived from qr0n/p100-llama-cpp, MIT License).
// fusion: nullptr, or a plain gate/up/SWIGLU fusion (src0 = ffn_up, fusion->gate = ffn_gate, dst = the GLU output)
bool ggml_cuda_gp100_mmvq_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);

// Ensure the per-(device, stream) GP100 activation cache is allocated outside CUDA graph capture.
void ggml_cuda_gp100_mmvq_prepare(ggml_backend_cuda_context & ctx);

// Fused RMS_NORM * weight for a single row (or up to 8 rows when a matmul consumes mul) that also fills
// the GP100 activation cache for the matmuls that consume it. Returns false (nothing launched) when not applicable.
bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, bool multi_row);

// types with a GP100 kernel, so MMVQ gate/up/GLU fusion can be allowed on GP100 for them
static inline bool ggml_cuda_gp100_mmvq_fusable_type(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K;
}
