#pragma once

#include "common.cuh"

// Zero-repack GP100 (sm_60) roofline matrix-vector and small-K MoE kernels (standard GGUF, FP32 accum).
// Targets key P100 bottlenecks for both T=1 decode and T=2..8 speculative verify:
//   - Q8_0 (NC=1..8): coalesced 16B SMEM-staged magic-bias FP32 FMA for ANY K % 32 == 0
//                     (incl. K=320 hc_gate, K=640 ffn_shexp, and KS=4 Split-K K=10240 hc_down).
//   - Q6_K (opt-in):  coalesced 53-word warp-load + shuffle + direct FP32 SMEM dot.
//   - BF16 / F32 (NC=1..8): vectorized uint4/float4 narrow-row (nrows <= 64) & warp-per-row F32 (nrows <= 2048).
//   - MUL_MAT_ID small-K (K=128/256) for Q2_0 and IQ4_NL: 4-lanes/row, 8-rows/warp coalesced SMEM staging
//                     (eliminates 87.5% idle warp lanes and q8_1 quantize launch on sharded TP MoE down).

bool ggml_cuda_p60_mv_q8_0_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active);

bool ggml_cuda_p60_mv_q6_k_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                               const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active);

bool ggml_cuda_p60_mv_narrow_f_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, ggml_tensor * dst, int64_t ncols_active);

bool ggml_cuda_p60_mmid_smallk_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                   const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
