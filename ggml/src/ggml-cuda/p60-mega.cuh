#pragma once

#include "common.cuh"

// GGML_CUDA_P60_INVAR=1: single-token decode runs the multi-token (MTP verify) persistent kernels with T = 1, so a token
// gets bit-identical results whether it is decoded alone or verified in a batch of up to 6
static inline bool ggml_cuda_p60_invar() {
    static const bool on = getenv("GGML_CUDA_P60_INVAR") != nullptr && atoi(getenv("GGML_CUDA_P60_INVAR")) != 0;
    return on;
}

// Persistent single-token kernels for the Qwen3.5/3.6 MoE layer halves on sm_60 (GGML_CUDA_P60_MEGA=1).
// One cooperative launch runs a whole half of a layer: all blocks stay resident and sync with a grid barrier
// between phases, so the ~30 small kernels of a half become 3 phases.

// gated delta net half: attn_norm -> qkv (+ conv, silu, conv-state update), z, alpha, beta -> recurrence (+ state
// update) -> gated norm -> ssm_out -> residual add
struct ggml_cuda_p60_mega_gdn_args {
    const float * x_in;      // layer input [2048]
    float *       x_out;     // attn_residual [2048]
    const float * attn_norm; // [2048]
    float         eps_norm;
    const char *  qkv;       // Q8_0 [8192 rows of 2048]
    const char *  z;         // Q8_0 [4096 rows of 2048]
    const char *  out;       // Q8_0 [2048 rows of 4096]
    const float * alpha;     // [32 rows of 2048]
    const float * beta;      // [32 rows of 2048]
    const float * dt;        // [32]
    const float * a;         // [32]
    const float * conv;      // [8192][4]
    const float * snorm;     // [128]
    float         eps_l2;    // rms_norm eps of the q/k l2 norm
    float         scale_l2;  // scale after it
    float         eps_gn;    // rms_norm eps of the gated norm
    const float * cs_base;   // conv-state cache, row cs_ids[0] is read
    const int32_t * cs_ids;
    int64_t       cs_row;    // row stride in floats
    float *       cs_out;    // updated conv state
    const float * ss_base;   // recurrent-state cache, row ss_ids[0] is read
    const int32_t * ss_ids;
    int64_t       ss_row;
    float *       ss_out;    // updated recurrent state
    int           il;        // layer index (debug dumps)
};

// MoE half: post-attention norm -> router top-8 + shared expert gate -> expert gate/up + shared down -> expert down,
// weighted sum, shared expert -> residual add
struct ggml_cuda_p60_mega_moe_args {
    const float * x_in;   // attn_residual [2048]
    float *       x_out;  // l_out [2048]
    const float * norm;   // post_attention_norm [2048]
    float         eps;
    const float * router; // [256 rows of 2048]
    const float * sgate;  // [2048]
    const char *  gate;   // Q4_K [256][512 rows of 2048]
    const char *  up;     // Q4_K
    const char *  down;   // Q5_K [256][2048 rows of 512]
    const char *  sg;     // Q8_0 [512 rows of 2048]
    const char *  su;     // Q8_0
    const char *  sd;     // Q8_0 [2048 rows of 512]
    int           gate_type; // ggml_type of gate / up: Q4_K (Q5_K in some layers, multi-token kernel only)
    int           down_type; // Q5_K (Q6_K in some layers, multi-token kernel only)
    float         clamp;     // min of the expert weight sum (exact kernel only)
    int           il;        // layer index (debug dumps)
};

void ggml_cuda_p60_mega_gdn(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_gdn_args & args);
void ggml_cuda_p60_mega_moe(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args);

// multi-token versions (p60-mega-t.cu, n_tokens <= 6, MTP verify): x_in / x_out hold n_tokens rows. fp16 activations
// with HFMA2 products. The gdn version keeps n_snap recurrent-state snapshots (n_rs_seq + 1) as llama.cpp does for
// rollback: cs_out / ss_out point at slot 0, slot s is cs_slot / ss_slot floats further.
void ggml_cuda_p60_mega_moe_t(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_moe_args & args, int n_tokens);
void ggml_cuda_p60_mega_gdn_t(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_gdn_args & args, int n_tokens, int n_snap,
        int64_t cs_slot, int64_t ss_slot);

// Returns true if node i starts a persistent sm_60 layer half (dry-run match).
// Used by GGML_CUDA_FUSE_ADD_NORM so a trailing ADD never consumes a persistent half's leading RMS_NORM.
bool ggml_cuda_p60_mega_matches_at(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i);

// dense q8_0 MUL_MAT with K = 2048 and 2..6 columns (MTP verify: output layer, attention projections), fp16 x scaled
// as in mmvq-p60. Returns false if not applicable. Needs GGML_CUDA_P60_MEGA (on by default); GGML_CUDA_P60_Q8T=0 disables it.
bool ggml_cuda_p60_mul_mat_q8_0_t(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// flash attention for 2..6 query tokens (MTP verify), head size 256, GQA 8, f16 K/V, on sm_60 (p60-fa.cu): K/V are read
// once for all query rows. Returns false if not applicable. Needs GGML_CUDA_P60_MEGA (on by default); GGML_CUDA_P60_FA=0 disables it.
bool ggml_cuda_p60_flash_attn_t(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Full-attention half of a Qwen3.5/3.6 MoE layer for 1..6 tokens (p60-fa.cu): attn_norm -> q (+gate) / k / v
// projections -> q / k RMS norm -> M-RoPE -> k / v cache rows (f16) -> flash attention over the cache -> sigmoid gate
// -> output projection -> residual add. Three launches: a persistent pre kernel, the flash-attention kernel, a
// persistent post kernel.
struct ggml_cuda_p60_mega_attn_args {
    const float * x_in;      // layer input [T][2048]
    float *       x_out;     // attn_residual [T][2048]
    const float * attn_norm; // [2048]
    float         eps_norm;
    const char *  wq;        // Q8_0 [8192 rows of 2048]: per head 256 query rows, then 256 gate rows
    const char *  wk;        // Q8_0 [512 rows of 2048]
    const char *  wv;        // Q8_0 [512 rows of 2048]
    const char *  wo;        // Q8_0 [2048 rows of 4096]
    const float * q_norm;    // [256]
    const float * k_norm;    // [256]
    float         eps_q, eps_k;
    const int32_t * pos;     // [4][T] M-RoPE positions
    int           n_dims;    // rotated dims
    int           sections[4];
    bool          imrope;
    float         freq_base, freq_scale, attn_factor;
    half *        k_cache;   // row = one position, 2 heads x 256
    int64_t       k_row;     // row stride in halves
    const int64_t * k_idx;   // [T] cache rows to write
    half *        v_cache;
    int64_t       v_row;
    const int64_t * v_idx;
    const half *  k_attn;    // first row attended: the sequence's stream in a per-sequence cache, else k_cache
    const half *  v_attn;
    int           n_kv;      // positions attended (cache view length)
    const half *  mask;      // [T rows of n_kv] f16
    int64_t       mask_row;  // in halves
    float         scale;     // kq scale
};
void ggml_cuda_p60_mega_attn(ggml_backend_cuda_context & ctx, const ggml_cuda_p60_mega_attn_args & args, int n_tokens);

// MUL_MAT_ID of q4_K / q5_K experts for prompt processing with fp16 math (p60-moe-gemm.cu). Returns false if not
// applicable. Needs GGML_CUDA_P60_MEGA (on by default); GGML_CUDA_P60_MOE_GEMM=0 disables it.
bool ggml_cuda_p60_moe_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);
