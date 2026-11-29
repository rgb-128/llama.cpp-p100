This tree is a fork of ggml-org/llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
All code in this repository is open-source MIT and carries patches and derived kernels from:

- Kmic-68/llama.cpp, branches p100-optimizations and p100-moe (MIT). Copyright (c) 2026 Kmic-68 and
  contributors (git authors Kaden, Tyler/Keoian, kane/KaneQuah). Pascal (sm_60) matvec,
  flash-attention, fold-GEMM (including 4-chunk exchange overlap, mixed-quant pairing, and
  wide-K min_rows tuning), gated-delta-net, GLM KDA fusion, pool-staged TOPK_MOE fusion,
  MTP catch-up cropping, and Inkling-2 indexed-bias FlashAttention / tensor-split foundations,
  plus fixed-width speculative verify, MTP draft vocab handling, and server padded verify.
  (Precompiled SASS cubin blobs were removed in v2026.11-pascal-r4 so the entire tree builds
  100% from C++/CUDA source.)
- sbendhiba/llama-cpp-pascal-patches (MIT). Persistent cooperative sm_60 layer halves
  (p60-mega.cu, p60-mega-t.cu, p60-fa.cu, p60-mt.cuh, p60-mega-match.cuh), vec_dot_q6_K_q8_1_p100
  (vdr=4), and LLAMA_MMVQ_MMID_MAX MoE MMVQ batch cap.
- Mrinohk/qwen36-p100-patches (MIT). Qwen3.6 sm_60 persistent-kernel matching extensions
  (Q5_K/Q6_K 1-token MoE templates, final-layer out_ids identity match, ADD_NORM guard),
  p60_mul_mat_q8_0_t, MTP draft-vocab trimming, and penalty-aware sampling prefilter.
- qr0n/p100-llama-cpp (MIT). Subnormal-FP16x2 GP100 matvec design (mmvq-gp100.cu / .cuh),
  batched copy (cpy-batch.cu), Pascal top-k (top-k.cu), and Pascal MMQ tile tuning.
- junkgpulab/llama.cpp-p100 (MIT). Padded speculative-verify NaN fix, GDN in-place gather buffer
  fix, compact KQ mask scoping to qwen35, per-card MoE cache budget, and initial sm_60 CMake preset.
- rgb-128/project-maya (MIT). O(1) 4-way 3-gram lossless SuffixDrafter algorithm adapted into
  common/speculative.cpp (LLAMA_SPEC_SUFFIX=1) and GPU-local NUMA placement patterns.
- poisonxa16/PXA (MIT host utility code only; zero closed-source PXQN binaries). Multi-socket
  NUMA interleaving design adapted in src/llama-numa-il.h.
- JonathanColetti: the DFlash2 draft head for Qwen3.8-27B used with --spec-type draft-dflash
  (weights, not code; license per the model card).
- ISTA-DASLab: the GSQ-RCO quantisation of Qwen3.8-Flash-Next (weights).
- ggml-org: llama.cpp and ggml themselves, including the upstream DFlash, DSpark, MTP, Gemma-4,
  LFM2.5, Inkling-2, Flint, Qwen3.8, and Qwen4Exp implementations this fork builds on.

The MIT permission notice in LICENSE applies to all of the above code.
