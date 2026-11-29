This tree is a fork of ggml-org/llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
All code in this repository is open-source MIT and carries patches and derived kernels from:

- Kmic-68/llama.cpp, branch p100-optimizations (MIT). Copyright (c) 2026 Kmic-68 and
  contributors (git authors Kaden, Tyler/Keoian, kane/KaneQuah). Pascal (sm_60) matvec,
  flash-attention, fold-GEMM, opt-in register-renamed sm_60 SASS cubins, gated-delta-net,
  GLM KDA fusion, and Inkling-2 indexed-bias FlashAttention / tensor-split foundations, plus
  fixed-width speculative verify, MTP draft vocab handling, and server padded verify.
- sbendhiba/llama-cpp-pascal-patches (MIT). Persistent cooperative sm_60 layer halves
  (p60-mega.cu, p60-mega-t.cu, p60-fa.cu, p60-mt.cuh, p60-mega-match.cuh), vec_dot_q6_K_q8_1_p100
  (vdr=4), and LLAMA_MMVQ_MMID_MAX MoE MMVQ batch cap.
- qr0n/p100-llama-cpp (MIT). Subnormal-FP16x2 GP100 matvec design (mmvq-gp100.cu / .cuh),
  batched copy (cpy-batch.cu), Pascal top-k (top-k.cu), and Pascal MMQ tile tuning.
- junkgpulab/llama.cpp-p100 (MIT). Padded speculative-verify NaN fix, GDN in-place gather buffer
  fix, compact KQ mask scoping to qwen35, per-card MoE cache budget, and initial sm_60 CMake preset.
- poisonxa16/PXA (MIT host utility code only; zero closed-source PXQN binaries). Multi-socket
  NUMA interleaving design adapted in src/llama-numa-il.h.
- JonathanColetti: the DFlash2 draft head for Qwen3.8-27B used with --spec-type draft-dflash
  (weights, not code; license per the model card).
- ISTA-DASLab: the GSQ-RCO quantisation of Qwen3.8-Flash-Next (weights).
- ggml-org: llama.cpp and ggml themselves, including the upstream DFlash, DSpark, MTP, Gemma-4,
  LFM2.5, Inkling-2, Flint, Qwen3.8, and Qwen4Exp implementations this fork builds on.

The MIT permission notice in LICENSE applies to all of the above code.
