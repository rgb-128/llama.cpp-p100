# Verification, Perplexity, and KL-Divergence Report

All optimizations in `llama.cpp-p100` (`p100-universal-2026`, `v2026.11-pascal-r3`) are **100% open-source MIT**, operate on **standard GGUF** models with zero repacking, and preserve full target-model intelligence (no router bias overrides, expert pruning, top-K truncation, or silent KV quantization).

Reproduce any gate below on your own hardware using:
- `./scripts/verify-pascal.sh --build-dir build-p100 [-m /path/to/model.gguf]`
- `./scripts/bench-pascal.sh --mode kld -m /path/to/model.gguf --corpus wikitext-2-raw/wiki.test.raw --gpus 0,1 --split tensor`
- `./scripts/bench-pascal.sh --mode mtp -m /path/to/model.gguf -d /path/to/draft.gguf --gpus 0,1 --split tensor`

## 1. WikiText-2 Perplexity & KL-Divergence Gate

Measured with `llama-perplexity -c 512 --chunks 20` (10,240 tokens of `wikitext-2-raw/wiki.test.raw`, `-fa on`), comparing default `llama.cpp-p100` (all Pascal fast paths ON) against a reference run with all Pascal fast paths disabled (`GGML_CUDA_P60_MEGA=0 GGML_CUDA_GP100_MMVQ=0 GGML_CUDA_P60_FAST_MV=0 GGML_CUDA_GEMM_FOLD=0 GGML_CUDA_MMID_F16=0 GGML_CUDA_MMVQ_F16=0 GGML_CUDA_ALLREDUCE=none`).

| Model (Standard GGUF) | Setup | Baseline PPL (All OFF) | Default PPL (All ON) | ΔPPL | Corr | Mean KLD | Median KLD | Same Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x P100 `-sm tensor` | `6.9223 ± 0.2396` | `6.9233 ± 0.2399` | `+0.0011 ± 0.0027` | `99.99%` | `0.000124` | `0.000077` | `99.33%` |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 2x P100 `-sm layer` | `6.6345 ± 0.2287` | `6.6411 ± 0.2294` | `+0.0066 ± 0.0092` | `99.92%` | `0.003172` | `0.001159` | `97.78%` |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS | 4x P100 `-sm tensor` | `2.3530 ± 0.0568` | **`2.3489 ± 0.0566`** | **`-0.0040 ± 0.0047`** | `99.65%` | `0.008421` | `0.001429` | `97.55%` |

### CPU FP32 Ground-Truth Comparison (`LFM2.5-24B-A2B`)

On `LFM2.5-24B-A2B` UD-Q4_K_XL (`shortconv` + MoE, 1x P100, `--chunks 5` against exact CPU FP32 `-ngl 0` ground truth), stock `cuBLAS` FP16 accumulation + `q8_1` MMQ drifts away from CPU FP32, whereas `llama.cpp-p100`'s prescaled FP32-folded `gemm-fold.cu` + FP16x2 `mmid-f16-p100.cu` stays **5.4x closer in PPL** and **41% lower in KLD**:

| Path vs CPU FP32 Ground Truth (`PPL = 17.0257 ± 1.6091`) | PPL | ΔPPL vs CPU FP32 | Mean KLD | Median KLD | Same Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stock baseline (all Pascal fast paths OFF: `cuBLAS` FP16 + `q8_1` MMQ) | `17.1991 ± 1.6263` | `+0.1733 ± 0.1519` | `0.027406` | `0.009526` | `93.26%` |
| **Default `llama.cpp-p100` (all Pascal fast paths ON)** | **`17.0577 ± 1.6118`** | **`+0.0320 ± 0.1091`** | **`0.016256`** | **`0.004909`** | **`95.37%`** |

Similarly, on `Qwen3.8-Flash-Next 177B`, `p60-fast-mv.cu` computes `Q8_0`, `Q2_0`, `IQ4_NL`, `BF16`, and `F32` projections directly against exact FP32 activations rather than 8-bit `q8_1` quantized activations, lowering WikiText-2 PPL (`2.3530 -> 2.3489`) while boosting MTP draft acceptance from `36.6%` to `45.7%+`.

## 2. Deterministic Greedy Speculative Parity

Tested via `./scripts/bench-pascal.sh --mode mtp` (`temperature=0.0`, 4 standardized prompts: `code`, `math`, `prose`, `edit`):

- **Plain vs MTP (`Qwen3.8-Flash-Next 177B` 4x `-sm tensor`, `max_tokens=128`):** Plain decode (`39.42 tps`), `n_max=3` (`48.89 tps`), `n_max=4` (`47.40 tps`), `n_max=6` (`LLAMA_SPEC_PAD=0` and `=1`) all produced **bit-exact identical output** (`md5=4132c8a2f4`).
- **MTP vs MTP + O(1) Suffix Front-End (`LLAMA_SPEC_SUFFIX=1`, `max_tokens=256`, 4/4 prompts):**
  - `Qwen3.8-27B` 2x (`SUFFIX=0` vs `SUFFIX=1` vs `SUFFIX=1 + LLAMA_MTP_DRAFT_VOCAB=32768`): **4/4 bit-exact identical MD5s** (`b49041a7`, `9c4799e8`, `3c756a1a`, `33d9ae8e`).
  - `Qwen3.8-Flash-Next 177B` 4x (`n_max=3`, `SUFFIX=0` vs `SUFFIX=1`): **4/4 bit-exact identical MD5s** (`0e2f05bb`, `e4c8a3e7`, `4587f320`, `b62df7cd`).
  - `Gemma-4-26B-A4B` 2x (`n_max=5`, `SUFFIX=0` vs `SUFFIX=1`): **4/4 bit-exact identical MD5s** (`63886eb0`, `b9179cdd`, `5a6f794f`, `cc734367`).

## 3. CUDA Kernel & Multi-GPU Op Verification

- `./scripts/verify-pascal.sh --build-dir build-p100` runs `test-backend-ops test -b CUDA0` across all 7 modified CUDA op families:
  `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `GET_ROWS`, `RMS_NORM`, and `SSM_CONV` — **100% PASS** (including all `NC=1..8` `p60-fast-mv` `Q8_0`/`BF16`/`F32` kernels and `K=128/256` `Q2_0`/`IQ4_NL` small-K `MUL_MAT_ID` kernels).
- Multi-GPU AllReduce parity checks pass across **2x, 3x, and 4x** Tesla P100 (`BAR1-P2P` vs mapped-RAM DDIO vs `GGML_CUDA_ALLREDUCE=none`).
- Secondary `sm_61` target (`-DCMAKE_CUDA_ARCHITECTURES=61`) builds cleanly from source.
