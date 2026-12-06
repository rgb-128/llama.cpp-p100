# Verification, Accuracy Parity, Long-Context, and Peer Shootout Report

All kernels and host optimizations in `llama.cpp-p100` (`p100-universal-2026`, `v2026.12-pascal-r5`) compile **100% from pure C++/CUDA source** (MIT, zero precompiled SASS/cubin blobs), run on **standard unmodified GGUF** files, and preserve target-model distribution without router bias overrides, expert pruning, top-K truncation, or silent KV quantization.

Reproduce any gate below on your own hardware:
- CUDA ops + multi-GPU collectives: `./scripts/verify-pascal.sh --build-dir build-p100 -m /path/to/model.gguf`
- Benchmarks, MTP suite, and WikiText-2 KLD: `./scripts/bench-pascal.sh --mode bench|mtp|kld ...`
- 20-problem math+coding eval & `32K-240K` Needle-in-a-Haystack: `python3 ./scripts/eval-pascal.py --mode eval|needle ...`

## 1. Direct CPU FP32 (`-ngl 0`) Ground-Truth WikiText-2 KLD Gate

To test against an independent reference free of GPU kernel shortcuts, we first generated exact CPU FP32 (`-ngl 0`) logit baselines on `wikitext-2-raw/wiki.test.raw` (`-c 512`, `--chunks 10` = `5,120` tokens for `27B` and `35B`; `--chunks 5` = `2,560` tokens for `LFM2.5`), then measured both stock Pascal CUDA (all Pascal runtime fast paths OFF: `GGML_CUDA_P60_MEGA=0 GGML_CUDA_GP100_MMVQ=0 GGML_CUDA_P60_FAST_MV=0 GGML_CUDA_GEMM_FOLD=0 GGML_CUDA_MMID_F16=0 GGML_CUDA_MMVQ_F16=0 GGML_CUDA_ALLREDUCE=none`) and default `llama.cpp-p100` `r4` (all ON) directly against the CPU FP32 baseline.

| Model (Standard GGUF) | CPU FP32 PPL (`-ngl 0`) | Configuration | GPU PPL | ΔPPL vs CPU FP32 | Corr | Mean KLD | Median KLD | Same Top-1 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** UD-Q4_K_XL (2x tensor) | `7.3598 ± 0.3601` | Stock (Pascal fast paths OFF) | `7.3676` | `+0.0078 ± 0.0053` | `99.99%` | `0.000128` | `0.000081` | `99.020%` |
| **Qwen3.8-27B** UD-Q4_K_XL (2x tensor) | `7.3598 ± 0.3601` | **`llama.cpp-p100` `r4` (All ON)** | **`7.3633`** | **`+0.0036 ± 0.0046`** | **`99.99%`** | **`0.000027`** | **`0.000003`** | **`99.608%`** |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL (2x layer) | `7.0873 ± 0.3509` | Stock (Pascal fast paths OFF) | `7.0852` | `-0.0020 ± 0.0160` | `99.90%` | `0.003748` | `0.001185` | `97.490%` |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL (2x layer) | `7.0873 ± 0.3509` | **`llama.cpp-p100` `r4` (All ON)** | **`7.0955`** | **`+0.0082 ± 0.0124`** | **`99.94%`** | **`0.001962`** | **`0.000485`** | **`98.471%`** |
| **LFM2.5-24B-A2B** UD-Q4_K_XL (1x) | `17.0257 ± 1.6091` | Stock (Pascal fast paths OFF) | `17.1991` | `+0.1733 ± 0.1519` | `99.78%` | `0.027406` | `0.009526` | `93.26%` |
| **LFM2.5-24B-A2B** UD-Q4_K_XL (1x) | `17.0257 ± 1.6091` | **`llama.cpp-p100` `r4` (All ON)** | **`17.0577`** | **`+0.0320 ± 0.1091`** | **`99.93%`** | **`0.016256`** | **`0.004909`** | **`95.37%`** |

On every tested model, default `llama.cpp-p100` `r4` achieves **1.7x to 4.7x lower mean KLD**, **1.9x to 27x lower median KLD**, and **higher exact top-1 token agreement** with exact CPU FP32 than stock Pascal `llama.cpp`, because prescaled FP32-accumulated `gemm-fold.cu`, direct-FP32 `p60-fast-mv.cu`, and FP32-accumulated `p60-mega.cu` avoid the `cuBLAS` FP16 accumulation and `q8_1` activation-quantization drift present in stock CUDA paths.

### 20-Chunk (`10,240`-Token) Pascal ON vs OFF WikiText-2 KLD Gate

Measured with `llama-perplexity -c 512 --chunks 20 -fa on`:

| Model (Standard GGUF) | Setup | Baseline PPL (All OFF) | Default PPL (All ON) | ΔPPL | Corr | Mean KLD | Median KLD | Same Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x P100 `-sm tensor` | `6.9223 ± 0.2396` | `6.9233 ± 0.2399` | `+0.0011 ± 0.0027` | `99.99%` | `0.000124` | `0.000077` | `99.33%` |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 2x P100 `-sm layer` | `6.6345 ± 0.2287` | `6.6411 ± 0.2294` | `+0.0066 ± 0.0092` | `99.92%` | `0.003172` | `0.001159` | `97.78%` |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS | 4x P100 `-sm tensor` | `2.3530 ± 0.0568` | **`2.3489 ± 0.0566`** | **`-0.0040 ± 0.0047`** | `99.65%` | `0.008421` | `0.001429` | `97.55%` |

## 2. 20-Problem Deterministic Math + Executable Python Coding Eval Parity

Measured with `python3 ./scripts/eval-pascal.py --mode eval --no-think --max-tokens 1024` (`temperature=0.0`, `seed=42`, 10 multi-step word/algebra/number-theory problems + 10 Python programming tasks verified by executing real `assert` suites):

| Model & Configuration | Math | Coding (Unit Tests Executed) | Total | Agg Decode Speed | Peak Prompt Speed | Output Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.8-27B** 2x tensor (Pascal fast paths OFF, plain) | `10/10` | `10/10` | **`20/20`** | `37.26 tps` | `37.22 tps` | Reference baseline |
| **Qwen3.8-27B** 2x tensor (`r4` All ON + built-in MTP `n_max=4`) | `10/10` | `10/10` | **`20/20`** | **`74.66 tps`** | **`80.55 tps`** | `14/20` byte-exact MD5s, `20/20` identical pass |

## 3. Long-Context Zero-NaN Needle-in-a-Haystack (`32K-240K`)

Measured with `python3 ./scripts/eval-pascal.py --mode needle --no-think --max-tokens 64` (non-repeating chronological telemetry archive, exact unique passkey verbatim recall, explicit `NaN`/`Inf` check):

| Model & Setup | KV Cache | Context Tested | Depths | Pass | Prefill Speed | Decode Speed | Notes |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| **Qwen3.8-27B** 2x tensor (`-c 262144 -ub 2048`, built-in MTP `n_max=4`) | `q4_0` / `q4_0` | `31,828` tok | `0.15, 0.50, 0.85` | **`3/3`** | `424.5-435.4 tps` | `59.1-62.8 tps` | `91.7%` MTP acc, zero NaN |
| **Qwen3.8-27B** 2x tensor (`-c 262144 -ub 2048`, built-in MTP `n_max=4`) | `q4_0` / `q4_0` | `127,074` tok | `0.50` | **`1/1`** | `320.8 tps` | `55.84 tps` | `12/12` (`100%`) MTP acc, zero NaN |
| **Qwen3.6-35B-A3B** 2x layer (`-c 131072`, `FA_F16_KV_CHUNK=16384`) | `f16` / `f16` | `31,828` tok | `0.15, 0.50, 0.85` | **`3/3`** | `1347.6-1363.7 tps` | `90.8-92.8 tps` | Chunked `f16` FA, zero NaN |
| **Qwen3.6-35B-A3B** 2x layer (`-c 131072`, `FA_F16_KV_CHUNK=16384`) | `f16` / `f16` | `99,247` tok | `0.50` | **`1/1`** | `792.5 tps` | `69.13 tps` | Chunked `f16` FA, zero NaN |
| **Qwen3.6-35B-A3B** 2x layer (`-c 262144 -ub 2048`) | `q4_0` / `q4_0` | **`238,185` tok** | `0.50` | **`1/1`** | `453.8 tps` | `19.39 tps` | Exact `240K` recall, zero NaN |

## 4. CUDA Kernel Suite, Multi-GPU Collectives, Speculative Parity & `sm_61` Build

- **CUDA op suite (`./scripts/verify-pascal.sh --build-dir build-p100`):** **`9,339 / 9,339` PASS** on Tesla P100 (`CUDA0`):
  - `MUL_MAT`: `3,174/3,174` PASS
  - `MUL_MAT_ID`: `1,105/1,105` PASS
  - `FLASH_ATTN_EXT`: `4,522/4,522` PASS
  - `GATED_DELTA_NET`: `103/103` PASS
  - `GET_ROWS`: `239/239` PASS
  - `RMS_NORM`: `121/121` PASS
  - `SSM_CONV`: `75/75` PASS
- **Multi-GPU AllReduce parity:** Passes across **2x, 3x, and 4x** Tesla P100 (`BAR1-P2P` vs mapped-RAM DDIO vs butterfly `GGML_CUDA_ALLREDUCE=none`).
- **Deterministic greedy speculative & `r5` parity (`temp=0.0`, 4-prompt suite):**
  - `Qwen3.8-Flash-Next 177B` 4x (`max_tokens=128`): plain decode (`LLAMA_PLE_DIRECT=0` vs `=1`: `2/2` bit-exact identical MD5s `20a520d9bbe4` / `a91c3b2ef5ea`), MTP `n_max=3/4/6`, and `r4` vs `r5` (`56.3-56.9 tps` mean, `77.1 tps` peak edit) produce **4/4 bit-exact identical MD5s** (`0eeeb67dc7b9`, `77b5e2d26d14`, `6f5529b14a77`, `3ad3879380d9`).
  - `Qwen3.8-27B` 2x (`max_tokens=256`): `r4` baseline vs `r5` VRAM-aware single-GPU auto-pinned MTP (`52.3 tps` mean, GPU `backend_sampling`) produce **4/4 bit-exact identical MD5s** (`0a7e06d6f958`, `f38bd88b434a`, `5a60ac41f335`, `922ab1942d8a`).
  - `LLAMA_SPEC_SUFFIX=0` vs `=1` (`max_tokens=256`): **4/4 bit-exact identical MD5s** on `Qwen3.8-27B` 2x, `Qwen3.8-Flash-Next 177B` 4x, and `Gemma-4-26B-A4B` 2x.
- **Secondary `sm_61` target:** Clean pure-source build with `-DCMAKE_CUDA_ARCHITECTURES=61` (`llama-bench` and `llama-server`) verified with zero errors.

## 5. Same-Hardware Peer Shootout Methodology

All competing MIT standard-GGUF Tesla P100 forks were built with CUDA 12.4 (`-DCMAKE_CUDA_ARCHITECTURES=60`, `Release`) and benchmarked sequentially on the exact same Tesla P100-PCIE-16GB GPUs (`250W`, `715 MHz` HBM2, `1328 MHz` core) using identical GGUF files and identical commands:

- **Peers & exact commits tested:**
  - `llama.cpp-p100` (`p100-universal-2026`, `v2026.11-pascal-r4`, 100% pure source)
  - `Kmic-68/llama.cpp` `p100-optimizations` (`792d76e`, tested with `GGML_CUDA_AR_P2P=1`, both pure-source `GGML_CUDA_GEMM_FOLD_SASS=0 GGML_CUDA_FA_SASS=0` and default `SASS=1`)
  - `Kmic-68/llama.cpp` `p100-moe` (`a85436b`, tested with `GGML_CUDA_AR_P2P=1`)
  - `sbendhiba/llama-cpp-pascal-patches` (`v1.1.0` applied cleanly onto upstream `17152752`, `GGML_CUDA_NCCL=OFF`)
  - `Mrinohk/qwen36-p100-patches` (17 `shinbunbun` + 37 `mrinohk` patches onto `c21284cdf`, tested with `GGML_CUDA_P60_MMVQ=1 GGML_CUDA_P60_MEGA=1`)
  - `junkgpulab/llama.cpp-p100` (`c89a8dc`, tested with `GGML_CUDA_AR_P2P=1`)
  - `qr0n/p100-llama-cpp` (`dc5c644`)
- **Commands used across all peers:**
  - `Qwen3.8-27B` 2x: `llama-bench -ngl 99 -sm tensor -fa 1 -ub 2048 -p 2048 -n 128 -r 3` and `./scripts/bench-pascal.sh --mode mtp` (`-sm tensor -fa on -c 4096 -np 1 --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.2`)
  - `Qwen3.6-35B-A3B` 2x: `llama-bench -ngl 99 -sm layer -fa 1 -p 512,2048 -n 128 -r 3` and 4-prompt `llama-server` with `--spec-type ngram-simple`
  - `Qwen3.8-Flash-Next 177B` 4x (page-cache warm): `llama-bench -ngl 99 -sm tensor -fa 1 -p 512 -n 128 -r 3` and 4-prompt MTP (`-md mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.2`)
  - `LFM2.5-24B-A2B` 1x: `llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128 -r 3`
