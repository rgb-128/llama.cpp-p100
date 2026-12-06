# llama.cpp-p100 (`p100-universal-2026`)

Tesla P100 (`sm_60`) fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) synced to Nov 26, 2026 (`fa9f928f2`), with secondary `sm_61` support (P40, P4, GTX 1080 Ti, Titan Xp).

- **100% pure C++/CUDA source (MIT):** Zero precompiled SASS/cubin binary blobs anywhere in the tree (all inherited `.h` cubin blobs removed in `v2026.11-pascal-r4`).
- **100% standard GGUF:** Runs unmodified GGUF quantizations (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XS`, `MXFP4`, `NVFP4`, etc.) with zero custom weight repacking.
- **Verified parity against CPU FP32 (`-ngl 0`), long context (`32K-240K`), and deterministic evals:** No router hacks, expert pruning, top-K truncation, or silent KV quantization. On direct CPU FP32 KLD gates (`Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `LFM2.5-24B-A2B`), default `llama.cpp-p100` stays strictly closer to exact CPU FP32 than stock `llama.cpp` on Pascal. Full tables and reproducible harnesses in [docs/VERIFICATION.md](docs/VERIFICATION.md).

Runs dense models, hybrid SSM/GDN models, looped MoEs (`Inkling-2`), and **70B-177B+ `>VRAM` MoEs** (`Qwen3.8-Flash-Next`, `GLM-5.3-Flash`) natively across **1x, 2x, 3x, or 4x** Pascal GPUs with zero external dependencies beyond CUDA 12.x drivers.

## Quick start

Requires Linux x86_64, NVIDIA driver 580.x, and CUDA Toolkit 12.x (CUDA 13 dropped `sm_60`/`sm_61` and is rejected at configure time).

### Option A: Precompiled Release Binaries (`sm_60` / `sm_61`)

Download the portable Linux `x86_64` CUDA 12 tarball matching your GPU from [Releases](https://github.com/rgb-128/llama.cpp-p100/releases/latest) (`sm60` for Tesla P100; `sm61` for Tesla P40 / P4 / GTX 1080 Ti / Titan Xp), verify `SHA256SUMS.txt`, and run immediately:

```bash
tar -xzf llama.cpp-p100-v2026.12-pascal-r5-linux-x86_64-cuda12-sm60.tar.gz
cd llama.cpp-p100-v2026.12-pascal-r5-linux-x86_64-cuda12-sm60
./scripts/run-pascal.sh -m /path/to/model.gguf
```

### Option B: Build from Source (100% Pure C++/CUDA, MIT)

```bash
git clone -b p100-universal-2026 https://github.com/rgb-128/llama.cpp-p100.git
cd llama.cpp-p100
./install-pascal.sh --install-deps
```

Launch any model (auto-picks 1x-4x split mode, `p60-mega` layer split for `Qwen3.5/3.6-35B-A3B`, `-sm tensor` with Pascal zero-sync AllReduce on 2x/3x/4x in-VRAM rigs, dynamic VRAM MoE cache + GPU-local NUMA placement + `--moe-cache-cpu-share 0.50` for `>VRAM` MoEs, and auto-fallback):

```bash
./scripts/run-pascal.sh -m /path/to/model.gguf
./scripts/run-pascal.sh -m /path/to/model.gguf --gpus 2
./scripts/run-pascal.sh -m /path/to/model.gguf --gpus 4 -d /path/to/draft.gguf
```

Options: `./install-pascal.sh --with-tests` (for `./scripts/verify-pascal.sh`). Reproduce benchmarks, KLD gates, 20-problem math+coding evals, and 32K-240K Needle-in-a-Haystack runs with `./scripts/bench-pascal.sh` and `./scripts/eval-pascal.py`.

## Same-Hardware Peer Shootout (MIT Standard-GGUF P100 Forks)

All competing MIT standard-GGUF Tesla P100 forks were built from source with CUDA 12.4 (`sm_60`) and benchmarked back-to-back on the exact same Tesla P100-PCIE-16GB GPUs (`250W`, `715 MHz` HBM2, `1328 MHz` core) using identical GGUF files, identical prompts, and each peer's recommended flags (`GGML_CUDA_AR_P2P=1` enabled for `Kmic-68` and `junkgpulab`; `Kmic-68` shown both pure-source `SASS=0` and with its default precompiled `SASS=1` cubins). All speeds in `tps`.

| Workload (Tesla P100-PCIE-16GB) | Metric | **llama.cpp-p100 `r4` (pure source)** | `Kmic-68` `p100-opt` (`SASS=0` / `SASS=1`) | `Kmic-68` `p100-moe` | `sbendhiba` `v1.1.0` | `Mrinohk` `qwen36` | `junkgpulab` `p100` | `qr0n` `p100` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** UD-Q4_K_XL (2x tensor) | `pp2048` (`-ub 2048`) | **531.0** | 472.1 / 483.8 | - | 457.3 | - | 473.3 | 254.0 |
| **Qwen3.8-27B** UD-Q4_K_XL (2x tensor) | `tg128` | **37.67** | 36.25 / 36.31 | - | 32.42 | - | 32.73 | 35.25 |
| **Qwen3.8-27B** UD-Q4_K_XL (2x tensor) | MTP 4-prompt agg | **52.07** (`52.55` ext) | - / 51.50 | - | 43.64 | - | 51.84 (`SASS=1`) | - |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL (2x layer) | `pp512` / `pp2048` | **1131.6 / 1658.2** | 856.8 / 1272.0 | 708.7 / 1018.1 | 1093.1 / 1483.9 | 1027.3 / 1382.9 | - | 486.8 / 658.2 |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL (2x layer) | `tg128` | **124.62** | 78.79 | 69.35 | 119.19 | 124.37 | - | 77.85 |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL (2x layer) | `ngram-simple` agg | **116.40** | - | - | 111.44 | 114.90 | - | - |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS (4x tensor) | `pp512` | **596.51** | 593.45 / - | 536.52 | 579.34 | - | 478.26 | - |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS (4x tensor) | `tg128` | **41.06** | 12.12 / - | 13.31 | 33.44 | - | 11.10 | - |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS (4x tensor) | MTP 4-prompt agg | **51.12** (`60.6%` acc) | 25.09 / - | init crash | - | - | - | - |
| **LFM2.5-24B-A2B** UD-Q4_K_XL (1x) | `pp512` / `pp2048` | **1380.6 / 1361.2** | 805.8 / 801.3 | - | 1323.0 / 1311.2 | - | - | 588.3 / 586.7 |
| **LFM2.5-24B-A2B** UD-Q4_K_XL (1x) | `tg128` | **121.02** (`121.33` G=0) | **121.48** | - | 119.84 | - | - | 116.16 |

*Notes:* Exact peer commit hashes, build options, and CLI flags are recorded in [docs/VERIFICATION.md](docs/VERIFICATION.md#5-same-hardware-peer-shootout-methodology). On `LFM2.5` 1x `tg128`, `llama.cpp-p100` (`121.33 tps` with `GGML_CUDA_GRAPHS_PRE_VOLTA=0`, `121.02` default) and `Kmic-68` (`121.48 tps`) are within `0.1%-0.4%` noise while `llama.cpp-p100` leads by `+71.3%` on `pp512` and `+69.9%` on `pp2048`.

## Benchmarks vs Stock Upstream `fa9f928f2` (1x / 2x / 3x / 4x Tesla P100-PCIE-16GB)

All values in `tps` (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128 -r 3`). Rows marked `*` ran at `1164 MHz` core / `715 MHz` HBM2; all other rows ran at `1328 MHz` / `715 MHz`.

| Model | Size | Setup | pp512 (Up -> Fork) | pp2048 (Up -> Fork) | tg128 (Up -> Fork) | Decode Gain |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | 2x / 3x / 4x layer (P60) | 796.8 -> **1131.6 / 1129.8 / 1129.0** (2xT **1497.3**) | 884.1 -> **1658.2 / 2047.2 / 2290.9** | 31.9 -> **124.6 / 123.6 / 123.9** | **3.9x** |
| **LFM2.5-24B-A2B** UD-Q4_K_XL | 13.9 GiB | 1x / 2x / 3x / 4x tensor | 696.4 -> **1380.6 / 1925.5 / 2241.7 / 1990.6** | 698.6 -> **1361.2 / 1898.3 / 2174.0 / 1944.5** | 87.7 (1x) / 28.2 (4x) -> **121.0 / 138.8 / 142.7 / 140.5** | **5.0x** (4x) |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 7.6 GiB | 1x / 2x / 3x / 4x* | 1567.8 -> **2008.9 / 2686.0 / 3076.4 / 2393.6** | 1601.3 -> **1974.5 / 2631.2 / 2963.8 / 2319.7** | 47.9 (1x) / 39.8 (2x) -> **61.9 / 77.3 / 74.7 / 81.0** | **+94%** (2x) |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 15.8 GiB | 2x / 3x* / 4x* tensor | 860.7 -> **1404.8 / 1476.6 / 1253.7** | 826.2 -> **1326.5 / 1388.5 / 1189.2** (2xL **1520.6**) | 38.5 (2x) -> **76.0 / 75.4 / 78.4** | **2.0x** |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | 2x / 3x / 4x layer | 712.2 -> **929.2 / 928.5 / 927.7** | 884.4 -> **1191.9 / 1169.4 / 1018.3** | 59.8 (2x) -> **74.4 / 74.0 / 74.1** | **+24%** |
| **Qwen3.8-27B** UD-Q4_K_XL | 16.4 GiB | 2x / 3x* / 4x* tensor | 236.6 / 296.9 -> **428.7 / 397.3 / 427.3** | 239.2 / 272.2 -> **531.0** (`-ub 2048`) / **389.8 / 420.7** | 19.9 / 13.2 -> **37.7 / 39.8 / 45.7** | **3.5x** (4x) |
| **Gemma-4-31B-it** UD-Q4_K_XL | 17.5 GiB | 2x / 3x* / 4x* tensor | 288.3 / 303.0 -> **325.5 / 408.5 / 394.1** | 275.7 / 264.4 -> **310.1 / 384.7 / 379.3** | 16.8 / 15.8 -> **33.4 / 36.6 / 41.7** | **2.6x** (4x) |
| **Inkling-2-Mini** UD-Q4_K_XL (`-ub 256`) | 16.4 GiB | 2x / 3x / 4x tensor | 236.7 (4xL) -> **461.5 / 537.5 / 380.9** | 213.5 (4xL) -> **464.7 / 562.2 / 387.0** | 16.4 (4xL) -> **36.2 / 34.8 / 36.2** | **2.2x** |

### Native `>VRAM` MoE Scaling (1x / 2x / 3x / 4x P100, Standard GGUF)

Zero external dependencies: pinned `CUDA_Host` slot-map/router DMA + per-GPU NUMA `MPOL_BIND` + coalesced `cudaHostRegister` pinning + dynamic VRAM LRU MoE cache (`-ncmoe 99 --moe-cache-mib ... --moe-cache-cpu-share 0.50`, `temp=0`):

| Model | File Size | 1x P100 (16 GB) | 2x P100 (32 GB) | 3x P100 (48 GB) | 4x P100 (64 GB) | Highlight |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | **65.0 tps** | **124.6 tps** | **123.6 tps** | **123.9 tps** | 35B MoE at 65 tps on 1x 16 GB card, 125 tps on 2x |
| **Gemma-4-26B-A4B** UD-Q4_K_XL | 15.8 GiB | **55.8 tps** | **76.0 tps** | **75.4 tps** | **78.4 tps** | Runs smoothly from 1x to 4x |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | **42.8 tps** | **74.4 tps** | **74.0 tps** | **74.1 tps** | 40B MoE on 1x 16 GB card |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 70.6 GiB | **23.3 tps** | **26.0 tps** | **26.0 tps** | **41.1 tps** (`596.5` pp512) | 177B model at **23.3 tps on 1x**, **41.1 tps plain** and **56.3-56.9 tps + MTP on 4x** (`77.1` peak edit) |
| **GLM-5.3-Flash-Maya-S24** IQ2_XXS_S | 89.0 GiB | **6.5 tps** | **8.9 tps** | **12.5 tps** | **16.2-16.5 tps** | **2.2x decode / 3.2x prompt** vs unpinned (`7.5 -> 16.5 tps`), `88-92%` cache hit rate |

### Live Speculative Decode (`llama-server`, `temp=0`, 4-Prompt Suite, `-np 1`)

Measured with `./scripts/bench-pascal.sh --mode mtp` (`code`, `math`, `prose`, `edit`; 256 tokens each, greedy `temp=0.0`, lossless target verification):

| Model | Setup | Drafter | Aggregate (4-Prompt) | Peak Prompt / Range (tps) |
| :--- | :--- | :--- | ---: | ---: |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 2x P100 layer | `ngram-simple` | **116.4 tps** | **122.4** edit / **114.8** code / **113.5** math / **112.9** prose |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 1x / 2x P100 tensor | DFlash (`n_max=3`) | - | **100.1-113.9** (1x) / **118.9-123.9** (2x) |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 2x P100 layer / tensor | MTP (`n_max=5` / `4`) | **98.6 tps** | **121.4** math / **97.0** code / **95.3** edit (2xT **105.4-106.4**) |
| **Gemma-4-31B-it** UD-Q4_K_XL | 2x / 4x* P100 tensor | MTP (`n_max=4`) | - | **50.7-53.4** (2x) / **58.7-61.4** (4x*) |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x P100 tensor | Built-in MTP / Auto-pinned Ext Q4_0 (`n_max=6`) | **52.1 tps** / **52.3 tps** (`52.6` `n_max=5`) | **71.6** edit (20-problem eval agg: **74.7 tps**, peak **80.6 tps**) |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 4x P100 tensor | MTP (`n_max=6`, on-device `h_nextn_dev` + direct PLE) | **56.3-56.9 tps** | **77.1** edit / **57.3** math / **49.7** code / **43.3** prose |
| **Inkling-2-Mini** UD-Q4_K_XL | 2x P100 tensor | DSpark (`n_max=3`) | - | **29.6-34.2** (plain 2xT: **36.2**) |

### Accuracy, Long-Context, and Kernel Verification Summary

Full tables, commands, and per-test outputs in [docs/VERIFICATION.md](docs/VERIFICATION.md):

- **Direct CPU FP32 (`-ngl 0`) WikiText-2 KLD:** `llama.cpp-p100` `r4` is closer to exact CPU FP32 than stock Pascal `llama.cpp` on all three tested architectures (`Qwen3.8-27B`: **`0.000027`** mean KLD / **`99.61%`** exact top-1 vs `0.000128` / `99.02%` stock; `Qwen3.6-35B-A3B`: **`0.001962`** / **`98.47%`** vs `0.003748` / `97.49%`; `LFM2.5-24B-A2B`: **`0.016256`** / **`95.37%`** vs `0.027406` / `93.26%`).
- **20-Problem Deterministic Math + Executable Python Coding Eval (`scripts/eval-pascal.py`):** `Qwen3.8-27B` 2x scores **`20/20`** (`10/10` math, `10/10` Python unit-test pass) both with Pascal fast paths OFF (`37.26 tps`) and with all `r4` fast paths + built-in MTP ON (**`74.66 tps`** agg, `80.55 tps` peak, `14/20` byte-exact MD5s).
- **Long-Context Zero-NaN Needle-in-a-Haystack (`32K-240K`):** **`9/9 PASS`**, zero NaNs across `Qwen3.8-27B` (`32K` `3/3` at `435 tps` pp / `62.8 tps` MTP; `128K` `1/1` at `320.8 tps` pp / `55.8 tps` MTP `100%` acc) and `Qwen3.6-35B-A3B` (`32K` `3/3` at `1364 tps` pp / `92.8 tps` tg; `100K` `f16` KV `1/1` at `792.5 tps` pp / `69.1 tps` tg; **`238K` `q4_0` KV `1/1`** at `453.8 tps` pp).
- **CUDA Ops, Multi-GPU Collectives & `sm_61` Build:** `./scripts/verify-pascal.sh` passes **`9,339/9,339`** `test-backend-ops` tests across 7 op families (`MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `GET_ROWS`, `RMS_NORM`, `SSM_CONV`) + 2x/3x/4x AllReduce parity; secondary `sm_61` builds cleanly from pure source.

### Kernel Microbenchmarks (1x P100, `test-backend-ops perf`, `m=4096, k=14336`)

| Kernel / Op | Before -> After | Gain / Effective BW |
| :--- | ---: | :--- |
| `Q4_K` `mmvq-gp100` `n=5` (spec verify) | 189.1 -> **156.8 us** | **+21%** (3.74 TFLOPS) |
| `Q6_K` `vecdotq-p100` (`vdr=4`) `n=1` | 142.2 -> **89.4 us** | **+59%** (**538 GB/s** HBM2) |
| `NVFP4` `n=1` / `n=4` / `n=5` | 100.9 -> **83.5 us** / 356.6 -> **191.6 us** / 418.5 -> **210.0 us** | **+21% / +86% / +99%** |
| `MXFP4` MoE (`2880x2880`) `n=1` / `n=4` | 66.1 -> **45.7 us** / 296.7 -> **196.1 us** | **+45% / +51%** |
| `MXFP4` Dense (`8704x5120`) `n=1` | 78.0 -> **57.6 us** | **+35%** (**411 GB/s** HBM2) |
| `IQ3_S` (`8704x5120`) `n=1` / `n=5` | 92.4 -> **75.6 us** / 293.8 -> **194.8 us** | **+22% / +51%** |
| `IQ2_XS` `n=5` / `MMQ` prefill `n=512` | 290.8 -> **213.7 us** / 5.37 -> **4.08 ms** | **+36% / +31%** |

## Memory, HBM2, and Paging Architecture

- **Direct-FP32 Multi-Column Matvec & Coalesced Small-K `MUL_MAT_ID` (`p60-fast-mv.cu`):** Eliminates `quantize_row_q8_1` overhead and fixes 12.5% warp underutilization on TP-sharded small-K MoE projections (`Q2_0`/`IQ4_NL` `K=128/256`, 4 lanes/row x 8 rows/warp = 100% warp occupancy -> **11.5x-15.8x faster** on `Flash-Next` down projections) alongside zero-SMEM Split-K `Q8_0` (`NC=1..8`), giant-LM-head-safe SMEM `Q8_0` gating, and vectorized `BF16`/`F32` kernels. Lifts `Qwen3.8-Flash-Next 177B` 4x decode to **41.1 tps** and MTP to **51.1 tps** while simultaneously lowering WikiText-2 PPL.
- **Persistent Cooperative Layer Halves (`p60-mega.cu`, `p60-mega-t.cu`, `p60-fa.cu`, `p60-mega-match.cuh`):** Matches **40/40** layers on `Qwen3.6-35B-A3B` (adding `Q5_K`/`Q6_K` 1-token MoE templates, final-layer `out_ids` identity matching, GDN Phase 2 `ss_in` 2-stage prefetch, and `ADD_NORM` guard) to hit **124.6 tps** (**3.9x** upstream).
- **4-Chunk Overlapped Fold-GEMM Prefill (`gemm-fold.cu`, `fattn-gemm.cu`):** Pure-source 4-chunk exchange AllReduce overlap with `gemm_fold_prefetch`, mixed-quant `gate+up` pairing (`Q4_K`/`Q5_K`/`Q6_K`), wide-K `min_rows=320` for `K >= 4096` (`Flash-Next` `hc_down`), and CUDA 12.8/12.9 `fa_fold` fix, propelling 2x P100 `Qwen3.8-27B` `pp2048` to **531.0 tps** with zero SASS blobs.
- **2x / 3x / 4x Pascal Zero-Sync AllReduce (`allreduce.cu`):** Mapped-RAM DDIO kernels for **2x, 3x, and 4x** GPUs (`F32`, `BF16-wire` with `saved_pk` register caching, `F16`, `BF16`, scalar misaligned fallback) with GPU-local NUMA `mbind` on host rings + direct BAR1-read P2P (`ld.global.cv.v4.f32`), plus a `4 MiB` 4-GPU prefill handoff (`GGML_CUDA_AR_PASCAL_4GPU_MAX_BYTES`) that hands multi-MB prefill tensors to the hardware DMA butterfly while keeping all decode and 4-token MTP tensors on zero-sync Pascal kernels.
- **Zero-VRAM On-the-Fly FP16x2 MoE GEMM (`mmid-f16-p100.cu`):** Streams 19 quant formats straight into GP100's 18.7 TFLOPS `HFMA2` pipelines with zero VRAM staging (`STACK:0`) and sparsity-gated pre-dequantization (`ncols_opt >= 32` for `!otf_ok` quants), plus `vecdotq-p100.cuh` `Q6_K` `vdr=4` (**538 GB/s** HBM2) and `mmvq-gp100.cu`.
- **Native `>VRAM` MoE Engine (`llama-moe-cache.cpp`, `llama-numa-il.h`, `ggml-backend.cpp`):** Allocates slot maps and router-ID DMA buffers in read-write `CUDA_Host` pinned memory, binds each cached layer's host experts to its GPU's local NUMA socket (`MPOL_BIND` + `MPOL_MF_MOVE`) before `cudaHostRegister`, pairs with `--moe-cache-cpu-share 0.50` (`88-92%` cache hit rate, `16.5 tps` on 89 GiB `GLM-5.3-Flash`), and keeps host-op scheduling GPU-local.
- **Lossless Speculative & Fusion Plumbing (`common/speculative.cpp`, `fusion.cu`, `qwen4exp.cpp`, `server-context.cpp`):** Default `GGML_CUDA_GRAPHS_PRE_VOLTA=4`, deterministic pool-staged `TOPK_MOE` fusion (`GGML_CUDA_TOPK_MOE_STAGE=1`), `LLAMA_MTP_CROP=1` catch-up cropping, prompt-scanning `ngram-simple` replay fix, optional O(1) 4-way 3-gram `SuffixDrafter` front-end (`LLAMA_SPEC_SUFFIX=1`), and `LLAMA_MTP_DRAFT_VOCAB`.

## Quantization & Architecture Coverage

- **GPUs:** Tesla P100 (`sm_60`, primary, benchmarked); Tesla P40 / P4 / GTX 1080 Ti / Titan Xp (`sm_61`, clean pure-source build verified).
- **4-bit & float:** `Q4_0`, `Q4_1`, `Q4_K` (`Q4_K_S`, `Q4_K_M`, `UD-Q4_K_XL`), `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`.
- **1/2/3-bit:** `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `Q3_K`, plus automatic `ggml_get_to_fp16_cuda` prefill for new quant types.

## Docs and Credits

- Full build flags, runtime switches, and architecture details: [docs/P100.md](docs/P100.md)
- Same-hardware peer shootout, CPU FP32 KLD, 20-problem eval, and 32K-240K Needle report: [docs/VERIFICATION.md](docs/VERIFICATION.md)
- MIT attributions and upstream credits: [NOTICE.md](NOTICE.md)
- Companion specialized async-paging MoE engine (Vision VRAM lending, 256K evicted-KV streaming): [rgb-128/project-maya](https://github.com/rgb-128/project-maya)
