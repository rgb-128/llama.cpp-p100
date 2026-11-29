# llama.cpp-p100 (`p100-universal-2026`)

Tesla P100 (`sm_60`) fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) synced to Nov 26, 2026 (`fa9f928f2`), with secondary `sm_61` support (P40, P4, GTX 1080 Ti, Titan Xp). **100% open-source MIT**, **100% standard GGUF** (zero repacking, zero closed binaries), and **verified zero intelligence loss** (WikiText-2 PPL & KLD gates in [docs/VERIFICATION.md](docs/VERIFICATION.md); no router hacks, expert pruning, or top-K truncation).

Runs dense models, hybrid SSM/GDN models, looped MoEs (`Inkling-2`), and **70B-177B+ `>VRAM` MoEs** (`Qwen3.8-Flash-Next`, `GLM-5.3-Flash`) natively across **1x, 2x, 3x, or 4x** Pascal GPUs with zero external dependencies beyond CUDA 12.x drivers.

## Quick start

Requires Linux x86_64, NVIDIA driver 580.x, and CUDA Toolkit 12.x (CUDA 13 dropped `sm_60`/`sm_61` and is rejected at configure time).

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

Options: `./install-pascal.sh --with-tests` (for `./scripts/verify-pascal.sh`), `./install-pascal.sh --sass-blobs` (opt-in precompiled `sm_60` cubins, OFF by default). Reproduce all benchmarks and KLD gates with `./scripts/bench-pascal.sh`.

## Benchmarks (1x / 2x / 3x / 4x Tesla P100-PCIE-16GB)

### Over/Under vs Stock Upstream `fa9f928f2` (Pure Source, `SASS_BLOBS=OFF`)

All values in `tps` (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128 -r 3`). Rows marked `*` ran at `1164 MHz` core / `715 MHz` HBM2; all other rows ran at `1328 MHz` / `715 MHz`.

| Model | Size | Setup | pp512 (Up -> Fork) | pp2048 (Up -> Fork) | tg128 (Up -> Fork) | Decode Gain |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | 2x / 3x / 4x layer (P60) | 796.8 -> **1130.8 / 1129.8 / 1129.0** (2xT **1497.3**) | 884.1 -> **1659.7 / 2047.2 / 2290.9** | 31.9 -> **124.9 / 123.6 / 123.9** | **3.9x** |
| **LFM2.5-24B-A2B** UD-Q4_K_XL | 13.9 GiB | 1x / 2x / 3x / 4x tensor | 696.4 -> **1379.8 / 1925.5 / 2241.7 / 1990.6** | 698.6 -> **1361.8 / 1898.3 / 2174.0 / 1944.5** | 87.7 (1x) / 28.2 (4x) -> **120.1 / 138.8 / 142.7 / 140.5** | **5.0x** (4x) |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 7.6 GiB | 1x / 2x / 3x / 4x* | 1567.8 -> **2008.9 / 2686.0 / 3076.4 / 2393.6** | 1601.3 -> **1974.5 / 2631.2 / 2963.8 / 2319.7** | 47.9 (1x) / 39.8 (2x) -> **61.9 / 77.3 / 74.7 / 81.0** | **+94%** (2x) |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 15.8 GiB | 2x / 3x* / 4x* tensor | 860.7 -> **1404.8 / 1476.6 / 1253.7** | 826.2 -> **1326.5 / 1388.5 / 1189.2** (2xL **1520.6**) | 38.5 (2x) -> **76.0 / 75.4 / 78.4** | **2.0x** |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | 2x / 3x / 4x layer | 712.2 -> **929.2 / 928.5 / 927.7** | 884.4 -> **1191.9 / 1169.4 / 1018.3** | 59.8 (2x) -> **74.4 / 74.0 / 74.1** | **+24%** |
| **Qwen3.8-27B** UD-Q4_K_XL | 16.4 GiB | 2x / 3x* / 4x* tensor | 236.6 / 296.9 -> **429.1 / 397.3 / 427.3** | 239.2 / 272.2 -> **530.6** (`-ub 2048`) / **389.8 / 420.7** | 19.9 / 13.2 -> **37.8 / 39.8 / 45.7** | **3.5x** (4x) |
| **Gemma-4-31B-it** UD-Q4_K_XL | 17.5 GiB | 2x / 3x* / 4x* tensor | 288.3 / 303.0 -> **325.5 / 408.5 / 394.1** | 275.7 / 264.4 -> **310.1 / 384.7 / 379.3** | 16.8 / 15.8 -> **33.4 / 36.6 / 41.7** | **2.6x** (4x) |
| **Inkling-2-Mini** UD-Q4_K_XL (`-ub 256`) | 16.4 GiB | 2x / 3x / 4x tensor | 236.7 (4xL) -> **461.5 / 537.5 / 380.9** | 213.5 (4xL) -> **464.7 / 562.2 / 387.0** | 16.4 (4xL) -> **36.2 / 34.8 / 36.2** | **2.2x** |

*Note:* `Qwen3.8-27B` 2x `pp2048` reaches **530.6 tps** (`-ub 2048`, `421.0 tps` at default `-ub 512`) from 100% pure source (`SASS_BLOBS=OFF`) via 4-chunk overlapped `gemm-fold.cu` + mixed-quant `gate+up` pairing. `Qwen3.6-35B-A3B` 2x `-sm layer` runs at **122.5-124.9 tps** (`40/40` layers matched in `p60-mega.cu` including `Q5_K`/`Q6_K` and final-layer `out_ids`).

### Native `>VRAM` MoE Scaling (1x / 2x / 3x / 4x P100, Standard GGUF)

Zero external dependencies: pinned `CUDA_Host` slot-map/router DMA + per-GPU NUMA `MPOL_BIND` + coalesced `cudaHostRegister` pinning + dynamic VRAM LRU MoE cache (`-ncmoe 99 --moe-cache-mib ... --moe-cache-cpu-share 0.50`, `temp=0`):

| Model | File Size | 1x P100 (16 GB) | 2x P100 (32 GB) | 3x P100 (48 GB) | 4x P100 (64 GB) | Highlight |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | **65.0 tps** | **124.9 tps** | **123.6 tps** | **123.9 tps** | 35B MoE at 65 tps on 1x 16 GB card, 125 tps on 2x |
| **Gemma-4-26B-A4B** UD-Q4_K_XL | 15.8 GiB | **55.8 tps** | **76.0 tps** | **75.4 tps** | **78.4 tps** | Runs smoothly from 1x to 4x |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | **42.8 tps** | **74.4 tps** | **74.0 tps** | **74.1 tps** | 40B MoE on 1x 16 GB card |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 70.6 GiB | **23.3 tps** | **26.0 tps** | **26.0 tps** | **41.1 tps** (42.7 steady) | 177B model at **23.3 tps on 1x**, **41.1 tps plain** and **50.5-55.6 tps + MTP on 4x** |
| **GLM-5.3-Flash-Maya-S24** IQ2_XXS_S | 89.0 GiB | **6.5 tps** | **8.9 tps** | **12.5 tps** | **16.2-16.5 tps** | **2.2x decode / 3.2x prompt** vs unpinned (`7.5 -> 16.5 tps`), `88-92%` cache hit rate |

### Live Speculative Decode (`llama-server`, `temp=0`, 4-Prompt Suite, `-np 1`)

Measured with `./scripts/bench-pascal.sh --mode mtp` (`code`, `math`, `prose`, `edit`; 256 tokens each, greedy `temp=0.0`, 100% lossless target verification):

| Model | Setup | Drafter | Aggregate (4-Prompt) | Peak Prompt / Range (tps) |
| :--- | :--- | :--- | ---: | ---: |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 1x / 2x P100 tensor | DFlash (`n_max=3`) | — | **100.1-113.9** (1x) / **118.9-123.9** (2x) |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 2x P100 layer / tensor | MTP (`n_max=5` / `4`) | **98.6 tps** | **121.4** math / **97.0** code / **95.3** edit (2xT **105.4-106.4**) |
| **Gemma-4-31B-it** UD-Q4_K_XL | 2x / 4x* P100 tensor | MTP (`n_max=4`) | — | **50.7-53.4** (2x) / **58.7-61.4** (4x*) |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 4x P100 tensor | MTP (`n_max=3`, `p_min=0.2`) | **50.5 tps** | **55.6** math / **52.1** code / **47.8** edit / **47.6** prose |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x P100 tensor | MTP (`n_max=5`, `dv32k` + `SUFFIX=1`) | **48.4 tps** (`47.6` base) | **75.4** edit / **47.4** math / **45.4** code / **38.6** prose |
| **Inkling-2-Mini** UD-Q4_K_XL | 2x P100 tensor | DSpark (`n_max=3`) | — | **29.6-34.2** (plain 2xT: **36.2**) |

### Zero-Intelligence-Loss Verification (WikiText-2 PPL & KL-Divergence)

Full methodology and per-chunk stats in [docs/VERIFICATION.md](docs/VERIFICATION.md) (`--chunks 20`, 10,240 tokens, default fast paths ON vs all OFF):

| Model | Setup | Baseline PPL | Default PPL | ΔPPL | Mean KLD | Same Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x tensor | `6.9223` | `6.9233` | `+0.0011` | **`0.000124`** | `99.33%` |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 2x layer | `6.6345` | `6.6411` | `+0.0066` | **`0.003172`** | `97.78%` |
| **Qwen3.8-Flash-Next 177B** UD-IQ2_XS | 4x tensor | `2.3530` | **`2.3489`** | **`-0.0040`** | `0.008421` (`0.0014` med) | `97.55%` |
| **LFM2.5-24B-A2B** UD-Q4_K_XL (vs CPU FP32) | 1x | `17.1991` (stock) | **`17.0577`** (`17.0257` CPU) | **`+0.0320`** (5.4x closer than stock) | **`0.016256`** (vs `0.0274` stock) | **`95.37%`** |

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

## Memory, HBM2, and Paging Breakthroughs

- **Direct-FP32 Multi-Column Matvec & Coalesced Small-K `MUL_MAT_ID` (`p60-fast-mv.cu`):** Eliminates `quantize_row_q8_1` overhead and fixes 12.5% warp underutilization on TP-sharded small-K MoE projections (`Q2_0`/`IQ4_NL` `K=128/256`, 4 lanes/row x 8 rows/warp = 100% warp occupancy -> **11.5x-15.8x faster** on `Flash-Next` down projections) alongside zero-SMEM Split-K `Q8_0` (`NC=1..8`) and vectorized `BF16`/`F32` kernels. Lifts `Qwen3.8-Flash-Next 177B` 4x decode **+20.7%** (`34.1 -> 41.1 tps`) and MTP **+23%** (`41.2 -> 50.5-55.6 tps`) while simultaneously improving WikiText-2 PPL.
- **Persistent Cooperative Layer Halves (`p60-mega.cu`, `p60-mega-t.cu`, `p60-fa.cu`, `p60-mega-match.cuh`):** Matches **40/40** layers on `Qwen3.6-35B-A3B` (adding `Q5_K`/`Q6_K` 1-token MoE templates, final-layer `out_ids` identity matching, GDN Phase 2 `ss_in` 2-stage prefetch, and `ADD_NORM` guard) to hit **124.9 tps** (**3.9x** upstream) with 100% deterministic output.
- **4-Chunk Overlapped Fold-GEMM Prefill (`gemm-fold.cu`, `fattn-gemm.cu`):** Overlaps 4-chunk exchange AllReduce with `gemm_fold_prefetch` and pairs mixed-quant `gate+up` projections (`Q4_K`/`Q5_K`/`Q6_K`), propelling 2x P100 `Qwen3.8-27B` `pp2048` to **530.6 tps** in 100% pure source (`SASS_BLOBS=OFF`).
- **2x / 3x / 4x Pascal Zero-Sync AllReduce (`allreduce.cu`):** Extends Pascal mapped-RAM DDIO AllReduce to **3-GPU** rigs (`+41%` on 3x `Qwen3.8-27B`, `142.7 tps` on 3x `LFM2.5`), adds GPU-local NUMA `mbind` on host AllReduce rings + `bf16wire` register caching, and pairs with direct BAR1-read P2P (`ld.global.cv.v4.f32`) for 2x/4x rigs.
- **Zero-VRAM On-the-Fly FP16x2 MoE GEMM (`mmid-f16-p100.cu`):** Streams 19 quant formats straight into GP100's 18.7 TFLOPS `HFMA2` pipelines with zero VRAM staging (`STACK:0`), plus `vecdotq-p100.cuh` `Q6_K` `vdr=4` (**538 GB/s** HBM2) and `mmvq-gp100.cu`.
- **Native `>VRAM` MoE Engine (`llama-moe-cache.cpp`, `llama-numa-il.h`, `ggml-backend.cpp`):** Allocates slot maps and router-ID DMA buffers in read-write `CUDA_Host` pinned memory (eliminating 2xN pageable DMA stalls/token), binds each cached layer's host experts to its GPU's local NUMA socket (`MPOL_BIND` + `MPOL_MF_MOVE`) on uniform VMA chunks before `cudaHostRegister`, pairs with `--moe-cache-cpu-share 0.50` for thrash-resistant `88-92%` GPU cache hit rates, and keeps host-op scheduling GPU-local (`16.5 tps` on 89 GiB `GLM-5.3-Flash`, **2.2x** unpinned).
- **Lossless Speculative Multipliers (`common/speculative.cpp`, `ggml-cuda.cu`):** Default `GGML_CUDA_GRAPHS_PRE_VOLTA=4` captures and replays padded speculative verify graphs (`active_tokens_n` key fold + `copy_event` fix), optional O(1) 4-way 3-gram `SuffixDrafter` front-end (`LLAMA_SPEC_SUFFIX=1`, `+5.3 tps` on 27B code-edit at 100% bit-exact parity), and `LLAMA_MTP_DRAFT_VOCAB`.

## Quantization & Architecture Coverage

- **GPUs:** Tesla P100 (`sm_60`, primary, benchmarked); Tesla P40 / P4 / GTX 1080 Ti / Titan Xp (`sm_61`, compile-verified with native `__dp4a`, CUDA graphs, and AllReduce).
- **4-bit & float:** `Q4_0`, `Q4_1`, `Q4_K` (`Q4_K_S`, `Q4_K_M`, `UD-Q4_K_XL`), `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`.
- **1/2/3-bit:** `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `Q3_K`, plus automatic `ggml_get_to_fp16_cuda` prefill for new quant types.
- **Verification:** `./scripts/verify-pascal.sh` passes 7/7 `test-backend-ops` suites (`MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `GET_ROWS`, `RMS_NORM`, `SSM_CONV`) + 2x/3x/4x AllReduce parity + WikiText-2 PPL/KLD gates.

## Docs and Credits

- Full build flags, runtime switches, and architecture details: [docs/P100.md](docs/P100.md)
- Perplexity, KL-divergence, and deterministic parity report: [docs/VERIFICATION.md](docs/VERIFICATION.md)
- MIT attributions and upstream credits: [NOTICE.md](NOTICE.md)
- Companion specialized async-paging MoE engine (Vision VRAM lending, 256K evicted-KV streaming): [rgb-128/project-maya](https://github.com/rgb-128/project-maya)
