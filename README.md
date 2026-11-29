# llama.cpp-p100 (`p100-universal-2026`)

Tesla P100 (`sm_60`) fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) synced to Nov 26, 2026 (`fa9f928f2`), with secondary `sm_61` support (P40, P4, GTX 1080 Ti, Titan Xp). **100% open-source MIT**, **100% standard GGUF** (zero repacking, zero closed binaries), and **zero intelligence loss** (no router hacks, expert pruning, or top-K truncation).

Runs dense models, hybrid SSM/GDN models, looped MoEs (`Inkling-2`), and **70B-177B+ `>VRAM` MoEs** (`Qwen3.8-Flash-Next`, `GLM-5.3-Flash`) natively across **1x, 2x, 3x, or 4x** Pascal GPUs with zero external dependencies beyond CUDA 12.x drivers.

## Quick start

Requires Linux x86_64, NVIDIA driver 580.x, and CUDA Toolkit 12.x (CUDA 13 dropped `sm_60`/`sm_61` and is rejected at configure time).

```bash
git clone -b p100-universal-2026 https://github.com/rgb-128/llama.cpp-p100.git
cd llama.cpp-p100
./install-pascal.sh --install-deps
```

Launch any model (auto-picks 1x-4x split mode, `p60-mega` layer split for `Qwen3.5/3.6-35B-A3B`, `-sm tensor` for in-VRAM 2x/4x rigs, dynamic VRAM MoE cache + NUMA interleaving for `>VRAM` MoEs, and auto-fallback):

```bash
./scripts/run-pascal.sh -m /path/to/model.gguf
./scripts/run-pascal.sh -m /path/to/model.gguf --gpus 2
./scripts/run-pascal.sh -m /path/to/model.gguf --gpus 4 -d /path/to/draft.gguf
```

Options: `./install-pascal.sh --with-tests` (for `./scripts/verify-pascal.sh`), `./install-pascal.sh --sass-blobs` (opt-in precompiled `sm_60` cubins, OFF by default).

## Benchmarks (1x / 2x / 3x / 4x Tesla P100-PCIE-16GB)

### Over/Under vs Stock Upstream `fa9f928f2` (Pure Source, `SASS_BLOBS=OFF`)

All values in `tps` (`llama-bench -ngl 99 -fa 1 -p 512,2048 -n 128 -r 3`). Rows marked `*` ran at `1164 MHz` core / `715 MHz` HBM2; all other rows ran at `1328 MHz` / `715 MHz`.

| Model | Size | Setup | pp512 (Up -> Fork) | pp2048 (Up -> Fork) | tg128 (Up -> Fork) | Decode Gain |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | 2x / 3x / 4x layer (P60) | 796.8 -> **1129.0** (2xT **1497.3**) | 884.1 -> **1647.9 / - / 1735.8** | 31.9 -> **120.6 / 121.0 / 121.4** | **3.8x** |
| **LFM2.5-24B-A2B** UD-Q4_K_XL | 13.9 GiB | 1x / 2x / 3x* / 4x* | 696.4 -> **1380.3 / 1947.2 / 2239.6 / 1850.2** | 698.6 -> **1360.7 / 1899.5 / 2162.5 / 1813.8** | 87.7 (1x) / 28.2 (4x) -> **119.7 / 137.0 / 131.9 / 130.8** | **4.6x** (4x) |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 7.6 GiB | 1x / 2x / 3x / 4x* | 1567.8 -> **2008.9 / 2686.0 / 3076.4 / 2393.6** | 1601.3 -> **1974.5 / 2631.2 / 2963.8 / 2319.7** | 47.9 (1x) / 39.8 (2x) -> **61.9 / 77.3 / 74.7 / 81.0** | **+94%** (2x) |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 15.8 GiB | 2x / 3x* / 4x* tensor | 860.7 -> **1346.7 / 1476.6 / 1253.7** | 826.2 -> **1268.4 / 1388.5 / 1189.2** | 38.5 (2x) -> **75.9 / 75.4 / 78.4** | **2.0x** |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | 2x / 3x / 4x layer | 712.2 -> **929.2 / 928.5 / 927.7** | 884.4 -> **1191.9 / 1169.4 / 1018.3** | 59.8 (2x) -> **74.4 / 74.0 / 74.1** | **+24%** |
| **Qwen3.8-27B** UD-Q4_K_XL | 16.4 GiB | 2x / 3x* / 4x* tensor | 236.6 / 296.9 -> **395.6 / 442.6 / 442.0** | 239.2 / 272.2 -> **388.6 / 432.5 / 434.9** | 19.9 / 13.2 -> **37.6 / 38.0 / 45.1** | **3.4x** (4x) |
| **Gemma-4-31B-it** UD-Q4_K_XL | 17.5 GiB | 2x / 3x* / 4x* tensor | 288.3 / 303.0 -> **325.5 / 408.5 / 394.1** | 275.7 / 264.4 -> **310.1 / 384.7 / 379.3** | 16.8 / 15.8 -> **33.4 / 36.6 / 41.7** | **2.6x** (4x) |
| **Inkling-2-Mini** UD-Q4_K_XL (`-ub 256`) | 16.4 GiB | 2x / 3x / 4x tensor | 236.7 (4xL) -> **461.5 / 537.5 / 380.9** | 213.5 (4xL) -> **464.7 / 562.2 / 387.0** | 16.4 (4xL) -> **36.2 / 34.8 / 36.2** | **2.2x** |

*Note:* 3x MoE decode numbers (`131.9` LFM2.5, `75.4` Gemma-4-26B) were measured at `1328 MHz` (`121.7` and `69.4` at `1164 MHz*`); `Qwen3.6-35B-A3B` peaks at **121.6 tps** on 3x/4x layer and **1497.3 pp512** on 2x tensor.

### Native `>VRAM` MoE Scaling (1x / 2x / 3x / 4x P100, Standard GGUF)

Zero external dependencies: coalesced page-aligned `cudaHostRegister` pinning + auto multi-socket `MPOL_INTERLEAVE` + dynamic VRAM LRU MoE cache (`-ncmoe 99 --moe-cache-mib ...`, `-n 256`, `temp=0`):

| Model | File Size | 1x P100 (16 GB) | 2x P100 (32 GB) | 3x P100 (48 GB) | 4x P100 (64 GB) | Highlight |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.6-35B-A3B** UD-Q4_K_XL | 20.8 GiB | **65.0 tps** | **120.6 tps** | **121.0 tps** | **121.4 tps** | 35B MoE at 65 tps on a single 16 GB card |
| **Gemma-4-26B-A4B** UD-Q4_K_XL | 15.8 GiB | **55.8 tps** | **75.9 tps** | **75.4 tps** | **78.4 tps** | Runs smoothly from 1x to 4x |
| **Flint-39B-A2.5B** UD-Q4_K_XL | 23.3 GiB | **42.8 tps** | **74.4 tps** | **74.0 tps** | **74.1 tps** | 40B MoE on 1x 16 GB card |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 70.6 GiB | **23.3 tps** | **26.0 tps** | **26.0 tps** | **35.8 tps** (T) / **32.0** (L) | 177B model at **23.3 tps on 1x** and **41.2 tps + MTP on 4x** |
| **GLM-5.3-Flash-Maya-S24** IQ2_XXS_S | 89.0 GiB | **6.5 tps** | **8.9 tps** | **12.5 tps** | **15.1 tps** | **2.0x decode / 3.2x prompt** vs unpinned (`7.5 -> 15.1 tps`) |

### Live Speculative Decode (`llama-server`, `temp=0`, 256 tokens)

| Model | Setup | Drafter | Live Decode (tps) |
| :--- | :--- | :--- | ---: |
| **Nemotron-3.5-Bolt-E4B** UD-Q8_K_XL | 1x / 2x P100 tensor | DFlash (w=3) | **100.1-113.9** / **118.9-123.9** |
| **Gemma-4-26B-A4B-it** UD-Q4_K_XL | 2x P100 tensor | MTP (w=4) | **105.4-106.4** |
| **Gemma-4-31B-it** UD-Q4_K_XL | 2x / 4x* P100 tensor | MTP (w=4) | **50.7-53.4** / **58.7-61.4** |
| **Qwen3.8-27B** UD-Q4_K_XL | 2x / 4x* P100 tensor | MTP (w=4) | **44.4-46.2** / **46.3-47.7** |
| **Qwen3.8-Flash-Next** UD-IQ2_XS (177B) | 4x P100 layer | MTP (w=4) | **36.3-41.2** |
| **Inkling-2-Mini** UD-Q4_K_XL | 2x P100 tensor | DSpark (w=3) | **29.6-34.2** (plain 2xT: **36.2**) |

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

- **Persistent Cooperative Layer Halves (`p60-mega.cu`, `p60-mega-t.cu`, `p60-fa.cu`):** Fuses ~30 small kernels per Qwen3.5/3.6 MoE layer half (GDN recurrence, MoE routing + 8 experts + shared expert, full attention + M-RoPE + KV write) into 3 `cooperative_groups::this_grid().sync()` phases in FP32, staying resident across all 56 SMs with full CUDA graph replay. Lifts `Qwen3.6-35B-A3B` decode to **121.6 tps** (**3.8x** upstream) with 100% deterministic output.
- **Unlocking GP100's 732 GB/s HBM2 (`mmvq-gp100.cu`, `vecdotq-p100.cuh`, `mmvq-f16.cu`):** GP100 has no `__dp4a`, only a 24 KB L1 TEX cache, and 32-bit SMEM banks. Selective subnormal-FP16x2 weight unpacking (`mmvq-gp100` on `Q4_K`/`Q5_K`/`Q8_0`), `Q6_K` `vdr=4` (`538 GB/s` HBM2), bank-split 32-bit SMEM IQ1-IQ3 codebooks (`lo[]`/`hi[]`), and a 4-op branchless IEEE-754 `ue4m3` decode saturate HBM2 bandwidth across 1-bit through 8-bit quants with zero repacking.
- **Zero-VRAM On-the-Fly FP16x2 MoE GEMM (`mmid-f16-p100.cu`):** Streams 19 quant formats (including `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`) straight into registers/SMEM (`STACK:0`) to feed GP100's 18.7 TFLOPS native `HFMA2` pipelines with zero FP16 staging allocation in VRAM, plus automatic `ggml_get_to_fp16_cuda` fallback for any future quant type.
- **Coalesced Host Expert Pinning + Auto Multi-Socket NUMA Interleave + Multi-GPU Prefill (`llama-moe-cache.cpp`, `llama-numa-il.h`, `ggml-backend.cpp`):**
  - Sorts and coalesces 4 KiB page-aligned `mmap` expert spans before `cudaHostRegister` (`126` ranges, `80.12 GiB` pinned, `0` failures), guarded by Linux `MemAvailable` headroom. On 89 GiB `GLM-5.3-Flash`, cuts decode latency in half (`133.4 -> 66.8 ms/tok`, **2.0x**) and boosts prompt speed **3.2x**.
  - Automatically applies `MPOL_INTERLEAVE` across active NUMA nodes when host experts reside in RAM on multi-socket systems (no-op on 1-socket hosts), preventing single-socket first-touch DRAM bottlenecks.
  - Fixes scheduler GPU-0 funneling so host-expert `MUL_MAT_ID` ops stay local to the GPU holding their layer activations and hit per-GPU VRAM MoE caches across all GPUs.
- **Direct BAR1-Read P2P + Zero-Sync DDIO AllReduce (`allreduce.cu`):** Exploits GP100's asymmetric PCIe Gen3 wire speed (~10.2 GB/s direct BAR1 `LDG.E.CV.128` reads vs ~7.1 GB/s writes) plus 4-slot mapped pinned host DDIO rings (`BF16`-wire compression, zero `cudaEventSynchronize` stalls, zero 32 MB `dev_tmp` scratch). Self-tests non-zero P2P at startup and falls back cleanly to mapped host RAM if unsupported.
- **Indexed-Bias FlashAttention + `-sm tensor` for `Inkling-2` (`fattn-*.cuh`, `inkling2.cpp`, `ggml-backend-meta.cpp`):** Moves Inkling-2 relative bias into FlashAttention and splits heads/KV/shortconv states across GPUs, cutting compute buffers 2x-4x (enabling 2x P100 where layer split OOMs) and lifting decode **2.2x** (`16.4 -> 36.2 tps`).
- **Host PCIe/IOMMU Paging + VRAM Capacity:** Combining `iommu=pt`, ACS disable, `MaxReadReq=4096B` + `ExtTag+`, tied LM head sharding (saving 450-690 MB/GPU on Gemma-4), and chunked KV dequant (`GGML_CUDA_FA_F16_KV_CHUNK=16384`, saving ~512 MiB/GPU at 262K ctx) unlocks up to **46.4 GB/s** 4-GPU concurrent H2D (94.5% of PCIe Gen3 x16 ceiling).

## Quantization & Architecture Coverage

- **GPUs:** Tesla P100 (`sm_60`, primary, benchmarked); Tesla P40 / P4 / GTX 1080 Ti / Titan Xp (`sm_61`, compile-verified with native `__dp4a`, CUDA graphs, and AllReduce).
- **4-bit & float:** `Q4_0`, `Q4_1`, `Q4_K` (`Q4_K_S`, `Q4_K_M`, `UD-Q4_K_XL`), `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`.
- **1/2/3-bit:** `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `Q3_K`, plus automatic `ggml_get_to_fp16_cuda` prefill for new quant types.
- **Verification:** `./scripts/verify-pascal.sh` passes 7/7 `test-backend-ops` suites (`MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `GATED_DELTA_NET`, `GET_ROWS`, `RMS_NORM`, `SSM_CONV`) + 2x/4x AllReduce parity + multi-arch greedy parity.

## Docs and Credits

- Full build flags, runtime switches, and architecture details: [docs/P100.md](docs/P100.md)
- MIT attributions and upstream credits: [NOTICE.md](NOTICE.md)
- Optional custom async-paging server companion (Vision VRAM lending, 256K evicted-KV streaming): [rgb-128/project-maya](https://github.com/rgb-128/project-maya)
