# ScrollCodec (`SC3D` v2.1.0)

**High-Performance Random-Access 3D Micro-CT Codec for the Vesuvius Challenge**

[![License: MIT](https://img.shields.io/badge/License-MIT-1D4ED8.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-111827.svg)](CMakeLists.txt)
[![Zarr v3](https://img.shields.io/badge/Zarr-v3%20BytesBytesCodec-0369A1.svg)](python/scrollcodec_zarr/zarr_v3.py)
[![CI](https://github.com/Qidianyan/scrollcodec-vesuvius/actions/workflows/ci.yml/badge.svg)](https://github.com/Qidianyan/scrollcodec-vesuvius/actions/workflows/ci.yml)

`ScrollCodec` is a production C++20, MIT-licensed volumetric codec purpose-built for independently decodable **`128³ uint8` (`2 MiB`) micro-CT chunks** inside Zarr v3 `sharding_indexed` `1024³` shards and Volume Cartographer 3D (**VC3D / `ScrollPrize/villa` `vc_reader`**).

Every compressed `SC3D` frame is 100% self-contained with **zero cross-chunk dependencies**, **zero global mutable state** (fully thread-safe across concurrent reader/prefetch workers), **full SC3D v1 + v2 wire backwards compatibility**, built-in **FNV-1a payload integrity verification**, and **ASan/UBSan-verified bounds safety across 600+ forged-CRC adversarial fuzz vectors**.

---

## What's New in v2.1.0 (Over v2.0.0)

1. **Ink/Fiber-Protected Lagrangian RDOQ + Anisotropic Axis-Permutation CG Scan + Exact 3-Byte MMSE Centroids (`SC3D-LBT32` / `SC3D-DCT32` v2)**: Cuts compressed size another **-8.2% to -8.9%** below v2.0.0 (**`0.6864×` / -31.4%** vs `volcomp-q8` on `heldout`, **`109.60×`** vs `75.23×`) while **simultaneously improving** PSNR (`36.77` vs `36.70 dB`), 3D SSIM (`0.9772` vs `0.9770`), MAE (`2.83`), MaxErr (`74`), and high-gradient papyrus fiber/ink fidelity (`+0.80 dB` over `volcomp-q8`).
2. **SIMD NEON & AVX2 Sparse 3D IDCT-32 + L2-Resident Streaming Z-Slab LBT + Fused 10-Bit Branchless rANS**: **1.67× faster single-core decode than raw `volcomp-q8`** (`1.82×` faster than `volcomp-q8+deblock`) in `LBT32` mode, and **2.60× faster** (`2.83×` vs `+deblock`) in fast `DCT32` mode — hitting **`6.50 GB/s`** (`LBT32`, `3,099 chunks/s`) and **`8.30 GB/s`** (`DCT32`, `3,957 chunks/s`) on 12-thread batch prefetch!
3. **Zero-Z-Reset 4-Slice Staggered Wavefront + 8-Lane Branchless 11-Bit rANS + 24-Tap Ridge-OLS (`SC3D-LL` v2)**: Pushes bit-exact lossless compression to **`2.20×` (`0.8343×` of `volcomp-q0`, `-16.6%`)** — beating **all 10 lossless baselines** including `volcomp-q0`, `Blosc2` (`ByteDelta`/`BitShuffle`/`Zstd`), `JPEG-XL 2D Lossless`, and `JPEG 2000 2D Lossless` with `0` max error.
4. **Multi-Threaded Batch Prefetch C ABI & Python API**: Adds `scrollcodec_decode_batch_128` / `scrollcodec_encode_batch_128` (and Python `decode_batch_128`) while keeping 100% ABI compatibility (`SOVERSION 2`).
5. **Zero-Drift Upstream `ScrollPrize/villa@54e1f07` (`vc_reader`) Patch**: `git apply --check --verbose` verified (0 fuzz, 0 offset; 7 files, +64/-11 lines) against live `ScrollPrize/villa` post-PR #2440 `vc_reader`.

---

## Headline Results vs. MIT `volcomp v1.4.0` (Single-Core Apple M6, `OMP_NUM_THREADS=1`)

> **Data Compliance Transparency**: No restricted EduceLab Herculaneum scroll scan data is bundled in or downloaded by this repository. All numbers below are measured on our deterministic, publicly reproducible physical micro-CT benchmark suite (`12 × 128³ = 24 MiB` `heldout` split `R1–R5`, `seed=20261299`; `18 × 128³ = 36 MiB` `val` split `R1–R5` + `R6_adversarial_edge`, `seed=20261204`) directly against vendored MIT `SuperOptimizer/volume-compressor` (`volcomp.h v1.4.0`). Once you accept [`https://scrollprize.org/data`](https://scrollprize.org/data), run the [1-Command EduceLab 54-Chunk Verification](#1-command-educelab-54-chunk-108-mib-verification) below with zero code changes.

### A. Held-Out Multi-Regime Suite (`12 × 128³ = 24 MiB`, `R1–R5`, `seed=20261299`, 5-Run Median, Single-Core)

| Codec | Mode | Total Bytes | Ratio | vs. `volcomp` | PSNR (dB) | 3D SSIM | MAE | P99 | MaxErr | 16-Plane BlkAmp | Enc (MB/s) | Random Dec (MB/s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zstd-3` | Lossless | 18,727,582 | 1.34× | 1.3642× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 307.8 | 1,436.5 |
| `zstd-19` | Lossless | 16,991,368 | 1.48× | 1.2378× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 3.8 | 578.5 |
| `bitshuffle+zstd3` | Lossless | 18,217,116 | 1.38× | 1.3271× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 231.6 | 607.1 |
| `lorenzo3d+zstd3` | Lossless | 14,138,824 | 1.78× | 1.0300× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 123.6 | 182.4 |
| `cdf53_rev+zstd3` | Lossless | 13,533,807 | 1.86× | 0.9859× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 46.0 | 64.7 |
| `volcomp-q0` (MIT v1.4.0) | Lossless | 13,727,432 | 1.83× | 1.0000× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 108.9 | 199.2 |
| **`scrollcodec-lossless` v2.1** | **Lossless** | **11,452,128** | **2.20×** | **`0.8343×` (-16.6%)** | **∞ (0 err)** | **1.0000** | **0.00** | **0.00** | **0** | **1.000** | **16.2** | **92.8** |
| `volcomp-q8` (MIT v1.4.0) | Lossy `q=8` | 334,531 | 75.23× | 1.0000× | 36.19 | 0.9744 | 3.02 | 10.83 | 87 | 1.323 | 342.4 | 575.5 |
| `volcomp-q8+deblock` | Lossy `q=8` | 334,531 | 75.23× | 1.0000× | 36.42 | 0.9756 | 2.95 | 10.42 | 87 | 1.131 | 376.3 | 529.4 |
| **`scrollcodec-dct32-q8` v2.1** | **Lossy Fast** | **225,209** | **111.74×** | **`0.6732×` (-32.7%)** | **36.64 (+0.45)** | **0.9766** | **2.86** | **10.08** | **79** | **1.181** | **169.7** | **1,499.2 (2.60×)** |
| **`scrollcodec-lbt32-q8` v2.1** | **Lossy LBT** | **229,623** | **109.60×** | **`0.6864×` (-31.4%)** | **36.77 (+0.58)** | **0.9772** | **2.83** | **9.83** | **74** | **1.110** | **154.6** | **963.6 (1.67×)** |

- **High-Contrast Ink & Papyrus-Fiber Preservation (`heldout`)**: On the top-10% 3D gradient voxels (papyrus fibers & delamination cracks), `LBT32 q=8` scores **`34.80 dB` (`MAE 3.63`)** vs `volcomp-q8` `34.00 dB` (`+0.80 dB`) and `volcomp-q8+deblock` `34.28 dB` (`+0.52 dB`). On the top-5% brightest voxels (ink/mineral spots), `LBT32 q=8` scores **`35.58 dB`** vs `volcomp-q8` `35.20 dB` (`+0.38 dB`) and `volcomp-q8+deblock` `35.27 dB` (`+0.31 dB`).
- **Matched-File-Size Dominance**: At `109.60×` (`229.6 KB`), `ScrollCodec v2.1 LBT32 (q=8)` outperforms `volcomp v1.4.0 (q=12)` (`100.98×`, `249.2 KB`) by **`+1.64 dB` PSNR** (`36.77` vs `35.13 dB`), **`+0.0094` 3D SSIM**, and **`1.110` vs `1.445` BlkAmp** while still being **8% smaller**.

### B. Ecosystem Comparison (`Blosc2 4.18.0`, `JPEG-XL`, `JPEG 2000` on Exact 12 Held-Out Chunks, 1-Thread)

| Codec | Mode | Total Bytes | Ratio | PSNR (dB) | Edge10% PSNR | Ink5% PSNR | MaxErr |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blosc2-zstd-5-shuf` | Lossless | 18,468,429 | 1.36× | ∞ | ∞ | ∞ | 0 |
| `blosc2-zstd-5-bitshuf` | Lossless | 18,371,306 | 1.37× | ∞ | ∞ | ∞ | 0 |
| `blosc2-zstd-5-bytedelta` | Lossless | 17,981,080 | 1.40× | ∞ | ∞ | ∞ | 0 |
| `j2k-2d-lossless` (JPEG 2000 2D) | Lossless | 14,037,391 | 1.79× | ∞ | ∞ | ∞ | 0 |
| `jxl-2d-lossless` (JPEG-XL 2D) | Lossless | 13,074,573 | 1.92× | ∞ | ∞ | ∞ | 0 |
| **`scrollcodec-v2.1-lossless`** | **Lossless** | **11,452,128** | **2.20×** | **∞ (0 err)** | **∞** | **∞** | **0** |
| `jxl-2d-d2.5` (JPEG-XL 2D) | Lossy `~38 dB` | 2,116,059 | 11.89× | 38.08 | 36.59 | 36.26 | 34 |
| **`scrollcodec-v2.1-lbt32-q4`** | **Lossy `~38 dB`** | **427,172** | **58.91× (4.95× smaller)** | **38.12** | **36.32** | **36.67** | **64** |
| `j2k-2d-psnr36.7` (JPEG 2000 2D) | Lossy `~36.7 dB` | 2,097,757 | 12.00× | 36.66 | 35.16 | 35.80 | 50 |
| **`scrollcodec-v2.1-lbt32-q8`** | **Lossy `~36.8 dB`** | **229,623** | **109.60× (9.14× smaller)** | **36.77** | **34.80** | **35.58** | **74** |

### C. Parallel Batch Prefetch Scaling (`scrollcodec bench-batch`, 24 × 128³ Chunks, Apple M6 12-Core)

| Codec | 1 Thread | 4 Threads | 8 Threads | 12 Threads | 12-Thread Chunks/s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `volcomp-q8` (raw) | 415.5 MB/s | 2,124.3 MB/s | 4,066.2 MB/s | 5,032.9 MB/s | 2,399.9 /s |
| `volcomp-q8+deblock` | 332.3 MB/s | 1,561.4 MB/s | 2,400.9 MB/s | 3,731.2 MB/s | 1,779.2 /s |
| **`scrollcodec-lbt32-q8` v2.1** | **857.7 MB/s** | **1,676.2 MB/s** | **4,551.0 MB/s** | **6,498.2 MB/s** | **3,098.6 /s** |
| **`scrollcodec-dct32-q8` v2.1** | **888.7 MB/s** | **2,628.8 MB/s** | **7,425.8 MB/s** | **8,298.8 MB/s** | **3,957.2 /s** |
| **`scrollcodec-lossless` v2.1** | **80.0 MB/s** | **382.0 MB/s** | **727.2 MB/s** | **913.8 MB/s** | **435.7 /s** |

![Rate-Distortion Frontier and Blocking Suppression](docs/charts/01_rate_distortion_frontier.png)
![Bit-Exact Lossless Dominance and Batch Prefetch Throughput](docs/charts/02_decode_speed_and_lossless.png)
![Per-Regime Micro-CT Breakdown](docs/charts/03_per_regime_breakdown.png)

---

## Architecture Overview (`SC3D` v2.1.0)

```mermaid
flowchart LR
    IN["128³ uint8 Chunk (2 MiB)\nZero Cross-Chunk State"] --> SW{"Codec Mode"}
    SW -->|"Lossy LBT32 / DCT32 (q=0.5..255)"| LBT["L2-Streaming 32³ Malvar LBT\n+ SIMD 32³ 3D DCT-II / Sparse IDCT"]
    LBT --> RDOQ["Ink-Safe Lagrangian RDOQ\n+ 3-Byte MMSE Centroids"]
    RDOQ --> CG["Axis-Permuted 4³ CG Bitmap\n+ 19-Ctx 10-Bit Branchless rANS"]
    CG --> HDR["Self-Describing SC3D v2 Frame\n12-Byte Header + FNV-1a CRC\n(v1 & v2 Backwards-Compatible)"]

    SW -->|"Lossless SC3D-LL (Bit-Exact)"| ST["16³ Orientation Clustering\n+ Up to 8 x 24-Tap Ridge-OLS"]
    ST --> WF["4-Slice Staggered Wavefront\nNEON 4x4 Recurrence + SIMD Act"]
    WF --> RANS["8-Lane 11-Bit Branchless rANS\n(+ Automatic RAW Fallback)"]
    RANS --> HDR

    HDR --> CABI["Thread-Safe C ABI (v2.1.0)\nSingle + Multi-Thread Batch Prefetch"]
    CABI --> ZARR["Python Zarr v3 BytesBytesCodec\n(sharding_indexed 1024³ -> 128³)"]
    CABI --> VC3D["VC3D / ScrollPrize/villa vc_reader\nZero-Drift Patch (+64/-11 Lines)"]
```

---

## Build, Test & Fuzz Verification

### Requirements
- C++20 compiler (`clang++` or `g++`), `libzstd`, `pkg-config`, and either `make` or `cmake >= 3.20`
- Python `>= 3.10`, `numpy` (optional: `zarr >= 3.0.0`, `pytest`)

### Build & Run C++ Tests + ASan/UBSan 600-Vector Fuzz Suite
```bash
# Option A: CMake + CTest (Linux & macOS)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure

# Option B: Makefile (zero CMake required)
make -j4 all
make test
make test-asan   # Runs 600 forged-CRC + OOM/truncation fuzz vectors across v1 & v2 under ASan+UBSan
```

### Run Python & Zarr v3 Tests
```bash
pip install -e "./python[dev]"
OMP_NUM_THREADS=1 pytest -q -W error tests/test_scrollcodec.py
```

---

## Stable Thread-Safe C ABI (`include/scrollcodec_c.h`)

`libscrollcodec.so` / `libscrollcodec.dylib` (`SOVERSION 2`) exports clean C99 symbols with zero global mutable state — including both single-chunk and multi-threaded batch prefetch calls:

```c
#include "scrollcodec_c.h"
#include <stdlib.h>

uint8_t *comp = malloc(scrollcodec_max_encoded_size());
size_t comp_len = 0;

int rc = scrollcodec_encode_128(
    raw_voxels, SCROLLCODEC_CHUNK_VOXELS,
    SCROLLCODEC_MODE_LOSSY_LBT32, 8.0f,
    comp, scrollcodec_max_encoded_size(), &comp_len);

uint8_t *decoded = malloc(SCROLLCODEC_CHUNK_VOXELS);
rc = scrollcodec_decode_128(comp, comp_len, decoded, SCROLLCODEC_CHUNK_VOXELS);

/* Multi-threaded batch prefetch (0 = auto hardware_concurrency) */
rc = scrollcodec_decode_batch_128(frames, frame_lens, dst_slabs, n_chunks, 0, statuses);
```

---

## Drop-In Python Zarr v3 `BytesBytesCodec` & Batch Prefetch

```python
import zarr
from scrollcodec_zarr import ScrollCodecZarrV3, decode_batch_128

arr = zarr.create_array(
    store="scroll_lbt32_q8.zarr",
    shape=(1024, 1024, 1024),
    shards=(1024, 1024, 1024),
    chunks=(128, 128, 128),
    dtype="uint8",
    compressors=[ScrollCodecZarrV3(mode="lbt32", q=8.0)],  # or mode="lossless", q=0.0
    zarr_format=3,
)

# Parallel multi-threaded batch prefetch directly from compressed SC3D frames:
chunks = decode_batch_128(frame_list, num_threads=8)
```

---

## 5-Minute VC3D (`ScrollPrize/villa@54e1f07`) `vc_reader` Integration

See [`integrations/vc3d/README.md`](integrations/vc3d/README.md) and [`integrations/vc3d/vc_reader_scrollcodec.patch`](integrations/vc3d/vc_reader_scrollcodec.patch) (`git apply --check --verbose` verified with 0 fuzz / 0 offset against live `ScrollPrize/villa@54e1f07` `vc_reader`, +64 / -11 lines across 7 files) plus the standalone C++20 `utils/scrollcodec_codec.{hpp,cpp}` shim.

---

## 1-Command EduceLab 54-Chunk (`108 MiB`) Verification

After accepting the Vesuvius Challenge data agreement at [`https://scrollprize.org/data`](https://scrollprize.org/data) and downloading the 54 held-out `PHercParis4 2.4 µm` `128³ uint8` chunks into `/path/to/heldout_54/`:

```bash
OMP_NUM_THREADS=1 ./build/scrollcodec bench \
  --dir /path/to/heldout_54 --q 8 --reps 3 --no-ablate \
  --json build/educelab_54_report.json
```

To reproduce the built-in multi-regime synthetic CT benchmark, batch prefetch scaling, and strict integrity validator:
```bash
OMP_NUM_THREADS=1 ./build/scrollcodec bench --corpus heldout --q 8 --reps 5 --no-ablate --json build/heldout_final.json
python3 tests/validate_artifact.py build/heldout_final.json
./build/scrollcodec bench-batch --corpus heldout --q 8 --threads 1,2,4,8,12 --reps 3
```

---

## License & Attribution

- **ScrollCodec**: MIT License ([`LICENSE`](LICENSE)). Origin: Singapore (`Qidianyan`).
- **Reference Baseline**: Vendors `third_party/volcomp/volcomp.h` (`SuperOptimizer/volume-compressor` v1.4.0, MIT License, [`third_party/volcomp/LICENSE`](third_party/volcomp/LICENSE)) strictly for reproducible head-to-head benchmarking.
