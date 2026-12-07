# ScrollCodec (`SC3D` v2.0.0)

**High-Performance Random-Access 3D Micro-CT Codec for the Vesuvius Challenge**

[![License: MIT](https://img.shields.io/badge/License-MIT-1D4ED8.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-111827.svg)](CMakeLists.txt)
[![Zarr v3](https://img.shields.io/badge/Zarr-v3%20BytesBytesCodec-0369A1.svg)](python/scrollcodec_zarr/zarr_v3.py)
[![CI](https://github.com/Qidianyan/scrollcodec-vesuvius/actions/workflows/ci.yml/badge.svg)](https://github.com/Qidianyan/scrollcodec-vesuvius/actions/workflows/ci.yml)

`ScrollCodec` is a production C++20, MIT-licensed volumetric codec purpose-built for independently decodable **`128³ uint8` (`2 MiB`) micro-CT chunks** inside Zarr v3 `sharding_indexed` `1024³` shards and Volume Cartographer 3D (**VC3D**).

Every compressed `SC3D` frame is 100% self-contained with **zero cross-chunk dependencies**, **zero global mutable state** (fully thread-safe across `ChunkCache` workers), built-in **FNV-1a payload integrity checking**, and **ASan/UBSan-verified bounds safety** against corrupted or adversarial streams.

---

## Headline Results vs. MIT `volcomp v1.4.0` (Single-Core Apple M6, `OMP_NUM_THREADS=1`)

> **Data Compliance Transparency**: No restricted EduceLab Herculaneum scroll scan data is bundled in or downloaded by this repository. All numbers below are measured on our deterministic, publicly reproducible physical micro-CT benchmark suite spanning 6 regimes total (`R1–R5` across 12 chunks in the `heldout` split, `seed=20261299`; `R1–R5` plus `R6_adversarial_edge` smooth-mask and uniform white-noise null tests across 18 chunks in the `val` split, `seed=20261204`) directly against vendored MIT `SuperOptimizer/volume-compressor` (`volcomp.h v1.4.0`). Once you accept the official terms at [`https://scrollprize.org/data`](https://scrollprize.org/data), run the [1-Command EduceLab 54-Chunk Verification](#1-command-educelab-54-chunk-108-mib-verification) below to reproduce on real Herculaneum chunks with zero code changes.

### Held-Out Multi-Regime Suite (`12 × 128³ = 24 MiB`, `R1–R5`, `seed=20261299`, 3-Run Median, Single-Core)

| Codec | Mode | Total Bytes | Ratio | vs. `volcomp` | PSNR (dB) | 3D SSIM | MAE | P99 | MaxErr | 16-Plane BlkAmp | Enc (MB/s) | Random Dec (MB/s) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zstd-3` | Lossless | 18,727,582 | 1.34× | 1.3642× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 695.4 | 1,809.1 |
| `zstd-19` | Lossless | 16,991,368 | 1.48× | 1.2378× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 14.0 | 913.0 |
| `bitshuffle+zstd3` | Lossless | 18,217,116 | 1.38× | 1.3271× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 431.2 | 893.8 |
| `lorenzo3d+zstd3` | Lossless | 14,138,824 | 1.78× | 1.0300× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 348.5 | 423.7 |
| `cdf53_rev+zstd3` | Lossless | 13,533,807 | 1.86× | 0.9859× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 120.8 | 158.9 |
| `volcomp-q0` (MIT v1.4.0) | Lossless | 13,727,432 | 1.83× | 1.0000× | ∞ | 1.0000 | 0.00 | 0.00 | 0 | 1.000 | 245.3 | 342.4 |
| **`scrollcodec-lossless`** | **Lossless** | **11,546,888** | **2.18×** | **`0.8412×` (-15.9%)** | **∞ (0 err)** | **1.0000** | **0.00** | **0.00** | **0** | **1.000** | **76.7** | **152.1** |
| `volcomp-q8` (MIT v1.4.0) | Lossy `q=8` | 334,531 | 75.23× | 1.0000× | 36.19 | 0.9744 | 3.02 | 10.83 | 87 | 1.323 | 785.1 | 1,211.8 |
| `volcomp-q8+deblock` | Lossy `q=8` | 334,531 | 75.23× | 1.0000× | 36.42 | 0.9756 | 2.95 | 10.42 | 87 | 1.131 | 764.3 | 843.7 |
| **`scrollcodec-dct32-q8`** | **Lossy Fast** | **244,534** | **102.91×** | **`0.7310×` (-26.9%)** | **36.57 (+0.38)** | **0.9763** | **2.88** | **10.58** | **80** | **1.183** | **260.6** | **805.1** |
| **`scrollcodec-lbt32-q8`** | **Lossy LBT** | **250,180** | **100.59×** | **`0.7479×` (-25.2%)** | **36.70 (+0.51)** | **0.9770** | **2.84** | **10.00** | **75** | **1.109** | **266.3** | **709.4** |

- **Peak Memory Footprint**: `80.2 MiB` RSS (`84,131,840 B`, persisted as `peak_rss_bytes` in `heldout_final.json`) for the full multi-codec benchmark runner (single-chunk decode working set `< 12 MiB`).
- **Matched-File-Size Dominance**: At identical `~101×` compression (`~250 KB` across 12 chunks), `ScrollCodec LBT32 (q=8)` outperforms `volcomp v1.4.0 (q=12)` by **`+1.57 dB` PSNR** (`36.70` vs `35.13 dB`), **`+0.0092` 3D SSIM** (`0.9770` vs `0.9678`), and **`1.109` vs `1.445` 16-plane BlkAmp** (`+1.26 dB` over `volcomp+deblock`!).

![Rate-Distortion Frontier and Blocking Suppression](docs/charts/01_rate_distortion_frontier.png)
![Single-Core Decode Speed and Bit-Exact Lossless Comparison](docs/charts/02_decode_speed_and_lossless.png)
![Per-Regime Micro-CT Breakdown](docs/charts/03_per_regime_breakdown.png)

---

## Architecture Overview

```mermaid
flowchart LR
    IN["128³ uint8 Chunk (2 MiB)\nZero Cross-Chunk State"] --> SW{"Codec Mode"}
    SW -->|"Lossy LBT32 / DCT32 (q=0.5..255)"| LBT["Internal 32³ Malvar 4-Pt LBT\n+ 32³ Orthonormal 3D DCT-II"]
    LBT --> WF["Water-Filling Quantizer (exp 0.16)\n+ Laplacian Centroid Dequant"]
    WF --> CG["4³ Coeff-Group Bitmap (Zstd)\n+ 25-Ctx 4-Way Interleaved rANS"]
    CG --> HDR["Self-Describing SC3D Frame\n12-Byte Header + FNV-1a CRC"]

    SW -->|"Lossless SC3D-LL (Bit-Exact)"| ST["16³ Structure-Tensor Clustering\n+ Up to 4 × 13-Tap Ridge-OLS"]
    ST --> ACT["NEON Row-Precompute Predictor\n+ Adaptive 16-Ctx Activity LUT"]
    ACT --> RANS["4-Way Unrolled 12-Bit rANS\n(+ Automatic RAW Fallback)"]
    RANS --> HDR

    HDR --> CABI["Thread-Safe C ABI\nlibscrollcodec.{so,dylib}"]
    CABI --> ZARR["Python Zarr v3 BytesBytesCodec\n(sharding_indexed 1024³ → 128³)"]
    CABI --> VC3D["VC3D C++ Drop-In Shim\n(VcDataset / ChunkCache / .sc3d)"]
```

### Why ScrollCodec Beats `volcomp v1.4.0`
1. **32³ Reversible Lapped Transform Inside `128³` (`SC3D-LBT32`)**: Replaces `16³` hard-partitioned DCT blocks with `32³` blocks bridged by an exact DC-preserving 4-point reversible overlap operator strictly inside each `128³` chunk—delivering **8× finer 3D spectral resolution** for quasi-periodic wound papyrus sheets while cutting 16-plane blocking amplification below `volcomp+deblock` with zero post-filter pass.
2. **Water-Filling Quantization & HEVC-Style `4³` Coefficient Groups**: Replaces steep radial attenuation `(1+u+v+w)^0.65` with near-flat water-filling `(1+0.08r)^0.16` + deadzone `0.74` + Laplacian centroid bias `0.10`, paired with transposed `4³` CG significance maps and 25-context 4-way interleaved rANS (separate first-run, continuation-run/EOB, and magnitude-conditioned contexts) plus exact `16³` masked-air `zero_guard`.
3. **NEON-Accelerated Multi-Model Ridge-OLS Lossless (`SC3D-LL`)**: Fits up to 4 orientation-clustered 13-tap causal Q10 fixed-point 3D Wiener predictors per chunk (eliminating the 8× shot-noise variance amplification of fixed 3D Lorenzo), pre-accumulates 11 non-current-row taps in 16-voxel ARM NEON vector passes, and decodes via 4-way unrolled bounds-checked 12-bit rANS (`152.1–170.8 MB/s` single-core, `0` max error, automatic RAW fallback `<= raw + 13 B` across all modes so `scrollcodec_max_encoded_size()` is a strict hard bound even on incompressible Bernoulli noise at `q=0.5`).

---

## Build, Test & Fuzz Verification

### Requirements
- C++20 compiler (`clang++` or `g++`), `libzstd`, `pkg-config`, and either `make` or `cmake >= 3.20`
- Python `>= 3.10`, `numpy` (optional: `zarr >= 3.0.0`, `pytest`)

### Build & Run C++ Tests + ASan/UBSan Fuzz Suite
```bash
# Option A: CMake + CTest (Linux & macOS)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure

# Option B: Makefile (zero CMake required)
make -j1 all
make -j1 test
make -j1 test-asan   # Runs 300 forged-checksum + OOM/truncation adversarial fuzz vectors under ASan+UBSan
```

### Run Python & Zarr v3 Tests
```bash
pip install -e "./python[dev]"
OMP_NUM_THREADS=1 pytest -q -W error tests/test_scrollcodec.py
```

---

## Stable Thread-Safe C ABI (`include/scrollcodec_c.h`)

`libscrollcodec.so` / `libscrollcodec.dylib` exports **only** the C99-compatible ABI symbols in [`include/scrollcodec_c.h`](include/scrollcodec_c.h) with zero global mutable state:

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
```

---

## Drop-In Python Zarr v3 `BytesBytesCodec`

Installing `python/` automatically registers the `"scrollcodec"` entry point under `zarr.codecs`:

```python
import numpy as np
import zarr
from scrollcodec_zarr import ScrollCodecZarrV3

arr = zarr.create_array(
    store="scroll_lbt32_q8.zarr",
    shape=(1024, 1024, 1024),
    shards=(1024, 1024, 1024),
    chunks=(128, 128, 128),
    dtype="uint8",
    compressors=[ScrollCodecZarrV3(mode="lbt32", q=8.0)],  # or mode="lossless", q=0.0
    zarr_format=3,
)
```

---

## 15-Minute VC3D (`ScrollPrize/villa`) Integration

See [`integrations/vc3d/README.md`](integrations/vc3d/README.md) for the complete drop-in C++20 shim (`utils/include/utils/scrollcodec_codec.hpp`, `utils/src/scrollcodec_codec.cpp`) and unified patch (`vc3d_scrollcodec.patch`) wiring `CompressorId::ScrollCodec`, zero-copy `ChunkCache` decoding via `scrollcodec_decode_into`, and `.sc3d` persistent cache pass-through into `VcDataset.cpp` and `ZarrChunkFetcher.cpp`.

---

## 1-Command EduceLab 54-Chunk (`108 MiB`) Verification

After accepting the Vesuvius Challenge data agreement at [`https://scrollprize.org/data`](https://scrollprize.org/data) and downloading the 54 held-out `PHercParis4 2.4 µm` `128³ uint8` chunks into `/path/to/heldout_54/`:

```bash
OMP_NUM_THREADS=1 ./build/scrollcodec bench \
  --dir /path/to/heldout_54 --q 8 --reps 3 --no-ablate \
  --json build/educelab_54_report.json
```

To reproduce the built-in multi-regime synthetic CT benchmark and verify all strict invariants:
```bash
OMP_NUM_THREADS=1 ./build/scrollcodec bench --corpus heldout --q 8 --reps 3 --no-ablate --json build/heldout_final.json
python3 tests/validate_artifact.py build/heldout_final.json
```

---

## License & Attribution

- **ScrollCodec**: MIT License ([`LICENSE`](LICENSE)). Origin: Singapore (`Qidianyan`).
- **Reference Baseline**: Vendors `third_party/volcomp/volcomp.h` (`SuperOptimizer/volume-compressor` v1.4.0, MIT License, [`third_party/volcomp/LICENSE`](third_party/volcomp/LICENSE)) strictly for reproducible head-to-head benchmarking.
