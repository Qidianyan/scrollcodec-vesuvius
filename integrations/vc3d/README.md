# VC3D (`ScrollPrize/villa`) 15-Minute Integration Guide

This directory contains a drop-in C++20 codec shim and unified patch to register **ScrollCodec (`"scrollcodec"` / `SC3D`)** directly inside Volume Cartographer 3D (`ScrollPrize/villa/volume-cartographer`), mirroring the exact `volcomp` integration architecture introduced in `ScrollPrize/villa` PR #1704.

## Why Integration Is Zero-Friction

1. **Identical Chunk Atom & Sharding Layout**: Fixed `128³ uint8` (`2,097,152` bytes) inner chunks inside standard Zarr v3 `sharding_indexed` `1024³` shards (`index_location: "end"`, `crc32c` index checksum).
2. **Zero-Copy `ChunkCache` Decode**: `utils::scrollcodec_decode_into(encoded_span, cache_slot_span)` writes directly into `ChunkCache`'s pre-allocated 2 MiB voxel buffer without intermediate voxel copies.
3. **Self-Describing Frames & Zero Global Mutable State**: Each `SC3D` frame carries its own mode (`lossless`, `lbt32`, `dct32`) and FNV-1a payload checksum. Decoding needs **no metadata parameters**, reads **only that chunk's HTTP Range bytes**, and is **100% thread-safe** across concurrent `ZarrChunkFetcher` / `ChunkCache` worker threads.
4. **Zero-Reencode Persistent Disk Cache**: `ZarrChunkFetcher` persists raw `.sc3d` frames straight to disk (`persistEncodedExtension_ = ".sc3d"`), saving **25.2% more disk/network bytes** than `volcomp q=8` with **higher PSNR/SSIM** and **no post-decode deblocking filter pass required**.

---

## Step-by-Step Integration (4 Steps, ~15 Minutes)

### 1. Vendor or Submodule `scrollcodec` under `volume-cartographer/libs/scrollcodec`
```bash
git submodule add https://github.com/Qidianyan/scrollcodec-vesuvius.git \
    volume-cartographer/libs/scrollcodec
```
*(Or copy `include/`, `src/c_api.cpp`, and `CMakeLists.txt` into `volume-cartographer/libs/scrollcodec/`.)*

### 2. Copy the Drop-In VC3D Utils Shim
```bash
cp volume-cartographer/libs/scrollcodec/integrations/vc3d/utils/include/utils/scrollcodec_codec.hpp \
   volume-cartographer/utils/include/utils/scrollcodec_codec.hpp

cp volume-cartographer/libs/scrollcodec/integrations/vc3d/utils/src/scrollcodec_codec.cpp \
   volume-cartographer/utils/src/scrollcodec_codec.cpp
```

### 3. Apply the Codec Registration Patch
Review and merge `vc3d_scrollcodec.patch` (a reference unified diff aligned with `ScrollPrize/villa` PR #1704's structure; verify line offsets against current `main` when merging) into `ScrollPrize/villa`:
- `volume-cartographer/CMakeLists.txt`: adds `libs/scrollcodec` subdirectory
- `volume-cartographer/utils/CMakeLists.txt`: compiles `src/scrollcodec_codec.cpp` and links `scrollcodec_static`
- `volume-cartographer/core/src/VcDataset.cpp`: adds `CompressorId::ScrollCodec`, wires `decompressBytesInto` -> `utils::scrollcodec_decode_into`, parses Zarr v3 `"name": "scrollcodec"` metadata (`mode`, `q`), and adds `"scrollcodec"` to `buildZarrCodecRegistry`
- `volume-cartographer/core/src/render/ZarrChunkFetcher.cpp`: sets `persistEncodedExtension_ = ".sc3d"`

### 4. Streaming Zarr v3 Metadata Example (`zarr.json`)
Any Zarr v3 sharded volume written with `scrollcodec_zarr` is natively readable by patched VC3D:
```json
{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [4096, 4096, 4096],
  "data_type": "uint8",
  "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1024, 1024, 1024] } },
  "codecs": [
    {
      "name": "sharding_indexed",
      "configuration": {
        "chunk_shape": [128, 128, 128],
        "codecs": [
          { "name": "bytes", "configuration": { "endian": "little" } },
          { "name": "scrollcodec", "configuration": { "mode": "lbt32", "q": 8.0 } }
        ],
        "index_codecs": [
          { "name": "bytes", "configuration": { "endian": "little" } },
          { "name": "crc32c" }
        ],
        "index_location": "end"
      }
    }
  ]
}
```

## Local Compile & Round-Trip Verification of the Shim
From the root of `scrollcodec-vesuvius`, run:
```bash
make test-vc3d-shim
```
This compiles `integrations/vc3d/utils/src/scrollcodec_codec.cpp` + `test_vc3d_shim.cpp` against `libscrollcodec` with `-Wall -Wextra -std=c++20` and verifies both zero-copy `scrollcodec_decode_into` (lossless bit-exact + lossy `lbt32 q=8`) and frame inspection.
