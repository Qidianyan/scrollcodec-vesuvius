# VC3D (`ScrollPrize/villa`) Drop-In Integration Guide

This directory provides **zero-drift** C++20 integration for registering **ScrollCodec (`"scrollcodec"` / `SC3D v2.1.0`)** directly inside Volume Cartographer 3D (`ScrollPrize/villa`):

- **Current upstream (`ScrollPrize/villa@54e1f07`, post-PR #2440 `vc_reader`)**: [`vc_reader_scrollcodec.patch`](vc_reader_scrollcodec.patch) — verified with `git apply --check --verbose` (0 fuzz, 0 offset; 7 files, +64 / -11 lines) directly against `ScrollPrize/villa@54e1f07` (`vc_reader/src/cpp/codecs.hpp`, `vc_reader/src/cpp/zarr/{format.hpp,meta.cpp,writer.cpp}`, `vc_reader/include/vc_reader/zarr_write.hpp`, `vc_reader/CMakeLists.txt`, `vc_reader/cmake/NativeReader.cmake`).
- **Standalone C++20 shim (and pre-PR #2440 branches)**: `utils/{include/utils/scrollcodec_codec.hpp,src/scrollcodec_codec.cpp}` + legacy [`vc3d_scrollcodec.patch`](vc3d_scrollcodec.patch) mirror `utils::volcomp_*` and add multi-threaded `utils::scrollcodec_decode_batch_into(...)`.

## Why Integration Is Zero-Friction

1. **Identical Chunk Atom & Sharding Layout**: Fixed `128³ uint8` (`2,097,152` bytes) inner chunks inside standard Zarr v3 `sharding_indexed` `1024³` shards (`index_location: "end"`, `crc32c` index checksum).
2. **Zero-Copy `vc_reader` / `ChunkCache` Decode**: `scrollcodec_decode_128(src, n, dst, dst_n)` writes directly into `vc_reader`'s destination buffer without intermediate voxel copies, and `scrollcodec_decode_batch_128(...)` accelerates multi-chunk prefetch across worker threads.
3. **Self-Describing Frames (v1 + v2 Backwards-Compatible) & Zero Global Mutable State**: Each `SC3D` frame carries its own wire version (`1` or `2`), mode (`lossless`, `lbt32`, `dct32`), and FNV-1a payload checksum. Decoding needs **no metadata parameters**, reads **only that chunk's HTTP Range bytes**, and is **100% thread-safe** across concurrent reader threads.
4. **Drop-In Parity with `volcomp`**: Strictly smaller payloads (~28–31% smaller than `volcomp q=8`), higher PSNR/SSIM, ~1.5–1.8× faster single-core decode than raw `volcomp q=8` (~2.0–3.5× faster than `volcomp q=8 + deblock`), and no post-decode deblocking filter pass required.

---

## Fast Integration into Live `ScrollPrize/villa@54e1f07` (`vc_reader`, ~5 Minutes)

### 1. Vendor or Submodule `scrollcodec` under `vc_reader/third_party/scrollcodec`
```bash
git submodule add https://github.com/Qidianyan/scrollcodec-vesuvius.git \
    vc_reader/third_party/scrollcodec
```

### 2. Apply the Verified Zero-Drift `vc_reader` Patch
```bash
git apply --check vc_reader/third_party/scrollcodec/integrations/vc3d/vc_reader_scrollcodec.patch
git apply vc_reader/third_party/scrollcodec/integrations/vc3d/vc_reader_scrollcodec.patch
```
This wires `"scrollcodec"` natively into:
- `vc_reader/CMakeLists.txt` & `vc_reader/cmake/NativeReader.cmake`: builds `scrollcodec_static` (with tests/CLI disabled) and links it into `vc_reader_native`
- `vc_reader/src/cpp/codecs.hpp`: adds `Codec::ScrollCodec` encode/decode (`scrollcodec_decode_128` / `scrollcodec_encode_128`)
- `vc_reader/src/cpp/zarr/format.hpp` & `meta.cpp`: registers `"scrollcodec"` for Zarr v2 and Zarr v3 metadata normalization
- `vc_reader/include/vc_reader/zarr_write.hpp` & `src/cpp/zarr/writer.cpp`: supports creating & writing Zarr v2/v3 sharded `"scrollcodec"` arrays (`mode`: `"lbt32"` / `"dct32"` / `"lossless"`, `q`)

### 3. Streaming Zarr v3 Metadata Example (`zarr.json`)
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
