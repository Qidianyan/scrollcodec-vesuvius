# `scrollcodec-zarr`

Python bindings and native **Zarr v3 `BytesBytesCodec`** adapter (`zarr.codecs` entry point `"scrollcodec"`) for **ScrollCodec (`SC3D` v2.0.0)** — an independently decodable `128³ uint8` 3D micro-CT codec for the Vesuvius Challenge.

## Install

Build `libscrollcodec.{so,dylib}` in the parent repository first (`cmake -S . -B build && cmake --build build` or `make -j1 all`), then:

```bash
pip install -e ".[zarr]"
```

## Quick Example (Zarr v3 `sharding_indexed`)

```python
import zarr
from scrollcodec_zarr import ScrollCodecZarrV3

arr = zarr.create_array(
    store="scroll.zarr",
    shape=(1024, 1024, 1024),
    shards=(1024, 1024, 1024),
    chunks=(128, 128, 128),
    dtype="uint8",
    compressors=[ScrollCodecZarrV3(mode="lbt32", q=8.0)],
    zarr_format=3,
)
```

See the root repository README for full benchmarks, C ABI docs, and VC3D integration.
