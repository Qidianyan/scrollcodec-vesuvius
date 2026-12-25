"""ScrollCodec (SC3D v2.1.0) Python & Zarr v3 Codec Package."""

from ._ffi import (
    CHUNK_DIM,
    CHUNK_VOXELS,
    ENCODE_BOUND,
    FRAME_HEADER_BYTES,
    MODE_ADCT,
    MODE_DCT32,
    MODE_LBT32,
    MODE_LOSSLESS,
    MODE_W97,
    FrameInfo,
    ScrollCodecError,
    inspect_frame,
    library_version,
    load_library,
)
from .codec import ScrollCodec, decode_128, decode_batch_128, encode_128
from .sharded_store import ByteRangeRead, ZarrV3ShardedStore, crc32c
from .zarr_v3 import HAS_ZARR_V3, ScrollCodecZarrV3

__version__ = "2.1.0"

__all__ = [
    "CHUNK_DIM",
    "CHUNK_VOXELS",
    "ENCODE_BOUND",
    "FRAME_HEADER_BYTES",
    "MODE_LOSSLESS",
    "MODE_W97",
    "MODE_ADCT",
    "MODE_DCT32",
    "MODE_LBT32",
    "HAS_ZARR_V3",
    "FrameInfo",
    "ScrollCodecError",
    "ScrollCodec",
    "ScrollCodecZarrV3",
    "ByteRangeRead",
    "ZarrV3ShardedStore",
    "crc32c",
    "library_version",
    "inspect_frame",
    "load_library",
    "encode_128",
    "decode_128",
    "decode_batch_128",
]
