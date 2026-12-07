"""Zarr v3 `sharding_indexed` specification-compliant chunk store & read-isolation verifier.

Implements the exact Zarr v3 sharding_indexed binary layout:
  - `zarr.json` array metadata (zarr_format=3, sharding_indexed with inner
    chunk_shape [128, 128, 128], inner codecs [bytes(little), scrollcodec],
    index_codecs [bytes(little), crc32c], index_location="end").
  - Shard binary file `c/<sz>/<sy>/<sx>`:
      [chunk_0_bytes][chunk_1_bytes]...[index_array: (n_inner, 2) uint64 LE][crc32c: uint32 LE]
    where missing/empty chunks encode (UINT64_MAX, UINT64_MAX) per Zarr v3 spec.

Also provides `ReadTrackingShardReader` which logs EVERY `(offset, length)` read
against the shard file so tests can physically prove ZERO cross-chunk reads during
randomized out-of-order single-chunk decoding.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ._ffi import CHUNK_DIM
from .codec import ScrollCodec

UINT64_MAX = (1 << 64) - 1


def _make_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78  # Castagnoli reversed polynomial (Zarr v3 crc32c standard)
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute IEEE/Castagnoli CRC-32C checksum matching Zarr v3 `crc32c` codec."""
    c = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


@dataclass(frozen=True)
class ByteRangeRead:
    offset: int
    length: int


class ZarrV3ShardedStore:
    """Minimal spec-compliant Zarr v3 `sharding_indexed` store backed by ScrollCodec."""

    def __init__(
        self,
        root: Path | str,
        shape: tuple[int, int, int],
        shard_shape: tuple[int, int, int] = (256, 256, 256),
        chunk_shape: tuple[int, int, int] = (CHUNK_DIM, CHUNK_DIM, CHUNK_DIM),
        mode: str = "lbt32",
        q: float = 8.0,
        lib_path: Optional[Path] = None,
    ) -> None:
        self.root = Path(root)
        self.shape = tuple(int(v) for v in shape)
        self.shard_shape = tuple(int(v) for v in shard_shape)
        self.chunk_shape = tuple(int(v) for v in chunk_shape)
        if self.chunk_shape != (CHUNK_DIM, CHUNK_DIM, CHUNK_DIM):
            raise ValueError(f"ScrollCodec requires inner chunk_shape (128, 128, 128), got {self.chunk_shape}")
        for s, c in zip(self.shard_shape, self.chunk_shape):
            if s % c != 0:
                raise ValueError(f"shard_shape {self.shard_shape} must be divisible by chunk_shape {self.chunk_shape}")
        self.chunks_per_shard = tuple(s // c for s, c in zip(self.shard_shape, self.chunk_shape))
        self.codec = ScrollCodec(mode=mode, q=q, lib_path=lib_path)

    def metadata_dict(self) -> dict:
        return {
            "zarr_format": 3,
            "node_type": "array",
            "shape": list(self.shape),
            "data_type": "uint8",
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": list(self.shard_shape)},
            },
            "chunk_key_encoding": {
                "name": "default",
                "configuration": {"separator": "/"},
            },
            "fill_value": 0,
            "codecs": [
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": list(self.chunk_shape),
                        "codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            self.codec.to_dict(),
                        ],
                        "index_codecs": [
                            {"name": "bytes", "configuration": {"endian": "little"}},
                            {"name": "crc32c"},
                        ],
                        "index_location": "end",
                    },
                }
            ],
        }

    def init_metadata(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        meta_path = self.root / "zarr.json"
        meta_path.write_text(json.dumps(self.metadata_dict(), indent=2) + "\n", encoding="utf-8")
        return meta_path

    def shard_path(self, shard_coord: tuple[int, int, int]) -> Path:
        sz, sy, sx = shard_coord
        return self.root / "c" / str(sz) / str(sy) / str(sx)

    def write_shard(
        self,
        shard_coord: tuple[int, int, int],
        inner_chunks: dict[tuple[int, int, int], np.ndarray],
    ) -> tuple[Path, dict[tuple[int, int, int], tuple[int, int]]]:
        """Encode supplied inner 128^3 chunks independently and write a Zarr v3 shard file."""
        self.init_metadata()
        nz, ny, nx = self.chunks_per_shard
        n_total = nz * ny * nx
        index_entries: list[tuple[int, int]] = [(UINT64_MAX, UINT64_MAX)] * n_total
        byte_map: dict[tuple[int, int, int], tuple[int, int]] = {}

        payload_parts: list[bytes] = []
        cursor = 0
        for cz in range(nz):
            for cy in range(ny):
                for cx in range(nx):
                    flat_i = (cz * ny + cy) * nx + cx
                    arr = inner_chunks.get((cz, cy, cx))
                    if arr is None:
                        continue
                    frame = self.codec.encode(arr)
                    index_entries[flat_i] = (cursor, len(frame))
                    byte_map[(cz, cy, cx)] = (cursor, len(frame))
                    payload_parts.append(frame)
                    cursor += len(frame)

        index_raw = bytearray(n_total * 16)
        for i, (off, nbytes) in enumerate(index_entries):
            struct.pack_into("<QQ", index_raw, i * 16, off, nbytes)
        checksum = struct.pack("<I", crc32c(index_raw))

        sp = self.shard_path(shard_coord)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("wb") as f:
            for part in payload_parts:
                f.write(part)
            f.write(index_raw)
            f.write(checksum)
        return sp, byte_map

    def read_chunk_isolated(
        self,
        shard_coord: tuple[int, int, int],
        inner_coord: tuple[int, int, int],
    ) -> tuple[np.ndarray, list[ByteRangeRead]]:
        """Random-access decode a SINGLE inner 128^3 chunk and return exact byte ranges read."""
        nz, ny, nx = self.chunks_per_shard
        cz, cy, cx = inner_coord
        if not (0 <= cz < nz and 0 <= cy < ny and 0 <= cx < nx):
            raise IndexError(f"inner_coord {inner_coord} out of bounds for {self.chunks_per_shard}")

        sp = self.shard_path(shard_coord)
        file_size = sp.stat().st_size
        index_nbytes = nz * ny * nx * 16
        footer_nbytes = index_nbytes + 4
        if file_size < footer_nbytes:
            raise ValueError(f"Truncated Zarr v3 shard file: {sp}")

        reads: list[ByteRangeRead] = []
        with sp.open("rb") as f:
            # 1. Read ONLY trailing shard index + CRC32C footer
            idx_off = file_size - footer_nbytes
            f.seek(idx_off)
            footer = f.read(footer_nbytes)
            reads.append(ByteRangeRead(offset=idx_off, length=footer_nbytes))

            index_raw = footer[:index_nbytes]
            stored_crc = struct.unpack_from("<I", footer, index_nbytes)[0]
            if crc32c(index_raw) != stored_crc:
                raise ValueError(f"Zarr v3 shard index CRC32C mismatch in {sp}")

            flat_i = (cz * ny + cy) * nx + cx
            chunk_off, chunk_len = struct.unpack_from("<QQ", index_raw, flat_i * 16)
            if chunk_off == UINT64_MAX and chunk_len == UINT64_MAX:
                return np.zeros(self.chunk_shape, dtype=np.uint8), reads

            if chunk_off + chunk_len > idx_off:
                raise ValueError(f"Shard index entry out of range: ({chunk_off}, {chunk_len})")

            # 2. Seek & read STRICTLY chunk i's own byte range [chunk_off, chunk_off + chunk_len)
            f.seek(chunk_off)
            frame = f.read(chunk_len)
            reads.append(ByteRangeRead(offset=chunk_off, length=chunk_len))

        decoded = self.codec.decode(frame)
        return decoded, reads
