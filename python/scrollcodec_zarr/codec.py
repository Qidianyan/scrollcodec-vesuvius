"""Direct NumPy / bytes API for ScrollCodec (SC3D v2.1.0)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from ._ffi import (
    CHUNK_DIM,
    CHUNK_VOXELS,
    ENCODE_BOUND,
    MODE_ADCT,
    MODE_DCT32,
    MODE_LBT32,
    MODE_LOSSLESS,
    MODE_W97,
    STATUS_OK,
    ScrollCodecError,
    load_library,
)

MODE_MAP: dict[str, int] = {
    "lossless": MODE_LOSSLESS,
    "lbt32": MODE_LBT32,
    "lossy": MODE_LBT32,
    "dct32": MODE_DCT32,
    "w97": MODE_W97,
    "adct": MODE_ADCT,
}


class ScrollCodec:
    """Independently decodable 128^3 uint8 volumetric CT codec (SC3D v1/v2 wire / C ABI v2.1)."""

    codec_id = "scrollcodec"

    def __init__(
        self,
        mode: str = "lossless",
        q: float = 0.0,
        lib_path: Optional[Path] = None,
    ) -> None:
        if mode not in MODE_MAP:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(MODE_MAP)}")
        self.mode_name = "lbt32" if mode == "lossy" else mode
        self.mode_id = MODE_MAP[mode]
        qf = float(q)
        if self.mode_id == MODE_LOSSLESS:
            if qf < 0.0:
                raise ValueError(f"Lossless ScrollCodec requires q >= 0, got {q!r}")
            self.q = 0.0
        else:
            if qf == 0.0:
                self.q = 8.0
            elif 0.5 <= qf <= 255.0:
                self.q = qf
            else:
                raise ValueError(f"Lossy ScrollCodec requires q in [0.5, 255.0], got {q!r}")
        self._lib_path = lib_path
        self._lib = load_library(lib_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.codec_id,
            "configuration": {
                "mode": self.mode_name,
                "q": self.q,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], lib_path: Optional[Path] = None) -> "ScrollCodec":
        cfg = data.get("configuration", {}) if isinstance(data, dict) else {}
        return cls(
            mode=str(cfg.get("mode", "lossless")),
            q=float(cfg.get("q", 0.0)),
            lib_path=lib_path,
        )

    def encode_bytes(self, raw_bytes: bytes | bytearray | memoryview) -> bytes:
        raw = bytes(raw_bytes)
        if len(raw) != CHUNK_VOXELS:
            raise ValueError(f"Expected exactly {CHUNK_VOXELS} uint8 bytes (128^3), got {len(raw)}")
        src_buf = (ctypes.c_uint8 * CHUNK_VOXELS).from_buffer_copy(raw)
        max_out = int(self._lib.scrollcodec_max_encoded_size())
        dst_buf = (ctypes.c_uint8 * max_out)()
        out_len = ctypes.c_size_t(0)
        rc = self._lib.scrollcodec_encode_128(
            src_buf,
            ctypes.c_size_t(CHUNK_VOXELS),
            ctypes.c_uint8(self.mode_id),
            ctypes.c_float(self.q),
            dst_buf,
            ctypes.c_size_t(max_out),
            ctypes.byref(out_len),
        )
        if rc != STATUS_OK:
            msg = self._lib.scrollcodec_strerror(rc).decode("ascii", errors="replace")
            raise ScrollCodecError(rc, msg)
        return bytes(dst_buf[: out_len.value])

    def decode_bytes(self, frame_bytes: bytes | bytearray | memoryview) -> bytes:
        arr = self.decode(frame_bytes)
        return arr.tobytes()

    def encode(self, chunk: np.ndarray | bytes | bytearray | memoryview) -> bytes:
        if isinstance(chunk, np.ndarray):
            arr = np.ascontiguousarray(chunk, dtype=np.uint8)
            if arr.size != CHUNK_VOXELS:
                raise ValueError(f"Expected {CHUNK_VOXELS} uint8 voxels, got {arr.size}")
            max_out = int(self._lib.scrollcodec_max_encoded_size())
            dst_buf = (ctypes.c_uint8 * max_out)()
            out_len = ctypes.c_size_t(0)
            rc = self._lib.scrollcodec_encode_128(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_size_t(CHUNK_VOXELS),
                ctypes.c_uint8(self.mode_id),
                ctypes.c_float(self.q),
                dst_buf,
                ctypes.c_size_t(max_out),
                ctypes.byref(out_len),
            )
            if rc != STATUS_OK:
                msg = self._lib.scrollcodec_strerror(rc).decode("ascii", errors="replace")
                raise ScrollCodecError(rc, msg)
            return bytes(dst_buf[: out_len.value])
        return self.encode_bytes(chunk)

    def decode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        buf = bytes(data)
        src_buf = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf) if buf else (ctypes.c_uint8 * 1)()
        dst = np.empty((CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), dtype=np.uint8)
        rc = self._lib.scrollcodec_decode_128(
            src_buf,
            ctypes.c_size_t(len(buf)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(CHUNK_VOXELS),
        )
        if rc != STATUS_OK:
            msg = self._lib.scrollcodec_strerror(rc).decode("ascii", errors="replace")
            raise ScrollCodecError(rc, msg)
        return dst

    def decode_batch(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
        *,
        num_threads: int = 0,
    ) -> list[np.ndarray]:
        """Multi-threaded parallel batch decode (releases GIL inside C++20 worker pool)."""
        n = len(frames)
        if n == 0:
            return []
        u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        raw_keepalive: list[Any] = []
        src_ptrs = (u8_ptr * n)()
        src_lens = (ctypes.c_size_t * n)()
        dst_arrays: list[np.ndarray] = []
        dst_ptrs = (u8_ptr * n)()
        statuses = (ctypes.c_int * n)()

        for i, fr in enumerate(frames):
            b = bytes(fr)
            c_src = (ctypes.c_uint8 * len(b)).from_buffer_copy(b) if b else (ctypes.c_uint8 * 1)()
            raw_keepalive.append(c_src)
            src_ptrs[i] = c_src
            src_lens[i] = len(b)
            arr = np.empty((CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), dtype=np.uint8)
            dst_arrays.append(arr)
            dst_ptrs[i] = arr.ctypes.data_as(u8_ptr)

        rc = self._lib.scrollcodec_decode_batch_128(
            src_ptrs,
            src_lens,
            dst_ptrs,
            ctypes.c_size_t(n),
            ctypes.c_uint32(max(0, int(num_threads))),
            statuses,
        )
        if rc != STATUS_OK:
            msg = self._lib.scrollcodec_strerror(rc).decode("ascii", errors="replace")
            raise ScrollCodecError(rc, msg)
        return dst_arrays


def encode_128(
    chunk: np.ndarray | bytes,
    *,
    mode: str = "lbt32",
    q: float = 8.0,
    lib_path: Optional[Path] = None,
) -> bytes:
    return ScrollCodec(mode=mode, q=q, lib_path=lib_path).encode(chunk)


def decode_128(frame: bytes | bytearray | memoryview, *, lib_path: Optional[Path] = None) -> np.ndarray:
    return ScrollCodec(mode="lossless", lib_path=lib_path).decode(frame)


def decode_batch_128(
    frames: Sequence[bytes | bytearray | memoryview],
    *,
    num_threads: int = 0,
    lib_path: Optional[Path] = None,
) -> list[np.ndarray]:
    return ScrollCodec(mode="lossless", lib_path=lib_path).decode_batch(frames, num_threads=num_threads)
