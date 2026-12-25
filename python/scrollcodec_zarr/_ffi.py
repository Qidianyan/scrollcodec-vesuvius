"""Low-level ctypes bindings to the thread-safe ScrollCodec C ABI (scrollcodec_c.h)."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

CHUNK_DIM = 128
CHUNK_VOXELS = CHUNK_DIM * CHUNK_DIM * CHUNK_DIM  # 2,097,152 bytes (2 MiB)
FRAME_HEADER_BYTES = 12
ENCODE_BOUND = CHUNK_VOXELS + 65536

MODE_LOSSLESS = 0
MODE_W97 = 1
MODE_ADCT = 2
MODE_DCT32 = 3
MODE_LBT32 = 4

STATUS_OK = 0
STATUS_ERR_NULL_ARG = -1
STATUS_ERR_INVALID_SIZE = -2
STATUS_ERR_INVALID_MODE = -3
STATUS_ERR_INVALID_Q = -4
STATUS_ERR_BUFFER_TOO_SMALL = -5
STATUS_ERR_INVALID_HEADER = -6
STATUS_ERR_UNSUPPORTED_VERSION = -7
STATUS_ERR_CHECKSUM_MISMATCH = -8
STATUS_ERR_CORRUPT_STREAM = -9
STATUS_ERR_INTERNAL = -10


class ScrollCodecError(ValueError):
    """Raised when libscrollcodec returns a non-zero status code."""

    def __init__(self, status: int, message: str):
        self.status = status
        super().__init__(f"ScrollCodec error ({status}): {message}")


class _CFrameInfo(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint8),
        ("mode", ctypes.c_uint8),
        ("chunk_dim", ctypes.c_uint16),
        ("checksum_fnv1a", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class FrameInfo:
    version: int
    mode: int
    chunk_dim: int
    checksum_fnv1a: int
    payload_bytes: int


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _resolve_library_path(lib_path: Optional[Path] = None) -> Path:
    if lib_path is not None:
        p = Path(lib_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit libscrollcodec path not found: {p}")

    env_path = os.environ.get("SCROLLCODEC_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"SCROLLCODEC_LIB does not exist: {p}")

    pkg_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        pkg_root / "build" / "libscrollcodec.dylib",
        pkg_root / "build" / "libscrollcodec.so",
        pkg_root / "build" / "libscrollcodec.so.2",
        Path(__file__).resolve().parent / "libscrollcodec.dylib",
        Path(__file__).resolve().parent / "libscrollcodec.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    sys_lib = ctypes.util.find_library("scrollcodec")
    if sys_lib:
        return Path(sys_lib)

    raise FileNotFoundError(
        "libscrollcodec shared library not found; build via `make` or `cmake --build build`, "
        "or set SCROLLCODEC_LIB=/path/to/libscrollcodec.{dylib,so}."
    )


def load_library(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    resolved = str(_resolve_library_path(lib_path))
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached

    lib = ctypes.CDLL(resolved)

    lib.scrollcodec_version.argtypes = []
    lib.scrollcodec_version.restype = ctypes.c_char_p

    lib.scrollcodec_version_number.argtypes = []
    lib.scrollcodec_version_number.restype = ctypes.c_uint32

    lib.scrollcodec_max_encoded_size.argtypes = []
    lib.scrollcodec_max_encoded_size.restype = ctypes.c_size_t

    lib.scrollcodec_strerror.argtypes = [ctypes.c_int]
    lib.scrollcodec_strerror.restype = ctypes.c_char_p

    lib.scrollcodec_inspect_frame.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(_CFrameInfo),
    ]
    lib.scrollcodec_inspect_frame.restype = ctypes.c_int

    lib.scrollcodec_encode_128.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.scrollcodec_encode_128.restype = ctypes.c_int

    lib.scrollcodec_decode_128.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
    ]
    lib.scrollcodec_decode_128.restype = ctypes.c_int

    lib.scrollcodec_decode_batch_128.argtypes = [
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.scrollcodec_decode_batch_128.restype = ctypes.c_int

    lib.scrollcodec_encode_batch_128.argtypes = [
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_uint8,
        ctypes.c_float,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.scrollcodec_encode_batch_128.restype = ctypes.c_int

    _LIB_CACHE[resolved] = lib
    return lib


def library_version(lib_path: Optional[Path] = None) -> str:
    lib = load_library(lib_path)
    return lib.scrollcodec_version().decode("ascii")


def inspect_frame(
    frame: bytes | bytearray | memoryview,
    *,
    verify_checksum: bool = True,
    lib_path: Optional[Path] = None,
) -> FrameInfo:
    lib = load_library(lib_path)
    raw = bytes(frame)
    src_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw) if raw else ctypes.POINTER(ctypes.c_uint8)()
    c_info = _CFrameInfo()
    rc = lib.scrollcodec_inspect_frame(
        src_buf,
        ctypes.c_size_t(len(raw)),
        ctypes.c_int(1 if verify_checksum else 0),
        ctypes.byref(c_info),
    )
    if rc != STATUS_OK:
        msg = lib.scrollcodec_strerror(rc).decode("ascii", errors="replace")
        raise ScrollCodecError(rc, msg)
    return FrameInfo(
        version=int(c_info.version),
        mode=int(c_info.mode),
        chunk_dim=int(c_info.chunk_dim),
        checksum_fnv1a=int(c_info.checksum_fnv1a),
        payload_bytes=int(c_info.payload_bytes),
    )
