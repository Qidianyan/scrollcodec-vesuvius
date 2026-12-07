"""Native Zarr v3 BytesBytesCodec adapter for ScrollCodec (SC3D).

When `zarr>=3.0.0` is installed, `ScrollCodecZarrV3` subclasses
`zarr.abc.codec.BytesBytesCodec` directly and integrates cleanly with
`zarr.codecs.ShardingCodec` (e.g., 1024^3 shards containing 8x8x8 independent
128^3 uint8 chunks). When `zarr` is not installed, a lightweight duck-typed
BytesBytesCodec base is provided so the package remains usable with zero
extra dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .codec import MODE_MAP, ScrollCodec

try:
    from zarr.abc.codec import BytesBytesCodec as _ZarrBytesBytesCodec
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, BufferPrototype
    from zarr.core.common import JSON, parse_named_configuration

    HAS_ZARR_V3 = True
except Exception:  # pragma: no cover - optional runtime dependency
    _ZarrBytesBytesCodec = object  # type: ignore[assignment,misc]
    ArraySpec = Any  # type: ignore[assignment,misc]
    Buffer = Any  # type: ignore[assignment,misc]
    BufferPrototype = Any  # type: ignore[assignment,misc]
    JSON = Any  # type: ignore[assignment,misc]
    parse_named_configuration = None  # type: ignore[assignment]
    HAS_ZARR_V3 = False


@dataclass(frozen=True)
class ScrollCodecZarrV3(_ZarrBytesBytesCodec):  # type: ignore[misc]
    """Zarr v3 BytesBytesCodec for independent 128^3 uint8 CT chunks.

    Zarr v3 metadata representation:
        {
            "name": "scrollcodec",
            "configuration": {
                "mode": "lbt32",   # "lossless" | "lbt32" | "dct32"
                "q": 8.0           # 0.0 for lossless, [0.5, 255.0] for lossy
            }
        }
    """

    is_fixed_size = False
    mode: str = "lbt32"
    q: float = 8.0

    def __init__(self, *, mode: str = "lbt32", q: float = 8.0) -> None:
        if mode not in MODE_MAP:
            raise ValueError(f"Unsupported ScrollCodec mode {mode!r}; expected one of {sorted(MODE_MAP)}")
        canonical_mode = "lbt32" if mode == "lossy" else mode
        effective_q = 0.0 if canonical_mode == "lossless" else float(q)
        if canonical_mode != "lossless" and not (0.5 <= effective_q <= 255.0):
            raise ValueError(f"Lossy ScrollCodec requires q in [0.5, 255.0], got {q!r}")
        object.__setattr__(self, "mode", canonical_mode)
        object.__setattr__(self, "q", effective_q)

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> "ScrollCodecZarrV3":
        if parse_named_configuration is not None:
            _, cfg = parse_named_configuration(data, "scrollcodec")
        else:
            if not isinstance(data, dict) or data.get("name") != "scrollcodec":
                raise ValueError(f"Expected codec name 'scrollcodec', got {data!r}")
            cfg = data.get("configuration", {}) or {}
        mode = str(cfg.get("mode", "lbt32"))
        default_q = 0.0 if mode == "lossless" else 8.0
        q = float(cfg.get("q", default_q))
        return cls(mode=mode, q=q)

    def to_dict(self) -> dict[str, JSON]:
        return {
            "name": "scrollcodec",
            "configuration": {
                "mode": self.mode,
                "q": self.q,
            },
        }

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        raise NotImplementedError("ScrollCodec produces variable-length frames")

    def _codec(self) -> ScrollCodec:
        return ScrollCodec(mode=self.mode, q=self.q)

    @staticmethod
    def _validate_chunk_spec(chunk_spec: Any) -> None:
        if chunk_spec is None:
            return
        shape = getattr(chunk_spec, "shape", None)
        if shape is not None and tuple(shape) != (128, 128, 128):
            raise ValueError(
                f"ScrollCodecZarrV3 requires chunk shape (128, 128, 128), got {tuple(shape)!r}"
            )
        dtype = getattr(chunk_spec, "dtype", None)
        if dtype is not None:
            dtype_str = str(getattr(dtype, "to_native_dtype", lambda: dtype)())
            if dtype_str not in ("uint8", "u1", "|u1"):
                raise ValueError(
                    f"ScrollCodecZarrV3 requires uint8 chunks, got dtype={dtype!r}"
                )

    def validate(self, *, shape: tuple[int, ...], dtype: Any, chunk_grid: Any) -> None:
        dtype_str = str(getattr(dtype, "to_native_dtype", lambda: dtype)())
        if dtype_str not in ("uint8", "u1", "|u1"):
            raise ValueError(f"ScrollCodecZarrV3 requires uint8 dtype, got {dtype!r}")
        cshape = getattr(chunk_grid, "chunk_shape", None)
        if cshape is not None and tuple(cshape) != (128, 128, 128):
            raise ValueError(
                f"ScrollCodecZarrV3 requires inner chunk shape (128, 128, 128), got {tuple(cshape)!r}"
            )

    async def _encode_single(
        self,
        chunk_bytes: Buffer,
        chunk_spec: ArraySpec,
    ) -> Buffer | None:
        self._validate_chunk_spec(chunk_spec)
        raw = chunk_bytes.to_bytes()
        encoded = self._codec().encode_bytes(raw)
        if HAS_ZARR_V3:
            return chunk_spec.prototype.buffer.from_bytes(encoded)
        return encoded  # type: ignore[return-value]

    async def _decode_single(
        self,
        chunk_bytes: Buffer,
        chunk_spec: ArraySpec,
    ) -> Buffer:
        self._validate_chunk_spec(chunk_spec)
        encoded = chunk_bytes.to_bytes()
        decoded = self._codec().decode_bytes(encoded)
        if HAS_ZARR_V3:
            return chunk_spec.prototype.buffer.from_bytes(decoded)
        return decoded  # type: ignore[return-value]

    # Convenience synchronous helpers for direct use outside an event loop
    def encode_bytes(self, raw_bytes: bytes) -> bytes:
        return self._codec().encode_bytes(raw_bytes)

    def decode_bytes(self, encoded_bytes: bytes) -> bytes:
        return self._codec().decode_bytes(encoded_bytes)
