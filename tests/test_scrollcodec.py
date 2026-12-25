"""Comprehensive test suite for ScrollCodec (SC3D v2.1.0) C ABI, batch prefetch, Zarr v3, and random-access isolation."""

from __future__ import annotations

import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "scrollcodec"
sys.path.insert(0, str(ROOT / "python"))

from scrollcodec_zarr import (  # noqa: E402
    CHUNK_DIM,
    CHUNK_VOXELS,
    HAS_ZARR_V3,
    MODE_LBT32,
    MODE_LOSSLESS,
    ScrollCodec,
    ScrollCodecError,
    ScrollCodecZarrV3,
    ZarrV3ShardedStore,
    decode_batch_128,
    inspect_frame,
    library_version,
)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BIN), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _make_scroll_chunk(seed: int, masked_corner: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z, y, x = np.mgrid[0:CHUNK_DIM, 0:CHUNK_DIM, 0:CHUNK_DIM]
    phase = 0.28 * x + 0.14 * y + 0.05 * z + (seed % 7) * 0.4
    vol = np.clip(
        np.rint(108.0 + 52.0 * np.sin(phase) * np.cos(0.04 * z) + rng.normal(0.0, 2.5, size=x.shape)),
        0,
        255,
    ).astype(np.uint8)
    if masked_corner:
        vol[:32, :32, :32] = 0
    return vol


def test_binary_exists_and_c_abi_version() -> None:
    assert BIN.is_file(), f"Missing built binary: {BIN}"
    res = _run_cli()
    assert res.returncode == 0
    assert "ScrollCodec" in res.stdout
    assert library_version() == "2.1.0"


def test_python_lossless_bit_exact_and_edge_cases() -> None:
    codec = ScrollCodec(mode="lossless")

    # 1. Constant zero (masked air) -> ultra-tiny frame
    zeros = np.zeros((CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), dtype=np.uint8)
    enc_z = codec.encode(zeros)
    assert len(enc_z) <= 20
    info = inspect_frame(enc_z)
    assert info.version == 2 and info.mode == MODE_LOSSLESS and info.chunk_dim == CHUNK_DIM
    assert np.array_equal(codec.decode(enc_z), zeros)

    # 2. Constant non-zero
    const = np.full((CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), 137, dtype=np.uint8)
    enc_c = codec.encode(const)
    assert len(enc_c) <= 20
    assert np.array_equal(codec.decode(enc_c), const)

    # 3. Null test: incompressible uniform random noise -> RAW fallback <= raw + 32 B
    rng = np.random.default_rng(12345)
    noise = rng.integers(0, 256, size=(CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), dtype=np.uint8)
    enc_n = codec.encode(noise)
    assert len(enc_n) <= CHUNK_VOXELS + 32
    assert np.array_equal(codec.decode(enc_n), noise)

    # 4. Synthetic anisotropic layered scroll volume -> exact 0 error
    vol = _make_scroll_chunk(2026)
    enc_v = codec.encode(vol)
    assert len(enc_v) < CHUNK_VOXELS * 0.55
    dec_v = codec.decode(enc_v)
    assert np.array_equal(dec_v, vol)


def test_python_lossy_lbt32_and_dct32_fidelity() -> None:
    vol = _make_scroll_chunk(777, masked_corner=True)

    for mode in ("lbt32", "dct32"):
        codec = ScrollCodec(mode=mode, q=8.0)
        enc = codec.encode(vol)
        assert len(enc) < CHUNK_VOXELS / 30.0
        dec = codec.decode(enc)
        assert dec.shape == vol.shape and dec.dtype == np.uint8
        assert np.all(dec[:32, :32, :32] == 0)
        mse = float(np.mean((vol.astype(np.float64) - dec.astype(np.float64)) ** 2))
        psnr = 20.0 * np.log10(255.0 / np.sqrt(mse))
        assert psnr >= 35.0, f"{mode} PSNR too low: {psnr:.2f}"

        info = inspect_frame(enc)
        assert info.version == 2 and info.chunk_dim == 128
        if mode == "lbt32":
            assert info.mode == MODE_LBT32


def test_python_batch_prefetch_decode() -> None:
    vols = [_make_scroll_chunk(1000 + i, masked_corner=(i % 2 == 0)) for i in range(4)]
    c_ll = ScrollCodec(mode="lossless")
    c_lbt = ScrollCodec(mode="lbt32", q=8.0)
    frames = [c_ll.encode(vols[0]), c_lbt.encode(vols[1]), c_ll.encode(vols[2]), c_lbt.encode(vols[3])]

    for nt in (1, 4):
        decs = decode_batch_128(frames, num_threads=nt)
        assert len(decs) == 4
        assert np.array_equal(decs[0], vols[0])
        assert np.array_equal(decs[2], vols[2])
        assert np.array_equal(decs[1], c_lbt.decode(frames[1]))
        assert np.array_equal(decs[3], c_lbt.decode(frames[3]))

    # Corrupt one frame in batch -> must raise ScrollCodecError
    bad_frames = list(frames)
    corrupted = bytearray(frames[1])
    corrupted[len(corrupted) // 2] ^= 0xFF
    bad_frames[1] = bytes(corrupted)
    with pytest.raises(ScrollCodecError):
        decode_batch_128(bad_frames, num_threads=2)


def test_corrupt_truncated_and_bad_frames_rejected() -> None:
    codec = ScrollCodec(mode="lossless")
    vol = np.full((CHUNK_DIM, CHUNK_DIM, CHUNK_DIM), 42, dtype=np.uint8)
    vol[10, 20, 30] = 99
    enc = bytearray(codec.encode(vol))

    # Empty & truncated frames
    with pytest.raises(ScrollCodecError):
        codec.decode(b"")
    with pytest.raises(ScrollCodecError):
        codec.decode(bytes(enc[:10]))
    with pytest.raises(ScrollCodecError):
        codec.decode(bytes(enc[:-1]))

    # 1-bit flip -> checksum mismatch
    flipped = bytearray(enc)
    flipped[len(flipped) // 2] ^= 0x01
    with pytest.raises(ScrollCodecError):
        codec.decode(bytes(flipped))
    with pytest.raises(ScrollCodecError):
        inspect_frame(bytes(flipped), verify_checksum=True)


def test_zarr_v3_sharded_store_zero_cross_chunk_reads_256_and_512(tmp_path: Path) -> None:
    """Prove ZERO cross-chunk reads inside Zarr v3 sharding_indexed 256^3 and 512^3 virtual shards."""
    for mode, q in (("lossless", 0.0), ("lbt32", 8.0)):
        # A. Dense 256^3 shard (2x2x2 = 8 independent 128^3 chunks)
        store256 = ZarrV3ShardedStore(
            tmp_path / f"zarr3_256_{mode}.zarr",
            shape=(256, 256, 256),
            shard_shape=(256, 256, 256),
            mode=mode,
            q=q,
        )
        chunks_256 = {
            (cz, cy, cx): _make_scroll_chunk(100 + cz * 4 + cy * 2 + cx, masked_corner=(cx == 0))
            for cz in range(2)
            for cy in range(2)
            for cx in range(2)
        }
        shard_file, byte_map = store256.write_shard((0, 0, 0), chunks_256)

        meta = json.loads((store256.root / "zarr.json").read_text(encoding="utf-8"))
        assert meta["zarr_format"] == 3
        assert meta["codecs"][0]["name"] == "sharding_indexed"
        assert meta["codecs"][0]["configuration"]["codecs"][1]["name"] == "scrollcodec"

        # Randomized out-of-order single-chunk decode + strict byte-range isolation assertion
        coords = list(chunks_256.keys())
        rng = random.Random(20261207)
        rng.shuffle(coords)
        idx_footer_len = 8 * 16 + 4
        file_sz = shard_file.stat().st_size

        for target in coords:
            dec, reads = store256.read_chunk_isolated((0, 0, 0), target)
            # Must read strictly 2 byte ranges: trailing index + chunk i's own [off, off+len)
            assert len(reads) == 2
            assert reads[0].offset == file_sz - idx_footer_len
            assert reads[0].length == idx_footer_len
            t_off, t_len = byte_map[target]
            assert reads[1].offset == t_off and reads[1].length == t_len

            # Confirm ZERO byte overlap with any sibling chunk range
            for other, (o_off, o_len) in byte_map.items():
                if other == target:
                    continue
                assert (t_off + t_len <= o_off) or (o_off + o_len <= t_off)

            if mode == "lossless":
                assert np.array_equal(dec, chunks_256[target])
            else:
                standalone = ScrollCodec(mode=mode, q=q)
                assert np.array_equal(dec, standalone.decode(standalone.encode(chunks_256[target])))

        # Physical corruption proof: wipe ALL sibling chunk bytes to 0xFF and decode target (1, 0, 1)
        target = (1, 0, 1)
        raw_shard = bytearray(shard_file.read_bytes())
        for coord, (o_off, o_len) in byte_map.items():
            if coord != target:
                raw_shard[o_off : o_off + o_len] = b"\xff" * o_len
        shard_file.write_bytes(raw_shard)
        dec_isolated, _ = store256.read_chunk_isolated((0, 0, 0), target)
        if mode == "lossless":
            assert np.array_equal(dec_isolated, chunks_256[target])
        else:
            standalone = ScrollCodec(mode=mode, q=q)
            assert np.array_equal(dec_isolated, standalone.decode(standalone.encode(chunks_256[target])))

    # B. Sparse 512^3 virtual shard (4x4x4 = 64 slots; populate 4 scattered corners & verify missing slots return 0)
    store512 = ZarrV3ShardedStore(
        tmp_path / "zarr3_512_virtual.zarr",
        shape=(512, 512, 512),
        shard_shape=(512, 512, 512),
        mode="lbt32",
        q=8.0,
    )
    populated = {
        (0, 0, 0): _make_scroll_chunk(501),
        (3, 2, 1): _make_scroll_chunk(502),
        (2, 3, 3): _make_scroll_chunk(503),
    }
    shard512, bmap512 = store512.write_shard((0, 0, 0), populated)
    for coord in [(2, 3, 3), (0, 0, 0), (3, 2, 1)]:
        dec, reads = store512.read_chunk_isolated((0, 0, 0), coord)
        assert len(reads) == 2
        assert (reads[1].offset, reads[1].length) == bmap512[coord]
        assert dec.shape == (128, 128, 128)
    # Missing slot inside 512^3 virtual shard reads ONLY index (1 range) and returns exact zeros
    empty_dec, empty_reads = store512.read_chunk_isolated((0, 0, 0), (1, 1, 1))
    assert len(empty_reads) == 1
    assert np.all(empty_dec == 0)
    assert shard512.is_file()


def test_zarr_v3_codec_metadata_roundtrip() -> None:
    for mode, q in (("lossless", 0.0), ("lbt32", 8.0), ("dct32", 6.0)):
        c = ScrollCodecZarrV3(mode=mode, q=q)
        d = c.to_dict()
        assert d == {"name": "scrollcodec", "configuration": {"mode": mode, "q": q}}
        c2 = ScrollCodecZarrV3.from_dict(d)
        assert c2 == c

    # Reject wrong dtype (e.g. uint16 (64, 128, 128) = same 2 MiB byte length) & wrong shape
    class _FakeGrid:
        def __init__(self, cshape: tuple[int, ...]) -> None:
            self.chunk_shape = cshape

    c = ScrollCodecZarrV3(mode="lbt32", q=8.0)
    with pytest.raises(ValueError, match="uint8"):
        c.validate(shape=(64, 128, 128), dtype=np.dtype("uint16"), chunk_grid=_FakeGrid((64, 128, 128)))
    with pytest.raises(ValueError, match="128, 128, 128"):
        c.validate(shape=(64, 64, 64), dtype=np.dtype("uint8"), chunk_grid=_FakeGrid((64, 64, 64)))


@pytest.mark.skipif(not HAS_ZARR_V3, reason="optional zarr>=3.0.0 not installed in current interpreter")
def test_real_zarr_python_v3_sharding_codec_roundtrip(tmp_path: Path) -> None:
    """End-to-end test using real zarr-python v3 sharding_indexed + entry-point ScrollCodecZarrV3."""
    import zarr
    from zarr.registry import get_codec_class

    assert get_codec_class("scrollcodec") is ScrollCodecZarrV3

    vol = np.zeros((256, 256, 256), dtype=np.uint8)
    for cz in range(2):
        for cy in range(2):
            for cx in range(2):
                vol[cz * 128 : (cz + 1) * 128, cy * 128 : (cy + 1) * 128, cx * 128 : (cx + 1) * 128] = (
                    _make_scroll_chunk(900 + cz * 4 + cy * 2 + cx)
                )

    for mode, q in (("lossless", 0.0), ("lbt32", 8.0)):
        store_path = tmp_path / f"real_zarr3_{mode}.zarr"
        arr = zarr.create_array(
            store=str(store_path),
            shape=(256, 256, 256),
            shards=(256, 256, 256),
            chunks=(128, 128, 128),
            dtype="uint8",
            compressors=[ScrollCodecZarrV3(mode=mode, q=q)],
            zarr_format=3,
        )
        arr[:] = vol

        # Verify persisted zarr.json contains standard Zarr v3 sharding_indexed + scrollcodec
        meta = json.loads((store_path / "zarr.json").read_text(encoding="utf-8"))
        assert meta["zarr_format"] == 3
        assert meta["codecs"][0]["name"] == "sharding_indexed"
        inner_codecs = meta["codecs"][0]["configuration"]["codecs"]
        assert any(c.get("name") == "scrollcodec" for c in inner_codecs)

        # Re-open fresh via entry-point discovery and read a single interior 128^3 chunk out-of-order
        arr2 = zarr.open_array(store=str(store_path), mode="r")
        sub = arr2[128:256, 0:128, 128:256]
        expected = vol[128:256, 0:128, 128:256]
        if mode == "lossless":
            assert np.array_equal(sub, expected)
        else:
            mse = float(np.mean((expected.astype(np.float64) - sub.astype(np.float64)) ** 2))
            psnr = 20.0 * np.log10(255.0 / np.sqrt(mse))
            assert psnr >= 35.0

        # Cross-interop proof: our zero-dep ZarrV3ShardedStore reads the REAL zarr-python v3 shard
        # with strictly 2 byte-range reads (index + chunk) and matches zarr-python bit-for-bit!
        reader = ZarrV3ShardedStore(
            store_path,
            shape=(256, 256, 256),
            shard_shape=(256, 256, 256),
            mode=mode,
            q=q,
        )
        isolated, reads = reader.read_chunk_isolated((0, 0, 0), (1, 0, 1))
        assert len(reads) == 2
        assert np.array_equal(isolated, sub)


def test_strict_random_access_scar_archive_independence(tmp_path: Path) -> None:
    """Physical proof: decoding chunk i from SCAR archive touches ONLY chunk i's byte range."""
    raw_dir = tmp_path / "raw_chunks"
    res = _run_cli("gen-corpus", "--out", str(raw_dir), "--split", "heldout")
    assert res.returncode == 0, res.stderr

    chunk_files = sorted(raw_dir.glob("*.u8"))[:6]
    sub_dir = tmp_path / "sub6"
    sub_dir.mkdir()
    for p in chunk_files:
        (sub_dir / p.name).write_bytes(p.read_bytes())

    for mode in ("lossless", "lbt32"):
        scar = tmp_path / f"test_{mode}.scar"
        enc_res = _run_cli("encode", "--in", str(sub_dir), "--out", str(scar), "--mode", mode, "--q", "8")
        assert enc_res.returncode == 0, enc_res.stderr

        blob = bytearray(scar.read_bytes())
        idx_off, idx_sz = struct.unpack("<QQ", blob[-16:])
        idx_bytes = blob[idx_off : idx_off + idx_sz]
        cnt = struct.unpack_from("<I", idx_bytes, 0)[0]
        assert cnt == len(chunk_files)
        pos = 4
        ranges: list[tuple[int, int]] = []
        for _ in range(cnt):
            off, sz, nlen = struct.unpack_from("<QQH", idx_bytes, pos)
            pos += 18 + nlen
            ranges.append((off, sz))

        target_i = 3
        corrupted = bytearray(blob)
        for j, (off, sz) in enumerate(ranges):
            if j != target_i:
                corrupted[off : off + sz] = b"\xff" * sz
        corrupted_scar = tmp_path / f"isolated_{mode}.scar"
        corrupted_scar.write_bytes(corrupted)

        dec_out = tmp_path / f"dec_{mode}.u8"
        dec_res = _run_cli(
            "decode",
            "--in",
            str(corrupted_scar),
            "--out",
            str(dec_out),
            "--chunk-index",
            str(target_i),
        )
        assert dec_res.returncode == 0, dec_res.stderr

        standalone_sc3d = tmp_path / f"single_{mode}.sc3d"
        standalone_raw = tmp_path / f"single_dec_{mode}.u8"
        assert _run_cli("encode", "--in", str(chunk_files[target_i]), "--out", str(standalone_sc3d), "--mode", mode, "--q", "8").returncode == 0
        assert _run_cli("decode", "--in", str(standalone_sc3d), "--out", str(standalone_raw)).returncode == 0

        assert dec_out.read_bytes() == standalone_raw.read_bytes()
        if mode == "lossless":
            assert dec_out.read_bytes() == chunk_files[target_i].read_bytes()


@pytest.mark.parametrize("split_file", ["val_final.json", "heldout_final.json"])
def test_locked_benchmark_hard_gates(split_file: str) -> None:
    artifact = ROOT / "build" / split_file
    if not artifact.is_file():
        pytest.skip(f"Benchmark artifact not generated yet: {artifact}")
    val_script = ROOT / "tests" / "validate_artifact.py"
    res = subprocess.run(
        [sys.executable, str(val_script), str(artifact)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"{split_file} failed validator:\n{res.stdout}\n{res.stderr}"
    data = json.loads(artifact.read_text(encoding="utf-8"))
    by_c = {s["codec"]: s for s in data["summaries"]}
    lbt = by_c["scrollcodec-lbt32-q8"]
    vcd = by_c["volcomp-q8+deblock"]
    assert lbt["total_comp"] / vcd["total_comp"] <= 0.85
    assert lbt["mean_psnr"] >= vcd["mean_psnr"]
    assert lbt["mean_ssim"] >= vcd["mean_ssim"]
    assert lbt["mean_block_amp"] <= vcd["mean_block_amp"]
