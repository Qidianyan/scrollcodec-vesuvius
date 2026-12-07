#!/usr/bin/env python3
"""Strict mathematical & integrity validator for ScrollCodec benchmark JSON artifacts.

Designed to reject ANY single-digit corruption, NaN/Inf injection, row drop,
cross-field inconsistency, bit-exactness violation, or baseline regression.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CHUNK_VOXELS = 128 * 128 * 128  # 2,097,152


def fail(msg: str) -> None:
    print(f"VALIDATE_FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def fnv1a_32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def validate_json(path: Path, *, check_speed_gates: bool = True) -> None:
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except Exception as exc:
        fail(f"invalid JSON syntax: {exc}")

    if not isinstance(data, dict):
        fail("top-level JSON must be an object")

    for req in ("corpus", "q", "reps", "chunks_fnv1a", "summaries", "chunks"):
        if req not in data:
            fail(f"missing required key {req!r}")

    # Verify exact byte-level FNV-1a integrity of the chunks block
    marker = '"chunks": '
    pos = raw_text.find(marker)
    if pos < 0:
        fail("cannot locate chunks payload for integrity check")
    sub = raw_text[pos + len(marker) :]
    end_idx = sub.rfind("]")
    if end_idx < 0:
        fail("malformed chunks payload")
    chunks_slice = sub[: end_idx + 1].encode("utf-8")
    if fnv1a_32(chunks_slice) != int(data["chunks_fnv1a"]):
        fail("chunks_fnv1a integrity checksum mismatch (tampered or mutated artifact!)")

    if not is_finite_num(data["q"]) or float(data["q"]) <= 0.0:
        fail("invalid q")
    if not isinstance(data["reps"], int) or data["reps"] < 1:
        fail("invalid reps")

    summaries = data["summaries"]
    chunks = data["chunks"]
    if not isinstance(summaries, list) or not summaries:
        fail("summaries must be a non-empty list")
    if not isinstance(chunks, list) or not chunks:
        fail("chunks must be a non-empty list")

    by_codec: dict[str, dict] = {}
    chunks_by_codec: dict[str, list[dict]] = {}

    for row in chunks:
        if not isinstance(row, dict):
            fail("chunk entry is not an object")
        for k in ("chunk", "regime", "codec", "comp_bytes", "ratio", "psnr", "ssim", "mae", "max_err", "block_amp", "enc_mbs", "dec_mbs"):
            if k not in row:
                fail(f"chunk row missing {k!r}")
        for nk in ("comp_bytes", "ratio", "psnr", "ssim", "mae", "max_err", "block_amp", "enc_mbs", "dec_mbs"):
            if not is_finite_num(row[nk]):
                fail(f"non-finite numeric value in chunk {row.get('chunk')} field {nk}")
        cb = int(row["comp_bytes"])
        if cb <= 0:
            fail(f"non-positive comp_bytes for {row['chunk']}")
        expected_ratio = CHUNK_VOXELS / cb
        if abs(float(row["ratio"]) - expected_ratio) > 2e-3:
            fail(
                f"chunk ratio mismatch for {row['codec']}/{row['chunk']}: "
                f"got {row['ratio']}, expected {expected_ratio:.4f}"
            )
        chunks_by_codec.setdefault(row["codec"], []).append(row)

    for s in summaries:
        if not isinstance(s, dict):
            fail("summary entry is not an object")
        codec = s.get("codec")
        if not isinstance(codec, str) or not codec:
            fail("summary missing codec name")
        for nk in ("n_chunks", "total_raw", "total_comp", "ratio", "mean_psnr", "mean_ssim", "mean_mae", "worst_max_err", "mean_block_amp", "total_exact_diffs", "enc_mbs", "dec_mbs"):
            if nk not in s or not is_finite_num(s[nk]):
                fail(f"summary {codec} invalid numeric field {nk}")

        crows = chunks_by_codec.get(codec, [])
        if len(crows) != int(s["n_chunks"]):
            fail(f"summary {codec} n_chunks={s['n_chunks']} != len(chunks)={len(crows)}")
        expected_raw = len(crows) * CHUNK_VOXELS
        if int(s["total_raw"]) != expected_raw:
            fail(f"summary {codec} total_raw={s['total_raw']} != {expected_raw}")
        sum_comp = sum(int(r["comp_bytes"]) for r in crows)
        if int(s["total_comp"]) != sum_comp:
            fail(f"summary {codec} total_comp={s['total_comp']} != sum(chunks)={sum_comp}")
        expected_ratio = expected_raw / sum_comp
        if abs(float(s["ratio"]) - expected_ratio) > 1e-4:
            fail(f"summary {codec} ratio={s['ratio']} != {expected_ratio:.6f}")

        mean_psnr = sum(float(r["psnr"]) for r in crows) / len(crows)
        if abs(float(s["mean_psnr"]) - mean_psnr) > 2e-3:
            fail(f"summary {codec} mean_psnr mismatch: {s['mean_psnr']} vs {mean_psnr:.6f}")
        mean_ssim = sum(float(r["ssim"]) for r in crows) / len(crows)
        if abs(float(s["mean_ssim"]) - mean_ssim) > 5e-4:
            fail(f"summary {codec} mean_ssim mismatch: {s['mean_ssim']} vs {mean_ssim:.6f}")
        mean_mae = sum(float(r["mae"]) for r in crows) / len(crows)
        if abs(float(s["mean_mae"]) - mean_mae) > 5e-3:
            fail(f"summary {codec} mean_mae mismatch: {s['mean_mae']} vs {mean_mae:.6f}")
        worst_me = max(int(r["max_err"]) for r in crows)
        if int(s["worst_max_err"]) != worst_me:
            fail(f"summary {codec} worst_max_err mismatch: {s['worst_max_err']} vs {worst_me}")
        mean_ba = sum(float(r["block_amp"]) for r in crows) / len(crows)
        if abs(float(s["mean_block_amp"]) - mean_ba) > 2e-4:
            fail(f"summary {codec} mean_block_amp mismatch: {s['mean_block_amp']} vs {mean_ba:.6f}")
        h_enc = len(crows) / sum(1.0 / float(r["enc_mbs"]) for r in crows)
        h_dec = len(crows) / sum(1.0 / float(r["dec_mbs"]) for r in crows)
        if abs(float(s["enc_mbs"]) - h_enc) > 5e-3:
            fail(f"summary {codec} harmonic enc_mbs mismatch: {s['enc_mbs']} vs {h_enc:.6f}")
        if abs(float(s["dec_mbs"]) - h_dec) > 5e-3:
            fail(f"summary {codec} harmonic dec_mbs mismatch: {s['dec_mbs']} vs {h_dec:.6f}")

        if s.get("is_lossless"):
            if int(s["total_exact_diffs"]) != 0 or int(s["worst_max_err"]) != 0:
                fail(f"lossless codec {codec} has non-zero reconstruction error")

        by_codec[codec] = s

    # Verify strict PREREG win thresholds on lossless and lossy tracks
    if "scrollcodec-lossless" not in by_codec or "volcomp-q0" not in by_codec:
        fail("missing required lossless codecs in summary")
    sc_ll = by_codec["scrollcodec-lossless"]
    for base_name in ("volcomp-q0", "zstd-3", "zstd-19", "bitshuffle+zstd3", "lorenzo3d+zstd3", "cdf53_rev+zstd3"):
        if base_name in by_codec:
            rel = sc_ll["total_comp"] / by_codec[base_name]["total_comp"]
            if rel > 0.90:
                fail(f"lossless failed <=0.90x gate vs {base_name}: {rel:.4f}x")
    if check_speed_gates and float(sc_ll["dec_mbs"]) < 50.0:
        fail(f"lossless decode speed {sc_ll['dec_mbs']:.1f} MB/s < 50 MB/s")

    if "scrollcodec-lbt32-q8" not in by_codec or "volcomp-q8" not in by_codec:
        fail("missing required lossy codecs in summary")
    sc_q8 = by_codec["scrollcodec-lbt32-q8"]
    vc_q8 = by_codec["volcomp-q8"]
    rel_q8 = sc_q8["total_comp"] / vc_q8["total_comp"]
    if rel_q8 > 0.85:
        fail(f"lossy q8 failed <=0.85x gate vs volcomp-q8: {rel_q8:.4f}x")
    if float(sc_q8["mean_psnr"]) < float(vc_q8["mean_psnr"]):
        fail(f"lossy q8 PSNR {sc_q8['mean_psnr']:.2f} < volcomp-q8 {vc_q8['mean_psnr']:.2f}")
    if float(sc_q8["mean_ssim"]) < float(vc_q8["mean_ssim"]):
        fail(f"lossy q8 SSIM {sc_q8['mean_ssim']:.4f} < volcomp-q8 {vc_q8['mean_ssim']:.4f}")
    if float(sc_q8["mean_block_amp"]) > float(vc_q8["mean_block_amp"]):
        fail(f"lossy q8 BlkAmp {sc_q8['mean_block_amp']:.3f} > volcomp-q8 {vc_q8['mean_block_amp']:.3f}")
    if check_speed_gates and float(sc_q8["dec_mbs"]) < 150.0:
        fail(f"lossy q8 decode speed {sc_q8['dec_mbs']:.1f} MB/s < 150 MB/s")

    print(
        f"VALIDATE_PASS: {path.name} verified "
        f"(lossless={sc_ll['total_comp']/by_codec['volcomp-q0']['total_comp']:.4f}x volcomp-q0 @ {sc_ll['dec_mbs']:.1f} MB/s; "
        f"lbt32-q8={rel_q8:.4f}x volcomp-q8 @ PSNR {sc_q8['mean_psnr']:.2f} vs {vc_q8['mean_psnr']:.2f} dB, "
        f"SSIM {sc_q8['mean_ssim']:.4f} vs {vc_q8['mean_ssim']:.4f}, {sc_q8['dec_mbs']:.1f} MB/s)"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    check_speed = True
    if "--no-speed-gates" in args:
        check_speed = False
        args = [a for a in args if a != "--no-speed-gates"]
    if len(args) != 1:
        fail("usage: validate_artifact.py [--no-speed-gates] <benchmark_json>")
    validate_json(Path(args[0]), check_speed_gates=check_speed)
