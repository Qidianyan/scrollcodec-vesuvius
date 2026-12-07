#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sc {

static constexpr int kChunkDim = 128;
static constexpr size_t kChunkVoxels =
    static_cast<size_t>(kChunkDim) * kChunkDim * kChunkDim; // 2,097,152 bytes (2 MiB)
static constexpr int kBlockDim = 16;
static constexpr int kBlocksPerAxis = kChunkDim / kBlockDim; // 8
static constexpr int kNumBlocks = kBlocksPerAxis * kBlocksPerAxis * kBlocksPerAxis; // 512

// ZigZag mapping signed <-> unsigned for residual/coefficient coding
inline uint32_t zigzag_enc(int32_t v) noexcept {
    return (static_cast<uint32_t>(v) << 1) ^ static_cast<uint32_t>(v >> 31);
}

inline int32_t zigzag_dec(uint32_t u) noexcept {
    return static_cast<int32_t>((u >> 1) ^ -static_cast<int32_t>(u & 1u));
}

inline uint8_t clamp_u8(int32_t v) noexcept {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline uint8_t clamp_u8_f(float v) noexcept {
    if (!(v > 0.0f)) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uint8_t>(v + 0.5f);
}

inline size_t vidx(int z, int y, int x) noexcept {
    return (static_cast<size_t>(z) * kChunkDim + static_cast<size_t>(y)) * kChunkDim +
           static_cast<size_t>(x);
}

// 3D Median Edge Detector (clamped 3D Lorenzo) — overflow-safe int64 arithmetic
inline int32_t med3d_pred(int32_t a, int32_t b, int32_t c,
                          int32_t ab, int32_t ac, int32_t bc, int32_t abc) noexcept {
    int64_t p = static_cast<int64_t>(a) + static_cast<int64_t>(b) + static_cast<int64_t>(c)
              - static_cast<int64_t>(ab) - static_cast<int64_t>(ac) - static_cast<int64_t>(bc)
              + static_cast<int64_t>(abc);
    int64_t lo = a < b ? (a < c ? a : c) : (b < c ? b : c);
    int64_t hi = a > b ? (a > c ? a : c) : (b > c ? b : c);
    if (p < lo) p = lo;
    if (p > hi) p = hi;
    return static_cast<int32_t>(p);
}

inline int32_t med2d_pred(int32_t a, int32_t b, int32_t ab) noexcept {
    int64_t lo = a < b ? a : b;
    int64_t hi = a > b ? a : b;
    if (ab >= hi) return static_cast<int32_t>(lo);
    if (ab <= lo) return static_cast<int32_t>(hi);
    return static_cast<int32_t>(static_cast<int64_t>(a) + static_cast<int64_t>(b) - static_cast<int64_t>(ab));
}

struct QualityMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double psnr_db = 0.0;     // 999.0 for exact lossless (mse == 0)
    double ssim_3d = 1.0;     // 8x8x8 volumetric SSIM
    double mae = 0.0;
    uint32_t p95 = 0;
    uint32_t p99 = 0;
    uint32_t max_err = 0;
    double blocking_amp = 1.0; // boundary/interior 16-plane gradient-error RMSE ratio
    uint64_t exact_diffs = 0;
};

struct ChunkBenchRow {
    std::string chunk_name;
    std::string regime;
    std::string codec_name;
    size_t raw_bytes = kChunkVoxels;
    size_t comp_bytes = 0;
    double ratio = 0.0;
    double enc_ms = 0.0;
    double dec_ms = 0.0;
    double enc_mbs = 0.0;
    double dec_mbs = 0.0;
    QualityMetrics qm;
};

} // namespace sc
