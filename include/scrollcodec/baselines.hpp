#pragma once

#include "types.hpp"
#include "wavelet3d.hpp"
#include <cstdint>
#include <cstring>
#include <vector>
#include <zstd.h>

extern "C" {
size_t vc_ref_encode_bound(void);
int vc_ref_encode(const uint8_t *src, float q, uint8_t *dst, size_t dst_cap, size_t *out_n);
int vc_ref_decode(const uint8_t *src, size_t src_n, uint8_t *dst, size_t dst_cap);
int vc_ref_deblock(const uint8_t *src, size_t src_n, uint8_t *dst, size_t dst_cap);
}

namespace sc {

// ============================================================================
// Baseline 1 & 2: Raw Zstd (level 3 and level 19, single-thread)
// ============================================================================
inline bool baseline_zstd_encode(const uint8_t *src, size_t n, int level, std::vector<uint8_t> &out) {
    size_t bound = ZSTD_compressBound(n);
    out.resize(bound);
    size_t csz = ZSTD_compress(out.data(), bound, src, n, level);
    if (ZSTD_isError(csz)) return false;
    out.resize(csz);
    return true;
}

inline bool baseline_zstd_decode(const uint8_t *src, size_t n, uint8_t *dst, size_t dst_n) {
    size_t dsz = ZSTD_decompress(dst, dst_n, src, n);
    return !ZSTD_isError(dsz) && dsz == dst_n;
}

// ============================================================================
// Baseline 3: Blosc2-style BitShuffle (8 bitplanes) + Zstd-3
// ============================================================================
inline void bitshuffle_u8_fwd(const uint8_t *src, uint8_t *dst, size_t n) {
    // Transpose every 8-byte group into 8 bit-planes across chunk (exact BitShuffle on 1-byte elem)
    const size_t plane_bytes = n / 8;
    for (int bit = 0; bit < 8; ++bit) {
        uint8_t *plane = dst + static_cast<size_t>(bit) * plane_bytes;
        for (size_t i = 0; i < plane_bytes; ++i) {
            const uint8_t *g = src + i * 8;
            uint8_t b = 0;
            b |= static_cast<uint8_t>(((g[0] >> bit) & 1u) << 0);
            b |= static_cast<uint8_t>(((g[1] >> bit) & 1u) << 1);
            b |= static_cast<uint8_t>(((g[2] >> bit) & 1u) << 2);
            b |= static_cast<uint8_t>(((g[3] >> bit) & 1u) << 3);
            b |= static_cast<uint8_t>(((g[4] >> bit) & 1u) << 4);
            b |= static_cast<uint8_t>(((g[5] >> bit) & 1u) << 5);
            b |= static_cast<uint8_t>(((g[6] >> bit) & 1u) << 6);
            b |= static_cast<uint8_t>(((g[7] >> bit) & 1u) << 7);
            plane[i] = b;
        }
    }
}

inline void bitshuffle_u8_inv(const uint8_t *src, uint8_t *dst, size_t n) {
    const size_t plane_bytes = n / 8;
    std::memset(dst, 0, n);
    for (int bit = 0; bit < 8; ++bit) {
        const uint8_t *plane = src + static_cast<size_t>(bit) * plane_bytes;
        for (size_t i = 0; i < plane_bytes; ++i) {
            uint8_t b = plane[i];
            uint8_t *g = dst + i * 8;
            g[0] |= static_cast<uint8_t>(((b >> 0) & 1u) << bit);
            g[1] |= static_cast<uint8_t>(((b >> 1) & 1u) << bit);
            g[2] |= static_cast<uint8_t>(((b >> 2) & 1u) << bit);
            g[3] |= static_cast<uint8_t>(((b >> 3) & 1u) << bit);
            g[4] |= static_cast<uint8_t>(((b >> 4) & 1u) << bit);
            g[5] |= static_cast<uint8_t>(((b >> 5) & 1u) << bit);
            g[6] |= static_cast<uint8_t>(((b >> 6) & 1u) << bit);
            g[7] |= static_cast<uint8_t>(((b >> 7) & 1u) << bit);
        }
    }
}

inline bool baseline_bitshuffle_zstd_encode(const uint8_t *src, std::vector<uint8_t> &out) {
    std::vector<uint8_t> tmp(kChunkVoxels);
    bitshuffle_u8_fwd(src, tmp.data(), kChunkVoxels);
    return baseline_zstd_encode(tmp.data(), kChunkVoxels, 3, out);
}

inline bool baseline_bitshuffle_zstd_decode(const uint8_t *src, size_t n, uint8_t *dst) {
    std::vector<uint8_t> tmp(kChunkVoxels);
    if (!baseline_zstd_decode(src, n, tmp.data(), kChunkVoxels)) return false;
    bitshuffle_u8_inv(tmp.data(), dst, kChunkVoxels);
    return true;
}

// ============================================================================
// Baseline 4: 3D Clamped Lorenzo / MED + ZigZag + Zstd-3 (D3D1-style baseline)
// ============================================================================
inline bool baseline_lorenzo3d_zstd_encode(const uint8_t *src, std::vector<uint8_t> &out) {
    std::vector<uint8_t> res(kChunkVoxels);
    constexpr int N = kChunkDim;
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                int32_t a = (x > 0) ? src[vidx(z, y, x - 1)] : 0;
                int32_t b = (y > 0) ? src[vidx(z, y - 1, x)] : 0;
                int32_t c = (z > 0) ? src[vidx(z - 1, y, x)] : 0;
                int32_t ab = (x > 0 && y > 0) ? src[vidx(z, y - 1, x - 1)] : 0;
                int32_t ac = (x > 0 && z > 0) ? src[vidx(z - 1, y, x - 1)] : 0;
                int32_t bc = (y > 0 && z > 0) ? src[vidx(z - 1, y - 1, x)] : 0;
                int32_t abc = (x > 0 && y > 0 && z > 0) ? src[vidx(z - 1, y - 1, x - 1)] : 0;
                int32_t p = (z > 0 && y > 0 && x > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
                          : (y > 0 && x > 0) ? med2d_pred(a, b, ab)
                          : (x > 0) ? a : (y > 0) ? b : c;
                int8_t err = static_cast<int8_t>(static_cast<uint8_t>(src[vidx(z, y, x)] - p));
                res[vidx(z, y, x)] = static_cast<uint8_t>(zigzag_enc(static_cast<int32_t>(err)));
            }
        }
    }
    return baseline_zstd_encode(res.data(), kChunkVoxels, 3, out);
}

inline bool baseline_lorenzo3d_zstd_decode(const uint8_t *src, size_t n, uint8_t *dst) {
    std::vector<uint8_t> res(kChunkVoxels);
    if (!baseline_zstd_decode(src, n, res.data(), kChunkVoxels)) return false;
    constexpr int N = kChunkDim;
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                int32_t a = (x > 0) ? dst[vidx(z, y, x - 1)] : 0;
                int32_t b = (y > 0) ? dst[vidx(z, y - 1, x)] : 0;
                int32_t c = (z > 0) ? dst[vidx(z - 1, y, x)] : 0;
                int32_t ab = (x > 0 && y > 0) ? dst[vidx(z, y - 1, x - 1)] : 0;
                int32_t ac = (x > 0 && z > 0) ? dst[vidx(z - 1, y, x - 1)] : 0;
                int32_t bc = (y > 0 && z > 0) ? dst[vidx(z - 1, y - 1, x)] : 0;
                int32_t abc = (x > 0 && y > 0 && z > 0) ? dst[vidx(z - 1, y - 1, x - 1)] : 0;
                int32_t p = (z > 0 && y > 0 && x > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
                          : (y > 0 && x > 0) ? med2d_pred(a, b, ab)
                          : (x > 0) ? a : (y > 0) ? b : c;
                int32_t err = zigzag_dec(res[vidx(z, y, x)]);
                dst[vidx(z, y, x)] = static_cast<uint8_t>((p + err) & 0xFF);
            }
        }
    }
    return true;
}

// ============================================================================
// Baseline 5: Reversible 3D CDF 5/3 Integer Lifting Wavelet + ZigZag + Zstd-3
// ============================================================================
inline bool baseline_cdf53_zstd_encode(const uint8_t *src, std::vector<uint8_t> &out) {
    std::vector<int16_t> vol(kChunkVoxels);
    for (size_t i = 0; i < kChunkVoxels; ++i) vol[i] = static_cast<int16_t>(src[i]);
    cdf53_fwd_3d(vol.data(), 3);
    // Split into low byte (zigzagged) + escape high byte stream for clean Zstd coding
    std::vector<uint8_t> packed(kChunkVoxels * 2);
    for (size_t i = 0; i < kChunkVoxels; ++i) {
        uint32_t u = zigzag_enc(static_cast<int32_t>(vol[i]));
        packed[i] = static_cast<uint8_t>(u & 0xFFu);
        packed[kChunkVoxels + i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    }
    return baseline_zstd_encode(packed.data(), packed.size(), 3, out);
}

inline bool baseline_cdf53_zstd_decode(const uint8_t *src, size_t n, uint8_t *dst) {
    std::vector<uint8_t> packed(kChunkVoxels * 2);
    if (!baseline_zstd_decode(src, n, packed.data(), packed.size())) return false;
    std::vector<int16_t> vol(kChunkVoxels);
    for (size_t i = 0; i < kChunkVoxels; ++i) {
        uint32_t u = static_cast<uint32_t>(packed[i]) | (static_cast<uint32_t>(packed[kChunkVoxels + i]) << 8);
        vol[i] = static_cast<int16_t>(zigzag_dec(u));
    }
    cdf53_inv_3d(vol.data(), 3);
    for (size_t i = 0; i < kChunkVoxels; ++i) dst[i] = static_cast<uint8_t>(vol[i] & 0xFF);
    return true;
}

// ============================================================================
// Baseline 6 & 7: ACTUAL MIT volcomp.h v1.4.0 (q=0 lossless, q=8 lossy)
// ============================================================================
inline bool baseline_volcomp_encode(const uint8_t *src, float q, std::vector<uint8_t> &out) {
    size_t bound = vc_ref_encode_bound();
    out.resize(bound);
    size_t out_n = 0;
    if (vc_ref_encode(src, q, out.data(), bound, &out_n) != 0) return false;
    out.resize(out_n);
    return true;
}

inline bool baseline_volcomp_decode(const uint8_t *src, size_t n, uint8_t *dst, bool deblock = false) {
    int rc = deblock ? vc_ref_deblock(src, n, dst, kChunkVoxels)
                     : vc_ref_decode(src, n, dst, kChunkVoxels);
    return rc == 0;
}

} // namespace sc
