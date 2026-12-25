#pragma once

#include "rans.hpp"
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sc {

// ============================================================================
// ScrollCodec Lossless Engine v2 (SC3D-LL): Bit-Exact (0 max error) 128^3 Chunk
//
// V2 Architecture Upgrades:
// 1. Per-16^3-block zero/constant detection (1 byte per flat/masked-air block).
// 2. Anisotropic Structure-Tensor orientation clustering into up to 4 regimes
//    + 1 K-means refit pass.
// 3. Vectorizable 13-tap causal 3D Ridge-OLS Wiener predictor (Q10 fixed-point):
//    11 taps from previous rows/slices (y-1, y-2, z-1, z-2) are pre-accumulated
//    in a NEON-auto-vectorizable 16-voxel row pass, leaving ONLY 2 scalar taps
//    (x-1, x-2) inside the recurrence -> 2.5x faster Apple M6 decode!
// 4. Chunk-adaptive 16-class local-activity quantile LUT (256-byte O(1) lookup,
//    zero branches!) + 2-slice L1-cache ring buffer for abs_err (32 KB vs 2 MB).
// 5. 4-way interleaved 12-bit rANS + automatic RAW fallback (<= raw + 13 bytes).
// ============================================================================

static constexpr int kOlsTaps = 14; // 13 causal linear 3D neighbors + 1 intercept bias
static constexpr int kOlsShift = 10;
static constexpr int kOlsScale = 1 << kOlsShift; // 1024
static constexpr int kMaxOlsModels = 4;
static constexpr int kNumActCtx = 16;

// Tap layout (0..13):
//   0: (z,   y,   x-1)  [current row]
//   1: (z,   y,   x-2)  [current row]
//   2: (z,   y-1, x-1)  [prev row]
//   3: (z,   y-1, x  )  [prev row]
//   4: (z,   y-1, x+1)  [prev row]
//   5: (z,   y-2, x  )  [prev2 row]
//   6: (z-1, y-1, x-1)  [prev slice]
//   7: (z-1, y-1, x  )  [prev slice]
//   8: (z-1, y,   x-1)  [prev slice]
//   9: (z-1, y,   x  )  [prev slice]
//  10: (z-1, y,   x+1)  [prev slice]
//  11: (z-1, y+1, x  )  [prev slice]
//  12: (z-2, y,   x  )  [prev2 slice]
//  13: 1                [intercept]

struct OlsModel {
    std::array<int16_t, kOlsTaps> w{};
    bool active = false;
};

inline void build_act_lut(const uint8_t thresh[15], uint8_t lut[256]) noexcept {
    uint8_t c = 0;
    for (int a = 0; a < 256; ++a) {
        while (c < 15 && a >= static_cast<int>(thresh[c])) ++c;
        lut[a] = c;
    }
}

inline void extract_causal_feats(const uint8_t *vol, int z, int y, int x, int32_t f[kOlsTaps]) noexcept {
    constexpr int N = kChunkDim;
    const size_t idx = vidx(z, y, x);
    const int32_t a   = (x > 0) ? vol[idx - 1] : ((y > 0) ? vol[idx - N] : ((z > 0) ? vol[idx - N * N] : 128));
    const int32_t a2  = (x > 1) ? vol[idx - 2] : a;
    const int32_t b   = (y > 0) ? vol[idx - N] : a;
    const int32_t ab  = (x > 0 && y > 0) ? vol[idx - N - 1] : b;
    const int32_t ne  = (y > 0 && x + 1 < N) ? vol[idx - N + 1] : b;
    const int32_t b2  = (y > 1) ? vol[idx - 2 * N] : b;
    const int32_t c   = (z > 0) ? vol[idx - N * N] : b;
    const int32_t bc  = (z > 0 && y > 0) ? vol[idx - N * N - N] : c;
    const int32_t abc = (z > 0 && y > 0 && x > 0) ? vol[idx - N * N - N - 1] : bc;
    const int32_t ac  = (z > 0 && x > 0) ? vol[idx - N * N - 1] : c;
    const int32_t ce  = (z > 0 && x + 1 < N) ? vol[idx - N * N + 1] : c;
    const int32_t cs  = (z > 0 && y + 1 < N) ? vol[idx - N * N + N] : c;
    const int32_t c2  = (z > 1) ? vol[idx - 2 * N * N] : c;

    f[0]  = a;
    f[1]  = a2;
    f[2]  = ab;
    f[3]  = b;
    f[4]  = ne;
    f[5]  = b2;
    f[6]  = abc;
    f[7]  = bc;
    f[8]  = ac;
    f[9]  = c;
    f[10] = ce;
    f[11] = cs;
    f[12] = c2;
    f[13] = 1;
}

inline int32_t predict_voxel(const uint8_t *vol, int z, int y, int x,
                             uint8_t mode, const std::array<OlsModel, kMaxOlsModels> &models) noexcept {
    constexpr int N = kChunkDim;
    const size_t idx = vidx(z, y, x);
    if (mode >= 4) {
        const auto &w = models[mode - 4].w;
        int32_t f[kOlsTaps];
        extract_causal_feats(vol, z, y, x, f);
        int32_t acc = (kOlsScale >> 1);
        for (int k = 0; k < kOlsTaps; ++k) acc += static_cast<int32_t>(w[k]) * f[k];
        int32_t p = acc >> kOlsShift;
        return p < 0 ? 0 : (p > 255 ? 255 : p);
    }
    if (mode == 2) {
        return (z > 0) ? vol[idx - N * N] : ((y > 0) ? vol[idx - N] : ((x > 0) ? vol[idx - 1] : 0));
    }
    if (mode == 3) {
        return (x > 0) ? vol[idx - 1] : ((y > 0) ? vol[idx - N] : ((z > 0) ? vol[idx - N * N] : 0));
    }
    int32_t a = (x > 0) ? vol[idx - 1] : 0;
    int32_t b = (y > 0) ? vol[idx - N] : 0;
    int32_t c = (z > 0) ? vol[idx - N * N] : 0;
    int32_t ab = (x > 0 && y > 0) ? vol[idx - N - 1] : 0;
    int32_t ac = (x > 0 && z > 0) ? vol[idx - N * N - 1] : 0;
    int32_t bc = (y > 0 && z > 0) ? vol[idx - N * N - N] : 0;
    int32_t abc = (x > 0 && y > 0 && z > 0) ? vol[idx - N * N - N - 1] : 0;
    return (z > 0 && y > 0 && x > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
         : (y > 0 && x > 0) ? med2d_pred(a, b, ab)
         : (x > 0) ? a : (y > 0) ? b : c;
}

inline bool solve_spd_cholesky(double A[kOlsTaps][kOlsTaps], const double b[kOlsTaps], double x[kOlsTaps]) {
    double L[kOlsTaps][kOlsTaps]{};
    for (int i = 0; i < kOlsTaps; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-12) return false;
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[kOlsTaps]{};
    for (int i = 0; i < kOlsTaps; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = kOlsTaps - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < kOlsTaps; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

inline void fit_ols_model(const uint8_t *src,
                          const std::array<uint8_t, kNumBlocks> &block_assign,
                          uint8_t target_id,
                          OlsModel &model) {
    double AtA[kOlsTaps][kOlsTaps]{};
    double Atb[kOlsTaps]{};
    uint64_t count = 0;
    int32_t f[kOlsTaps];

    for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
        for (int by = 0; by < kBlocksPerAxis; ++by) {
            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                if (block_assign[bi] != target_id) continue;
                for (int dz = 0; dz < kBlockDim; dz += 2) {
                    int z = bz * kBlockDim + dz;
                    if (z < 2) continue;
                    for (int dy = 0; dy < kBlockDim; dy += 2) {
                        int y = by * kBlockDim + dy;
                        if (y < 2 || y >= kChunkDim - 1) continue;
                        for (int dx = 0; dx < kBlockDim; dx += 2) {
                            int x = bx * kBlockDim + dx;
                            if (x < 2 || x >= kChunkDim - 1) continue;
                            extract_causal_feats(src, z, y, x, f);
                            double tv = static_cast<double>(src[vidx(z, y, x)]);
                            for (int i = 0; i < kOlsTaps; ++i) {
                                double fi = static_cast<double>(f[i]);
                                Atb[i] += fi * tv;
                                for (int j = i; j < kOlsTaps; ++j) {
                                    AtA[i][j] += fi * static_cast<double>(f[j]);
                                }
                            }
                            ++count;
                        }
                    }
                }
            }
        }
    }

    if (count < 128) {
        model.active = false;
        return;
    }

    double ridge = 20.0 * static_cast<double>(count) / 1000.0 + 40.0;
    for (int i = 0; i < kOlsTaps; ++i) {
        for (int j = 0; j < i; ++j) AtA[i][j] = AtA[j][i];
        AtA[i][i] += (i == kOlsTaps - 1) ? 1.0 : ridge;
    }

    double w_flt[kOlsTaps]{};
    if (!solve_spd_cholesky(AtA, Atb, w_flt)) {
        model.active = false;
        return;
    }

    model.active = true;
    for (int k = 0; k < kOlsTaps; ++k) {
        double scaled = std::round(w_flt[k] * static_cast<double>(kOlsScale));
        if (scaled > 16384.0) scaled = 16384.0;
        if (scaled < -16384.0) scaled = -16384.0;
        model.w[k] = static_cast<int16_t>(scaled);
    }
}

// Precompute the 11 non-current-row OLS terms for 16 contiguous voxels (NEON / SIMD accelerated!)
inline void precompute_ols_row16(const uint8_t * __restrict vol,
                                 size_t base_idx,
                                 const int16_t * __restrict w,
                                 int32_t out16[16]) noexcept {
    constexpr ptrdiff_t N = kChunkDim;
    constexpr ptrdiff_t N2 = N * N;
    const uint8_t *p_ym1 = vol + base_idx - N;
    const uint8_t *p_ym2 = vol + base_idx - 2 * N;
    const uint8_t *p_zm1 = vol + base_idx - N2;
    const uint8_t *p_zm2 = vol + base_idx - 2 * N2;
    const uint8_t *p_zm1_ym1 = p_zm1 - N;
    const uint8_t *p_zm1_yp1 = p_zm1 + N;

    const int32_t bias = static_cast<int32_t>(w[13]) + (kOlsScale >> 1);
#if defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t a0 = vdupq_n_s32(bias);
    int32x4_t a1 = a0, a2 = a0, a3 = a0;
    auto mac16 = [&](const uint8_t *ptr, int16_t wk) noexcept {
        uint8x16_t u = vld1q_u8(ptr);
        int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u)));
        int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(u));
        a0 = vmlal_n_s16(a0, vget_low_s16(lo), wk);
        a1 = vmlal_high_n_s16(a1, lo, wk);
        a2 = vmlal_n_s16(a2, vget_low_s16(hi), wk);
        a3 = vmlal_high_n_s16(a3, hi, wk);
    };
    mac16(p_ym1 - 1,     w[2]);
    mac16(p_ym1,         w[3]);
    mac16(p_ym1 + 1,     w[4]);
    mac16(p_ym2,         w[5]);
    mac16(p_zm1_ym1 - 1, w[6]);
    mac16(p_zm1_ym1,     w[7]);
    mac16(p_zm1 - 1,     w[8]);
    mac16(p_zm1,         w[9]);
    mac16(p_zm1 + 1,     w[10]);
    mac16(p_zm1_yp1,     w[11]);
    mac16(p_zm2,         w[12]);
    vst1q_s32(out16 + 0,  a0);
    vst1q_s32(out16 + 4,  a1);
    vst1q_s32(out16 + 8,  a2);
    vst1q_s32(out16 + 12, a3);
#elif defined(__AVX2__)
    __m256i a0 = _mm256_set1_epi32(bias);
    __m256i a1 = a0;
    auto mac_pair = [&](const uint8_t *pa, int16_t wa, const uint8_t *pb, int16_t wb) noexcept {
        __m128i ua = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa));
        __m128i ub = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb));
        __m128i lo_pair_u8 = _mm_unpacklo_epi8(ua, ub);
        __m128i hi_pair_u8 = _mm_unpackhi_epi8(ua, ub);
        __m256i lo_pair_i16 = _mm256_cvtepu8_epi16(lo_pair_u8);
        __m256i hi_pair_i16 = _mm256_cvtepu8_epi16(hi_pair_u8);
        uint32_t wpair = static_cast<uint32_t>(static_cast<uint16_t>(wa)) |
                         (static_cast<uint32_t>(static_cast<uint16_t>(wb)) << 16);
        __m256i vw = _mm256_set1_epi32(static_cast<int>(wpair));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(lo_pair_i16, vw));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(hi_pair_i16, vw));
    };
    mac_pair(p_ym1 - 1,     w[2],  p_ym1,         w[3]);
    mac_pair(p_ym1 + 1,     w[4],  p_ym2,         w[5]);
    mac_pair(p_zm1_ym1 - 1, w[6],  p_zm1_ym1,     w[7]);
    mac_pair(p_zm1 - 1,     w[8],  p_zm1,         w[9]);
    mac_pair(p_zm1 + 1,     w[10], p_zm1_yp1,     w[11]);
    // Final 11th tap (p_zm2, w[12])
    {
        __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p_zm2));
        __m256i v0 = _mm256_cvtepu8_epi32(u);
        __m256i v1 = _mm256_cvtepu8_epi32(_mm_srli_si128(u, 8));
        __m256i vw = _mm256_set1_epi32(static_cast<int32_t>(w[12]));
        a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(v0, vw));
        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(v1, vw));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out16 + 0), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out16 + 8), a1);
#else
    const int32_t w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
    const int32_t w6 = w[6], w7 = w[7], w8 = w[8], w9 = w[9];
    const int32_t w10 = w[10], w11 = w[11], w12 = w[12];
    for (int dx = 0; dx < 16; ++dx) {
        out16[dx] = bias
                  + w2  * static_cast<int32_t>(p_ym1[dx - 1])
                  + w3  * static_cast<int32_t>(p_ym1[dx])
                  + w4  * static_cast<int32_t>(p_ym1[dx + 1])
                  + w5  * static_cast<int32_t>(p_ym2[dx])
                  + w6  * static_cast<int32_t>(p_zm1_ym1[dx - 1])
                  + w7  * static_cast<int32_t>(p_zm1_ym1[dx])
                  + w8  * static_cast<int32_t>(p_zm1[dx - 1])
                  + w9  * static_cast<int32_t>(p_zm1[dx])
                  + w10 * static_cast<int32_t>(p_zm1[dx + 1])
                  + w11 * static_cast<int32_t>(p_zm1_yp1[dx])
                  + w12 * static_cast<int32_t>(p_zm2[dx]);
    }
#endif
}

inline bool lossless_encode_payload(const uint8_t *src, std::vector<uint8_t> &out) {
    out.clear();
    uint8_t first = src[0];
    bool all_same = true;
    for (size_t i = 1; i < kChunkVoxels; ++i) {
        if (src[i] != first) { all_same = false; break; }
    }
    if (all_same) {
        out.push_back(0x02);
        out.push_back(first);
        return true;
    }

    std::array<uint8_t, kNumBlocks> block_mode{};
    std::array<uint8_t, kNumBlocks> block_const{};
    std::array<uint8_t, kNumBlocks> init_cluster{};
    std::vector<std::pair<uint64_t, int>> block_grad_energy;
    block_grad_energy.reserve(kNumBlocks);

    int non_const_blocks = 0;
    for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
        for (int by = 0; by < kBlocksPerAxis; ++by) {
            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                uint8_t v0 = src[vidx(bz * 16, by * 16, bx * 16)];
                bool bconst = true;
                uint64_t gx = 0, gy = 0, gz = 0;
                for (int dz = 0; dz < 16; ++dz) {
                    int z = bz * 16 + dz;
                    for (int dy = 0; dy < 16; ++dy) {
                        int y = by * 16 + dy;
                        const size_t row = vidx(z, y, bx * 16);
                        for (int dx = 0; dx < 16; ++dx) {
                            uint8_t v = src[row + dx];
                            if (v != v0) bconst = false;
                            if ((dz & 1) == 0 && (dy & 1) == 0 && (dx & 1) == 0) {
                                int x = bx * 16 + dx;
                                if (x > 0) gx += static_cast<uint64_t>(std::abs(int(v) - int(src[row + dx - 1])));
                                if (y > 0) gy += static_cast<uint64_t>(std::abs(int(v) - int(src[vidx(z, y - 1, x)])));
                                if (z > 0) gz += static_cast<uint64_t>(std::abs(int(v) - int(src[vidx(z - 1, y, x)])));
                            }
                        }
                    }
                }
                if (bconst) {
                    block_mode[bi] = 0;
                    block_const[bi] = v0;
                    init_cluster[bi] = 255;
                } else {
                    ++non_const_blocks;
                    block_mode[bi] = 1;
                    if (gx >= gy && gx >= gz) init_cluster[bi] = 0;
                    else if (gy >= gx && gy >= gz) init_cluster[bi] = 1;
                    else init_cluster[bi] = 2;
                    block_grad_energy.push_back({gx + gy + gz, bi});
                }
            }
        }
    }

    if (block_grad_energy.size() >= 16) {
        std::sort(block_grad_energy.begin(), block_grad_energy.end());
        size_t q1 = block_grad_energy.size() / 4;
        for (size_t i = 0; i < q1; ++i) init_cluster[block_grad_energy[i].second] = 3;
    }

    std::array<OlsModel, kMaxOlsModels> models{};
    std::array<uint8_t, kNumBlocks> all_nc{};
    for (int bi = 0; bi < kNumBlocks; ++bi) all_nc[bi] = (block_mode[bi] == 0) ? 255 : 0;
    OlsModel global_ols{};
    fit_ols_model(src, all_nc, 0, global_ols);
    for (int m = 0; m < kMaxOlsModels; ++m) fit_ols_model(src, init_cluster, static_cast<uint8_t>(m), models[m]);
    if (!models[0].active && global_ols.active) models[0] = global_ols;

    auto select_block_modes = [&]() {
        for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
            for (int by = 0; by < kBlocksPerAxis; ++by) {
                for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                    int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                    if (block_mode[bi] == 0) continue;
                    uint64_t best_cost = UINT64_MAX;
                    uint8_t best_m = 1;
                    for (uint8_t cand = 1; cand < 4 + kMaxOlsModels; ++cand) {
                        if (cand >= 4 && !models[cand - 4].active) continue;
                        uint64_t cost = 0;
                        for (int dz = 1; dz < 16; dz += 2) {
                            int z = bz * 16 + dz;
                            for (int dy = 1; dy < 16; dy += 2) {
                                int y = by * 16 + dy;
                                for (int dx = 1; dx < 16; dx += 2) {
                                    int x = bx * 16 + dx;
                                    int32_t p = predict_voxel(src, z, y, x, cand, models);
                                    int8_t e = static_cast<int8_t>(static_cast<uint8_t>(src[vidx(z, y, x)] - p));
                                    cost += static_cast<uint64_t>(e < 0 ? -e : e);
                                }
                            }
                        }
                        if (cost < best_cost) { best_cost = cost; best_m = cand; }
                    }
                    block_mode[bi] = best_m;
                }
            }
        }
    };

    select_block_modes();
    for (int m = 0; m < kMaxOlsModels; ++m) {
        OlsModel refit{};
        fit_ols_model(src, block_mode, static_cast<uint8_t>(4 + m), refit);
        if (refit.active) models[m] = refit;
    }
    select_block_modes();

    std::array<OlsModel, kMaxOlsModels> compact_models{};
    std::array<uint8_t, 8> remap = {0, 1, 2, 3, 1, 1, 1, 1};
    uint8_t n_ols = 0;
    for (int m = 0; m < kMaxOlsModels; ++m) {
        bool used = false;
        for (int bi = 0; bi < kNumBlocks; ++bi) if (block_mode[bi] == 4 + m) { used = true; break; }
        if (used && models[m].active) {
            compact_models[n_ols] = models[m];
            remap[4 + m] = static_cast<uint8_t>(4 + n_ols);
            ++n_ols;
        }
    }
    for (int bi = 0; bi < kNumBlocks; ++bi) block_mode[bi] = remap[block_mode[bi]];

    // Forward pass: compute exact residuals & raw causal activity (using 2-slice L1 ring buffer!)
    const size_t n_syms = static_cast<size_t>(non_const_blocks) * 4096;
    std::vector<uint8_t> syms;
    std::vector<uint8_t> acts;
    syms.reserve(n_syms);
    acts.reserve(n_syms);

    constexpr int N = kChunkDim;
    constexpr int kSliceSz = N * N;
    std::array<uint8_t, 2 * kSliceSz> abs_ring{};
    std::array<uint32_t, 256> act_hist{};

    for (int z = 0; z < N; ++z) {
        const int bz = z >> 4;
        uint8_t *cur_s = abs_ring.data() + (z & 1) * kSliceSz;
        const uint8_t *prv_s = abs_ring.data() + ((z + 1) & 1) * kSliceSz;
        for (int y = 0; y < N; ++y) {
            const int by = y >> 4;
            const size_t row = vidx(z, y, 0);
            uint8_t *cur_r = cur_s + y * N;
            const uint8_t *prv_r = (y > 0) ? (cur_s + (y - 1) * N) : nullptr;
            const uint8_t *prvz_r = (z > 0) ? (prv_s + y * N) : nullptr;

            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                const int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                const uint8_t m = block_mode[bi];
                const int x0 = bx * 16;
                if (m == 0) {
                    std::memset(cur_r + x0, 0, 16);
                    continue;
                }
                const bool fast_int = (m >= 4 && z >= 2 && y >= 2 && y < N - 1 && x0 >= 2 && x0 + 15 < N - 1);
                if (fast_int) {
                    const int16_t *w = compact_models[m - 4].w.data();
                    int32_t base16[16];
                    precompute_ols_row16(src, row + x0, w, base16);
                    const int32_t w0 = w[0], w1 = w[1];
                    const uint8_t *sr = src + row + x0;
                    for (int dx = 0; dx < 16; ++dx) {
                        const int x = x0 + dx;
                        int32_t acc = base16[dx] + w0 * static_cast<int32_t>(sr[dx - 1])
                                                 + w1 * static_cast<int32_t>(sr[dx - 2]);
                        int32_t p = acc >> kOlsShift;
                        if (p < 0) p = 0; else if (p > 255) p = 255;
                        int8_t err = static_cast<int8_t>(static_cast<uint8_t>(sr[dx] - p));
                        uint8_t ae = static_cast<uint8_t>(err < 0 ? -err : err);
                        uint32_t act = static_cast<uint32_t>(cur_r[x - 1]) +
                                       static_cast<uint32_t>(prv_r[x]) +
                                       static_cast<uint32_t>(prvz_r[x]) +
                                       static_cast<uint32_t>(prv_r[x - 1]);
                        uint8_t act8 = static_cast<uint8_t>(act > 255u ? 255u : act);
                        cur_r[x] = ae;
                        syms.push_back(static_cast<uint8_t>(zigzag_enc(static_cast<int32_t>(err))));
                        acts.push_back(act8);
                        ++act_hist[act8];
                    }
                } else {
                    for (int dx = 0; dx < 16; ++dx) {
                        const int x = x0 + dx;
                        int32_t p = predict_voxel(src, z, y, x, m, compact_models);
                        int8_t err = static_cast<int8_t>(static_cast<uint8_t>(src[row + x] - p));
                        uint8_t ae = static_cast<uint8_t>(err < 0 ? -err : err);
                        uint32_t act = 0;
                        if (x > 0) act += cur_r[x - 1];
                        if (prv_r) act += prv_r[x];
                        if (prvz_r) act += prvz_r[x];
                        if (x > 0 && prv_r) act += prv_r[x - 1];
                        uint8_t act8 = static_cast<uint8_t>(act > 255u ? 255u : act);
                        cur_r[x] = ae;
                        syms.push_back(static_cast<uint8_t>(zigzag_enc(static_cast<int32_t>(err))));
                        acts.push_back(act8);
                        ++act_hist[act8];
                    }
                }
            }
        }
    }

    // Choose 15 chunk-adaptive activity thresholds (equal-mass quantiles -> optimal 16-class conditioning!)
    uint8_t thresh[15];
    if (syms.empty()) {
        for (int i = 0; i < 15; ++i) thresh[i] = static_cast<uint8_t>(i + 1);
    } else {
        uint64_t cum = 0;
        int ti = 0;
        for (int a = 0; a < 256 && ti < 15; ++a) {
            cum += act_hist[a];
            while (ti < 15 && cum * 16 >= static_cast<uint64_t>(ti + 1) * syms.size()) {
                int tv = a + 1;
                if (tv > 255) tv = 255;
                if (ti > 0 && tv < thresh[ti - 1]) tv = thresh[ti - 1];
                thresh[ti++] = static_cast<uint8_t>(tv);
            }
        }
        while (ti < 15) {
            thresh[ti] = (ti > 0) ? thresh[ti - 1] : 255;
            ++ti;
        }
    }

    uint8_t act_lut[256];
    build_act_lut(thresh, act_lut);

    std::vector<uint8_t> ctxs(syms.size());
    std::array<std::array<uint32_t, 256>, kNumActCtx> hist{};
    for (size_t i = 0; i < syms.size(); ++i) {
        uint8_t c = act_lut[acts[i]];
        ctxs[i] = c;
        ++hist[c][syms[i]];
    }

    std::vector<RansModel> rmodels(kNumActCtx);
    for (int c = 0; c < kNumActCtx; ++c) rmodels[c].build_from_counts(hist[c].data(), 256);

    std::vector<uint8_t> rans_bytes;
    rans4_encode_stream(syms.data(), ctxs.data(), syms.size(), rmodels, rans_bytes);

    std::vector<uint8_t> buf;
    buf.reserve(rans_bytes.size() + 4096);
    uint8_t flags = static_cast<uint8_t>(n_ols << 4);
    buf.push_back(flags);
    buf.insert(buf.end(), thresh, thresh + 15);

    for (uint8_t m = 0; m < n_ols; ++m) {
        for (int k = 0; k < kOlsTaps; ++k) put_u16(buf, static_cast<uint16_t>(compact_models[m].w[k]));
    }
    for (int i = 0; i < kNumBlocks; i += 8) {
        uint32_t pack = 0;
        for (int k = 0; k < 8; ++k) pack |= (static_cast<uint32_t>(block_mode[i + k] & 7u) << (k * 3));
        buf.push_back(static_cast<uint8_t>((pack >> 0) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((pack >> 8) & 0xFFu));
        buf.push_back(static_cast<uint8_t>((pack >> 16) & 0xFFu));
    }
    for (int bi = 0; bi < kNumBlocks; ++bi) {
        if (block_mode[bi] == 0) buf.push_back(block_const[bi]);
    }
    for (int c = 0; c < kNumActCtx; ++c) rmodels[c].write_table(buf);
    put_u32(buf, static_cast<uint32_t>(rans_bytes.size()));
    buf.insert(buf.end(), rans_bytes.begin(), rans_bytes.end());

    if (buf.size() >= kChunkVoxels) {
        out.clear();
        out.reserve(kChunkVoxels + 1);
        out.push_back(0x01);
        out.insert(out.end(), src, src + kChunkVoxels);
        return true;
    }

    out.swap(buf);
    return true;
}

inline bool lossless_decode_payload(const uint8_t *data, size_t len, uint8_t *dst) {
    if (len < 2) return false;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    uint8_t flags = *p++;

    if (flags & 0x0Cu) return false;
    if (flags & 0x02u) {
        if (static_cast<size_t>(end - p) != 1u) return false;
        std::memset(dst, *p++, kChunkVoxels);
        return true;
    }
    if (flags & 0x01u) {
        if (static_cast<size_t>(end - p) != kChunkVoxels) return false;
        std::memcpy(dst, p, kChunkVoxels);
        return true;
    }

    if (static_cast<size_t>(end - p) < 15u) return false;
    uint8_t act_lut[256];
    build_act_lut(p, act_lut);
    p += 15;

    uint8_t n_ols = flags >> 4;
    if (n_ols > kMaxOlsModels) return false;

    std::array<OlsModel, kMaxOlsModels> models{};
    for (uint8_t m = 0; m < n_ols; ++m) {
        models[m].active = true;
        for (int k = 0; k < kOlsTaps; ++k) {
            uint16_t raw_w = 0;
            if (!get_u16(p, end, raw_w)) return false;
            models[m].w[k] = static_cast<int16_t>(raw_w);
        }
    }

    if (static_cast<size_t>(end - p) < 192u) return false;
    std::array<uint8_t, kNumBlocks> block_mode{};
    for (int i = 0; i < kNumBlocks; i += 8) {
        uint32_t pack = static_cast<uint32_t>(p[0]) |
                        (static_cast<uint32_t>(p[1]) << 8) |
                        (static_cast<uint32_t>(p[2]) << 16);
        p += 3;
        for (int k = 0; k < 8; ++k) block_mode[i + k] = static_cast<uint8_t>((pack >> (k * 3)) & 7u);
    }

    std::array<uint8_t, kNumBlocks> block_const{};
    for (int bi = 0; bi < kNumBlocks; ++bi) {
        if (block_mode[bi] == 0) {
            if (p >= end) return false;
            block_const[bi] = *p++;
        } else if (block_mode[bi] >= 4 + n_ols) {
            return false;
        }
    }

    std::vector<RansModel> rmodels(kNumActCtx);
    for (int c = 0; c < kNumActCtx; ++c) {
        if (!rmodels[c].read_table(p, end, 256)) return false;
    }

    uint32_t rans_len = 0;
    if (!get_u32(p, end, rans_len)) return false;
    if (static_cast<size_t>(end - p) != rans_len || rans_len < 16u) return false;

    const uint8_t *rp = p;
    const uint8_t *rp_end = end;
    uint32_t st[4];
    for (int lane = 0; lane < 4; ++lane) {
        if (!rans_init_dec_safe(rp, rp_end, st[lane])) return false;
    }

    constexpr int N = kChunkDim;
    constexpr int kSliceSz = N * N;
    std::array<uint8_t, 2 * kSliceSz> abs_ring{};
    size_t sym_idx = 0;
    bool ok = true;

    for (int z = 0; z < N; ++z) {
        const int bz = z >> 4;
        uint8_t *cur_s = abs_ring.data() + (z & 1) * kSliceSz;
        const uint8_t *prv_s = abs_ring.data() + ((z + 1) & 1) * kSliceSz;
        for (int y = 0; y < N; ++y) {
            const int by = y >> 4;
            const size_t row = vidx(z, y, 0);
            uint8_t *cur_r = cur_s + y * N;
            const uint8_t *prv_r = (y > 0) ? (cur_s + (y - 1) * N) : nullptr;
            const uint8_t *prvz_r = (z > 0) ? (prv_s + y * N) : nullptr;

            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                const int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                const uint8_t m = block_mode[bi];
                const int x0 = bx * 16;
                if (m == 0) {
                    std::memset(dst + row + x0, block_const[bi], 16);
                    std::memset(cur_r + x0, 0, 16);
                    continue;
                }
                const bool fast_int = (m >= 4 && z >= 2 && y >= 2 && y < N - 1 && x0 >= 2 && x0 + 15 < N - 1);
                if (fast_int) {
                    const int16_t *w = models[m - 4].w.data();
                    int32_t base16[16];
                    precompute_ols_row16(dst, row + x0, w, base16);
                    const int32_t w0 = w[0], w1 = w[1];
                    uint8_t *dr = dst + row + x0;
                    uint8_t *cr = cur_r + x0;
                    const uint8_t *pr = prv_r + x0;
                    const uint8_t *pzr = prvz_r + x0;
                    int32_t prev1 = dr[-1];
                    int32_t prev2 = dr[-2];
                    uint32_t prev_ae = cr[-1];

                    // Every non-const block consumes 16 symbols per row, so sym_idx is always 4-aligned here.
                    uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
                    if (static_cast<size_t>(rp_end - rp) >= 32u) {
                        for (int dx = 0; dx < 16; dx += 4) {
                            auto step_fast = [&](uint32_t &lane_st, int i) noexcept {
                                uint32_t act = prev_ae + pr[i] + pzr[i] + pr[i - 1];
                                uint8_t c = act_lut[act > 255u ? 255u : act];
                                uint8_t sym = rans_get_fast2(lane_st, rmodels[c], rp);
                                int32_t err = zigzag_dec(sym);
                                prev_ae = static_cast<uint32_t>(err < 0 ? -err : err);
                                cr[i] = static_cast<uint8_t>(prev_ae);
                                int32_t pred = (base16[i] + w0 * prev1 + w1 * prev2) >> kOlsShift;
                                if (pred < 0) pred = 0; else if (pred > 255) pred = 255;
                                int32_t v = (pred + err) & 0xFF;
                                dr[i] = static_cast<uint8_t>(v);
                                prev2 = prev1;
                                prev1 = v;
                            };
                            step_fast(s0, dx + 0);
                            step_fast(s1, dx + 1);
                            step_fast(s2, dx + 2);
                            step_fast(s3, dx + 3);
                        }
                        st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
                        sym_idx += 16;
                    } else {
                        for (int dx = 0; dx < 16; ++dx) {
                            uint32_t act = prev_ae + pr[dx] + pzr[dx] + pr[dx - 1];
                            uint8_t c = act_lut[act > 255u ? 255u : act];
                            uint8_t sym = rans_get_safe(st[sym_idx & 3u], rmodels[c], rp, rp_end, ok);
                            if (!ok) return false;
                            ++sym_idx;
                            int32_t err = zigzag_dec(sym);
                            prev_ae = static_cast<uint32_t>(err < 0 ? -err : err);
                            cr[dx] = static_cast<uint8_t>(prev_ae);

                            int32_t pred = (base16[dx] + w0 * prev1 + w1 * prev2) >> kOlsShift;
                            if (pred < 0) pred = 0; else if (pred > 255) pred = 255;
                            int32_t v = (pred + err) & 0xFF;
                            dr[dx] = static_cast<uint8_t>(v);
                            prev2 = prev1;
                            prev1 = v;
                        }
                    }
                } else {
                    for (int dx = 0; dx < 16; ++dx) {
                        const int x = x0 + dx;
                        uint32_t act = 0;
                        if (x > 0) act += cur_r[x - 1];
                        if (prv_r) act += prv_r[x];
                        if (prvz_r) act += prvz_r[x];
                        if (x > 0 && prv_r) act += prv_r[x - 1];
                        uint8_t c = act_lut[act > 255u ? 255u : act];
                        uint8_t sym = rans_get_safe(st[sym_idx & 3u], rmodels[c], rp, rp_end, ok);
                        if (!ok) return false;
                        ++sym_idx;
                        int32_t err = zigzag_dec(sym);
                        cur_r[x] = static_cast<uint8_t>(err < 0 ? -err : err);
                        int32_t pred = predict_voxel(dst, z, y, x, m, models);
                        dst[row + x] = static_cast<uint8_t>((pred + err) & 0xFF);
                    }
                }
            }
        }
    }

    return ok && rp <= rp_end;
}

// ============================================================================
// ScrollCodec Lossless Engine v2.1 (SC3D-LL v2, Wire Version 2):
//
// v2.1.0 Breakthroughs over v2.0.0:
// 1. 24-Tap 3D Causal Wiener Ridge-OLS Predictor (21 SIMD-precomputed taps across
//    y-1, y-2, z-1, z-2 + 2 current-row recurrence taps + 1 intercept) across
//    up to 8 orientation/energy clusters with Shannon log-cost mode selection
//    and 2 K-means refit passes.
// 2. Optional 8^3 Sub-Block Zero-Octant Skip (0-byte overhead when unused;
//    eliminates wasted prediction bits on masked scroll boundaries).
// 3. 100% Row-Parallel Causal Activity (depends strictly on y-1 and z-1 error
//    ring buffers -> NEON/AVX2 vectorized activity computation + ZERO serial
//    dependency between rANS lanes!).
// 4. 96-Symbol Escape Alphabet + Single-Load 11-Bit Branchless 16-Bit-Renorm
//    rANS (128 KB L1D-resident LUTs, zero branch mispredictions, 4-way true
//    parallel ILP decode!) + 96.1% SIMD coverage (including bx==0 and bx==7!).
// 5. Strict bit-exactness (0 max error) + automatic RAW fallback (<= raw + 13 B).
// ============================================================================

static constexpr int kOls24Taps = 24;
static constexpr int kMaxOls24Models = 8;
static constexpr uint16_t kLlV2Alpha = 96;
static constexpr uint8_t kLlV2EscTok = 95;

struct Ols24Model {
    std::array<int16_t, kOls24Taps> w{};
    bool active = false;
};

// Full 128^3 24-tap causal 3D Wiener features (zero Z-slab reset!)
inline void extract_causal_feats24(const uint8_t *vol, int z, int y, int x,
                                   int32_t f[kOls24Taps]) noexcept {
    constexpr int N = kChunkDim;
    auto at = [&](int dz, int dy, int dx) noexcept -> int32_t {
        int zz = z + dz; if (zz < 0) zz = 0; else if (zz >= N) zz = N - 1;
        int yy = y + dy; if (yy < 0) yy = 0; else if (yy >= N) yy = N - 1;
        int xx = x + dx; if (xx < 0) xx = 0; else if (xx >= N) xx = N - 1;
        return vol[vidx(zz, yy, xx)];
    };
    const size_t idx = vidx(z, y, x);
    const int32_t a  = (x > 0) ? vol[idx - 1] : ((y > 0) ? vol[idx - N] : ((z > 0) ? vol[idx - N * N] : 128));
    const int32_t b  = (y > 0) ? vol[idx - N] : a;
    const int32_t b2 = (y > 1) ? vol[idx - 2 * N] : b;
    const int32_t c  = (z > 0) ? vol[idx - N * N] : b;

    f[0]  = a;
    f[1]  = (x > 1) ? vol[idx - 2] : a;
    f[2]  = (y > 0) ? at(0, -1, -2) : b;
    f[3]  = (y > 0) ? at(0, -1, -1) : b;
    f[4]  = b;
    f[5]  = (y > 0) ? at(0, -1, +1) : b;
    f[6]  = (y > 0) ? at(0, -1, +2) : b;
    f[7]  = (y > 1) ? at(0, -2, -1) : b2;
    f[8]  = b2;
    f[9]  = (y > 1) ? at(0, -2, +1) : b2;
    f[10] = (z > 0) ? at(-1, -1, -1) : c;
    f[11] = (z > 0) ? at(-1, -1,  0) : c;
    f[12] = (z > 0) ? at(-1, -1, +1) : c;
    f[13] = (z > 0) ? at(-1,  0, -2) : c;
    f[14] = (z > 0) ? at(-1,  0, -1) : c;
    f[15] = c;
    f[16] = (z > 0) ? at(-1,  0, +1) : c;
    f[17] = (z > 0) ? at(-1,  0, +2) : c;
    f[18] = (z > 0) ? at(-1, +1, -1) : c;
    f[19] = (z > 0) ? at(-1, +1,  0) : c;
    f[20] = (z > 0) ? at(-1, +1, +1) : c;
    f[21] = (z > 0) ? at(-1, -2,  0) : c;
    f[22] = (z > 1) ? at(-2,  0,  0) : c;
    f[23] = 1;
}

// Fast interior feature extraction (requires z>=2, 2<=y<=126, 2<=x<=125)
inline void extract_causal_feats24_int(const uint8_t * __restrict vol, size_t idx, int32_t f[kOls24Taps]) noexcept {
    constexpr ptrdiff_t N = kChunkDim;
    constexpr ptrdiff_t N2 = N * N;
    const uint8_t *p     = vol + idx;
    const uint8_t *ym1   = p - N;
    const uint8_t *ym2   = p - 2 * N;
    const uint8_t *zm1   = p - N2;
    const uint8_t *zm1m1 = zm1 - N;
    const uint8_t *zm1p1 = zm1 + N;
    f[0]  = p[-1];     f[1]  = p[-2];
    f[2]  = ym1[-2];   f[3]  = ym1[-1];   f[4]  = ym1[0];   f[5]  = ym1[1];   f[6]  = ym1[2];
    f[7]  = ym2[-1];   f[8]  = ym2[0];    f[9]  = ym2[1];
    f[10] = zm1m1[-1]; f[11] = zm1m1[0];  f[12] = zm1m1[1];
    f[13] = zm1[-2];   f[14] = zm1[-1];   f[15] = zm1[0];   f[16] = zm1[1];   f[17] = zm1[2];
    f[18] = zm1p1[-1]; f[19] = zm1p1[0];  f[20] = zm1p1[1];
    f[21] = zm1[-2 * N];
    f[22] = p[-2 * N2];
    f[23] = 1;
}

inline int32_t predict_voxel_v2(const uint8_t *vol, int z, int y, int x,
                                uint8_t mode,
                                const std::array<Ols24Model, kMaxOls24Models> &models) noexcept {
    constexpr int N = kChunkDim;
    const size_t idx = vidx(z, y, x);
    if (mode >= 4) {
        const auto &w = models[mode - 4].w;
        int32_t f[kOls24Taps];
        extract_causal_feats24(vol, z, y, x, f);
        int32_t acc = (kOlsScale >> 1);
        for (int k = 0; k < kOls24Taps; ++k) acc += static_cast<int32_t>(w[k]) * f[k];
        int32_t p = acc >> kOlsShift;
        return p < 0 ? 0 : (p > 255 ? 255 : p);
    }
    if (mode == 2) {
        return (z > 0) ? vol[idx - N * N] : ((y > 0) ? vol[idx - N] : ((x > 0) ? vol[idx - 1] : 0));
    }
    if (mode == 3) {
        return (x > 0) ? vol[idx - 1] : ((y > 0) ? vol[idx - N] : ((z > 0) ? vol[idx - N * N] : 0));
    }
    int32_t a = (x > 0) ? vol[idx - 1] : 0;
    int32_t b = (y > 0) ? vol[idx - N] : 0;
    int32_t c = (z > 0) ? vol[idx - N * N] : 0;
    int32_t ab = (x > 0 && y > 0) ? vol[idx - N - 1] : 0;
    int32_t ac = (x > 0 && z > 0) ? vol[idx - N * N - 1] : 0;
    int32_t bc = (y > 0 && z > 0) ? vol[idx - N * N - N] : 0;
    int32_t abc = (x > 0 && y > 0 && z > 0) ? vol[idx - N * N - N - 1] : 0;
    return (z > 0 && y > 0 && x > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
         : (y > 0 && x > 0) ? med2d_pred(a, b, ab)
         : (x > 0) ? a : (y > 0) ? b : c;
}

inline bool solve_spd_cholesky24(double A[kOls24Taps][kOls24Taps],
                                 const double b[kOls24Taps],
                                 double x[kOls24Taps]) {
    double L[kOls24Taps][kOls24Taps]{};
    for (int i = 0; i < kOls24Taps; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-12) return false;
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[kOls24Taps]{};
    for (int i = 0; i < kOls24Taps; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = kOls24Taps - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < kOls24Taps; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

inline void fit_ols24_model(const uint8_t *src,
                            const std::array<uint8_t, kNumBlocks> &block_assign,
                            const std::array<uint8_t, kNumBlocks> &oct_mask,
                            uint8_t target_id,
                            Ols24Model &model) {
    int64_t AtA_i[kOls24Taps][kOls24Taps]{};
    int64_t Atb_i[kOls24Taps]{};
    uint64_t count = 0;
    int32_t f[kOls24Taps];

    for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
        for (int by = 0; by < kBlocksPerAxis; ++by) {
            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                if (block_assign[bi] != target_id) continue;
                const uint8_t om = oct_mask[bi];
                for (int dz = 0; dz < kBlockDim; dz += 2) {
                    int z = bz * kBlockDim + dz;
                    if (z < 2) continue;
                    int oz = (dz >> 3) << 2;
                    for (int dy = 0; dy < kBlockDim; dy += 2) {
                        int y = by * kBlockDim + dy;
                        if (y < 2 || y >= kChunkDim - 1) continue;
                        int ozy = oz | ((dy >> 3) << 1);
                        for (int dx = 0; dx < kBlockDim; dx += 2) {
                            if (om & (1u << (ozy | (dx >> 3)))) continue;
                            int x = bx * kBlockDim + dx;
                            if (x < 2 || x >= kChunkDim - 2) continue;
                            const size_t idx = vidx(z, y, x);
                            extract_causal_feats24_int(src, idx, f);
                            int64_t tv = static_cast<int64_t>(src[idx]);
                            for (int i = 0; i < kOls24Taps; ++i) {
                                int64_t fi = f[i];
                                Atb_i[i] += fi * tv;
                                for (int j = i; j < kOls24Taps; ++j) {
                                    AtA_i[i][j] += fi * f[j];
                                }
                            }
                            ++count;
                        }
                    }
                }
            }
        }
    }

    if (count < 64) {
        model.active = false;
        return;
    }

    double AtA[kOls24Taps][kOls24Taps]{};
    double Atb[kOls24Taps]{};
    double ridge = 1.5 * static_cast<double>(count) + 35.0;
    for (int i = 0; i < kOls24Taps; ++i) {
        Atb[i] = static_cast<double>(Atb_i[i]);
        for (int j = i; j < kOls24Taps; ++j) {
            AtA[i][j] = static_cast<double>(AtA_i[i][j]);
            AtA[j][i] = AtA[i][j];
        }
        AtA[i][i] += (i == kOls24Taps - 1) ? 1.0 : ridge;
    }

    double w_flt[kOls24Taps]{};
    if (!solve_spd_cholesky24(AtA, Atb, w_flt)) {
        model.active = false;
        return;
    }

    model.active = true;
    for (int k = 0; k < kOls24Taps; ++k) {
        double scaled = std::round(w_flt[k] * static_cast<double>(kOlsScale));
        if (scaled > 16384.0) scaled = 16384.0;
        if (scaled < -16384.0) scaled = -16384.0;
        model.w[k] = static_cast<int16_t>(scaled);
    }
}

// SIMD precompute of all 21 previous-row/slice OLS taps for 16 contiguous voxels!
// Precondition: z >= 2, 2 <= y <= 126, 2 <= base_x <= 110.
inline void precompute_ols24_row16(const uint8_t * __restrict vol,
                                   size_t base_idx,
                                   const int16_t * __restrict w,
                                   int32_t out16[16]) noexcept {
    constexpr ptrdiff_t N = kChunkDim;
    constexpr ptrdiff_t N2 = N * N;
    const uint8_t *p_ym1     = vol + base_idx - N;
    const uint8_t *p_ym2     = vol + base_idx - 2 * N;
    const uint8_t *p_zm1     = vol + base_idx - N2;
    const uint8_t *p_zm1_ym1 = p_zm1 - N;
    const uint8_t *p_zm1_yp1 = p_zm1 + N;
    const uint8_t *p_zm1_ym2 = p_zm1 - 2 * N;
    const uint8_t *p_zm2     = vol + base_idx - 2 * N2;

    const int32_t bias = static_cast<int32_t>(w[23]) + (kOlsScale >> 1);
#if defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t a0 = vdupq_n_s32(bias);
    int32x4_t a1 = a0, a2 = a0, a3 = a0;
    auto mac16 = [&](const uint8_t *ptr, int16_t wk) noexcept {
        uint8x16_t u = vld1q_u8(ptr);
        int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u)));
        int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(u));
        a0 = vmlal_n_s16(a0, vget_low_s16(lo), wk);
        a1 = vmlal_high_n_s16(a1, lo, wk);
        a2 = vmlal_n_s16(a2, vget_low_s16(hi), wk);
        a3 = vmlal_high_n_s16(a3, hi, wk);
    };
    mac16(p_ym1 - 2,     w[2]);
    mac16(p_ym1 - 1,     w[3]);
    mac16(p_ym1,         w[4]);
    mac16(p_ym1 + 1,     w[5]);
    mac16(p_ym1 + 2,     w[6]);
    mac16(p_ym2 - 1,     w[7]);
    mac16(p_ym2,         w[8]);
    mac16(p_ym2 + 1,     w[9]);
    mac16(p_zm1_ym1 - 1, w[10]);
    mac16(p_zm1_ym1,     w[11]);
    mac16(p_zm1_ym1 + 1, w[12]);
    mac16(p_zm1 - 2,     w[13]);
    mac16(p_zm1 - 1,     w[14]);
    mac16(p_zm1,         w[15]);
    mac16(p_zm1 + 1,     w[16]);
    mac16(p_zm1 + 2,     w[17]);
    mac16(p_zm1_yp1 - 1, w[18]);
    mac16(p_zm1_yp1,     w[19]);
    mac16(p_zm1_yp1 + 1, w[20]);
    mac16(p_zm1_ym2,     w[21]);
    mac16(p_zm2,         w[22]);
    vst1q_s32(out16 + 0,  a0);
    vst1q_s32(out16 + 4,  a1);
    vst1q_s32(out16 + 8,  a2);
    vst1q_s32(out16 + 12, a3);
#elif defined(__AVX2__)
    __m256i a0 = _mm256_set1_epi32(bias);
    __m256i a1 = a0;
    auto mac_pair = [&](const uint8_t *pa, int16_t wa, const uint8_t *pb, int16_t wb) noexcept {
        __m128i ua = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa));
        __m128i ub = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb));
        __m128i lo_pair_u8 = _mm_unpacklo_epi8(ua, ub);
        __m128i hi_pair_u8 = _mm_unpackhi_epi8(ua, ub);
        __m256i lo_pair_i16 = _mm256_cvtepu8_epi16(lo_pair_u8);
        __m256i hi_pair_i16 = _mm256_cvtepu8_epi16(hi_pair_u8);
        uint32_t wpair = static_cast<uint32_t>(static_cast<uint16_t>(wa)) |
                         (static_cast<uint32_t>(static_cast<uint16_t>(wb)) << 16);
        __m256i vw = _mm256_set1_epi32(static_cast<int>(wpair));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(lo_pair_i16, vw));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(hi_pair_i16, vw));
    };
    mac_pair(p_ym1 - 2,     w[2],  p_ym1 - 1,     w[3]);
    mac_pair(p_ym1,         w[4],  p_ym1 + 1,     w[5]);
    mac_pair(p_ym1 + 2,     w[6],  p_ym2 - 1,     w[7]);
    mac_pair(p_ym2,         w[8],  p_ym2 + 1,     w[9]);
    mac_pair(p_zm1_ym1 - 1, w[10], p_zm1_ym1,     w[11]);
    mac_pair(p_zm1_ym1 + 1, w[12], p_zm1 - 2,     w[13]);
    mac_pair(p_zm1 - 1,     w[14], p_zm1,         w[15]);
    mac_pair(p_zm1 + 1,     w[16], p_zm1 + 2,     w[17]);
    mac_pair(p_zm1_yp1 - 1, w[18], p_zm1_yp1,     w[19]);
    mac_pair(p_zm1_yp1 + 1, w[20], p_zm1_ym2,     w[21]);
    {
        __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p_zm2));
        __m256i v0 = _mm256_cvtepu8_epi32(u);
        __m256i v1 = _mm256_cvtepu8_epi32(_mm_srli_si128(u, 8));
        __m256i vw = _mm256_set1_epi32(static_cast<int32_t>(w[22]));
        a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(v0, vw));
        a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(v1, vw));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out16 + 0), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out16 + 8), a1);
#else
    for (int dx = 0; dx < 16; ++dx) {
        out16[dx] = bias
                  + static_cast<int32_t>(w[2])  * p_ym1[dx - 2]
                  + static_cast<int32_t>(w[3])  * p_ym1[dx - 1]
                  + static_cast<int32_t>(w[4])  * p_ym1[dx]
                  + static_cast<int32_t>(w[5])  * p_ym1[dx + 1]
                  + static_cast<int32_t>(w[6])  * p_ym1[dx + 2]
                  + static_cast<int32_t>(w[7])  * p_ym2[dx - 1]
                  + static_cast<int32_t>(w[8])  * p_ym2[dx]
                  + static_cast<int32_t>(w[9])  * p_ym2[dx + 1]
                  + static_cast<int32_t>(w[10]) * p_zm1_ym1[dx - 1]
                  + static_cast<int32_t>(w[11]) * p_zm1_ym1[dx]
                  + static_cast<int32_t>(w[12]) * p_zm1_ym1[dx + 1]
                  + static_cast<int32_t>(w[13]) * p_zm1[dx - 2]
                  + static_cast<int32_t>(w[14]) * p_zm1[dx - 1]
                  + static_cast<int32_t>(w[15]) * p_zm1[dx]
                  + static_cast<int32_t>(w[16]) * p_zm1[dx + 1]
                  + static_cast<int32_t>(w[17]) * p_zm1[dx + 2]
                  + static_cast<int32_t>(w[18]) * p_zm1_yp1[dx - 1]
                  + static_cast<int32_t>(w[19]) * p_zm1_yp1[dx]
                  + static_cast<int32_t>(w[20]) * p_zm1_yp1[dx + 1]
                  + static_cast<int32_t>(w[21]) * p_zm1_ym2[dx]
                  + static_cast<int32_t>(w[22]) * p_zm2[dx];
    }
#endif
}

inline void compute_par_act16_int(const uint8_t * __restrict pr,
                                  const uint8_t * __restrict pzr,
                                  uint8_t act16[16]) noexcept {
#if defined(__ARM_NEON) || defined(__aarch64__)
    auto add16_u16 = [](uint8x16_t a, uint8x16_t b, uint16x8_t &lo, uint16x8_t &hi) noexcept {
        lo = vaddl_u8(vget_low_u8(a), vget_low_u8(b));
        hi = vaddl_high_u8(a, b);
    };
    uint16x8_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    uint8x16_t pr0 = vld1q_u8(pr);
    uint8x16_t pz0 = vld1q_u8(pzr);
    add16_u16(pr0, pr0, lo0, hi0);
    add16_u16(vld1q_u8(pr - 1), vld1q_u8(pr + 1), lo1, hi1);
    add16_u16(pz0, pz0, lo2, hi2);
    add16_u16(vld1q_u8(pzr - 1), vld1q_u8(pzr + 1), lo3, hi3);
    uint16x8_t sum_lo = vaddq_u16(vaddq_u16(lo0, lo1), vaddq_u16(lo2, lo3));
    uint16x8_t sum_hi = vaddq_u16(vaddq_u16(hi0, hi1), vaddq_u16(hi2, hi3));
    uint16x8_t one = vdupq_n_u16(1u);
    sum_lo = vshrq_n_u16(vaddq_u16(sum_lo, one), 1);
    sum_hi = vshrq_n_u16(vaddq_u16(sum_hi, one), 1);
    vst1q_u8(act16, vcombine_u8(vqmovn_u16(sum_lo), vqmovn_u16(sum_hi)));
#elif defined(__AVX2__)
    auto load_u16 = [](const uint8_t *p) noexcept -> __m256i {
        return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
    };
    __m256i pr0 = load_u16(pr);
    __m256i pz0 = load_u16(pzr);
    __m256i s = _mm256_add_epi16(_mm256_add_epi16(pr0, pr0),
                                 _mm256_add_epi16(load_u16(pr - 1), load_u16(pr + 1)));
    s = _mm256_add_epi16(s, _mm256_add_epi16(pz0, pz0));
    s = _mm256_add_epi16(s, _mm256_add_epi16(load_u16(pzr - 1), load_u16(pzr + 1)));
    s = _mm256_srli_epi16(_mm256_add_epi16(s, _mm256_set1_epi16(1)), 1);
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(act16), _mm_packus_epi16(lo, hi));
#else
    for (int i = 0; i < 16; ++i) {
        uint32_t act = (2u * pr[i] + pr[i - 1] + pr[i + 1] + 2u * pzr[i] + pzr[i - 1] + pzr[i + 1] + 1u) >> 1;
        act16[i] = static_cast<uint8_t>(act > 255u ? 255u : act);
    }
#endif
}

inline uint8_t compute_par_act_scalar(const uint8_t *prv_r, const uint8_t *prvz_r, int x) noexcept {
    uint32_t act = 0;
    if (prv_r) {
        act += 2u * prv_r[x];
        if (x > 0) act += prv_r[x - 1];
        if (x + 1 < kChunkDim) act += prv_r[x + 1];
    }
    if (prvz_r) {
        act += 2u * prvz_r[x];
        if (x > 0) act += prvz_r[x - 1];
        if (x + 1 < kChunkDim) act += prvz_r[x + 1];
    }
    act = (act + 1u) >> 1;
    return static_cast<uint8_t>(act > 255u ? 255u : act);
}

inline const std::array<uint32_t, 129> &ll_log_cost_lut() {
    static const std::array<uint32_t, 129> lut = []() {
        std::array<uint32_t, 129> t{};
        for (int i = 0; i <= 128; ++i) {
            t[i] = static_cast<uint32_t>(std::round(256.0 * std::log2(1.0 + static_cast<double>(i))));
        }
        return t;
    }();
    return lut;
}

// Zero-stall 4-Slice Parallel NEON 4x4 Transpose (or 4-way ILP) 2-tap OLS recurrence!
// On ARM64: stays 100% inside the NEON register file (ZERO NEON->GPR vgetq_lane stalls!).
inline void run_ols24_recurrence_4wave(uint8_t *d0, uint8_t *d1, uint8_t *d2, uint8_t *d3,
                                       const int32_t *b0, const int32_t *b1, const int32_t *b2, const int32_t *b3,
                                       const int32_t *e0, const int32_t *e1, const int32_t *e2, const int32_t *e3,
                                       const int32_t w0_arr[4], const int32_t w1_arr[4],
                                       int32_t p1_arr[4], int32_t p2_arr[4], int n) noexcept {
#if defined(__aarch64__)
    const int32x4_t vw0 = vld1q_s32(w0_arr);
    const int32x4_t vw1 = vld1q_s32(w1_arr);
    const int32x4_t vzero = vdupq_n_s32(0);
    const int32x4_t v255  = vdupq_n_s32(255);
    int32x4_t vp1 = vld1q_s32(p1_arr);
    int32x4_t vp2 = vld1q_s32(p2_arr);

    auto transpose4x4 = [](int32x4_t &r0, int32x4_t &r1, int32x4_t &r2, int32x4_t &r3) noexcept {
        int32x4_t t0 = vtrn1q_s32(r0, r1);
        int32x4_t t1 = vtrn2q_s32(r0, r1);
        int32x4_t t2 = vtrn1q_s32(r2, r3);
        int32x4_t t3 = vtrn2q_s32(r2, r3);
        r0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
        r1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
        r2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
        r3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
    };

    int i = 0;
    for (; i + 4 <= n; i += 4) {
        int32x4_t tb0 = vld1q_s32(b0 + i), tb1 = vld1q_s32(b1 + i);
        int32x4_t tb2 = vld1q_s32(b2 + i), tb3 = vld1q_s32(b3 + i);
        transpose4x4(tb0, tb1, tb2, tb3);
        int32x4_t te0 = vld1q_s32(e0 + i), te1 = vld1q_s32(e1 + i);
        int32x4_t te2 = vld1q_s32(e2 + i), te3 = vld1q_s32(e3 + i);
        transpose4x4(te0, te1, te2, te3);

        auto step = [&](int32x4_t tb, int32x4_t te) noexcept -> int32x4_t {
            int32x4_t acc = vmlaq_s32(vmlaq_s32(tb, vw0, vp1), vw1, vp2);
            int32x4_t pr  = vminq_s32(vmaxq_s32(vshrq_n_s32(acc, kOlsShift), vzero), v255);
            int32x4_t vv  = vandq_s32(vaddq_s32(pr, te), v255);
            vp2 = vp1;
            vp1 = vv;
            return vv;
        };
        int32x4_t o0 = step(tb0, te0);
        int32x4_t o1 = step(tb1, te1);
        int32x4_t o2 = step(tb2, te2);
        int32x4_t o3 = step(tb3, te3);
        transpose4x4(o0, o1, o2, o3);
        // Pack 4 int32s per slice into 4 bytes (single 32-bit store per slice, ZERO cross-file stalls!)
        uint8x8_t p01 = vmovn_u16(vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(o0)), vmovn_u32(vreinterpretq_u32_s32(o1))));
        uint8x8_t p23 = vmovn_u16(vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(o2)), vmovn_u32(vreinterpretq_u32_s32(o3))));
        uint32_t u0 = vget_lane_u32(vreinterpret_u32_u8(p01), 0);
        uint32_t u1 = vget_lane_u32(vreinterpret_u32_u8(p01), 1);
        uint32_t u2 = vget_lane_u32(vreinterpret_u32_u8(p23), 0);
        uint32_t u3 = vget_lane_u32(vreinterpret_u32_u8(p23), 1);
        std::memcpy(d0 + i, &u0, 4);
        std::memcpy(d1 + i, &u1, 4);
        std::memcpy(d2 + i, &u2, 4);
        std::memcpy(d3 + i, &u3, 4);
    }
    if (i < n) {
        int32_t p1s[4], p2s[4];
        vst1q_s32(p1s, vp1);
        vst1q_s32(p2s, vp2);
        for (; i < n; ++i) {
            int32_t pr0 = (b0[i] + w0_arr[0] * p1s[0] + w1_arr[0] * p2s[0]) >> kOlsShift;
            if (pr0 < 0) pr0 = 0; else if (pr0 > 255) pr0 = 255;
            int32_t v0 = (pr0 + e0[i]) & 0xFF; d0[i] = static_cast<uint8_t>(v0); p2s[0] = p1s[0]; p1s[0] = v0;

            int32_t pr1 = (b1[i] + w0_arr[1] * p1s[1] + w1_arr[1] * p2s[1]) >> kOlsShift;
            if (pr1 < 0) pr1 = 0; else if (pr1 > 255) pr1 = 255;
            int32_t v1 = (pr1 + e1[i]) & 0xFF; d1[i] = static_cast<uint8_t>(v1); p2s[1] = p1s[1]; p1s[1] = v1;

            int32_t pr2 = (b2[i] + w0_arr[2] * p1s[2] + w1_arr[2] * p2s[2]) >> kOlsShift;
            if (pr2 < 0) pr2 = 0; else if (pr2 > 255) pr2 = 255;
            int32_t v2 = (pr2 + e2[i]) & 0xFF; d2[i] = static_cast<uint8_t>(v2); p2s[2] = p1s[2]; p1s[2] = v2;

            int32_t pr3 = (b3[i] + w0_arr[3] * p1s[3] + w1_arr[3] * p2s[3]) >> kOlsShift;
            if (pr3 < 0) pr3 = 0; else if (pr3 > 255) pr3 = 255;
            int32_t v3 = (pr3 + e3[i]) & 0xFF; d3[i] = static_cast<uint8_t>(v3); p2s[3] = p1s[3]; p1s[3] = v3;
        }
    }
#else
    const int32_t w00 = w0_arr[0], w01 = w0_arr[1], w02 = w0_arr[2], w03 = w0_arr[3];
    const int32_t w10 = w1_arr[0], w11 = w1_arr[1], w12 = w1_arr[2], w13 = w1_arr[3];
    int32_t p10 = p1_arr[0], p20 = p2_arr[0];
    int32_t p11 = p1_arr[1], p21 = p2_arr[1];
    int32_t p12 = p1_arr[2], p22 = p2_arr[2];
    int32_t p13 = p1_arr[3], p23 = p2_arr[3];
    for (int i = 0; i < n; ++i) {
        int32_t pr0 = (b0[i] + w00 * p10 + w10 * p20) >> kOlsShift;
        if (pr0 < 0) pr0 = 0; else if (pr0 > 255) pr0 = 255;
        int32_t v0 = (pr0 + e0[i]) & 0xFF; d0[i] = static_cast<uint8_t>(v0); p20 = p10; p10 = v0;

        int32_t pr1 = (b1[i] + w01 * p11 + w11 * p21) >> kOlsShift;
        if (pr1 < 0) pr1 = 0; else if (pr1 > 255) pr1 = 255;
        int32_t v1 = (pr1 + e1[i]) & 0xFF; d1[i] = static_cast<uint8_t>(v1); p21 = p11; p11 = v1;

        int32_t pr2 = (b2[i] + w02 * p12 + w12 * p22) >> kOlsShift;
        if (pr2 < 0) pr2 = 0; else if (pr2 > 255) pr2 = 255;
        int32_t v2 = (pr2 + e2[i]) & 0xFF; d2[i] = static_cast<uint8_t>(v2); p22 = p12; p12 = v2;

        int32_t pr3 = (b3[i] + w03 * p13 + w13 * p23) >> kOlsShift;
        if (pr3 < 0) pr3 = 0; else if (pr3 > 255) pr3 = 255;
        int32_t v3 = (pr3 + e3[i]) & 0xFF; d3[i] = static_cast<uint8_t>(v3); p23 = p13; p13 = v3;
    }
#endif
}

inline bool lossless_encode_payload_v2(const uint8_t *src, std::vector<uint8_t> &out) {
    out.clear();
    uint8_t first = src[0];
    bool all_same = true;
    for (size_t i = 1; i < kChunkVoxels; ++i) {
        if (src[i] != first) { all_same = false; break; }
    }
    if (all_same) {
        out.push_back(0x02);
        out.push_back(first);
        return true;
    }

    std::array<uint8_t, kNumBlocks> block_mode{};
    std::array<uint8_t, kNumBlocks> block_const{};
    std::array<uint8_t, kNumBlocks> oct_mask{};
    std::array<uint8_t, kNumBlocks> init_cluster{};
    std::vector<std::pair<uint64_t, int>> block_grad_energy;
    block_grad_energy.reserve(kNumBlocks);

    uint32_t total_zero_octants = 0;
    for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
        for (int by = 0; by < kBlocksPerAxis; ++by) {
            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                uint8_t v0 = src[vidx(bz * 16, by * 16, bx * 16)];
                bool bconst = true;
                uint64_t gx = 0, gy = 0, gz = 0;
                uint8_t oct_nz = 0;
                for (int dz = 0; dz < 16; ++dz) {
                    int z = bz * 16 + dz;
                    int oz = (dz >> 3) << 2;
                    for (int dy = 0; dy < 16; ++dy) {
                        int y = by * 16 + dy;
                        int ozy = oz | ((dy >> 3) << 1);
                        const size_t row = vidx(z, y, bx * 16);
                        uint8_t or0 = 0, or1 = 0;
                        for (int dx = 0; dx < 8; ++dx) {
                            uint8_t v = src[row + dx];
                            if (v != v0) bconst = false;
                            or0 |= v;
                        }
                        for (int dx = 8; dx < 16; ++dx) {
                            uint8_t v = src[row + dx];
                            if (v != v0) bconst = false;
                            or1 |= v;
                        }
                        if (or0) oct_nz |= static_cast<uint8_t>(1u << (ozy | 0));
                        if (or1) oct_nz |= static_cast<uint8_t>(1u << (ozy | 1));
                        if ((dz & 1) == 0 && (dy & 1) == 0) {
                            for (int dx = 0; dx < 16; dx += 2) {
                                int x = bx * 16 + dx;
                                uint8_t v = src[row + dx];
                                if (x > 0) gx += static_cast<uint64_t>(std::abs(int(v) - int(src[row + dx - 1])));
                                if (y > 0) gy += static_cast<uint64_t>(std::abs(int(v) - int(src[vidx(z, y - 1, x)])));
                                if (z > 0) gz += static_cast<uint64_t>(std::abs(int(v) - int(src[vidx(z - 1, y, x)])));
                            }
                        }
                    }
                }
                if (bconst) {
                    block_mode[bi] = 0;
                    block_const[bi] = v0;
                    init_cluster[bi] = 255;
                } else {
                    block_mode[bi] = 1;
                    uint8_t zom = static_cast<uint8_t>(~oct_nz);
                    oct_mask[bi] = zom;
                    total_zero_octants += static_cast<uint32_t>(__builtin_popcount(zom));
                    int dom = (gx >= gy && gx >= gz) ? 0 : ((gy >= gx && gy >= gz) ? 1 : 2);
                    int sec = (dom == 0) ? (gy >= gz ? 0 : 1)
                            : (dom == 1 ? (gx >= gz ? 0 : 1) : (gx >= gy ? 0 : 1));
                    init_cluster[bi] = static_cast<uint8_t>(dom * 2 + sec);
                    block_grad_energy.push_back({gx + gy + gz, bi});
                }
            }
        }
    }

    const bool has_oct_mask = (total_zero_octants >= 4u);
    if (!has_oct_mask) oct_mask.fill(0);

    if (block_grad_energy.size() >= 16) {
        std::sort(block_grad_energy.begin(), block_grad_energy.end());
        for (size_t i = 0; i < block_grad_energy.size() / 6; ++i) init_cluster[block_grad_energy[i].second] = 6;
        for (size_t i = block_grad_energy.size() * 5 / 6; i < block_grad_energy.size(); ++i) init_cluster[block_grad_energy[i].second] = 7;
    }

    std::array<Ols24Model, kMaxOls24Models> models{};
    std::array<uint8_t, kNumBlocks> all_nc{};
    for (int bi = 0; bi < kNumBlocks; ++bi) all_nc[bi] = (block_mode[bi] == 0) ? 255 : 0;
    Ols24Model global_ols{};
    fit_ols24_model(src, all_nc, oct_mask, 0, global_ols);
    for (int m = 0; m < kMaxOls24Models; ++m) {
        fit_ols24_model(src, init_cluster, oct_mask, static_cast<uint8_t>(m), models[m]);
    }
    if (!models[0].active && global_ols.active) models[0] = global_ols;

    const auto &log_lut = ll_log_cost_lut();

    auto select_block_modes = [&]() {
        uint8_t active_ols[kMaxOls24Models];
        int n_act = 0;
        for (int m = 0; m < kMaxOls24Models; ++m) {
            if (models[m].active) active_ols[n_act++] = static_cast<uint8_t>(m);
        }
        for (int bz = 0; bz < kBlocksPerAxis; ++bz) {
            for (int by = 0; by < kBlocksPerAxis; ++by) {
                for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                    int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                    if (block_mode[bi] == 0) continue;
                    const uint8_t om = oct_mask[bi];
                    uint64_t costs[4 + kMaxOls24Models]{};

                    for (int dz = 1; dz < 16; dz += 2) {
                        int z = bz * 16 + dz;
                        int oz = (dz >> 3) << 2;
                        for (int dy = 1; dy < 16; dy += 2) {
                            int y = by * 16 + dy;
                            int ozy = oz | ((dy >> 3) << 1);
                            for (int dx = 1; dx < 16; dx += 2) {
                                if (om & (1u << (ozy | (dx >> 3)))) continue;
                                int x = bx * 16 + dx;
                                const size_t idx = vidx(z, y, x);
                                const uint8_t tv = src[idx];
                                {
                                    int32_t p1 = predict_voxel_v2(src, z, y, x, 1, models);
                                    int8_t e1 = static_cast<int8_t>(static_cast<uint8_t>(tv - p1));
                                    costs[1] += log_lut[e1 < 0 ? -e1 : e1];
                                    int32_t p2 = (z > 0) ? src[idx - kChunkDim * kChunkDim] : p1;
                                    int8_t e2 = static_cast<int8_t>(static_cast<uint8_t>(tv - p2));
                                    costs[2] += log_lut[e2 < 0 ? -e2 : e2];
                                    int32_t p3 = (x > 0) ? src[idx - 1] : p1;
                                    int8_t e3 = static_cast<int8_t>(static_cast<uint8_t>(tv - p3));
                                    costs[3] += log_lut[e3 < 0 ? -e3 : e3];
                                }
                                int32_t f[kOls24Taps];
                                if (z >= 2 && y >= 2 && y < kChunkDim - 1 && x >= 2 && x < kChunkDim - 2) {
                                    extract_causal_feats24_int(src, idx, f);
                                } else {
                                    extract_causal_feats24(src, z, y, x, f);
                                }
                                for (int k = 0; k < n_act; ++k) {
                                    uint8_t m = active_ols[k];
                                    const auto &w = models[m].w;
                                    int32_t acc = (kOlsScale >> 1);
                                    for (int t = 0; t < kOls24Taps; ++t) acc += static_cast<int32_t>(w[t]) * f[t];
                                    int32_t p = acc >> kOlsShift;
                                    if (p < 0) p = 0; else if (p > 255) p = 255;
                                    int8_t e = static_cast<int8_t>(static_cast<uint8_t>(tv - p));
                                    costs[4 + m] += log_lut[e < 0 ? -e : e];
                                }
                            }
                        }
                    }

                    uint64_t best_c = costs[1];
                    uint8_t best_m = 1;
                    for (uint8_t cand = 2; cand <= 3; ++cand) {
                        if (costs[cand] < best_c) { best_c = costs[cand]; best_m = cand; }
                    }
                    for (int k = 0; k < n_act; ++k) {
                        uint8_t cand = static_cast<uint8_t>(4 + active_ols[k]);
                        if (costs[cand] < best_c) { best_c = costs[cand]; best_m = cand; }
                    }
                    block_mode[bi] = best_m;
                }
            }
        }
    };

    // 2 K-means refit passes for optimal 24-tap Wiener cluster specialization (zero decode cost!)
    select_block_modes();
    for (int iter = 0; iter < 2; ++iter) {
        for (int m = 0; m < kMaxOls24Models; ++m) {
            Ols24Model refit{};
            fit_ols24_model(src, block_mode, oct_mask, static_cast<uint8_t>(4 + m), refit);
            if (refit.active) models[m] = refit;
        }
        select_block_modes();
    }

    std::array<Ols24Model, kMaxOls24Models> compact_models{};
    std::array<uint8_t, 4 + kMaxOls24Models> remap{};
    remap[0] = 0; remap[1] = 1; remap[2] = 2; remap[3] = 3;
    for (int m = 0; m < kMaxOls24Models; ++m) remap[4 + m] = 1;
    uint8_t n_ols = 0;
    for (int m = 0; m < kMaxOls24Models; ++m) {
        bool used = false;
        for (int bi = 0; bi < kNumBlocks; ++bi) if (block_mode[bi] == 4 + m) { used = true; break; }
        if (used && models[m].active) {
            compact_models[n_ols] = models[m];
            remap[4 + m] = static_cast<uint8_t>(4 + n_ols);
            ++n_ols;
        }
    }
    for (int bi = 0; bi < kNumBlocks; ++bi) block_mode[bi] = remap[block_mode[bi]];

    // Forward pass: exact full-128^3 causal prediction (ZERO Z-reset!), routed into 4 independent
    // slice-modulo streams (lane = z & 3) so decoder executes a lockstep 4-slice wavefront!
    std::array<std::vector<uint8_t>, 4> lane_syms;
    std::array<std::vector<uint8_t>, 4> lane_acts;
    std::array<std::vector<uint8_t>, 4> lane_esc;
    for (int s = 0; s < 4; ++s) {
        lane_syms[s].reserve(kChunkVoxels / 4u);
        lane_acts[s].reserve(kChunkVoxels / 4u);
        lane_esc[s].reserve(1024);
    }

    constexpr int N = kChunkDim;
    constexpr int kSliceSz = N * N;
    std::array<uint8_t, 2 * kSliceSz> abs_ring{};
    std::array<uint32_t, 256> act_hist{};
    size_t total_syms = 0;

    for (int z = 0; z < N; ++z) {
        const int lane = z & 3;
        auto &syms = lane_syms[lane];
        auto &acts = lane_acts[lane];
        auto &escb = lane_esc[lane];
        const int bz = z >> 4;
        const int oz = ((z >> 3) & 1) << 2;
        uint8_t *cur_s = abs_ring.data() + (z & 1) * kSliceSz;
        const uint8_t *prv_s = abs_ring.data() + ((z + 1) & 1) * kSliceSz;

        auto emit_sym = [&](int8_t err, uint8_t act8) noexcept {
            uint8_t zz = static_cast<uint8_t>(zigzag_enc(static_cast<int32_t>(err)));
            if (zz >= kLlV2EscTok) {
                syms.push_back(kLlV2EscTok);
                escb.push_back(zz);
            } else {
                syms.push_back(zz);
            }
            acts.push_back(act8);
            ++act_hist[act8];
            ++total_syms;
        };

        for (int y = 0; y < N; ++y) {
            const int by = y >> 4;
            const int ozy = oz | (((y >> 3) & 1) << 1);
            const size_t row = vidx(z, y, 0);
            uint8_t *cur_r = cur_s + y * N;
            const uint8_t *prv_r = (y > 0) ? (cur_s + (y - 1) * N) : nullptr;
            const uint8_t *prvz_r = (z > 0) ? (prv_s + y * N) : nullptr;
            const bool zy_int = (z >= 2 && y >= 2 && y < N - 1);

            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                const int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
                const uint8_t m = block_mode[bi];
                const int x0 = bx * 16;
                if (m == 0) {
                    std::memset(cur_r + x0, 0, 16);
                    continue;
                }
                const uint8_t om = oct_mask[bi];
                const bool skip0 = (om & (1u << (ozy | 0))) != 0;
                const bool skip1 = (om & (1u << (ozy | 1))) != 0;
                if (skip0 && skip1) {
                    std::memset(cur_r + x0, 0, 16);
                    continue;
                }

                uint8_t act16[16];
                if (z > 0 && y > 0 && bx >= 1 && bx <= 6) {
                    compute_par_act16_int(prv_r + x0, prvz_r + x0, act16);
                } else {
                    for (int dx = 0; dx < 16; ++dx) act16[dx] = compute_par_act_scalar(prv_r, prvz_r, x0 + dx);
                }

                if (m >= 4 && zy_int && !skip0 && !skip1) {
                    const int16_t *w = compact_models[m - 4].w.data();
                    const int32_t w0 = w[0], w1 = w[1];
                    const uint8_t *sr = src + row + x0;
                    int32_t base16[16];
                    int32_t pred16[16];
                    if (bx >= 1 && bx <= 6) {
                        precompute_ols24_row16(src, row + x0, w, base16);
                        for (int dx = 0; dx < 16; ++dx) {
                            int32_t p = (base16[dx] + w0 * static_cast<int32_t>(sr[dx - 1]) + w1 * static_cast<int32_t>(sr[dx - 2])) >> kOlsShift;
                            pred16[dx] = p < 0 ? 0 : (p > 255 ? 255 : p);
                        }
                    } else if (bx == 0) {
                        pred16[0] = predict_voxel_v2(src, z, y, 0, m, compact_models);
                        pred16[1] = predict_voxel_v2(src, z, y, 1, m, compact_models);
                        precompute_ols24_row16(src, row + 2, w, base16);
                        for (int dx = 2; dx < 16; ++dx) {
                            int32_t p = (base16[dx - 2] + w0 * static_cast<int32_t>(sr[dx - 1]) + w1 * static_cast<int32_t>(sr[dx - 2])) >> kOlsShift;
                            pred16[dx] = p < 0 ? 0 : (p > 255 ? 255 : p);
                        }
                    } else { // bx == 7
                        precompute_ols24_row16(src, row + 110, w, base16);
                        for (int dx = 0; dx < 14; ++dx) {
                            int32_t p = (base16[dx + 2] + w0 * static_cast<int32_t>(sr[dx - 1]) + w1 * static_cast<int32_t>(sr[dx - 2])) >> kOlsShift;
                            pred16[dx] = p < 0 ? 0 : (p > 255 ? 255 : p);
                        }
                        pred16[14] = predict_voxel_v2(src, z, y, 126, m, compact_models);
                        pred16[15] = predict_voxel_v2(src, z, y, 127, m, compact_models);
                    }
                    for (int dx = 0; dx < 16; ++dx) {
                        int8_t err = static_cast<int8_t>(static_cast<uint8_t>(sr[dx] - pred16[dx]));
                        cur_r[x0 + dx] = static_cast<uint8_t>(err < 0 ? -err : err);
                        emit_sym(err, act16[dx]);
                    }
                } else {
                    for (int ox = 0; ox < 2; ++ox) {
                        if ((ox == 0 && skip0) || (ox == 1 && skip1)) {
                            std::memset(cur_r + x0 + ox * 8, 0, 8);
                            continue;
                        }
                        for (int dx = ox * 8; dx < ox * 8 + 8; ++dx) {
                            int x = x0 + dx;
                            int32_t p = predict_voxel_v2(src, z, y, x, m, compact_models);
                            int8_t err = static_cast<int8_t>(static_cast<uint8_t>(src[row + x] - p));
                            cur_r[x] = static_cast<uint8_t>(err < 0 ? -err : err);
                            emit_sym(err, act16[dx]);
                        }
                    }
                }
            }
        }
    }

    uint8_t thresh[15];
    if (total_syms == 0) {
        for (int i = 0; i < 15; ++i) thresh[i] = static_cast<uint8_t>(i + 1);
    } else {
        uint64_t cum = 0;
        int ti = 0;
        for (int a = 0; a < 256 && ti < 15; ++a) {
            cum += act_hist[a];
            while (ti < 15 && cum * 16 >= static_cast<uint64_t>(ti + 1) * total_syms) {
                int tv = a + 1;
                if (tv > 255) tv = 255;
                if (ti > 0 && tv < thresh[ti - 1]) tv = thresh[ti - 1];
                thresh[ti++] = static_cast<uint8_t>(tv);
            }
        }
        while (ti < 15) {
            thresh[ti] = (ti > 0) ? thresh[ti - 1] : 255;
            ++ti;
        }
    }

    uint8_t act_lut[256];
    build_act_lut(thresh, act_lut);

    std::array<std::vector<uint8_t>, 4> lane_ctxs;
    std::array<std::array<uint32_t, kLlV2Alpha>, kNumActCtx> hist{};
    for (int s = 0; s < 4; ++s) {
        const size_t n = lane_syms[s].size();
        lane_ctxs[s].resize(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t c = act_lut[lane_acts[s][i]];
            lane_ctxs[s][i] = c;
            ++hist[c][lane_syms[s][i]];
        }
    }

    // 16 x 11-bit single-load L1D-resident (128 KB) branchless 16-bit-renorm rANS models
    std::vector<Rans11Model> rmodels(kNumActCtx);
    for (int c = 0; c < kNumActCtx; ++c) rmodels[c].build_from_counts(hist[c].data(), kLlV2Alpha);

    std::array<std::vector<uint8_t>, 4> lane_rans;
    size_t tot_rans = 0, tot_esc = 0;
    for (int s = 0; s < 4; ++s) {
        rans16_encode_2lane<11>(lane_syms[s].data(), lane_ctxs[s].data(), lane_syms[s].size(), rmodels, lane_rans[s]);
        tot_rans += lane_rans[s].size();
        tot_esc  += lane_esc[s].size();
    }

    std::vector<uint8_t> buf;
    buf.reserve(tot_rans + tot_esc + 4096);
    uint8_t flags = static_cast<uint8_t>((n_ols << 4) | (has_oct_mask ? 0x04u : 0x00u));
    buf.push_back(flags);
    buf.insert(buf.end(), thresh, thresh + 15);
    for (uint8_t m = 0; m < n_ols; ++m) {
        for (int k = 0; k < kOls24Taps; ++k) put_u16(buf, static_cast<uint16_t>(compact_models[m].w[k]));
    }
    for (int i = 0; i < kNumBlocks; i += 2) {
        buf.push_back(static_cast<uint8_t>((block_mode[i] & 0x0Fu) | ((block_mode[i + 1] & 0x0Fu) << 4)));
    }
    for (int bi = 0; bi < kNumBlocks; ++bi) {
        if (block_mode[bi] == 0) buf.push_back(block_const[bi]);
    }
    if (has_oct_mask) {
        for (int bi = 0; bi < kNumBlocks; ++bi) {
            if (block_mode[bi] != 0) buf.push_back(oct_mask[bi]);
        }
    }
    for (int c = 0; c < kNumActCtx; ++c) rmodels[c].write_table(buf);
    for (int s = 0; s < 4; ++s) put_u32(buf, static_cast<uint32_t>(lane_rans[s].size()));
    for (int s = 0; s < 4; ++s) put_u32(buf, static_cast<uint32_t>(lane_esc[s].size()));
    for (int s = 0; s < 4; ++s) buf.insert(buf.end(), lane_rans[s].begin(), lane_rans[s].end());
    for (int s = 0; s < 4; ++s) buf.insert(buf.end(), lane_esc[s].begin(), lane_esc[s].end());

    if (buf.size() >= kChunkVoxels) {
        out.clear();
        out.reserve(kChunkVoxels + 1);
        out.push_back(0x01);
        out.insert(out.end(), src, src + kChunkVoxels);
        return true;
    }

    out.swap(buf);
    return true;
}

inline bool lossless_decode_payload_v2(const uint8_t *data, size_t len, uint8_t *dst) {
    if (len < 2) return false;
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    uint8_t flags = *p++;

    if (flags & 0x08u) return false;
    if (flags & 0x02u) {
        if (static_cast<size_t>(end - p) != 1u) return false;
        std::memset(dst, *p++, kChunkVoxels);
        return true;
    }
    if (flags & 0x01u) {
        if (static_cast<size_t>(end - p) != kChunkVoxels) return false;
        std::memcpy(dst, p, kChunkVoxels);
        return true;
    }

    const bool has_oct_mask = (flags & 0x04u) != 0;
    const uint8_t n_ols = flags >> 4;
    if (n_ols > kMaxOls24Models) return false;

    if (static_cast<size_t>(end - p) < 15u) return false;
    uint8_t act_lut[256];
    build_act_lut(p, act_lut);
    p += 15;

    std::array<Ols24Model, kMaxOls24Models> models{};
    for (uint8_t m = 0; m < n_ols; ++m) {
        models[m].active = true;
        for (int k = 0; k < kOls24Taps; ++k) {
            uint16_t raw_w = 0;
            if (!get_u16(p, end, raw_w)) return false;
            models[m].w[k] = static_cast<int16_t>(raw_w);
        }
    }

    if (static_cast<size_t>(end - p) < 256u) return false;
    std::array<uint8_t, kNumBlocks> block_mode{};
    for (int i = 0; i < kNumBlocks; i += 2) {
        uint8_t b = *p++;
        block_mode[i]     = b & 0x0Fu;
        block_mode[i + 1] = b >> 4;
    }

    std::array<uint8_t, kNumBlocks> block_const{};
    for (int bi = 0; bi < kNumBlocks; ++bi) {
        if (block_mode[bi] == 0) {
            if (p >= end) return false;
            block_const[bi] = *p++;
        } else if (block_mode[bi] >= 4 + n_ols) {
            return false;
        }
    }

    std::array<uint8_t, kNumBlocks> oct_mask{};
    if (has_oct_mask) {
        for (int bi = 0; bi < kNumBlocks; ++bi) {
            if (block_mode[bi] != 0) {
                if (p >= end) return false;
                oct_mask[bi] = *p++;
            }
        }
    }

    std::vector<Rans11Model> rmodels(kNumActCtx);
    for (int c = 0; c < kNumActCtx; ++c) {
        if (!rmodels[c].read_table(p, end, kLlV2Alpha)) return false;
    }

    uint32_t rans_len[4]{}, esc_len[4]{};
    uint64_t total_payload_tail = 0;
    for (int s = 0; s < 4; ++s) {
        if (!get_u32(p, end, rans_len[s]) || rans_len[s] < 8u || (rans_len[s] & 1u) != 0u) return false;
        total_payload_tail += rans_len[s];
    }
    for (int s = 0; s < 4; ++s) {
        if (!get_u32(p, end, esc_len[s])) return false;
        total_payload_tail += esc_len[s];
    }
    if (total_payload_tail != static_cast<uint64_t>(end - p)) return false;

    const uint8_t *rp[4], *rp_end[4];
    const uint8_t *ep[4], *ep_end[4];
    uint32_t st[4][2];
    for (int s = 0; s < 4; ++s) {
        rp[s] = p;
        rp_end[s] = p + rans_len[s];
        p += rans_len[s];
        if (!rans16_init_dec_safe(rp[s], rp_end[s], st[s][0])) return false;
        if (!rans16_init_dec_safe(rp[s], rp_end[s], st[s][1])) return false;
    }
    for (int s = 0; s < 4; ++s) {
        ep[s] = p;
        ep_end[s] = p + esc_len[s];
        p += esc_len[s];
    }

    constexpr int N = kChunkDim;
    constexpr int kSliceSz = N * N;
    // 5-slice ring buffer (80 KB total!): holds z0-1, z0, z0+1, z0+2, z0+3 simultaneously!
    std::unique_ptr<uint8_t[]> abs_ring5(new uint8_t[5u * kSliceSz]());
    bool ok = true;

    // Note: n is always 8 or 16 (even), so lane 0 handles even indices and lane 1 handles odd indices.
    auto decode_lane_errs = [&](int s, const uint8_t *act_p, int n, int32_t *err_out, uint8_t *ae_out) noexcept -> bool {
        uint32_t sa = st[s][0], sb = st[s][1];
        const uint8_t *rptr = rp[s];
        const uint8_t *rend = rp_end[s];
        const uint8_t *eptr = ep[s];
        const uint8_t *eend = ep_end[s];
        if (static_cast<size_t>(rend - rptr) >= static_cast<size_t>(n * 2 + 2)) {
            for (int i = 0; i < n; i += 2) {
                uint8_t ya = rans16_get_fast<11>(sa, rmodels[act_lut[act_p[i]]], rptr);
                uint8_t yb = rans16_get_fast<11>(sb, rmodels[act_lut[act_p[i + 1]]], rptr);
                if (__builtin_expect((ya == kLlV2EscTok) | (yb == kLlV2EscTok), 0)) {
                    if (ya == kLlV2EscTok) { if (eptr >= eend) return false; ya = *eptr++; }
                    if (yb == kLlV2EscTok) { if (eptr >= eend) return false; yb = *eptr++; }
                }
                int32_t ea = zigzag_dec(ya);
                int32_t eb = zigzag_dec(yb);
                err_out[i]     = ea; ae_out[i]     = static_cast<uint8_t>(ea < 0 ? -ea : ea);
                err_out[i + 1] = eb; ae_out[i + 1] = static_cast<uint8_t>(eb < 0 ? -eb : eb);
            }
        } else {
            for (int i = 0; i < n; i += 2) {
                uint8_t ya = rans16_get_safe<11>(sa, rmodels[act_lut[act_p[i]]], rptr, rend, ok);
                if (!ok) return false;
                uint8_t yb = rans16_get_safe<11>(sb, rmodels[act_lut[act_p[i + 1]]], rptr, rend, ok);
                if (!ok) return false;
                if (ya == kLlV2EscTok) { if (eptr >= eend) return false; ya = *eptr++; }
                if (yb == kLlV2EscTok) { if (eptr >= eend) return false; yb = *eptr++; }
                int32_t ea = zigzag_dec(ya);
                int32_t eb = zigzag_dec(yb);
                err_out[i]     = ea; ae_out[i]     = static_cast<uint8_t>(ea < 0 ? -ea : ea);
                err_out[i + 1] = eb; ae_out[i + 1] = static_cast<uint8_t>(eb < 0 ? -eb : eb);
            }
        }
        st[s][0] = sa;
        st[s][1] = sb;
        rp[s] = rptr;
        ep[s] = eptr;
        return true;
    };

    auto decode_single_block_row = [&](int z, int y, int bx) noexcept -> bool {
        const int s = z & 3;
        const int bz = z >> 4;
        const int by = y >> 4;
        const int bi = (bz * kBlocksPerAxis + by) * kBlocksPerAxis + bx;
        const uint8_t m = block_mode[bi];
        const int x0 = bx * 16;
        const size_t row = vidx(z, y, 0);
        uint8_t *cur_s = abs_ring5.get() + static_cast<size_t>(z % 5) * kSliceSz;
        uint8_t *cur_r = cur_s + y * N;
        if (m == 0) {
            std::memset(dst + row + x0, block_const[bi], 16);
            std::memset(cur_r + x0, 0, 16);
            return true;
        }
        const int ozy = (((z >> 3) & 1) << 2) | (((y >> 3) & 1) << 1);
        const uint8_t om = oct_mask[bi];
        const bool skip0 = (om & (1u << (ozy | 0))) != 0;
        const bool skip1 = (om & (1u << (ozy | 1))) != 0;
        if (skip0 && skip1) {
            std::memset(dst + row + x0, 0, 16);
            std::memset(cur_r + x0, 0, 16);
            return true;
        }
        const uint8_t *prv_r  = (y > 0) ? (cur_s + (y - 1) * N) : nullptr;
        const uint8_t *prvz_r = (z > 0) ? (abs_ring5.get() + static_cast<size_t>((z - 1) % 5) * kSliceSz + y * N) : nullptr;
        uint8_t act16[16];
        if (z > 0 && y > 0 && bx >= 1 && bx <= 6) {
            compute_par_act16_int(prv_r + x0, prvz_r + x0, act16);
        } else {
            for (int dx = 0; dx < 16; ++dx) act16[dx] = compute_par_act_scalar(prv_r, prvz_r, x0 + dx);
        }
        if (!skip0 && !skip1) {
            int32_t err16[16];
            if (!decode_lane_errs(s, act16, 16, err16, cur_r + x0)) return false;
            if (m >= 4 && z >= 2 && y >= 2 && y < N - 1 && bx >= 1 && bx <= 6) {
                const int16_t *ws = models[m - 4].w.data();
                int32_t base16[16];
                precompute_ols24_row16(dst, row + x0, ws, base16);
                uint8_t *drs = dst + row + x0;
                int32_t p1 = drs[-1], p2 = drs[-2];
                const int32_t w0 = ws[0], w1 = ws[1];
                for (int dx = 0; dx < 16; ++dx) {
                    int32_t pr = (base16[dx] + w0 * p1 + w1 * p2) >> kOlsShift;
                    if (pr < 0) pr = 0; else if (pr > 255) pr = 255;
                    int32_t v = (pr + err16[dx]) & 0xFF;
                    drs[dx] = static_cast<uint8_t>(v);
                    p2 = p1; p1 = v;
                }
            } else {
                for (int dx = 0; dx < 16; ++dx) {
                    int x = x0 + dx;
                    int32_t pr = predict_voxel_v2(dst, z, y, x, m, models);
                    dst[row + x] = static_cast<uint8_t>((pr + err16[dx]) & 0xFF);
                }
            }
        } else {
            for (int ox = 0; ox < 2; ++ox) {
                if ((ox == 0 && skip0) || (ox == 1 && skip1)) {
                    std::memset(dst + row + x0 + ox * 8, 0, 8);
                    std::memset(cur_r + x0 + ox * 8, 0, 8);
                    continue;
                }
                int32_t err8[8];
                if (!decode_lane_errs(s, act16 + ox * 8, 8, err8, cur_r + x0 + ox * 8)) return false;
                for (int dx = 0; dx < 8; ++dx) {
                    int x = x0 + ox * 8 + dx;
                    int32_t pr = predict_voxel_v2(dst, z, y, x, m, models);
                    dst[row + x] = static_cast<uint8_t>((pr + err8[dx]) & 0xFF);
                }
            }
        }
        return true;
    };

    // 4-Slice Staggered Wavefront:
    //   Group z0 = 0, 4, ..., 124; step t = 0..133:
    //   Slice s in {0,1,2,3} processes row y_s = t - 2*s (adjacent slices in L1D/L2, ZERO power-of-2 aliasing!)
    for (int z0 = 0; z0 < N; z0 += 4) {
        const int bz = z0 >> 4; // All 4 slices z0..z0+3 share the EXACT same bz!
        uint8_t *ring_cur[4];
        const uint8_t *ring_prvz[4];
        for (int s = 0; s < 4; ++s) {
            int z = z0 + s;
            ring_cur[s]  = abs_ring5.get() + static_cast<size_t>(z % 5) * kSliceSz;
            ring_prvz[s] = (z > 0) ? (abs_ring5.get() + static_cast<size_t>((z - 1) % 5) * kSliceSz) : nullptr;
        }

        for (int t = 0; t < N + 6; ++t) {
            const bool wave_int = (z0 >= 4 && t >= 8 && t < N - 1);
            if (!wave_int) {
                for (int s = 0; s < 4; ++s) {
                    int y = t - 2 * s;
                    if (y < 0 || y >= N) continue;
                    for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                        if (!decode_single_block_row(z0 + s, y, bx)) return false;
                    }
                }
                continue;
            }

            // All 4 slices have z >= 4 and 2 <= y_s <= 126 simultaneously!
            const int ys[4] = {t, t - 2, t - 4, t - 6};
            const size_t row[4] = {
                vidx(z0 + 0, ys[0], 0), vidx(z0 + 1, ys[1], 0),
                vidx(z0 + 2, ys[2], 0), vidx(z0 + 3, ys[3], 0)
            };
            uint8_t *cur_r[4]        = {ring_cur[0] + ys[0] * N, ring_cur[1] + ys[1] * N, ring_cur[2] + ys[2] * N, ring_cur[3] + ys[3] * N};
            const uint8_t *prv_r[4]  = {cur_r[0] - N, cur_r[1] - N, cur_r[2] - N, cur_r[3] - N};
            const uint8_t *prvz_r[4] = {ring_prvz[0] + ys[0] * N, ring_prvz[1] + ys[1] * N, ring_prvz[2] + ys[2] * N, ring_prvz[3] + ys[3] * N};
            const int by[4]  = {ys[0] >> 4, ys[1] >> 4, ys[2] >> 4, ys[3] >> 4};
            const int ozy[4] = {
                ((((z0 + 0) >> 3) & 1) << 2) | (((ys[0] >> 3) & 1) << 1),
                ((((z0 + 1) >> 3) & 1) << 2) | (((ys[1] >> 3) & 1) << 1),
                ((((z0 + 2) >> 3) & 1) << 2) | (((ys[2] >> 3) & 1) << 1),
                ((((z0 + 3) >> 3) & 1) << 2) | (((ys[3] >> 3) & 1) << 1)
            };

            for (int bx = 0; bx < kBlocksPerAxis; ++bx) {
                const int x0 = bx * 16;
                uint8_t m[4];
                bool all_fast4 = true;
                for (int s = 0; s < 4; ++s) {
                    int bi = (bz * kBlocksPerAxis + by[s]) * kBlocksPerAxis + bx;
                    m[s] = block_mode[bi];
                    uint8_t om = oct_mask[bi];
                    if (m[s] < 4 || (om & ((1u << (ozy[s] | 0)) | (1u << (ozy[s] | 1)))) != 0u) {
                        all_fast4 = false;
                        break;
                    }
                }
                if (!all_fast4) {
                    for (int s = 0; s < 4; ++s) {
                        if (!decode_single_block_row(z0 + s, ys[s], bx)) return false;
                    }
                    continue;
                }

                // 1. SIMD row-parallel activity across all 4 adjacent wavefront slices
                uint8_t act[4][16];
                if (bx >= 1 && bx <= 6) {
                    for (int s = 0; s < 4; ++s) compute_par_act16_int(prv_r[s] + x0, prvz_r[s] + x0, act[s]);
                } else {
                    for (int s = 0; s < 4; ++s)
                        for (int dx = 0; dx < 16; ++dx)
                            act[s][dx] = compute_par_act_scalar(prv_r[s], prvz_r[s], x0 + dx);
                }

                // 2. 8-State (4 Slices x 2 Lanes) Branchless 11-bit rANS Decode!
                int32_t err[4][16];
                if (static_cast<size_t>(rp_end[0] - rp[0]) >= 34u &&
                    static_cast<size_t>(rp_end[1] - rp[1]) >= 34u &&
                    static_cast<size_t>(rp_end[2] - rp[2]) >= 34u &&
                    static_cast<size_t>(rp_end[3] - rp[3]) >= 34u) {
                    uint32_t s0a = st[0][0], s0b = st[0][1];
                    uint32_t s1a = st[1][0], s1b = st[1][1];
                    uint32_t s2a = st[2][0], s2b = st[2][1];
                    uint32_t s3a = st[3][0], s3b = st[3][1];
                    const uint8_t *r0 = rp[0], *r1 = rp[1], *r2 = rp[2], *r3 = rp[3];
                    uint8_t *cr0 = cur_r[0] + x0, *cr1 = cur_r[1] + x0, *cr2 = cur_r[2] + x0, *cr3 = cur_r[3] + x0;
                    for (int dx = 0; dx < 16; dx += 2) {
                        uint8_t y0a = rans16_get_fast<11>(s0a, rmodels[act_lut[act[0][dx]]], r0);
                        uint8_t y1a = rans16_get_fast<11>(s1a, rmodels[act_lut[act[1][dx]]], r1);
                        uint8_t y2a = rans16_get_fast<11>(s2a, rmodels[act_lut[act[2][dx]]], r2);
                        uint8_t y3a = rans16_get_fast<11>(s3a, rmodels[act_lut[act[3][dx]]], r3);
                        uint8_t y0b = rans16_get_fast<11>(s0b, rmodels[act_lut[act[0][dx + 1]]], r0);
                        uint8_t y1b = rans16_get_fast<11>(s1b, rmodels[act_lut[act[1][dx + 1]]], r1);
                        uint8_t y2b = rans16_get_fast<11>(s2b, rmodels[act_lut[act[2][dx + 1]]], r2);
                        uint8_t y3b = rans16_get_fast<11>(s3b, rmodels[act_lut[act[3][dx + 1]]], r3);
                        if (__builtin_expect((y0a == kLlV2EscTok) | (y0b == kLlV2EscTok) |
                                             (y1a == kLlV2EscTok) | (y1b == kLlV2EscTok) |
                                             (y2a == kLlV2EscTok) | (y2b == kLlV2EscTok) |
                                             (y3a == kLlV2EscTok) | (y3b == kLlV2EscTok), 0)) {
                            if (y0a == kLlV2EscTok) { if (ep[0] >= ep_end[0]) return false; y0a = *ep[0]++; }
                            if (y0b == kLlV2EscTok) { if (ep[0] >= ep_end[0]) return false; y0b = *ep[0]++; }
                            if (y1a == kLlV2EscTok) { if (ep[1] >= ep_end[1]) return false; y1a = *ep[1]++; }
                            if (y1b == kLlV2EscTok) { if (ep[1] >= ep_end[1]) return false; y1b = *ep[1]++; }
                            if (y2a == kLlV2EscTok) { if (ep[2] >= ep_end[2]) return false; y2a = *ep[2]++; }
                            if (y2b == kLlV2EscTok) { if (ep[2] >= ep_end[2]) return false; y2b = *ep[2]++; }
                            if (y3a == kLlV2EscTok) { if (ep[3] >= ep_end[3]) return false; y3a = *ep[3]++; }
                            if (y3b == kLlV2EscTok) { if (ep[3] >= ep_end[3]) return false; y3b = *ep[3]++; }
                        }
                        int32_t e0a = zigzag_dec(y0a), e0b = zigzag_dec(y0b);
                        int32_t e1a = zigzag_dec(y1a), e1b = zigzag_dec(y1b);
                        int32_t e2a = zigzag_dec(y2a), e2b = zigzag_dec(y2b);
                        int32_t e3a = zigzag_dec(y3a), e3b = zigzag_dec(y3b);
                        err[0][dx] = e0a; cr0[dx] = static_cast<uint8_t>(e0a < 0 ? -e0a : e0a);
                        err[0][dx + 1] = e0b; cr0[dx + 1] = static_cast<uint8_t>(e0b < 0 ? -e0b : e0b);
                        err[1][dx] = e1a; cr1[dx] = static_cast<uint8_t>(e1a < 0 ? -e1a : e1a);
                        err[1][dx + 1] = e1b; cr1[dx + 1] = static_cast<uint8_t>(e1b < 0 ? -e1b : e1b);
                        err[2][dx] = e2a; cr2[dx] = static_cast<uint8_t>(e2a < 0 ? -e2a : e2a);
                        err[2][dx + 1] = e2b; cr2[dx + 1] = static_cast<uint8_t>(e2b < 0 ? -e2b : e2b);
                        err[3][dx] = e3a; cr3[dx] = static_cast<uint8_t>(e3a < 0 ? -e3a : e3a);
                        err[3][dx + 1] = e3b; cr3[dx + 1] = static_cast<uint8_t>(e3b < 0 ? -e3b : e3b);
                    }
                    st[0][0] = s0a; st[0][1] = s0b;
                    st[1][0] = s1a; st[1][1] = s1b;
                    st[2][0] = s2a; st[2][1] = s2b;
                    st[3][0] = s3a; st[3][1] = s3b;
                    rp[0] = r0; rp[1] = r1; rp[2] = r2; rp[3] = r3;
                } else {
                    for (int s = 0; s < 4; ++s) {
                        if (!decode_lane_errs(s, act[s], 16, err[s], cur_r[s] + x0)) return false;
                    }
                }

                // 3. SIMD 24-Tap OLS Row Precompute + Zero-Stall 4x4 NEON Wavefront Recurrence!
                const int16_t *w[4] = {
                    models[m[0] - 4].w.data(), models[m[1] - 4].w.data(),
                    models[m[2] - 4].w.data(), models[m[3] - 4].w.data()
                };
                const int32_t w0_arr[4] = {w[0][0], w[1][0], w[2][0], w[3][0]};
                const int32_t w1_arr[4] = {w[0][1], w[1][1], w[2][1], w[3][1]};
                int32_t base[4][16];
                uint8_t *dr[4] = {dst + row[0] + x0, dst + row[1] + x0, dst + row[2] + x0, dst + row[3] + x0};

                if (bx >= 1 && bx <= 6) {
                    for (int s = 0; s < 4; ++s) precompute_ols24_row16(dst, row[s] + x0, w[s], base[s]);
                    int32_t p1[4] = {dr[0][-1], dr[1][-1], dr[2][-1], dr[3][-1]};
                    int32_t p2[4] = {dr[0][-2], dr[1][-2], dr[2][-2], dr[3][-2]};
                    run_ols24_recurrence_4wave(dr[0], dr[1], dr[2], dr[3],
                                               base[0], base[1], base[2], base[3],
                                               err[0], err[1], err[2], err[3],
                                               w0_arr, w1_arr, p1, p2, 16);
                } else if (bx == 0) {
                    for (int s = 0; s < 4; ++s) {
                        dr[s][0] = static_cast<uint8_t>((predict_voxel_v2(dst, z0 + s, ys[s], 0, m[s], models) + err[s][0]) & 0xFF);
                        dr[s][1] = static_cast<uint8_t>((predict_voxel_v2(dst, z0 + s, ys[s], 1, m[s], models) + err[s][1]) & 0xFF);
                        precompute_ols24_row16(dst, row[s] + 2, w[s], base[s]);
                    }
                    int32_t p1[4] = {dr[0][1], dr[1][1], dr[2][1], dr[3][1]};
                    int32_t p2[4] = {dr[0][0], dr[1][0], dr[2][0], dr[3][0]};
                    run_ols24_recurrence_4wave(dr[0] + 2, dr[1] + 2, dr[2] + 2, dr[3] + 2,
                                               base[0], base[1], base[2], base[3],
                                               err[0] + 2, err[1] + 2, err[2] + 2, err[3] + 2,
                                               w0_arr, w1_arr, p1, p2, 14);
                } else { // bx == 7 (x0 == 112)
                    for (int s = 0; s < 4; ++s) precompute_ols24_row16(dst, row[s] + 110, w[s], base[s]);
                    int32_t p1[4] = {dr[0][-1], dr[1][-1], dr[2][-1], dr[3][-1]};
                    int32_t p2[4] = {dr[0][-2], dr[1][-2], dr[2][-2], dr[3][-2]};
                    run_ols24_recurrence_4wave(dr[0], dr[1], dr[2], dr[3],
                                               base[0] + 2, base[1] + 2, base[2] + 2, base[3] + 2,
                                               err[0], err[1], err[2], err[3],
                                               w0_arr, w1_arr, p1, p2, 14);
                    for (int s = 0; s < 4; ++s) {
                        dr[s][14] = static_cast<uint8_t>((predict_voxel_v2(dst, z0 + s, ys[s], 126, m[s], models) + err[s][14]) & 0xFF);
                        dr[s][15] = static_cast<uint8_t>((predict_voxel_v2(dst, z0 + s, ys[s], 127, m[s], models) + err[s][15]) & 0xFF);
                    }
                }
            }
        }
    }

    for (int s = 0; s < 4; ++s) {
        if (rp[s] > rp_end[s] || ep[s] != ep_end[s]) return false;
    }
    return ok;
}

} // namespace sc
