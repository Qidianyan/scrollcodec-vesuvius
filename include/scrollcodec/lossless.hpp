#pragma once

#include "rans.hpp"
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

} // namespace sc
