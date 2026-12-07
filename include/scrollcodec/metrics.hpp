#pragma once

#include "types.hpp"
#include <array>
#include <cmath>
#include <cstdint>

namespace sc {

inline QualityMetrics compute_metrics(const uint8_t *orig, const uint8_t *dec) {
    QualityMetrics m{};
    uint64_t sum_sq = 0;
    uint64_t sum_abs = 0;
    uint64_t exact_diffs = 0;
    std::array<uint32_t, 256> err_hist{};
    uint32_t max_e = 0;

    for (size_t i = 0; i < kChunkVoxels; ++i) {
        int32_t d = static_cast<int32_t>(orig[i]) - static_cast<int32_t>(dec[i]);
        uint32_t ad = static_cast<uint32_t>(d < 0 ? -d : d);
        if (ad > 0) {
            ++exact_diffs;
            sum_abs += ad;
            sum_sq += static_cast<uint64_t>(ad) * ad;
            if (ad > max_e) max_e = ad;
        }
        ++err_hist[ad];
    }

    m.exact_diffs = exact_diffs;
    m.max_err = max_e;
    m.mse = static_cast<double>(sum_sq) / static_cast<double>(kChunkVoxels);
    m.rmse = std::sqrt(m.mse);
    m.mae = static_cast<double>(sum_abs) / static_cast<double>(kChunkVoxels);
    if (sum_sq == 0) {
        m.psnr_db = 999.0;
    } else {
        m.psnr_db = 20.0 * std::log10(255.0 / m.rmse);
    }

    // Percentiles
    uint64_t acc = 0;
    uint64_t t95 = static_cast<uint64_t>(0.95 * static_cast<double>(kChunkVoxels));
    uint64_t t99 = static_cast<uint64_t>(0.99 * static_cast<double>(kChunkVoxels));
    bool got95 = false, got99 = false;
    for (uint32_t e = 0; e < 256; ++e) {
        acc += err_hist[e];
        if (!got95 && acc >= t95) { m.p95 = e; got95 = true; }
        if (!got99 && acc >= t99) { m.p99 = e; got99 = true; break; }
    }

    // 3D SSIM over 8x8x8 windows (16x16x16 = 4096 windows covering the 128^3 chunk)
    constexpr double C1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double C2 = (0.03 * 255.0) * (0.03 * 255.0);
    double ssim_sum = 0.0;
    constexpr int W = 8;
    constexpr int NW = kChunkDim / W;
    constexpr double invN = 1.0 / static_cast<double>(W * W * W);

    for (int bz = 0; bz < NW; ++bz) {
        for (int by = 0; by < NW; ++by) {
            for (int bx = 0; bx < NW; ++bx) {
                double sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
                for (int dz = 0; dz < W; ++dz) {
                    const int z = bz * W + dz;
                    for (int dy = 0; dy < W; ++dy) {
                        const int y = by * W + dy;
                        const size_t base = vidx(z, y, bx * W);
                        for (int dx = 0; dx < W; ++dx) {
                            double vx = static_cast<double>(orig[base + dx]);
                            double vy = static_cast<double>(dec[base + dx]);
                            sx += vx;
                            sy += vy;
                            sxx += vx * vx;
                            syy += vy * vy;
                            sxy += vx * vy;
                        }
                    }
                }
                double mux = sx * invN;
                double muy = sy * invN;
                double vx = sxx * invN - mux * mux;
                double vy = syy * invN - muy * muy;
                double vxy = sxy * invN - mux * muy;
                if (vx < 0.0) vx = 0.0;
                if (vy < 0.0) vy = 0.0;
                double num = (2.0 * mux * muy + C1) * (2.0 * vxy + C2);
                double den = (mux * mux + muy * muy + C1) * (vx + vy + C2);
                ssim_sum += num / den;
            }
        }
    }
    m.ssim_3d = ssim_sum / static_cast<double>(NW * NW * NW);

    // 16-plane blocking amplification: boundary vs interior gradient-error RMSE across X, Y, Z
    double b_sq = 0.0, i_sq = 0.0;
    uint64_t b_cnt = 0, i_cnt = 0;
    for (int z = 0; z < kChunkDim; ++z) {
        for (int y = 0; y < kChunkDim; ++y) {
            const size_t row = vidx(z, y, 0);
            for (int x = 1; x < kChunkDim; ++x) {
                int32_t go = static_cast<int32_t>(orig[row + x]) - static_cast<int32_t>(orig[row + x - 1]);
                int32_t gd = static_cast<int32_t>(dec[row + x]) - static_cast<int32_t>(dec[row + x - 1]);
                double d = static_cast<double>(go - gd);
                if ((x & 15) == 0) { b_sq += d * d; ++b_cnt; }
                else { i_sq += d * d; ++i_cnt; }
            }
            if (y > 0) {
                const size_t prev = vidx(z, y - 1, 0);
                bool is_b = ((y & 15) == 0);
                for (int x = 0; x < kChunkDim; ++x) {
                    int32_t go = static_cast<int32_t>(orig[row + x]) - static_cast<int32_t>(orig[prev + x]);
                    int32_t gd = static_cast<int32_t>(dec[row + x]) - static_cast<int32_t>(dec[prev + x]);
                    double d = static_cast<double>(go - gd);
                    if (is_b) { b_sq += d * d; ++b_cnt; }
                    else { i_sq += d * d; ++i_cnt; }
                }
            }
            if (z > 0) {
                const size_t prevz = vidx(z - 1, y, 0);
                bool is_b = ((z & 15) == 0);
                for (int x = 0; x < kChunkDim; ++x) {
                    int32_t go = static_cast<int32_t>(orig[row + x]) - static_cast<int32_t>(orig[prevz + x]);
                    int32_t gd = static_cast<int32_t>(dec[row + x]) - static_cast<int32_t>(dec[prevz + x]);
                    double d = static_cast<double>(go - gd);
                    if (is_b) { b_sq += d * d; ++b_cnt; }
                    else { i_sq += d * d; ++i_cnt; }
                }
            }
        }
    }
    if (i_sq > 1e-12 && b_cnt > 0 && i_cnt > 0) {
        m.blocking_amp = std::sqrt((b_sq / b_cnt) / (i_sq / i_cnt));
    } else {
        m.blocking_amp = 1.0;
    }
    return m;
}

} // namespace sc
