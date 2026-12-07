#pragma once

#include "types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sc {

// ============================================================================
// 1. Reversible Integer 3D CDF 5/3 Wavelet Lifting (Exact Bit-Perfect)
//    Used as a lossless baseline & optional lossless transform.
// ============================================================================
inline void cdf53_fwd_1d(int16_t *x, int n, int16_t *tmp) noexcept {
    const int half = n >> 1;
    // Predict odd samples: d[i] = x[2i+1] - floor((x[2i] + x[2i+2]) / 2)
    // Update even samples: s[i] = x[2i] + floor((d[i-1] + d[i] + 2) / 4)
    for (int i = 0; i < half; ++i) {
        int32_t e0 = x[2 * i];
        int32_t e1 = (2 * i + 2 < n) ? x[2 * i + 2] : e0;
        tmp[half + i] = static_cast<int16_t>(x[2 * i + 1] - ((e0 + e1) >> 1));
    }
    for (int i = 0; i < half; ++i) {
        int32_t dm = (i > 0) ? tmp[half + i - 1] : tmp[half];
        int32_t dp = tmp[half + i];
        tmp[i] = static_cast<int16_t>(x[2 * i] + ((dm + dp + 2) >> 2));
    }
    for (int i = 0; i < n; ++i) x[i] = tmp[i];
}

inline void cdf53_inv_1d(int16_t *x, int n, int16_t *tmp) noexcept {
    const int half = n >> 1;
    for (int i = 0; i < half; ++i) {
        int32_t dm = (i > 0) ? x[half + i - 1] : x[half];
        int32_t dp = x[half + i];
        tmp[2 * i] = static_cast<int16_t>(x[i] - ((dm + dp + 2) >> 2));
    }
    for (int i = 0; i < half; ++i) {
        int32_t e0 = tmp[2 * i];
        int32_t e1 = (2 * i + 2 < n) ? tmp[2 * i + 2] : e0;
        tmp[2 * i + 1] = static_cast<int16_t>(x[half + i] + ((e0 + e1) >> 1));
    }
    for (int i = 0; i < n; ++i) x[i] = tmp[i];
}

inline void cdf53_fwd_3d(int16_t *vol, int levels = 3) {
    constexpr int N = kChunkDim;
    int16_t line[N], tmp[N];
    for (int lv = 0; lv < levels; ++lv) {
        const int sz = N >> lv;
        // X pass
        for (int z = 0; z < sz; ++z) {
            for (int y = 0; y < sz; ++y) {
                cdf53_fwd_1d(vol + vidx(z, y, 0), sz, tmp);
            }
        }
        // Y pass
        for (int z = 0; z < sz; ++z) {
            for (int x = 0; x < sz; ++x) {
                for (int y = 0; y < sz; ++y) line[y] = vol[vidx(z, y, x)];
                cdf53_fwd_1d(line, sz, tmp);
                for (int y = 0; y < sz; ++y) vol[vidx(z, y, x)] = line[y];
            }
        }
        // Z pass
        for (int y = 0; y < sz; ++y) {
            for (int x = 0; x < sz; ++x) {
                for (int z = 0; z < sz; ++z) line[z] = vol[vidx(z, y, x)];
                cdf53_fwd_1d(line, sz, tmp);
                for (int z = 0; z < sz; ++z) vol[vidx(z, y, x)] = line[z];
            }
        }
    }
}

inline void cdf53_inv_3d(int16_t *vol, int levels = 3) {
    constexpr int N = kChunkDim;
    int16_t line[N], tmp[N];
    for (int lv = levels - 1; lv >= 0; --lv) {
        const int sz = N >> lv;
        // Z pass
        for (int y = 0; y < sz; ++y) {
            for (int x = 0; x < sz; ++x) {
                for (int z = 0; z < sz; ++z) line[z] = vol[vidx(z, y, x)];
                cdf53_inv_1d(line, sz, tmp);
                for (int z = 0; z < sz; ++z) vol[vidx(z, y, x)] = line[z];
            }
        }
        // Y pass
        for (int z = 0; z < sz; ++z) {
            for (int x = 0; x < sz; ++x) {
                for (int y = 0; y < sz; ++y) line[y] = vol[vidx(z, y, x)];
                cdf53_inv_1d(line, sz, tmp);
                for (int y = 0; y < sz; ++y) vol[vidx(z, y, x)] = line[y];
            }
        }
        // X pass
        for (int z = 0; z < sz; ++z) {
            for (int y = 0; y < sz; ++y) {
                cdf53_inv_1d(vol + vidx(z, y, 0), sz, tmp);
            }
        }
    }
}

// ============================================================================
// 2. High-Speed Biorthogonal CDF 9/7 3D Wavelet Lifting (JPEG 2000 Part 1/2)
//    Cache-friendly vectorized row-lifting over 128^3 float volume!
//    Uses symmetric whole-sample reflection at chunk boundaries -> ZERO seams!
// ============================================================================
static constexpr float kCdf97Alpha = -1.586134342059924f;
static constexpr float kCdf97Beta  = -0.052980118572961f;
static constexpr float kCdf97Gamma =  0.882911075530934f;
static constexpr float kCdf97Delta =  0.443506852043971f;
// Exact unitary DC-gain lifting scale: L_gain = sqrt(2)/K, H_gain = K/sqrt(2)
// Since DC after lifting equals K, L * (sqrt(2)/K) = sqrt(2) (exact orthonormal DC energy!)
static constexpr float kCdf97K     =  1.1496043988602418f; // sqrt(2) / 1.230174104914
static constexpr float kCdf97InvK  =  0.8698644516247808f; // 1.230174104914 / sqrt(2)

// Vectorizable row-wise helper: dst[x] += c * (a[x] + b[x])
static inline void lift_row(float * __restrict dst,
                            const float * __restrict a,
                            const float * __restrict b,
                            int n, float c) noexcept {
    for (int x = 0; x < n; ++x) {
        dst[x] += c * (a[x] + b[x]);
    }
}

static inline void scale_row(float * __restrict dst, int n, float c) noexcept {
    for (int x = 0; x < n; ++x) {
        dst[x] *= c;
    }
}

// 1D CDF 9/7 forward on contiguous array of even length n (in-place -> [L (0..h-1) | H (h..n-1)])
inline void cdf97_fwd_1d(float * __restrict data, int n, float * __restrict buf) noexcept {
    const int h = n >> 1;
    // Deinterleave even -> buf[0..h-1], odd -> buf[h..n-1]
    float *L = buf;
    float *H = buf + h;
    for (int i = 0; i < h; ++i) {
        L[i] = data[2 * i];
        H[i] = data[2 * i + 1];
    }
    // Step 1: H[i] += alpha * (L[i] + L[i+1]), mirror L[h] = L[h-1]
    for (int i = 0; i < h - 1; ++i) H[i] += kCdf97Alpha * (L[i] + L[i + 1]);
    H[h - 1] += (2.0f * kCdf97Alpha) * L[h - 1];

    // Step 2: L[i] += beta * (H[i-1] + H[i]), mirror H[-1] = H[0]
    L[0] += (2.0f * kCdf97Beta) * H[0];
    for (int i = 1; i < h; ++i) L[i] += kCdf97Beta * (H[i - 1] + H[i]);

    // Step 3: H[i] += gamma * (L[i] + L[i+1])
    for (int i = 0; i < h - 1; ++i) H[i] += kCdf97Gamma * (L[i] + L[i + 1]);
    H[h - 1] += (2.0f * kCdf97Gamma) * L[h - 1];

    // Step 4: L[i] += delta * (H[i-1] + H[i])
    L[0] += (2.0f * kCdf97Delta) * H[0];
    for (int i = 1; i < h; ++i) L[i] += kCdf97Delta * (H[i - 1] + H[i]);

    // Scale for near-orthonormal energy (L *= K, H *= 1/K — wait: check Parseval:
    // For constant signal x=1: after lifting, L = (1+2a+...) = 1/K * sqrt(2) -> L*K = sqrt(2)!)
    for (int i = 0; i < h; ++i) {
        data[i]     = L[i] * kCdf97K;
        data[h + i] = H[i] * kCdf97InvK;
    }
}

// 1D CDF 9/7 inverse on contiguous array [L (0..h-1) | H (h..n-1)] -> reconstructed signal
inline void cdf97_inv_1d(float * __restrict data, int n, float * __restrict buf) noexcept {
    const int h = n >> 1;
    float *L = buf;
    float *H = buf + h;
    for (int i = 0; i < h; ++i) {
        L[i] = data[i] * kCdf97InvK;
        H[i] = data[h + i] * kCdf97K;
    }
    // Undo Step 4
    L[0] -= (2.0f * kCdf97Delta) * H[0];
    for (int i = 1; i < h; ++i) L[i] -= kCdf97Delta * (H[i - 1] + H[i]);

    // Undo Step 3
    for (int i = 0; i < h - 1; ++i) H[i] -= kCdf97Gamma * (L[i] + L[i + 1]);
    H[h - 1] -= (2.0f * kCdf97Gamma) * L[h - 1];

    // Undo Step 2
    L[0] -= (2.0f * kCdf97Beta) * H[0];
    for (int i = 1; i < h; ++i) L[i] -= kCdf97Beta * (H[i - 1] + H[i]);

    // Undo Step 1
    for (int i = 0; i < h - 1; ++i) H[i] -= kCdf97Alpha * (L[i] + L[i + 1]);
    H[h - 1] -= (2.0f * kCdf97Alpha) * L[h - 1];

    // Interleave back
    for (int i = 0; i < h; ++i) {
        data[2 * i]     = L[i];
        data[2 * i + 1] = H[i];
    }
}

// High-speed 3D CDF 9/7 forward (row-vectorized Y and Z passes — NO strided scalar transpose!)
inline void cdf97_fwd_3d(float * __restrict vol, int levels = 3) {
    constexpr int N = kChunkDim;
    float tmp1d[N];
    std::vector<float> slice_buf(static_cast<size_t>(N) * N);

    for (int lv = 0; lv < levels; ++lv) {
        const int sz = N >> lv;
        const int h = sz >> 1;

        // 1. X pass (contiguous along x)
        for (int z = 0; z < sz; ++z) {
            for (int y = 0; y < sz; ++y) {
                cdf97_fwd_1d(vol + vidx(z, y, 0), sz, tmp1d);
            }
        }

        // 2. Y pass (vectorized across x for each z slice!)
        for (int z = 0; z < sz; ++z) {
            // Deinterleave even rows -> slice_buf[0..h-1], odd rows -> slice_buf[h..sz-1]
            for (int i = 0; i < h; ++i) {
                const float *re = vol + vidx(z, 2 * i, 0);
                const float *ro = vol + vidx(z, 2 * i + 1, 0);
                float *dstL = slice_buf.data() + static_cast<size_t>(i) * sz;
                float *dstH = slice_buf.data() + static_cast<size_t>(h + i) * sz;
                for (int x = 0; x < sz; ++x) { dstL[x] = re[x]; dstH[x] = ro[x]; }
            }
            auto rowL = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(i) * sz; };
            auto rowH = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(h + i) * sz; };

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, kCdf97Alpha);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, kCdf97Alpha);

            lift_row(rowL(0), rowH(0), rowH(0), sz, kCdf97Beta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, kCdf97Beta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, kCdf97Gamma);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, kCdf97Gamma);

            lift_row(rowL(0), rowH(0), rowH(0), sz, kCdf97Delta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, kCdf97Delta);

            for (int i = 0; i < h; ++i) {
                float *dst0 = vol + vidx(z, i, 0);
                float *dst1 = vol + vidx(z, h + i, 0);
                const float *sL = rowL(i);
                const float *sH = rowH(i);
                for (int x = 0; x < sz; ++x) {
                    dst0[x] = sL[x] * kCdf97K;
                    dst1[x] = sH[x] * kCdf97InvK;
                }
            }
        }

        // 3. Z pass (vectorized across x for each y!)
        for (int y = 0; y < sz; ++y) {
            for (int i = 0; i < h; ++i) {
                const float *re = vol + vidx(2 * i, y, 0);
                const float *ro = vol + vidx(2 * i + 1, y, 0);
                float *dstL = slice_buf.data() + static_cast<size_t>(i) * sz;
                float *dstH = slice_buf.data() + static_cast<size_t>(h + i) * sz;
                for (int x = 0; x < sz; ++x) { dstL[x] = re[x]; dstH[x] = ro[x]; }
            }
            auto rowL = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(i) * sz; };
            auto rowH = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(h + i) * sz; };

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, kCdf97Alpha);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, kCdf97Alpha);

            lift_row(rowL(0), rowH(0), rowH(0), sz, kCdf97Beta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, kCdf97Beta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, kCdf97Gamma);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, kCdf97Gamma);

            lift_row(rowL(0), rowH(0), rowH(0), sz, kCdf97Delta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, kCdf97Delta);

            for (int i = 0; i < h; ++i) {
                float *dst0 = vol + vidx(i, y, 0);
                float *dst1 = vol + vidx(h + i, y, 0);
                const float *sL = rowL(i);
                const float *sH = rowH(i);
                for (int x = 0; x < sz; ++x) {
                    dst0[x] = sL[x] * kCdf97K;
                    dst1[x] = sH[x] * kCdf97InvK;
                }
            }
        }
    }
}

// High-speed 3D CDF 9/7 inverse (row-vectorized Z, Y, X passes!)
inline void cdf97_inv_3d(float * __restrict vol, int levels = 3) {
    constexpr int N = kChunkDim;
    float tmp1d[N];
    std::vector<float> slice_buf(static_cast<size_t>(N) * N);

    for (int lv = levels - 1; lv >= 0; --lv) {
        const int sz = N >> lv;
        const int h = sz >> 1;

        // 1. Z inverse pass
        for (int y = 0; y < sz; ++y) {
            for (int i = 0; i < h; ++i) {
                const float *sL = vol + vidx(i, y, 0);
                const float *sH = vol + vidx(h + i, y, 0);
                float *dL = slice_buf.data() + static_cast<size_t>(i) * sz;
                float *dH = slice_buf.data() + static_cast<size_t>(h + i) * sz;
                for (int x = 0; x < sz; ++x) {
                    dL[x] = sL[x] * kCdf97InvK;
                    dH[x] = sH[x] * kCdf97K;
                }
            }
            auto rowL = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(i) * sz; };
            auto rowH = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(h + i) * sz; };

            lift_row(rowL(0), rowH(0), rowH(0), sz, -kCdf97Delta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, -kCdf97Delta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, -kCdf97Gamma);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, -kCdf97Gamma);

            lift_row(rowL(0), rowH(0), rowH(0), sz, -kCdf97Beta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, -kCdf97Beta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, -kCdf97Alpha);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, -kCdf97Alpha);

            for (int i = 0; i < h; ++i) {
                float *de = vol + vidx(2 * i, y, 0);
                float *do_ = vol + vidx(2 * i + 1, y, 0);
                const float *sL = rowL(i);
                const float *sH = rowH(i);
                for (int x = 0; x < sz; ++x) { de[x] = sL[x]; do_[x] = sH[x]; }
            }
        }

        // 2. Y inverse pass
        for (int z = 0; z < sz; ++z) {
            for (int i = 0; i < h; ++i) {
                const float *sL = vol + vidx(z, i, 0);
                const float *sH = vol + vidx(z, h + i, 0);
                float *dL = slice_buf.data() + static_cast<size_t>(i) * sz;
                float *dH = slice_buf.data() + static_cast<size_t>(h + i) * sz;
                for (int x = 0; x < sz; ++x) {
                    dL[x] = sL[x] * kCdf97InvK;
                    dH[x] = sH[x] * kCdf97K;
                }
            }
            auto rowL = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(i) * sz; };
            auto rowH = [&](int i) -> float* { return slice_buf.data() + static_cast<size_t>(h + i) * sz; };

            lift_row(rowL(0), rowH(0), rowH(0), sz, -kCdf97Delta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, -kCdf97Delta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, -kCdf97Gamma);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, -kCdf97Gamma);

            lift_row(rowL(0), rowH(0), rowH(0), sz, -kCdf97Beta);
            for (int i = 1; i < h; ++i) lift_row(rowL(i), rowH(i - 1), rowH(i), sz, -kCdf97Beta);

            for (int i = 0; i < h - 1; ++i) lift_row(rowH(i), rowL(i), rowL(i + 1), sz, -kCdf97Alpha);
            lift_row(rowH(h - 1), rowL(h - 1), rowL(h - 1), sz, -kCdf97Alpha);

            for (int i = 0; i < h; ++i) {
                float *de = vol + vidx(z, 2 * i, 0);
                float *do_ = vol + vidx(z, 2 * i + 1, 0);
                const float *sL = rowL(i);
                const float *sH = rowH(i);
                for (int x = 0; x < sz; ++x) { de[x] = sL[x]; do_[x] = sH[x]; }
            }
        }

        // 3. X inverse pass
        for (int z = 0; z < sz; ++z) {
            for (int y = 0; y < sz; ++y) {
                cdf97_inv_1d(vol + vidx(z, y, 0), sz, tmp1d);
            }
        }
    }
}

// Compute exact 1D CDF 9/7 synthesis L2 norms for each (level, is_high) impulse!
struct Cdf97Norms1D {
    // norm[lv][0] = synthesis norm of L after (lv+1) levels; norm[lv][1] = H at level lv (0=finest)
    float normL[5];
    float normH[5];
};

inline Cdf97Norms1D compute_cdf97_norms_1d(int max_levels = 4) {
    Cdf97Norms1D res{};
    constexpr int N = kChunkDim;
    float sig[N], tmp[N];
    for (int lv = 0; lv < max_levels; ++lv) {
        const int sz = N >> lv;
        const int h = sz >> 1;
        // High band impulse at center of H at level lv
        std::fill(sig, sig + N, 0.0f);
        sig[h + (h >> 1)] = 1.0f;
        for (int k = lv; k >= 0; --k) cdf97_inv_1d(sig, N >> k, tmp);
        double e = 0.0;
        for (int i = 0; i < N; ++i) e += static_cast<double>(sig[i]) * sig[i];
        res.normH[lv] = static_cast<float>(std::sqrt(e));

        // Low band impulse at center of L at level lv
        std::fill(sig, sig + N, 0.0f);
        sig[h >> 1] = 1.0f;
        for (int k = lv; k >= 0; --k) cdf97_inv_1d(sig, N >> k, tmp);
        e = 0.0;
        for (int i = 0; i < N; ++i) e += static_cast<double>(sig[i]) * sig[i];
        res.normL[lv] = static_cast<float>(std::sqrt(e));
    }
    return res;
}

} // namespace sc
