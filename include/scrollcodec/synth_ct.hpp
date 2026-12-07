#pragma once

#include "types.hpp"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace sc {

// Deterministic SplitMix64 + fast Gaussian RNG (zero platform divergence)
struct FastRng {
    uint64_t state;
    explicit FastRng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float next_uniform() noexcept {
        return static_cast<float>((next_u64() >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
    }
    // Fast Irwin-Hall approximation to N(0, 1) (zero transcendental calls per voxel)
    inline float next_gauss() noexcept {
        uint64_t r = next_u64();
        int32_t s = 0;
        for (int i = 0; i < 4; ++i) {
            s += static_cast<int32_t>((r >> (i * 16)) & 0xFFFFu);
        }
        // mean = 4 * 32767.5 = 131070, std = sqrt(4 * (65536^2)/12) = 37837.22
        return (static_cast<float>(s) - 131070.0f) * (1.0f / 37837.22f);
    }
};

enum class SynthRegime {
    SpiralDense,     // R1: tightly wound carbonized papyrus sheets + recto/verso fibers + micro-CT noise
    DelamCracks,     // R2: air-gap delamination fissures + localized dense ink/mineral hotspots
    MaskedBoundary,  // R3: masked exterior zero-air + steep scroll edge + interior sheets
    TiltedCurved,    // R4: high-curvature twisted/folded sheets (normal rotates >60 deg across chunk)
    DownsampledL1,   // R5: pyramid level-1 higher spatial frequency & tighter sheet spacing
    AdversarialEdge  // R6: stress regime (either sparse mask+smooth OR incompressible noise / constant)
};

struct SynthChunkSpec {
    std::string name;
    std::string regime_name;
    SynthRegime regime;
    uint64_t seed;
    int variant;
};

// Separable 3-tap [0.2, 0.6, 0.2] 3D micro-CT PSF smoothing (models synchrotron beam PSF)
inline void apply_psf_3d(std::vector<float> &vol) {
    std::vector<float> tmp(kChunkVoxels);
    constexpr int N = kChunkDim;
    // X pass
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            const size_t row = vidx(z, y, 0);
            tmp[row] = 0.8f * vol[row] + 0.2f * vol[row + 1];
            for (int x = 1; x < N - 1; ++x) {
                tmp[row + x] = 0.2f * vol[row + x - 1] + 0.6f * vol[row + x] + 0.2f * vol[row + x + 1];
            }
            tmp[row + N - 1] = 0.2f * vol[row + N - 2] + 0.8f * vol[row + N - 1];
        }
    }
    // Y pass
    for (int z = 0; z < N; ++z) {
        for (int y = 0; y < N; ++y) {
            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y + 1 < N) ? y + 1 : N - 1;
            const size_t r0 = vidx(z, ym, 0);
            const size_t r1 = vidx(z, y, 0);
            const size_t r2 = vidx(z, yp, 0);
            for (int x = 0; x < N; ++x) {
                vol[r1 + x] = 0.2f * tmp[r0 + x] + 0.6f * tmp[r1 + x] + 0.2f * tmp[r2 + x];
            }
        }
    }
    // Z pass
    for (int z = 0; z < N; ++z) {
        int zm = (z > 0) ? z - 1 : 0;
        int zp = (z + 1 < N) ? z + 1 : N - 1;
        for (int y = 0; y < N; ++y) {
            const size_t r0 = vidx(zm, y, 0);
            const size_t r1 = vidx(z, y, 0);
            const size_t r2 = vidx(zp, y, 0);
            for (int x = 0; x < N; ++x) {
                tmp[r1 + x] = 0.2f * vol[r0 + x] + 0.6f * vol[r1 + x] + 0.2f * vol[r2 + x];
            }
        }
    }
    vol.swap(tmp);
}

inline std::vector<uint8_t> generate_synth_chunk(const SynthChunkSpec &spec) {
    std::vector<uint8_t> out(kChunkVoxels, 0);
    FastRng rng(spec.seed);

    if (spec.regime == SynthRegime::AdversarialEdge) {
        if (spec.variant == 0) {
            // Half masked-zero + sharp Voronoi-like papyrus label/mask structure + smooth ramp
            for (int z = 0; z < kChunkDim; ++z) {
                for (int y = 0; y < kChunkDim; ++y) {
                    for (int x = 0; x < kChunkDim; ++x) {
                        float dx = x - 64.0f, dy = y - 64.0f, dz = z - 64.0f;
                        float r2 = dx * dx + dy * dy + 0.5f * dz * dz;
                        if (r2 > 52.0f * 52.0f) {
                            out[vidx(z, y, x)] = 0;
                        } else {
                            float val = 70.0f + 0.8f * std::sqrt(r2) + 25.0f * std::sin(0.12f * x + 0.08f * z);
                            out[vidx(z, y, x)] = clamp_u8_f(val + rng.next_gauss() * 1.5f);
                        }
                    }
                }
            }
            return out;
        } else {
            // Uniform random high-entropy noise chunk (tests lossless raw fallback <= raw + header)
            for (size_t i = 0; i < kChunkVoxels; i += 8) {
                uint64_t r = rng.next_u64();
                for (int k = 0; k < 8; ++k) {
                    out[i + k] = static_cast<uint8_t>((r >> (k * 8)) & 0xFFu);
                }
            }
            return out;
        }
    }

    std::vector<float> field(kChunkVoxels, 0.0f);
    std::vector<uint8_t> mask(kChunkVoxels, 1);

    // Randomize scroll umbilicus offset & spiral pitch per chunk
    const float cx = -40.0f - 180.0f * rng.next_uniform() + (spec.variant % 2 ? 220.0f : 0.0f);
    const float cy = -30.0f + 190.0f * rng.next_uniform();
    const float pitch_base =
        (spec.regime == SynthRegime::DownsampledL1) ? (8.5f + 2.5f * rng.next_uniform())
                                                    : (14.5f + 5.5f * rng.next_uniform());
    const float z_warp = 0.06f + 0.07f * rng.next_uniform();
    const float sheet_phase = 6.2831853f * rng.next_uniform();
    const float ring_phase = 6.2831853f * rng.next_uniform();
    const float tilt_ang = (spec.regime == SynthRegime::TiltedCurved)
                               ? (0.55f + 0.45f * rng.next_uniform())
                               : (0.08f + 0.12f * rng.next_uniform());
    const float ct = std::cos(tilt_ang);
    const float st = std::sin(tilt_ang);

    // Pre-generate 6 localized ink/mineral dense spots for DelamCracks / SpiralDense
    struct Spot { float x, y, z, rx, ry, rz, amp; };
    std::vector<Spot> spots;
    int n_spots = (spec.regime == SynthRegime::DelamCracks) ? 10 : 4;
    for (int i = 0; i < n_spots; ++i) {
        spots.push_back({
            16.0f + 96.0f * rng.next_uniform(),
            16.0f + 96.0f * rng.next_uniform(),
            16.0f + 96.0f * rng.next_uniform(),
            6.0f + 10.0f * rng.next_uniform(),
            6.0f + 10.0f * rng.next_uniform(),
            12.0f + 18.0f * rng.next_uniform(),
            32.0f + 35.0f * rng.next_uniform()
        });
    }

    const float mask_plane_off = 56.0f + 28.0f * rng.next_uniform();
    const float noise_sigma =
        (spec.regime == SynthRegime::DownsampledL1) ? 4.2f :
        (spec.regime == SynthRegime::DelamCracks)   ? 3.2f : 2.8f;

    for (int z = 0; z < kChunkDim; ++z) {
        float fz = static_cast<float>(z);
        for (int y = 0; y < kChunkDim; ++y) {
            float fy = static_cast<float>(y);
            for (int x = 0; x < kChunkDim; ++x) {
                float fx = static_cast<float>(x);

                // Optional masked exterior boundary (real Vesuvius masked Zarr stores)
                if (spec.regime == SynthRegime::MaskedBoundary) {
                    float boundary = (fx * 0.78f + fy * 0.52f + 12.0f * std::sin(fz * 0.045f + fy * 0.03f));
                    if (boundary < mask_plane_off) {
                        mask[vidx(z, y, x)] = 0;
                        field[vidx(z, y, x)] = 0.0f;
                        continue;
                    }
                }

                // Local 3D scroll coordinates with smooth organic warp
                float wx = fx + 4.5f * std::sin(fz * 0.038f + fy * 0.025f);
                float wy = fy + 4.5f * std::cos(fz * 0.032f + fx * 0.022f);
                float wz = fz;

                // Apply sheet tilt/twist for TiltedCurved regime
                float rx = (wx - cx) * ct - (wz - 64.0f) * st;
                float ry = wy - cy;
                if (spec.regime == SynthRegime::TiltedCurved) {
                    float twist = 0.0085f * (fz - 64.0f);
                    float ctw = std::cos(twist), stw = std::sin(twist);
                    float tx = rx * ctw - ry * stw;
                    float ty = rx * stw + ry * ctw;
                    rx = tx;
                    ry = ty;
                }

                float radius = std::sqrt(rx * rx + ry * ry + 1.0f);
                float theta = std::atan2(ry, rx);

                // Archimedean spiral sheet coordinate s (integer turns = separate sheets)
                float spiral_r = radius + (pitch_base / 6.2831853f) * theta + z_warp * fz;
                float u = spiral_r / pitch_base;
                float frac = u - std::floor(u); // [0, 1) across sheet + air gap

                // Smooth sheet cross-section: recto peak, pith dip, verso peak, air gap trough
                float sheet_env = 0.0f;
                float gap_width = (spec.regime == SynthRegime::DelamCracks) ? 0.34f : 0.24f;
                if (frac > gap_width) {
                    float t = (frac - gap_width) / (1.0f - gap_width); // [0, 1] within papyrus
                    // Raised cosine envelope with recto/verso雙峰 fiber layer structure
                    float env = std::sin(3.14159265f * t);
                    float bilayer = 0.85f + 0.15f * std::cos(6.2831853f * t);
                    sheet_env = std::pow(env, 0.55f) * bilayer;
                }

                // Orthogonal papyrus fiber striations along tangent (theta * radius) and axial (z)
                float arc = radius * theta;
                float fiber_h = std::sin(arc * 0.72f + sheet_phase + 0.4f * std::sin(fz * 0.09f));
                float fiber_v = std::sin(fz * 0.85f + 0.35f * std::cos(arc * 0.08f));
                float fibers = (0.65f * fiber_h + 0.35f * fiber_v) * 14.0f * sheet_env;

                // Delamination crack fissures cutting obliquely across sheets
                float crack_att = 1.0f;
                if (spec.regime == SynthRegime::DelamCracks) {
                    float c1 = std::abs(std::sin(0.032f * fx - 0.041f * fy + 0.018f * fz + 0.8f));
                    if (c1 < 0.085f) {
                        crack_att = c1 / 0.085f;
                    }
                }

                // Base micro-CT attenuation: air ~28, carbonized papyrus ~112..148
                float val = 26.0f + (102.0f * sheet_env + fibers) * crack_att;

                // Weak synchrotron concentric ring artifact
                val += 2.2f * std::sin(radius * 1.15f + ring_phase);

                // Smooth low-frequency beam hardening shading
                val += 7.0f * std::sin(fx * 0.02f + fy * 0.015f) * std::cos(fz * 0.018f);

                field[vidx(z, y, x)] = val;
            }
        }
    }

    // Add dense carbonized ink / mineral hotspots
    for (const auto &sp : spots) {
        int z0 = std::max(0, static_cast<int>(sp.z - 2.0f * sp.rz));
        int z1 = std::min(kChunkDim - 1, static_cast<int>(sp.z + 2.0f * sp.rz));
        int y0 = std::max(0, static_cast<int>(sp.y - 2.0f * sp.ry));
        int y1 = std::min(kChunkDim - 1, static_cast<int>(sp.y + 2.0f * sp.ry));
        int x0 = std::max(0, static_cast<int>(sp.x - 2.0f * sp.rx));
        int x1 = std::min(kChunkDim - 1, static_cast<int>(sp.x + 2.0f * sp.rx));
        for (int z = z0; z <= z1; ++z) {
            float dz = (z - sp.z) / sp.rz;
            for (int y = y0; y <= y1; ++y) {
                float dy = (y - sp.y) / sp.ry;
                for (int x = x0; x <= x1; ++x) {
                    float dx = (x - sp.x) / sp.rx;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < 4.0f) {
                        size_t id = vidx(z, y, x);
                        if (mask[id]) {
                            field[id] += sp.amp * std::exp(-1.5f * d2);
                        }
                    }
                }
            }
        }
    }

    // Apply physical synchrotron PSF blur before adding sensor Poisson-Gaussian shot noise
    apply_psf_3d(field);

    for (size_t i = 0; i < kChunkVoxels; ++i) {
        if (!mask[i]) {
            out[i] = 0;
            continue;
        }
        float v = field[i];
        // Signal-dependent Poisson + Gaussian micro-CT detector shot noise
        float sigma = noise_sigma * (0.65f + 0.35f * std::sqrt(std::max(v, 1.0f) / 128.0f));
        float noisy = v + rng.next_gauss() * sigma;
        out[i] = clamp_u8_f(noisy);
    }

    return out;
}

inline std::vector<SynthChunkSpec> make_validation_corpus(uint64_t base_seed = 20261204ULL) {
    std::vector<SynthChunkSpec> s;
    uint64_t k = 1;
    for (int i = 0; i < 4; ++i)
        s.push_back({"val_spiral_" + std::to_string(i), "R1_spiral_dense", SynthRegime::SpiralDense, base_seed + k++ * 9973ULL, i});
    for (int i = 0; i < 4; ++i)
        s.push_back({"val_delam_" + std::to_string(i), "R2_delam_cracks", SynthRegime::DelamCracks, base_seed + k++ * 9973ULL, i});
    for (int i = 0; i < 3; ++i)
        s.push_back({"val_masked_" + std::to_string(i), "R3_masked_boundary", SynthRegime::MaskedBoundary, base_seed + k++ * 9973ULL, i});
    for (int i = 0; i < 3; ++i)
        s.push_back({"val_tilted_" + std::to_string(i), "R4_tilted_curved", SynthRegime::TiltedCurved, base_seed + k++ * 9973ULL, i});
    for (int i = 0; i < 2; ++i)
        s.push_back({"val_downL1_" + std::to_string(i), "R5_downsampled_L1", SynthRegime::DownsampledL1, base_seed + k++ * 9973ULL, i});
    s.push_back({"val_edge_smoothmask", "R6_adversarial_edge", SynthRegime::AdversarialEdge, base_seed + k++ * 9973ULL, 0});
    s.push_back({"val_edge_whitenoise", "R6_adversarial_edge", SynthRegime::AdversarialEdge, base_seed + k++ * 9973ULL, 1});
    return s;
}

inline std::vector<SynthChunkSpec> make_heldout_corpus(uint64_t base_seed = 20261299ULL) {
    std::vector<SynthChunkSpec> s;
    uint64_t k = 1;
    for (int i = 0; i < 3; ++i)
        s.push_back({"test_spiral_" + std::to_string(i), "R1_spiral_dense", SynthRegime::SpiralDense, base_seed + k++ * 10007ULL, i});
    for (int i = 0; i < 3; ++i)
        s.push_back({"test_delam_" + std::to_string(i), "R2_delam_cracks", SynthRegime::DelamCracks, base_seed + k++ * 10007ULL, i});
    for (int i = 0; i < 2; ++i)
        s.push_back({"test_masked_" + std::to_string(i), "R3_masked_boundary", SynthRegime::MaskedBoundary, base_seed + k++ * 10007ULL, i});
    for (int i = 0; i < 2; ++i)
        s.push_back({"test_tilted_" + std::to_string(i), "R4_tilted_curved", SynthRegime::TiltedCurved, base_seed + k++ * 10007ULL, i});
    for (int i = 0; i < 2; ++i)
        s.push_back({"test_downL1_" + std::to_string(i), "R5_downsampled_L1", SynthRegime::DownsampledL1, base_seed + k++ * 10007ULL, i});
    return s;
}

} // namespace sc
