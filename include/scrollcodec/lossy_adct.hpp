#pragma once

#include "rans.hpp"
#include "types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sc {

// ============================================================================
// Competing Lossy Lens B (SC3D-ADCT16):
// Orientation-Adaptive 16^3 3D Orthonormal DCT-II + 3D Lorenzo DC Prediction
// + Per-Block Dominant-Axis Scan (4 scan tables: Iso, X-normal, Y-normal, Z-normal)
// + 4-way Interleaved Multi-Context rANS
// Built specifically for honest V3R1T4S multi-lens ablation against Lens A (W97)
// and official MIT volcomp.h q=8!
// ============================================================================

struct Dct16Tables {
    float C[16][16];
    std::array<std::array<uint16_t, 4096>, 4> scans; // 0=Iso, 1=X-norm, 2=Y-norm, 3=Z-norm
    float ac_step_mul[4096];

    Dct16Tables() {
        constexpr double pi = 3.14159265358979323846;
        for (int k = 0; k < 16; ++k) {
            double alpha = (k == 0) ? std::sqrt(1.0 / 16.0) : std::sqrt(2.0 / 16.0);
            for (int n = 0; n < 16; ++n) {
                C[k][n] = static_cast<float>(alpha * std::cos(pi * (2.0 * n + 1.0) * k / 32.0));
            }
        }
        // Build 4 orientation-weighted scan orders (0=Iso, 1=X-dominant, 2=Y-dominant, 3=Z-dominant)
        for (int mode = 0; mode < 4; ++mode) {
            float wz = 1.0f, wy = 1.0f, wx = 1.0f;
            if (mode == 1) { wx = 0.55f; wy = 1.25f; wz = 1.25f; }
            if (mode == 2) { wx = 1.25f; wy = 0.55f; wz = 1.25f; }
            if (mode == 3) { wx = 1.25f; wy = 1.25f; wz = 0.55f; }
            std::vector<std::pair<float, uint16_t>> items;
            items.reserve(4096);
            for (int u = 0; u < 16; ++u) {
                for (int v = 0; v < 16; ++v) {
                    for (int w = 0; w < 16; ++w) {
                        uint16_t id = static_cast<uint16_t>(u * 256 + v * 16 + w);
                        float key = wz * u + wy * v + wx * w + 0.001f * (u * u + v * v + w * w);
                        items.push_back({key, id});
                    }
                }
            }
            std::sort(items.begin(), items.end());
            for (int i = 0; i < 4096; ++i) scans[mode][i] = items[i].second;
        }
        for (int u = 0; u < 16; ++u) {
            for (int v = 0; v < 16; ++v) {
                for (int w = 0; w < 16; ++w) {
                    int id = u * 256 + v * 16 + w;
                    ac_step_mul[id] = std::pow(1.0f + static_cast<float>(u + v + w), 0.65f);
                }
            }
        }
    }
};

inline const Dct16Tables &dct16_tables() {
    static const Dct16Tables t;
    return t;
}

inline void dct16_fwd_3d(float blk[4096]) {
    const auto &T = dct16_tables();
    float tmp[4096];
    // X
    for (int z = 0; z < 16; ++z) {
        for (int y = 0; y < 16; ++y) {
            const float *in = blk + (z * 16 + y) * 16;
            float *out = tmp + (z * 16 + y) * 16;
            for (int k = 0; k < 16; ++k) {
                float s = 0.0f;
                for (int n = 0; n < 16; ++n) s += T.C[k][n] * in[n];
                out[k] = s;
            }
        }
    }
    // Y
    for (int z = 0; z < 16; ++z) {
        for (int x = 0; x < 16; ++x) {
            for (int k = 0; k < 16; ++k) {
                float s = 0.0f;
                for (int n = 0; n < 16; ++n) s += T.C[k][n] * tmp[(z * 16 + n) * 16 + x];
                blk[(z * 16 + k) * 16 + x] = s;
            }
        }
    }
    // Z
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            for (int k = 0; k < 16; ++k) {
                float s = 0.0f;
                for (int n = 0; n < 16; ++n) s += T.C[k][n] * blk[(n * 16 + y) * 16 + x];
                tmp[(k * 16 + y) * 16 + x] = s;
            }
        }
    }
    std::memcpy(blk, tmp, sizeof(tmp));
}

inline void dct16_inv_3d(float blk[4096]) {
    const auto &T = dct16_tables();
    float tmp[4096];
    // Z inverse (C^T)
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            for (int n = 0; n < 16; ++n) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) s += T.C[k][n] * blk[(k * 16 + y) * 16 + x];
                tmp[(n * 16 + y) * 16 + x] = s;
            }
        }
    }
    // Y inverse
    for (int z = 0; z < 16; ++z) {
        for (int x = 0; x < 16; ++x) {
            for (int n = 0; n < 16; ++n) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) s += T.C[k][n] * tmp[(z * 16 + k) * 16 + x];
                blk[(z * 16 + n) * 16 + x] = s;
            }
        }
    }
    // X inverse
    for (int z = 0; z < 16; ++z) {
        for (int y = 0; y < 16; ++y) {
            const float *in = blk + (z * 16 + y) * 16;
            float *out = tmp + (z * 16 + y) * 16;
            for (int n = 0; n < 16; ++n) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) s += T.C[k][n] * in[k];
                out[n] = s;
            }
        }
    }
    std::memcpy(blk, tmp, sizeof(tmp));
}

inline bool lossy_adct_encode_payload(const uint8_t *src, float q, std::vector<uint8_t> &out) {
    out.clear();
    const auto &T = dct16_tables();
    uint16_t q_fixed = static_cast<uint16_t>(std::round(q * 256.0f));
    float q_eff = static_cast<float>(q_fixed) / 256.0f;
    float dc_step = std::max(0.25f, q_eff * 0.125f);

    std::vector<uint8_t> tok_syms, tok_ctxs;
    tok_syms.reserve(131072);
    tok_ctxs.reserve(131072);
    BitWriter raw_bits;
    constexpr int kModels = 10;
    std::array<std::array<uint32_t, 32>, kModels> hist{};
    auto push = [&](uint8_t s, uint8_t c) { tok_syms.push_back(s); tok_ctxs.push_back(c); ++hist[c][s]; };

    int32_t dc_grid[8][8][8]{};
    uint8_t blk_orient[512]{};
    std::vector<std::vector<std::pair<uint16_t, int32_t>>> blk_ac(512);
    float blk[4096];

    for (int bz = 0; bz < 8; ++bz) {
        for (int by = 0; by < 8; ++by) {
            for (int bx = 0; bx < 8; ++bx) {
                int bi = (bz * 8 + by) * 8 + bx;
                for (int dz = 0; dz < 16; ++dz) {
                    for (int dy = 0; dy < 16; ++dy) {
                        const uint8_t *r = src + vidx(bz * 16 + dz, by * 16 + dy, bx * 16);
                        for (int dx = 0; dx < 16; ++dx) blk[(dz * 16 + dy) * 16 + dx] = float(r[dx]) - 128.0f;
                    }
                }
                dct16_fwd_3d(blk);
                dc_grid[bz][by][bx] = static_cast<int32_t>(std::round(blk[0] / dc_step));

                // Quantize AC & measure directional AC energy to pick scan orientation
                int32_t qblk[4096]{};
                float ex = 0, ey = 0, ez = 0;
                for (int id = 1; id < 4096; ++id) {
                    float step = q_eff * T.ac_step_mul[id];
                    float a = std::abs(blk[id]) / step;
                    if (a >= 0.70f) {
                        int32_t mag = static_cast<int32_t>(a + 0.30f);
                        qblk[id] = (blk[id] < 0.0f) ? -mag : mag;
                        int u = id >> 8, v = (id >> 4) & 15, w = id & 15;
                        ex += float(w * mag); ey += float(v * mag); ez += float(u * mag);
                    }
                }
                uint8_t orient = 0;
                if (ex > 1.35f * std::max(ey, ez)) orient = 1;
                else if (ey > 1.35f * std::max(ex, ez)) orient = 2;
                else if (ez > 1.35f * std::max(ex, ey)) orient = 3;
                blk_orient[bi] = orient;

                const auto &scan = T.scans[orient];
                for (int p = 1; p < 4096; ++p) {
                    int32_t qv = qblk[scan[p]];
                    if (qv != 0) blk_ac[bi].push_back({static_cast<uint16_t>(p), qv});
                }
            }
        }
    }

    // 3D MED DC coding + oriented AC run/level coding
    for (int bz = 0; bz < 8; ++bz) {
        for (int by = 0; by < 8; ++by) {
            for (int bx = 0; bx < 8; ++bx) {
                int bi = (bz * 8 + by) * 8 + bx;
                int32_t a = bx > 0 ? dc_grid[bz][by][bx - 1] : 0;
                int32_t b = by > 0 ? dc_grid[bz][by - 1][bx] : 0;
                int32_t c = bz > 0 ? dc_grid[bz - 1][by][bx] : 0;
                int32_t ab = (bx > 0 && by > 0) ? dc_grid[bz][by - 1][bx - 1] : 0;
                int32_t ac = (bx > 0 && bz > 0) ? dc_grid[bz - 1][by][bx - 1] : 0;
                int32_t bc = (by > 0 && bz > 0) ? dc_grid[bz - 1][by - 1][bx] : 0;
                int32_t abc = (bx > 0 && by > 0 && bz > 0) ? dc_grid[bz - 1][by - 1][bx - 1] : 0;
                int32_t pred = (bz > 0 && by > 0 && bx > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
                             : (by > 0 && bx > 0) ? med2d_pred(a, b, ab)
                             : (bx > 0) ? a : (by > 0) ? b : c;
                uint8_t dt; uint32_t de; int deb;
                hybrid_split(zigzag_enc(dc_grid[bz][by][bx] - pred), dt, de, deb);
                if (dt >= 31) dt = 30;
                push(dt, 0);
                raw_bits.put(de, deb);

                int prev = 0;
                for (auto [pos, qv] : blk_ac[bi]) {
                    int run = static_cast<int>(pos) - prev - 1;
                    int rband = (prev < 32) ? 0 : (prev < 256 ? 1 : 2);
                    int mband = (pos < 32) ? 0 : (pos < 256 ? 1 : 2);
                    uint8_t rt; uint32_t re; int reb;
                    hybrid_split(static_cast<uint32_t>(run), rt, re, reb);
                    push(rt, static_cast<uint8_t>(1 + rband));
                    raw_bits.put(re, reb);

                    uint32_t am = static_cast<uint32_t>(qv < 0 ? -qv : qv) - 1u;
                    uint8_t mt; uint32_t me; int meb;
                    hybrid_split(am, mt, me, meb);
                    if (mt >= 31) mt = 30;
                    push(mt, static_cast<uint8_t>(4 + mband));
                    raw_bits.put(me, meb);
                    raw_bits.put(qv < 0 ? 1u : 0u, 1);
                    prev = pos;
                }
                int eob_band = (prev < 32) ? 0 : (prev < 256 ? 1 : 2);
                push(31, static_cast<uint8_t>(1 + eob_band));
            }
        }
    }
    raw_bits.flush();

    std::vector<RansModel> rmodels(kModels);
    for (int m = 0; m < kModels; ++m) rmodels[m].build_from_counts(hist[m].data(), 32);
    std::vector<uint8_t> rans_bytes;
    rans4_encode_stream(tok_syms.data(), tok_ctxs.data(), tok_syms.size(), rmodels, rans_bytes);

    put_u16(out, q_fixed);
    // Pack 512 2-bit orientations = 128 bytes
    for (int i = 0; i < 512; i += 4) {
        out.push_back(static_cast<uint8_t>(
            (blk_orient[i] & 3u) | ((blk_orient[i + 1] & 3u) << 2) |
            ((blk_orient[i + 2] & 3u) << 4) | ((blk_orient[i + 3] & 3u) << 6)));
    }
    for (int m = 0; m < kModels; ++m) rmodels[m].write_table(out);
    put_u32(out, static_cast<uint32_t>(rans_bytes.size()));
    put_u32(out, static_cast<uint32_t>(raw_bits.bytes.size()));
    out.insert(out.end(), rans_bytes.begin(), rans_bytes.end());
    out.insert(out.end(), raw_bits.bytes.begin(), raw_bits.bytes.end());
    return true;
}

inline bool lossy_adct_decode_payload(const uint8_t *data, size_t len, uint8_t *dst) {
    const uint8_t *p = data, *end = data + len;
    uint16_t q_fixed = 0;
    if (!get_u16(p, end, q_fixed) || q_fixed == 0 || static_cast<size_t>(end - p) < 128u) return false;
    float q_eff = static_cast<float>(q_fixed) / 256.0f;
    float dc_step = std::max(0.25f, q_eff * 0.125f);
    uint8_t blk_orient[512];
    for (int i = 0; i < 512; i += 4) {
        uint8_t b = *p++;
        blk_orient[i + 0] = b & 3u;
        blk_orient[i + 1] = (b >> 2) & 3u;
        blk_orient[i + 2] = (b >> 4) & 3u;
        blk_orient[i + 3] = (b >> 6) & 3u;
    }
    constexpr int kModels = 10;
    std::vector<RansModel> rmodels(kModels);
    for (int m = 0; m < kModels; ++m) if (!rmodels[m].read_table(p, end, 32)) return false;
    uint32_t rans_len = 0, raw_len = 0;
    if (!get_u32(p, end, rans_len) || !get_u32(p, end, raw_len)) return false;
    if (rans_len < 16u ||
        static_cast<uint64_t>(rans_len) + static_cast<uint64_t>(raw_len) != static_cast<uint64_t>(end - p)) {
        return false;
    }

    const uint8_t *rp = p;
    const uint8_t *rp_end = p + rans_len;
    uint32_t st[4];
    for (int lane = 0; lane < 4; ++lane) {
        if (!rans_init_dec_safe(rp, rp_end, st[lane])) return false;
    }
    BitReader br(p + rans_len, raw_len);
    size_t ti = 0;
    bool ok = true;
    auto next_tok = [&](uint8_t ctx) -> uint8_t {
        uint8_t sym = rans_get_safe(st[ti & 3u], rmodels[ctx], rp, rp_end, ok);
        ++ti;
        return sym;
    };

    const auto &T = dct16_tables();
    int32_t dc_grid[8][8][8]{};
    float blk[4096];

    for (int bz = 0; bz < 8; ++bz) {
        for (int by = 0; by < 8; ++by) {
            for (int bx = 0; bx < 8; ++bx) {
                int bi = (bz * 8 + by) * 8 + bx;
                int32_t a = bx > 0 ? dc_grid[bz][by][bx - 1] : 0;
                int32_t b = by > 0 ? dc_grid[bz][by - 1][bx] : 0;
                int32_t c = bz > 0 ? dc_grid[bz - 1][by][bx] : 0;
                int32_t ab = (bx > 0 && by > 0) ? dc_grid[bz][by - 1][bx - 1] : 0;
                int32_t ac = (bx > 0 && bz > 0) ? dc_grid[bz - 1][by][bx - 1] : 0;
                int32_t bc = (by > 0 && bz > 0) ? dc_grid[bz - 1][by - 1][bx] : 0;
                int32_t abc = (bx > 0 && by > 0 && bz > 0) ? dc_grid[bz - 1][by - 1][bx - 1] : 0;
                int32_t pred = (bz > 0 && by > 0 && bx > 0) ? med3d_pred(a, b, c, ab, ac, bc, abc)
                             : (by > 0 && bx > 0) ? med2d_pred(a, b, ab)
                             : (bx > 0) ? a : (by > 0) ? b : c;
                uint8_t dt = next_tok(0);
                uint32_t du = hybrid_join_safe(dt, br, ok);
                if (!ok) return false;
                int64_t dval = static_cast<int64_t>(pred) + static_cast<int64_t>(zigzag_dec(du));
                if (dval < -(1LL << 26) || dval > (1LL << 26)) return false;
                dc_grid[bz][by][bx] = static_cast<int32_t>(dval);

                std::memset(blk, 0, sizeof(blk));
                blk[0] = static_cast<float>(dc_grid[bz][by][bx]) * dc_step;

                const auto &scan = T.scans[blk_orient[bi]];
                int prev = 0;
                while (true) {
                    int band = (prev < 32) ? 0 : (prev < 256 ? 1 : 2);
                    uint8_t rt = next_tok(static_cast<uint8_t>(1 + band));
                    if (!ok) return false;
                    if (rt == 31) break;
                    uint32_t run = hybrid_join_safe(rt, br, ok);
                    if (!ok || run >= 4096u || prev + 1 + static_cast<int>(run) >= 4096) return false;
                    int pos = prev + 1 + static_cast<int>(run);
                    int mband = (pos < 32) ? 0 : (pos < 256 ? 1 : 2);
                    uint8_t mt = next_tok(static_cast<uint8_t>(4 + mband));
                    if (!ok || mt >= 31) return false;
                    uint32_t am = hybrid_join_safe(mt, br, ok) + 1u;
                    uint32_t sgn = br.get(1);
                    if (!ok || br.overflow) return false;
                    int32_t qv = sgn ? -static_cast<int32_t>(am) : static_cast<int32_t>(am);
                    uint16_t id = scan[pos];
                    blk[id] = static_cast<float>(qv) * q_eff * T.ac_step_mul[id];
                    prev = pos;
                }
                dct16_inv_3d(blk);
                for (int dz = 0; dz < 16; ++dz) {
                    for (int dy = 0; dy < 16; ++dy) {
                        uint8_t *out_r = dst + vidx(bz * 16 + dz, by * 16 + dy, bx * 16);
                        for (int dx = 0; dx < 16; ++dx) {
                            out_r[dx] = clamp_u8_f(blk[(dz * 16 + dy) * 16 + dx] + 128.0f);
                        }
                    }
                }
            }
        }
    }
    return ok && !br.overflow && rp <= rp_end;
}

} // namespace sc
