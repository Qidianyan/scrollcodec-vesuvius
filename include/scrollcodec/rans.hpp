#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sc {

// ============================================================================
// High-Speed Multi-Context 12-bit rANS (32-bit state, byte-renormalized)
// Supports arbitrary context count C and alphabet size A <= 256.
// Zero external dependencies; exact bit-perfect deterministic roundtrip.
// ============================================================================
static constexpr uint32_t kRansProbBits = 12;
static constexpr uint32_t kRansProbScale = 1u << kRansProbBits; // 4096
static constexpr uint32_t kRansL = 1u << 23;                    // lower bound for 8-bit renorm

struct RansSym {
    uint16_t start;
    uint16_t freq;
};

struct RansModel {
    uint16_t alpha = 256;
    std::array<RansSym, 256> syms{};
    std::array<uint8_t, kRansProbScale> slot2sym{}; // O(1) decode lookup!

    // Normalize raw counts -> exact sum == kRansProbScale (every nonzero count gets freq >= 1)
    void build_from_counts(const uint32_t *counts, uint16_t alphabet_size) {
        alpha = alphabet_size;
        uint64_t total = 0;
        for (uint16_t s = 0; s < alpha; ++s) {
            total += counts[s];
        }
        std::array<uint16_t, 256> freqs{};
        if (total == 0) {
            // Degenerate unused context: assign all mass to symbol 0
            freqs[0] = kRansProbScale;
        } else {
            // Initial proportional allocation (min 1 for every active symbol)
            uint32_t sum = 0;
            for (uint16_t s = 0; s < alpha; ++s) {
                if (counts[s] > 0) {
                    uint32_t f = static_cast<uint32_t>(
                        (static_cast<uint64_t>(counts[s]) * kRansProbScale) / total);
                    if (f == 0) f = 1;
                    freqs[s] = static_cast<uint16_t>(f);
                    sum += f;
                }
            }
            // Adjust sum to exact kRansProbScale prioritizing largest/smallest fractional errors
            while (sum < kRansProbScale) {
                int best_s = -1;
                double best_gain = -1.0;
                for (uint16_t s = 0; s < alpha; ++s) {
                    if (counts[s] > 0) {
                        double ideal = static_cast<double>(counts[s]) * kRansProbScale / static_cast<double>(total);
                        double gain = ideal - static_cast<double>(freqs[s]);
                        if (best_s < 0 || gain > best_gain) {
                            best_gain = gain;
                            best_s = s;
                        }
                    }
                }
                ++freqs[best_s];
                ++sum;
            }
            while (sum > kRansProbScale) {
                int best_s = -1;
                double best_excess = -1e18;
                for (uint16_t s = 0; s < alpha; ++s) {
                    if (freqs[s] > 1) {
                        double ideal = static_cast<double>(counts[s]) * kRansProbScale / static_cast<double>(total);
                        double excess = static_cast<double>(freqs[s]) - ideal;
                        if (best_s < 0 || excess > best_excess) {
                            best_excess = excess;
                            best_s = s;
                        }
                    }
                }
                --freqs[best_s];
                --sum;
            }
        }
        finalize_from_freqs(freqs.data(), alpha);
    }

    void finalize_from_freqs(const uint16_t *freqs, uint16_t alphabet_size) {
        alpha = alphabet_size;
        uint32_t cum = 0;
        for (uint16_t s = 0; s < alpha; ++s) {
            syms[s].start = static_cast<uint16_t>(cum);
            syms[s].freq = freqs[s];
            const uint32_t f = freqs[s];
            for (uint32_t j = 0; j < f && (cum + j) < kRansProbScale; ++j) {
                slot2sym[cum + j] = static_cast<uint8_t>(s);
            }
            cum += f;
        }
        for (uint16_t s = alpha; s < 256; ++s) {
            syms[s].start = 0;
            syms[s].freq = 0;
        }
    }

    // Compact table serialization: sparse (sym, freq) when <= 64 active, else dense varint
    void write_table(std::vector<uint8_t> &out) const {
        uint16_t nz = 0;
        for (uint16_t s = 0; s < alpha; ++s) if (syms[s].freq > 0) ++nz;
        if (nz == 1) {
            // Single-symbol degenerate table: 2 bytes!
            out.push_back(0xFE);
            for (uint16_t s = 0; s < alpha; ++s) {
                if (syms[s].freq > 0) { out.push_back(static_cast<uint8_t>(s)); break; }
            }
            return;
        }
        if (nz <= 80) {
            out.push_back(static_cast<uint8_t>(nz)); // 2..80 => sparse list
            for (uint16_t s = 0; s < alpha; ++s) {
                uint16_t f = syms[s].freq;
                if (f > 0) {
                    out.push_back(static_cast<uint8_t>(s));
                    // Varint 1..4096 (1 byte if <128, 2 bytes otherwise)
                    if (f < 128) {
                        out.push_back(static_cast<uint8_t>(f));
                    } else {
                        out.push_back(static_cast<uint8_t>(0x80u | (f & 0x7Fu)));
                        out.push_back(static_cast<uint8_t>(f >> 7));
                    }
                }
            }
        } else {
            out.push_back(0xFF); // dense varint table over 0..alpha-1
            for (uint16_t s = 0; s < alpha; ++s) {
                uint16_t f = syms[s].freq;
                if (f < 128) {
                    out.push_back(static_cast<uint8_t>(f));
                } else {
                    out.push_back(static_cast<uint8_t>(0x80u | (f & 0x7Fu)));
                    out.push_back(static_cast<uint8_t>(f >> 7));
                }
            }
        }
    }

    bool read_table(const uint8_t *&p, const uint8_t *end, uint16_t alphabet_size) {
        if (alphabet_size == 0 || alphabet_size > 256 || p >= end) return false;
        uint8_t tag = *p++;
        std::array<uint16_t, 256> freqs{};
        if (tag == 0xFE) {
            if (p >= end) return false;
            uint8_t s = *p++;
            if (s >= alphabet_size) return false;
            freqs[s] = kRansProbScale;
        } else if (tag == 0xFF) {
            uint32_t sum = 0;
            for (uint16_t s = 0; s < alphabet_size; ++s) {
                if (p >= end) return false;
                uint8_t b0 = *p++;
                uint16_t f = b0;
                if (b0 >= 128) {
                    if (p >= end) return false;
                    f = static_cast<uint16_t>((b0 & 0x7Fu) | (static_cast<uint16_t>(*p++) << 7));
                }
                if (f > kRansProbScale || sum + f > kRansProbScale) return false;
                freqs[s] = f;
                sum += f;
            }
            if (sum != kRansProbScale) return false;
        } else {
            if (tag == 0 || tag > alphabet_size) return false;
            uint32_t sum = 0;
            for (uint8_t i = 0; i < tag; ++i) {
                if (static_cast<size_t>(end - p) < 2u) return false;
                uint8_t s = *p++;
                if (s >= alphabet_size || freqs[s] != 0) return false;
                uint8_t b0 = *p++;
                uint16_t f = b0;
                if (b0 & 0x80u) {
                    if (p >= end) return false;
                    f = static_cast<uint16_t>((b0 & 0x7Fu) | (static_cast<uint16_t>(*p++) << 7));
                }
                if (f == 0 || f > kRansProbScale || sum + f > kRansProbScale) return false;
                freqs[s] = f;
                sum += f;
            }
            if (sum != kRansProbScale) return false;
        }
        finalize_from_freqs(freqs.data(), alphabet_size);
        return true;
    }
};

// Single-step rANS encode (emits bytes in reverse into buf)
inline void rans_put(uint32_t &state, const RansSym &s, std::vector<uint8_t> &rev_buf) noexcept {
    const uint32_t x_max = ((kRansL >> kRansProbBits) << 8) * s.freq;
    while (state >= x_max) {
        rev_buf.push_back(static_cast<uint8_t>(state & 0xFFu));
        state >>= 8;
    }
    state = ((state / s.freq) << kRansProbBits) + (state % s.freq) + s.start;
}

inline void rans_flush(uint32_t state, std::vector<uint8_t> &rev_buf) noexcept {
    rev_buf.push_back(static_cast<uint8_t>((state >> 0) & 0xFFu));
    rev_buf.push_back(static_cast<uint8_t>((state >> 8) & 0xFFu));
    rev_buf.push_back(static_cast<uint8_t>((state >> 16) & 0xFFu));
    rev_buf.push_back(static_cast<uint8_t>((state >> 24) & 0xFFu));
}

inline bool rans_init_dec_safe(const uint8_t *&p, const uint8_t *end, uint32_t &out_state) noexcept {
    if (static_cast<size_t>(end - p) < 4u) return false;
    uint32_t x = (static_cast<uint32_t>(p[0]) << 24) |
                 (static_cast<uint32_t>(p[1]) << 16) |
                 (static_cast<uint32_t>(p[2]) << 8)  |
                 static_cast<uint32_t>(p[3]);
    p += 4;
    if (x < kRansL) return false;
    out_state = x;
    return true;
}

inline uint32_t rans_init_dec(const uint8_t *&p) noexcept {
    uint32_t x = static_cast<uint32_t>(p[0]) << 24;
    x |= static_cast<uint32_t>(p[1]) << 16;
    x |= static_cast<uint32_t>(p[2]) << 8;
    x |= static_cast<uint32_t>(p[3]);
    p += 4;
    return x;
}

// Fast bounds-checked rANS decode: guaranteed zero over-read & zero infinite loop.
inline uint8_t rans_get_safe(uint32_t &state, const RansModel &m,
                             const uint8_t *&p, const uint8_t *end, bool &ok) noexcept {
    const uint32_t slot = state & (kRansProbScale - 1u);
    const uint8_t sym = m.slot2sym[slot];
    const RansSym &s = m.syms[sym];
    if (__builtin_expect(s.freq == 0, 0)) {
        ok = false;
        return 0;
    }
    state = s.freq * (state >> kRansProbBits) + (slot - s.start);
    if (state < kRansL) {
        if (__builtin_expect(p >= end, 0)) { ok = false; return 0; }
        state = (state << 8) | static_cast<uint32_t>(*p++);
        if (state < kRansL) {
            if (__builtin_expect(p >= end, 0)) { ok = false; return 0; }
            state = (state << 8) | static_cast<uint32_t>(*p++);
            if (__builtin_expect(state < kRansL, 0)) { ok = false; return 0; }
        }
    }
    return sym;
}

// Unchecked fast step when caller has verified (rp + 2 <= rp_end) and state >= kRansL.
inline uint8_t rans_get_fast2(uint32_t &state, const RansModel &m, const uint8_t *&p) noexcept {
    const uint32_t slot = state & (kRansProbScale - 1u);
    const uint8_t sym = m.slot2sym[slot];
    const RansSym &s = m.syms[sym];
    state = s.freq * (state >> kRansProbBits) + (slot - s.start);
    if (state < kRansL) {
        state = (state << 8) | static_cast<uint32_t>(*p++);
        if (state < kRansL) {
            state = (state << 8) | static_cast<uint32_t>(*p++);
        }
    }
    return sym;
}

inline uint8_t rans_get(uint32_t &state, const RansModel &m, const uint8_t *&p) noexcept {
    return rans_get_fast2(state, m, p);
}

// 4-way interleaved multi-context rANS encoder/decoder for bulk symbol streams
// (Decodes lanes 0,1,2,3 cyclically: sym[i] uses lane (i & 3), breaking loop latency!)
inline void rans4_encode_stream(const uint8_t *syms,
                                const uint8_t *ctxs,
                                size_t n,
                                const std::vector<RansModel> &models,
                                std::vector<uint8_t> &out) {
    std::vector<uint8_t> rev;
    rev.reserve(n / 2 + 64);
    uint32_t st[4] = {kRansL, kRansL, kRansL, kRansL};
    for (size_t i = n; i > 0; --i) {
        const size_t idx = i - 1;
        const int lane = static_cast<int>(idx & 3u);
        const RansSym &s = models[ctxs[idx]].syms[syms[idx]];
        rans_put(st[lane], s, rev);
    }
    // Flush lanes 3,2,1,0 so forward reader pops lanes 0,1,2,3!
    for (int lane = 3; lane >= 0; --lane) {
        rans_flush(st[lane], rev);
    }
    // Emit in forward order (reverse of rev)
    out.insert(out.end(), rev.rbegin(), rev.rend());
}

// Fast LSB-first raw bit writer/reader for sign bits and HybridUint bypass bits
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t acc = 0;
    int nbits = 0;

    inline void put(uint32_t val, int k) noexcept {
        if (k == 0) return;
        acc |= (static_cast<uint64_t>(val) & ((1ULL << k) - 1ULL)) << nbits;
        nbits += k;
        while (nbits >= 8) {
            bytes.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }
    }
    inline void flush() {
        if (nbits > 0) {
            bytes.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc = 0;
            nbits = 0;
        }
    }
};

struct BitReader {
    const uint8_t *p = nullptr;
    const uint8_t *end = nullptr;
    uint64_t acc = 0;
    int nbits = 0;
    bool overflow = false;

    BitReader(const uint8_t *ptr, size_t len) : p(ptr), end(ptr + len) {}

    inline uint32_t get(int k) noexcept {
        if (k <= 0) return 0;
        if (__builtin_expect(k > 25, 0)) {
            overflow = true;
            return 0;
        }
        while (nbits < k && p < end) {
            acc |= static_cast<uint64_t>(*p++) << nbits;
            nbits += 8;
        }
        if (__builtin_expect(nbits < k, 0)) {
            overflow = true;
            return 0;
        }
        uint32_t v = static_cast<uint32_t>(acc & ((1ULL << k) - 1ULL));
        acc >>= k;
        nbits -= k;
        return v;
    }
};

// HybridUint token encoding:
// u < 4  => token = u, 0 extra bits
// u >= 4 => k = floor(log2(u)) - 1 (wait: standard k = floor(log2(u)), msb implicit!)
//   Specifically: for u in [4..7], k=2 -> token=4 + (msb-1)? Let's keep super clean:
//   u in [0..3] => tok = u, extra_bits = 0
//   u >= 4: b = 31 - clz(u) (>= 2), tok = 2 + b (so b=2 -> tok=4, b=3 -> tok=5, ...),
//           extra_bits = b, val = u - (1 << b) (low b bits!).
//   Decode: if tok < 4 -> u = tok; else b = tok - 2, u = (1 << b) | read(b).
inline void hybrid_split(uint32_t u, uint8_t &tok, uint32_t &extra, int &ebits) noexcept {
    if (u < 4u) {
        tok = static_cast<uint8_t>(u);
        extra = 0;
        ebits = 0;
    } else {
        int b = 31 - __builtin_clz(u);
        tok = static_cast<uint8_t>(2 + b);
        extra = u - (1u << b);
        ebits = b;
    }
}

inline uint32_t hybrid_join_safe(uint8_t tok, BitReader &br, bool &ok) noexcept {
    if (tok < 4u) return tok;
    if (__builtin_expect(tok > 27u, 0)) {
        ok = false;
        return 0;
    }
    int b = static_cast<int>(tok) - 2;
    uint32_t extra = br.get(b);
    if (__builtin_expect(br.overflow, 0)) {
        ok = false;
        return 0;
    }
    return (1u << b) | extra;
}

inline uint32_t hybrid_join(uint8_t tok, BitReader &br) noexcept {
    bool ok = true;
    return hybrid_join_safe(tok, br, ok);
}

// Little-endian serialization helpers
inline void put_u16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}
inline void put_u32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 0) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}
inline void put_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}
inline bool get_u16(const uint8_t *&p, const uint8_t *end, uint16_t &v) {
    if (static_cast<size_t>(end - p) < 2u) return false;
    v = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    p += 2;
    return true;
}
inline bool get_u32(const uint8_t *&p, const uint8_t *end, uint32_t &v) {
    if (static_cast<size_t>(end - p) < 4u) return false;
    v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    p += 4;
    return true;
}
inline bool get_u64(const uint8_t *&p, const uint8_t *end, uint64_t &v) {
    if (static_cast<size_t>(end - p) < 8u) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (i * 8);
    p += 8;
    return true;
}

// ============================================================================
// ScrollCodec v2.1 Engine: Single-Load L1-Resident 16-Bit-Renorm rANS
//
// Key breakthroughs over v2.0 8-bit rANS:
// 1. Single-load packed decode LUT: decode_lut[slot] packs
//      [0..7]   sym  (8 bits)
//      [8..19]  freq (12 bits, 1..2048)
//      [20..30] bias = slot - start (11 bits, 0..2047)
//    Eliminates the dependent second memory load (slot2sym -> syms[sym])!
// 2. 16-bit word renormalization (kRans16L = 1 << 16):
//    At most ONE 16-bit refill per step (mathematically guaranteed for ProbBits <= 12),
//    enabling 100% BRANCHLESS decoding (zero branch mispredictions on ARM64/x86-64!).
// 3. Compact L1-cache footprint:
//    - ProbBits=10 (1024 slots, 4 KB/model): 19 lossy models = 76 KB (fits in L1D!)
//    - ProbBits=11 (2048 slots, 8 KB/model): 16 lossless models = 128 KB (fits in M6 L1D!)
// ============================================================================
static constexpr uint32_t kRans16L = 1u << 16; // 65536

template <uint32_t ProbBits>
struct Rans16Model {
    static_assert(ProbBits >= 8 && ProbBits <= 11, "ProbBits must be in [8, 11]");
    static constexpr uint32_t kScale = 1u << ProbBits;
    static constexpr uint32_t kMask = kScale - 1u;

    uint16_t alpha = 256;
    std::array<RansSym, 256> syms{};
    // Packed entry: sym | (freq << 8) | ((slot - start) << 20)
    alignas(64) std::array<uint32_t, kScale> decode_lut{};

    void build_from_counts(const uint32_t *counts, uint16_t alphabet_size) {
        alpha = alphabet_size;
        uint64_t total = 0;
        for (uint16_t s = 0; s < alpha; ++s) total += counts[s];
        std::array<uint16_t, 256> freqs{};
        if (total == 0) {
            freqs[0] = static_cast<uint16_t>(kScale);
        } else {
            uint32_t sum = 0;
            for (uint16_t s = 0; s < alpha; ++s) {
                if (counts[s] > 0) {
                    uint32_t f = static_cast<uint32_t>((static_cast<uint64_t>(counts[s]) * kScale) / total);
                    if (f == 0) f = 1;
                    freqs[s] = static_cast<uint16_t>(f);
                    sum += f;
                }
            }
            while (sum < kScale) {
                int best_s = -1;
                double best_gain = -1.0;
                for (uint16_t s = 0; s < alpha; ++s) {
                    if (counts[s] > 0) {
                        double ideal = static_cast<double>(counts[s]) * kScale / static_cast<double>(total);
                        double gain = ideal - static_cast<double>(freqs[s]);
                        if (best_s < 0 || gain > best_gain) {
                            best_gain = gain;
                            best_s = s;
                        }
                    }
                }
                ++freqs[best_s];
                ++sum;
            }
            while (sum > kScale) {
                int best_s = -1;
                double best_excess = -1e18;
                for (uint16_t s = 0; s < alpha; ++s) {
                    if (freqs[s] > 1) {
                        double ideal = static_cast<double>(counts[s]) * kScale / static_cast<double>(total);
                        double excess = static_cast<double>(freqs[s]) - ideal;
                        if (best_s < 0 || excess > best_excess) {
                            best_excess = excess;
                            best_s = s;
                        }
                    }
                }
                --freqs[best_s];
                --sum;
            }
        }
        finalize_from_freqs(freqs.data(), alpha);
    }

    void finalize_from_freqs(const uint16_t *freqs, uint16_t alphabet_size) {
        alpha = alphabet_size;
        uint32_t cum = 0;
        for (uint16_t s = 0; s < alpha; ++s) {
            syms[s].start = static_cast<uint16_t>(cum);
            syms[s].freq = freqs[s];
            const uint32_t f = freqs[s];
            const uint32_t base = static_cast<uint32_t>(s) | (f << 8);
            for (uint32_t j = 0; j < f && (cum + j) < kScale; ++j) {
                decode_lut[cum + j] = base | (j << 20);
            }
            cum += f;
        }
        for (uint16_t s = alpha; s < 256; ++s) {
            syms[s].start = 0;
            syms[s].freq = 0;
        }
    }

    void write_table(std::vector<uint8_t> &out) const {
        uint16_t nz = 0;
        for (uint16_t s = 0; s < alpha; ++s) if (syms[s].freq > 0) ++nz;
        if (nz == 1) {
            out.push_back(0xFE);
            for (uint16_t s = 0; s < alpha; ++s) {
                if (syms[s].freq > 0) { out.push_back(static_cast<uint8_t>(s)); break; }
            }
            return;
        }
        if (nz <= 80 && nz < alpha) {
            out.push_back(static_cast<uint8_t>(nz));
            for (uint16_t s = 0; s < alpha; ++s) {
                uint16_t f = syms[s].freq;
                if (f > 0) {
                    out.push_back(static_cast<uint8_t>(s));
                    if (f < 128) {
                        out.push_back(static_cast<uint8_t>(f));
                    } else {
                        out.push_back(static_cast<uint8_t>(0x80u | (f & 0x7Fu)));
                        out.push_back(static_cast<uint8_t>(f >> 7));
                    }
                }
            }
        } else {
            out.push_back(0xFF);
            for (uint16_t s = 0; s < alpha; ++s) {
                uint16_t f = syms[s].freq;
                if (f < 128) {
                    out.push_back(static_cast<uint8_t>(f));
                } else {
                    out.push_back(static_cast<uint8_t>(0x80u | (f & 0x7Fu)));
                    out.push_back(static_cast<uint8_t>(f >> 7));
                }
            }
        }
    }

    bool read_table(const uint8_t *&p, const uint8_t *end, uint16_t alphabet_size) {
        if (alphabet_size == 0 || alphabet_size > 256 || p >= end) return false;
        uint8_t tag = *p++;
        std::array<uint16_t, 256> freqs{};
        if (tag == 0xFE) {
            if (p >= end) return false;
            uint8_t s = *p++;
            if (s >= alphabet_size) return false;
            freqs[s] = static_cast<uint16_t>(kScale);
        } else if (tag == 0xFF) {
            uint32_t sum = 0;
            for (uint16_t s = 0; s < alphabet_size; ++s) {
                if (p >= end) return false;
                uint8_t b0 = *p++;
                uint16_t f = b0;
                if (b0 >= 128) {
                    if (p >= end) return false;
                    f = static_cast<uint16_t>((b0 & 0x7Fu) | (static_cast<uint16_t>(*p++) << 7));
                }
                if (f > kScale || sum + f > kScale) return false;
                freqs[s] = f;
                sum += f;
            }
            if (sum != kScale) return false;
        } else {
            if (tag == 0 || tag > alphabet_size) return false;
            uint32_t sum = 0;
            for (uint8_t i = 0; i < tag; ++i) {
                if (static_cast<size_t>(end - p) < 2u) return false;
                uint8_t s = *p++;
                if (s >= alphabet_size || freqs[s] != 0) return false;
                uint8_t b0 = *p++;
                uint16_t f = b0;
                if (b0 & 0x80u) {
                    if (p >= end) return false;
                    f = static_cast<uint16_t>((b0 & 0x7Fu) | (static_cast<uint16_t>(*p++) << 7));
                }
                if (f == 0 || f > kScale || sum + f > kScale) return false;
                freqs[s] = f;
                sum += f;
            }
            if (sum != kScale) return false;
        }
        finalize_from_freqs(freqs.data(), alphabet_size);
        return true;
    }
};

using Rans10Model = Rans16Model<10>;
using Rans11Model = Rans16Model<11>;

template <uint32_t ProbBits>
inline void rans16_put(uint32_t &state, const RansSym &s, std::vector<uint16_t> &rev_words) noexcept {
    const uint64_t x_max = static_cast<uint64_t>(s.freq) << (32u - ProbBits);
    if (static_cast<uint64_t>(state) >= x_max) {
        rev_words.push_back(static_cast<uint16_t>(state & 0xFFFFu));
        state >>= 16;
    }
    state = ((state / s.freq) << ProbBits) + (state % s.freq) + s.start;
}

template <uint32_t ProbBits>
inline void rans16_encode_stream(const uint8_t *syms,
                                 const uint8_t *ctxs,
                                 size_t n,
                                 const std::vector<Rans16Model<ProbBits>> &models,
                                 std::vector<uint8_t> &out) {
    std::vector<uint16_t> rev_words;
    rev_words.reserve(n / 4 + 32);
    uint32_t st[4] = {kRans16L, kRans16L, kRans16L, kRans16L};
    for (size_t i = n; i > 0; --i) {
        const size_t idx = i - 1;
        const int lane = static_cast<int>(idx & 3u);
        const RansSym &s = models[ctxs[idx]].syms[syms[idx]];
        rans16_put<ProbBits>(st[lane], s, rev_words);
    }
    // Flush lanes 3,2,1,0 (lo then hi -> forward order reads hi then lo for lanes 0,1,2,3)
    for (int lane = 3; lane >= 0; --lane) {
        rev_words.push_back(static_cast<uint16_t>(st[lane] & 0xFFFFu));
        rev_words.push_back(static_cast<uint16_t>(st[lane] >> 16));
    }
    const size_t old_sz = out.size();
    out.resize(old_sz + rev_words.size() * 2u);
    uint8_t *dst = out.data() + old_sz;
    for (size_t i = rev_words.size(); i > 0; --i) {
        uint16_t w = rev_words[i - 1];
        dst[0] = static_cast<uint8_t>(w & 0xFFu);
        dst[1] = static_cast<uint8_t>(w >> 8);
        dst += 2;
    }
}

// Single-lane 16-bit-renorm rANS encoder (used for 4 independent Z-slab streams!)
template <uint32_t ProbBits>
inline void rans16_encode_1lane(const uint8_t *syms,
                                const uint8_t *ctxs,
                                size_t n,
                                const std::vector<Rans16Model<ProbBits>> &models,
                                std::vector<uint8_t> &out) {
    std::vector<uint16_t> rev_words;
    rev_words.reserve(n / 4 + 16);
    uint32_t st = kRans16L;
    for (size_t i = n; i > 0; --i) {
        const size_t idx = i - 1;
        const RansSym &s = models[ctxs[idx]].syms[syms[idx]];
        rans16_put<ProbBits>(st, s, rev_words);
    }
    rev_words.push_back(static_cast<uint16_t>(st & 0xFFFFu));
    rev_words.push_back(static_cast<uint16_t>(st >> 16));
    const size_t old_sz = out.size();
    out.resize(old_sz + rev_words.size() * 2u);
    uint8_t *dst = out.data() + old_sz;
    for (size_t i = rev_words.size(); i > 0; --i) {
        uint16_t w = rev_words[i - 1];
        dst[0] = static_cast<uint8_t>(w & 0xFFu);
        dst[1] = static_cast<uint8_t>(w >> 8);
        dst += 2;
    }
}

// Dual-lane 16-bit-renorm rANS encoder (2 interleaved lanes per slice x 4 slices = 8-way ILP!)
template <uint32_t ProbBits>
inline void rans16_encode_2lane(const uint8_t *syms,
                                const uint8_t *ctxs,
                                size_t n,
                                const std::vector<Rans16Model<ProbBits>> &models,
                                std::vector<uint8_t> &out) {
    std::vector<uint16_t> rev_words;
    rev_words.reserve(n / 4 + 24);
    uint32_t st[2] = {kRans16L, kRans16L};
    for (size_t i = n; i > 0; --i) {
        const size_t idx = i - 1;
        const RansSym &s = models[ctxs[idx]].syms[syms[idx]];
        rans16_put<ProbBits>(st[idx & 1u], s, rev_words);
    }
    // Flush lane 1 then lane 0 so forward reader pops lane 0 then lane 1
    for (int lane = 1; lane >= 0; --lane) {
        rev_words.push_back(static_cast<uint16_t>(st[lane] & 0xFFFFu));
        rev_words.push_back(static_cast<uint16_t>(st[lane] >> 16));
    }
    const size_t old_sz = out.size();
    out.resize(old_sz + rev_words.size() * 2u);
    uint8_t *dst = out.data() + old_sz;
    for (size_t i = rev_words.size(); i > 0; --i) {
        uint16_t w = rev_words[i - 1];
        dst[0] = static_cast<uint8_t>(w & 0xFFu);
        dst[1] = static_cast<uint8_t>(w >> 8);
        dst += 2;
    }
}

inline bool rans16_init_dec_safe(const uint8_t *&p, const uint8_t *end, uint32_t &out_state) noexcept {
    if (static_cast<size_t>(end - p) < 4u) return false;
    uint16_t hi = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    uint16_t lo = static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8);
    p += 4;
    uint32_t x = (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
    if (x < kRans16L) return false;
    out_state = x;
    return true;
}

// Bounds-checked safe step for tail / untrusted buffers
template <uint32_t ProbBits>
inline uint8_t rans16_get_safe(uint32_t &state,
                               const Rans16Model<ProbBits> &m,
                               const uint8_t *&p,
                               const uint8_t *end,
                               bool &ok) noexcept {
    const uint32_t entry = m.decode_lut[state & Rans16Model<ProbBits>::kMask];
    const uint32_t freq = (entry >> 8) & 0xFFFu;
    if (__builtin_expect(freq == 0, 0)) {
        ok = false;
        return 0;
    }
    const uint32_t bias = entry >> 20;
    state = freq * (state >> ProbBits) + bias;
    if (state < kRans16L) {
        if (__builtin_expect(static_cast<size_t>(end - p) < 2u, 0)) {
            ok = false;
            return 0;
        }
        uint16_t w = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
        p += 2;
        state = (state << 16) | static_cast<uint32_t>(w);
        if (__builtin_expect(state < kRans16L, 0)) {
            ok = false;
            return 0;
        }
    }
    return static_cast<uint8_t>(entry & 0xFFu);
}

// 100% BRANCHLESS single-load fast step!
// Precondition: caller guarantees (p + 2 <= rp_end) and (state >= kRans16L).
template <uint32_t ProbBits>
inline uint8_t rans16_get_fast(uint32_t &state,
                               const Rans16Model<ProbBits> &m,
                               const uint8_t *&p) noexcept {
    const uint32_t entry = m.decode_lut[state & Rans16Model<ProbBits>::kMask];
    const uint32_t freq = (entry >> 8) & 0xFFFu;
    const uint32_t bias = entry >> 20;
    const uint32_t next = freq * (state >> ProbBits) + bias;
    const bool renorm = (next < kRans16L);
    uint16_t w = 0;
    std::memcpy(&w, p, 2); // Little-endian ARM64 / x86-64 native unaligned 16-bit load
    state = renorm ? ((next << 16) | static_cast<uint32_t>(w)) : next;
    p += renorm ? 2 : 0;
    return static_cast<uint8_t>(entry & 0xFFu);
}

// Fast 64-bit LSB-first BitReader (single 64-bit refill on fast path, safe tail fallback)
struct FastBitReader {
    const uint8_t *p = nullptr;
    const uint8_t *end = nullptr;
    uint64_t acc = 0;
    int nbits = 0;
    bool overflow = false;

    FastBitReader(const uint8_t *ptr, size_t len) : p(ptr), end(ptr + len) {}

    inline void refill_fast() noexcept {
        if (nbits <= 32 && p + 8 <= end) {
            uint64_t v = 0;
            std::memcpy(&v, p, 8);
            int consume_bytes = (63 - nbits) >> 3; // strictly in [3, 7]
            uint64_t mask = (1ULL << (consume_bytes * 8)) - 1ULL;
            acc |= (v & mask) << nbits;
            p += consume_bytes;
            nbits += consume_bytes * 8;
        } else {
            while (nbits <= 56 && p < end) {
                acc |= static_cast<uint64_t>(*p++) << nbits;
                nbits += 8;
            }
        }
    }

    inline uint32_t get(int k) noexcept {
        if (k <= 0) return 0;
        if (__builtin_expect(k > 25, 0)) {
            overflow = true;
            return 0;
        }
        if (nbits < k) refill_fast();
        if (__builtin_expect(nbits < k, 0)) {
            overflow = true;
            return 0;
        }
        uint32_t v = static_cast<uint32_t>(acc & ((1ULL << k) - 1ULL));
        acc >>= k;
        nbits -= k;
        return v;
    }

    inline uint32_t get1_fast() noexcept {
        if (__builtin_expect(nbits == 0, 0)) {
            refill_fast();
            if (__builtin_expect(nbits == 0, 0)) { overflow = true; return 0; }
        }
        uint32_t v = static_cast<uint32_t>(acc & 1ULL);
        acc >>= 1;
        --nbits;
        return v;
    }
};

inline uint32_t hybrid_join_fast(uint8_t tok, FastBitReader &br, bool &ok) noexcept {
    if (tok < 4u) return tok;
    if (__builtin_expect(tok > 27u, 0)) {
        ok = false;
        return 0;
    }
    int b = static_cast<int>(tok) - 2;
    uint32_t extra = br.get(b);
    if (__builtin_expect(br.overflow, 0)) {
        ok = false;
        return 0;
    }
    return (1u << b) | extra;
}

} // namespace sc
