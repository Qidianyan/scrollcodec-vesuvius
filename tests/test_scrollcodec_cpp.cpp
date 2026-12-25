/*
 * ScrollCodec (SC3D v2.1.0) — C++20 C ABI, Random-Access, Batch Prefetch,
 * Wire v1/v2 Compatibility, Thread-Safety & Adversarial Fuzz Suite (ASan / UBSan Clean)
 */

#include "scrollcodec_c.h"
#include "scrollcodec/metrics.hpp"
#include "scrollcodec/scrollcodec.hpp"
#include "scrollcodec/synth_ct.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond  \
                      << "\n";                                                   \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static std::vector<uint8_t> make_forged_frame(uint8_t version, uint8_t mode, const std::vector<uint8_t> &payload) {
    std::vector<uint8_t> f;
    f.reserve(12 + payload.size());
    f.push_back('S');
    f.push_back('C');
    f.push_back('3');
    f.push_back('D');
    f.push_back(version);
    f.push_back(mode);
    sc::put_u16(f, static_cast<uint16_t>(sc::kChunkDim));
    sc::put_u32(f, sc::fnv1a_32(payload.data(), payload.size()));
    f.insert(f.end(), payload.begin(), payload.end());
    return f;
}

static void test_version_and_bounds() {
    CHECK(std::strcmp(scrollcodec_version(), "2.1.0") == 0);
    CHECK(scrollcodec_version_number() == ((2u << 16) | (1u << 8) | 0u));
    CHECK(scrollcodec_max_encoded_size() == SCROLLCODEC_MAX_ENCODED_SIZE);
    CHECK(std::strlen(scrollcodec_strerror(SCROLLCODEC_OK)) > 0);
    CHECK(std::strlen(scrollcodec_strerror(SCROLLCODEC_ERR_CHECKSUM_MISMATCH)) > 0);

    std::vector<uint8_t> raw(SCROLLCODEC_CHUNK_VOXELS, 42);
    std::vector<uint8_t> out(scrollcodec_max_encoded_size());
    size_t out_len = 0;

    // Strict argument validation (including legacy sc_encode_chunk rejecting bad mode even when q==0)
    CHECK(scrollcodec_encode_128(nullptr, SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSLESS, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_NULL_ARG);
    CHECK(scrollcodec_encode_128(raw.data(), 100, SCROLLCODEC_MODE_LOSSLESS, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_SIZE);
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, 99, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_MODE);
    CHECK(sc_encode_chunk(raw.data(), 99, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_MODE);
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSY_LBT32, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_Q);
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSY_LBT32, std::numeric_limits<float>::quiet_NaN(), out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_Q);
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSY_LBT32, 300.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_ERR_INVALID_Q);

    // Query required buffer size when dst_cap is too small
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSLESS, 0.0f, out.data(), 4, &out_len) == SCROLLCODEC_ERR_BUFFER_TOO_SMALL);
    CHECK(out_len > 4 && out_len <= 20);

    // Valid encode + inspect + decode (v2.1 writes wire version 2 for Lossless/DCT32/LBT32)
    CHECK(scrollcodec_encode_128(raw.data(), SCROLLCODEC_CHUNK_VOXELS, SCROLLCODEC_MODE_LOSSLESS, 0.0f, out.data(), out.size(), &out_len) == SCROLLCODEC_OK);
    scrollcodec_frame_info_t info{};
    CHECK(scrollcodec_inspect_frame(out.data(), out_len, 1, &info) == SCROLLCODEC_OK);
    CHECK(info.version == 2);
    CHECK(info.mode == SCROLLCODEC_MODE_LOSSLESS);
    CHECK(info.chunk_dim == 128);
    CHECK(info.payload_bytes == out_len - SCROLLCODEC_FRAME_HEADER_BYTES);

    std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS, 0);
    CHECK(scrollcodec_decode_128(out.data(), out_len, dec.data(), 1024) == SCROLLCODEC_ERR_BUFFER_TOO_SMALL);
    CHECK(scrollcodec_decode_128(out.data(), out_len, dec.data(), dec.size()) == SCROLLCODEC_OK);
    CHECK(dec == raw);
}

static void test_all_modes_roundtrip_and_zero_error_lossless() {
    auto specs = sc::make_heldout_corpus();
    CHECK(specs.size() >= 4);
    std::vector<uint8_t> buf(scrollcodec_max_encoded_size());
    std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS);

    for (size_t i = 0; i < 3; ++i) {
        auto vol = sc::generate_synth_chunk(specs[i]);
        // Lossless exact 0-error check
        size_t len = 0;
        CHECK(scrollcodec_encode_128(vol.data(), vol.size(), SCROLLCODEC_MODE_LOSSLESS, 0.0f, buf.data(), buf.size(), &len) == SCROLLCODEC_OK);
        CHECK(scrollcodec_decode_128(buf.data(), len, dec.data(), dec.size()) == SCROLLCODEC_OK);
        CHECK(dec == vol);

        // Lossy LBT32 & DCT32 quality check
        for (uint8_t m : {static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_LBT32),
                          static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_DCT32)}) {
            size_t llen = 0;
            CHECK(scrollcodec_encode_128(vol.data(), vol.size(), m, 8.0f, buf.data(), buf.size(), &llen) == SCROLLCODEC_OK);
            CHECK(llen < SCROLLCODEC_CHUNK_VOXELS / 20u);
            CHECK(scrollcodec_decode_128(buf.data(), llen, dec.data(), dec.size()) == SCROLLCODEC_OK);
            auto qm = sc::compute_metrics(vol.data(), dec.data());
            CHECK(qm.psnr_db >= 34.0);
            CHECK(qm.ssim_3d >= 0.96);
        }
    }
}

static void test_thread_safety_zero_global_mutable_state() {
    // 2-thread concurrent encode/decode test (respects strict <=2 concurrency cap)
    auto specs = sc::make_heldout_corpus();
    auto v0 = sc::generate_synth_chunk(specs[0]);
    auto v1 = sc::generate_synth_chunk(specs[1]);

    // Pre-compute single-threaded golden frames
    std::vector<uint8_t> gold0(scrollcodec_max_encoded_size()), gold1(scrollcodec_max_encoded_size());
    size_t g0_len = 0, g1_len = 0;
    CHECK(scrollcodec_encode_128(v0.data(), v0.size(), SCROLLCODEC_MODE_LOSSY_LBT32, 8.0f, gold0.data(), gold0.size(), &g0_len) == SCROLLCODEC_OK);
    CHECK(scrollcodec_encode_128(v1.data(), v1.size(), SCROLLCODEC_MODE_LOSSLESS, 0.0f, gold1.data(), gold1.size(), &g1_len) == SCROLLCODEC_OK);
    gold0.resize(g0_len);
    gold1.resize(g1_len);

    std::vector<uint8_t> gold0_dec(SCROLLCODEC_CHUNK_VOXELS);
    CHECK(scrollcodec_decode_128(gold0.data(), gold0.size(), gold0_dec.data(), gold0_dec.size()) == SCROLLCODEC_OK);

    bool ok0 = true, ok1 = true;
    std::thread t0([&]() {
        std::vector<uint8_t> tmp(scrollcodec_max_encoded_size());
        std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS);
        for (int r = 0; r < 3; ++r) {
            size_t len = 0;
            if (scrollcodec_encode_128(v0.data(), v0.size(), SCROLLCODEC_MODE_LOSSY_LBT32, 8.0f, tmp.data(), tmp.size(), &len) != SCROLLCODEC_OK ||
                len != gold0.size() || std::memcmp(tmp.data(), gold0.data(), len) != 0) {
                ok0 = false;
                return;
            }
            if (scrollcodec_decode_128(tmp.data(), len, dec.data(), dec.size()) != SCROLLCODEC_OK ||
                dec != gold0_dec) {
                ok0 = false;
                return;
            }
        }
    });
    std::thread t1([&]() {
        std::vector<uint8_t> tmp(scrollcodec_max_encoded_size());
        std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS);
        for (int r = 0; r < 2; ++r) {
            size_t len = 0;
            if (scrollcodec_encode_128(v1.data(), v1.size(), SCROLLCODEC_MODE_LOSSLESS, 0.0f, tmp.data(), tmp.size(), &len) != SCROLLCODEC_OK ||
                len != gold1.size() || std::memcmp(tmp.data(), gold1.data(), len) != 0) {
                ok1 = false;
                return;
            }
            if (scrollcodec_decode_128(tmp.data(), len, dec.data(), dec.size()) != SCROLLCODEC_OK ||
                dec != v1) {
                ok1 = false;
                return;
            }
        }
    });
    t0.join();
    t1.join();
    CHECK(ok0 && ok1);
}

static void test_v1_wire_backwards_compatibility() {
    auto specs = sc::make_heldout_corpus();
    auto vol = sc::generate_synth_chunk(specs[0]);
    std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS);

    // 1. SC3D v1 Lossless payload -> must inspect as version==1 and decode bit-exact
    std::vector<uint8_t> p_ll;
    CHECK(sc::lossless_encode_payload(vol.data(), p_ll));
    auto f_ll = make_forged_frame(1, SCROLLCODEC_MODE_LOSSLESS, p_ll);
    scrollcodec_frame_info_t info{};
    CHECK(scrollcodec_inspect_frame(f_ll.data(), f_ll.size(), 1, &info) == SCROLLCODEC_OK);
    CHECK(info.version == 1 && info.mode == SCROLLCODEC_MODE_LOSSLESS);
    CHECK(scrollcodec_decode_128(f_ll.data(), f_ll.size(), dec.data(), dec.size()) == SCROLLCODEC_OK);
    CHECK(dec == vol);

    // 2. SC3D v1 DCT32 and LBT32 payloads -> must inspect as version==1 and decode cleanly
    for (bool lbt : {false, true}) {
        std::vector<uint8_t> p_ly;
        CHECK(sc::lossy_dct32_encode_payload(vol.data(), 8.0f, lbt, p_ly));
        uint8_t mode = lbt ? SCROLLCODEC_MODE_LOSSY_LBT32 : SCROLLCODEC_MODE_LOSSY_DCT32;
        auto f_ly = make_forged_frame(1, mode, p_ly);
        CHECK(scrollcodec_inspect_frame(f_ly.data(), f_ly.size(), 1, &info) == SCROLLCODEC_OK);
        CHECK(info.version == 1 && info.mode == mode);
        CHECK(scrollcodec_decode_128(f_ly.data(), f_ly.size(), dec.data(), dec.size()) == SCROLLCODEC_OK);
        auto qm = sc::compute_metrics(vol.data(), dec.data());
        CHECK(qm.psnr_db >= 35.0 && qm.ssim_3d >= 0.96);
    }
}

static void test_batch_prefetch_api() {
    auto specs = sc::make_heldout_corpus();
    constexpr size_t kN = 4;
    std::vector<std::vector<uint8_t>> raw(kN), comp(kN), dec(kN);
    std::vector<const uint8_t *> raw_ptrs(kN), frame_ptrs(kN);
    std::vector<uint8_t *> comp_ptrs(kN), dec_ptrs(kN);
    std::vector<size_t> comp_caps(kN, scrollcodec_max_encoded_size()), comp_lens(kN, 0);
    std::vector<int> statuses(kN, -999);

    for (size_t i = 0; i < kN; ++i) {
        raw[i] = sc::generate_synth_chunk(specs[i]);
        comp[i].resize(comp_caps[i]);
        dec[i].resize(SCROLLCODEC_CHUNK_VOXELS);
        raw_ptrs[i] = raw[i].data();
        comp_ptrs[i] = comp[i].data();
        dec_ptrs[i] = dec[i].data();
    }

    // Empty batch & null-arg safety
    CHECK(scrollcodec_decode_batch_128(nullptr, nullptr, nullptr, 0, 2, nullptr) == SCROLLCODEC_OK);
    CHECK(scrollcodec_decode_batch_128(nullptr, comp_lens.data(), dec_ptrs.data(), 1, 2, nullptr) == SCROLLCODEC_ERR_NULL_ARG);
    CHECK(scrollcodec_encode_batch_128(nullptr, SCROLLCODEC_MODE_LOSSY_LBT32, 8.0f, comp_ptrs.data(), comp_caps.data(), comp_lens.data(), 1, 2, nullptr) == SCROLLCODEC_ERR_NULL_ARG);

    // Parallel batch encode (LBT32 q=8, 2 threads) + parallel batch decode (1 & 4 threads)
    CHECK(scrollcodec_encode_batch_128(raw_ptrs.data(), SCROLLCODEC_MODE_LOSSY_LBT32, 8.0f,
                                       comp_ptrs.data(), comp_caps.data(), comp_lens.data(),
                                       kN, 2, statuses.data()) == SCROLLCODEC_OK);
    for (size_t i = 0; i < kN; ++i) {
        CHECK(statuses[i] == SCROLLCODEC_OK && comp_lens[i] > 12);
        frame_ptrs[i] = comp[i].data();
    }
    for (uint32_t nt : {0u, 1u, 4u}) {
        CHECK(scrollcodec_decode_batch_128(frame_ptrs.data(), comp_lens.data(), dec_ptrs.data(),
                                           kN, nt, statuses.data()) == SCROLLCODEC_OK);
        for (size_t i = 0; i < kN; ++i) {
            CHECK(statuses[i] == SCROLLCODEC_OK);
            auto qm = sc::compute_metrics(raw[i].data(), dec[i].data());
            CHECK(qm.psnr_db >= 34.0);
        }
    }

    // Bit-exact batch encode + decode for Lossless
    CHECK(scrollcodec_encode_batch_128(raw_ptrs.data(), SCROLLCODEC_MODE_LOSSLESS, 0.0f,
                                       comp_ptrs.data(), comp_caps.data(), comp_lens.data(),
                                       kN, 2, statuses.data()) == SCROLLCODEC_OK);
    CHECK(scrollcodec_decode_batch_128(frame_ptrs.data(), comp_lens.data(), dec_ptrs.data(),
                                       kN, 2, statuses.data()) == SCROLLCODEC_OK);
    for (size_t i = 0; i < kN; ++i) CHECK(dec[i] == raw[i]);

    // Partial failure reporting: corrupt chunk #2 -> batch returns CHECKSUM_MISMATCH, others OK
    comp[2][comp_lens[2] / 2] ^= 0x55u;
    int rc = scrollcodec_decode_batch_128(frame_ptrs.data(), comp_lens.data(), dec_ptrs.data(),
                                          kN, 2, statuses.data());
    CHECK(rc == SCROLLCODEC_ERR_CHECKSUM_MISMATCH);
    CHECK(statuses[0] == SCROLLCODEC_OK && statuses[1] == SCROLLCODEC_OK &&
          statuses[2] == SCROLLCODEC_ERR_CHECKSUM_MISMATCH && statuses[3] == SCROLLCODEC_OK);
}

static void test_adversarial_corrupt_and_forged_checksum_fuzz() {
    auto specs = sc::make_heldout_corpus();
    auto v0 = sc::generate_synth_chunk(specs[0]);
    std::vector<uint8_t> dst(SCROLLCODEC_CHUNK_VOXELS);

    std::vector<std::vector<uint8_t>> valid_frames;
    for (uint8_t m : {static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSLESS),
                      static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_LBT32),
                      static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_DCT32),
                      static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_W97),
                      static_cast<uint8_t>(SCROLLCODEC_MODE_LOSSY_ADCT16)}) {
        std::vector<uint8_t> f(scrollcodec_max_encoded_size());
        size_t len = 0;
        float q = (m == SCROLLCODEC_MODE_LOSSLESS) ? 0.0f : 8.0f;
        CHECK(scrollcodec_encode_128(v0.data(), v0.size(), m, q, f.data(), f.size(), &len) == SCROLLCODEC_OK);
        f.resize(len);
        valid_frames.push_back(std::move(f));
    }

    // 1. Header errors, truncations, bitflips (must return explicit negative status, never crash)
    CHECK(scrollcodec_decode_128(nullptr, 100, dst.data(), dst.size()) == SCROLLCODEC_ERR_NULL_ARG);
    uint8_t empty_buf[1] = {0};
    CHECK(scrollcodec_decode_128(empty_buf, 0, dst.data(), dst.size()) == SCROLLCODEC_ERR_INVALID_HEADER);

    for (const auto &vf : valid_frames) {
        // Bad magic
        auto bad_magic = vf;
        bad_magic[0] = 'X';
        CHECK(scrollcodec_decode_128(bad_magic.data(), bad_magic.size(), dst.data(), dst.size()) == SCROLLCODEC_ERR_INVALID_HEADER);

        // Bad version
        auto bad_ver = vf;
        bad_ver[4] = 9;
        CHECK(scrollcodec_decode_128(bad_ver.data(), bad_ver.size(), dst.data(), dst.size()) == SCROLLCODEC_ERR_UNSUPPORTED_VERSION);

        // Bad mode
        auto bad_mode = vf;
        bad_mode[5] = 77;
        CHECK(scrollcodec_decode_128(bad_mode.data(), bad_mode.size(), dst.data(), dst.size()) == SCROLLCODEC_ERR_INVALID_MODE);

        // Bitflip in payload -> checksum mismatch
        auto flip = vf;
        flip[12 + (flip.size() - 12) / 2] ^= 0x80u;
        CHECK(scrollcodec_decode_128(flip.data(), flip.size(), dst.data(), dst.size()) == SCROLLCODEC_ERR_CHECKSUM_MISMATCH);

        // Prefix truncations across lengths
        for (size_t cut : {size_t(1), size_t(11), size_t(12), size_t(13), size_t(32), vf.size() / 2, vf.size() - 1}) {
            if (cut < vf.size()) {
                int rc = scrollcodec_decode_128(vf.data(), cut, dst.data(), dst.size());
                CHECK(rc < 0);
            }
        }
    }

    // 2. Adversarial FORGED-CHECKSUM fuzzing (bypasses FNV-1a to stress-test internal parsers & rANS!)
    std::mt19937_64 rng(0x5C3DF022ULL);

    // 2a. Explicit OOM / integer-overflow header attacks across BOTH wire v1 and v2 (modes 0..4)
    for (uint8_t ver : {uint8_t(1), uint8_t(2)}) {
        for (uint8_t m = 0; m <= 4; ++m) {
            std::vector<uint8_t> attack_ff(64, 0xFF);
            attack_ff[0] = 0x00;
            auto f1 = make_forged_frame(ver, m, attack_ff);
            CHECK(scrollcodec_decode_128(f1.data(), f1.size(), dst.data(), dst.size()) < 0);

            std::vector<uint8_t> attack_zero(256, 0x00);
            auto f2 = make_forged_frame(ver, m, attack_zero);
            CHECK(scrollcodec_decode_128(f2.data(), f2.size(), dst.data(), dst.size()) < 0);
        }
    }

    // Also include SC3D v1 valid frames in the fuzz seed corpus so BOTH v1 and v2 parsers are fuzzed!
    {
        std::vector<uint8_t> p1;
        CHECK(sc::lossless_encode_payload(v0.data(), p1));
        valid_frames.push_back(make_forged_frame(1, SCROLLCODEC_MODE_LOSSLESS, p1));
        CHECK(sc::lossy_dct32_encode_payload(v0.data(), 8.0f, true, p1));
        valid_frames.push_back(make_forged_frame(1, SCROLLCODEC_MODE_LOSSY_LBT32, p1));
    }

    // 2b. Mutated payloads with RE-FORGED valid FNV-1a checksums (600 mutations across v1 & v2, all 5 modes)
    for (size_t iter = 0; iter < 600; ++iter) {
        const auto &base = valid_frames[iter % valid_frames.size()];
        std::vector<uint8_t> payload(base.begin() + 12, base.end());
        uint8_t ver = base[4];
        uint8_t mode = base[5];

        uint64_t strategy = rng() % 6;
        if (strategy == 0 && payload.size() > 8) {
            // Truncate payload at random cut
            size_t cut = static_cast<size_t>(rng() % payload.size());
            payload.resize(cut);
        } else if (strategy == 1 && !payload.empty()) {
            // Mutate 1..8 random bytes inside payload (tables, lengths, rANS stream)
            size_t flips = 1 + static_cast<size_t>(rng() % 8);
            for (size_t k = 0; k < flips; ++k) {
                payload[static_cast<size_t>(rng() % payload.size())] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        } else if (strategy == 2 && payload.size() > 32) {
            // Corrupt rANS tail (zero out last 32 bytes -> tests rANS state==0 / over-read safety)
            for (size_t k = payload.size() - 32; k < payload.size(); ++k) payload[k] = 0;
        } else if (strategy == 3) {
            // Pure random garbage with valid header + checksum
            size_t len = static_cast<size_t>(rng() % 512);
            payload.resize(len);
            for (auto &b : payload) b = static_cast<uint8_t>(rng() & 0xFFu);
        } else if (strategy == 4 && payload.size() > 16) {
            // Corrupt first 16 bytes (flags, q_fixed, sizes, thresholds)
            size_t pos = static_cast<size_t>(rng() % 16);
            payload[pos] ^= static_cast<uint8_t>(1u << (rng() & 7u));
        } else if (payload.size() > 64) {
            // Splice random 0xFF burst into middle of stream (tests table/offset bounds)
            size_t pos = static_cast<size_t>(rng() % (payload.size() - 16));
            for (size_t k = 0; k < 16; ++k) payload[pos + k] = 0xFFu;
        }

        auto forged = make_forged_frame(ver, mode, payload);
        // Must NEVER crash, leak, trigger ASan/UBSan, or hang!
        int rc = scrollcodec_decode_128(forged.data(), forged.size(), dst.data(), dst.size());
        (void)rc;
    }
}

static void test_worst_case_bernoulli_and_med3d_overflow_safety() {
    // 1. Worst-case incompressible Bernoulli {0, 255} noise at q=0.5f across ALL 5 modes
    //    MUST strictly stay <= scrollcodec_max_encoded_size() and decode cleanly!
    std::mt19937_64 rng(0xB3A00111ULL);
    std::vector<uint8_t> bern(SCROLLCODEC_CHUNK_VOXELS);
    for (auto &v : bern) v = (rng() & 1u) ? 255u : 0u;

    std::vector<uint8_t> out(scrollcodec_max_encoded_size());
    std::vector<uint8_t> dec(SCROLLCODEC_CHUNK_VOXELS);
    for (uint8_t m = 0; m <= 4; ++m) {
        size_t len = 0;
        float q = (m == SCROLLCODEC_MODE_LOSSLESS) ? 0.0f : 0.5f;
        int rc = scrollcodec_encode_128(bern.data(), bern.size(), m, q, out.data(), out.size(), &len);
        CHECK(rc == SCROLLCODEC_OK);
        CHECK(len <= scrollcodec_max_encoded_size());
        CHECK(scrollcodec_decode_128(out.data(), len, dec.data(), dec.size()) == SCROLLCODEC_OK);
        if (m == SCROLLCODEC_MODE_LOSSLESS) CHECK(dec == bern);
    }

    // 2. Verify med3d_pred & med2d_pred never trigger signed int32 overflow UB under extreme inputs
    const int32_t hi = std::numeric_limits<int32_t>::max() - 10;
    const int32_t lo = std::numeric_limits<int32_t>::min() + 10;
    CHECK(sc::med3d_pred(hi, hi, hi, lo, lo, lo, hi) == hi);
    CHECK(sc::med3d_pred(lo, lo, lo, hi, hi, hi, lo) == lo);
    CHECK(sc::med2d_pred(hi, hi, lo) == hi);
    CHECK(sc::med2d_pred(lo, lo, hi) == lo);
}

int main() {
    test_version_and_bounds();
    std::cout << "[PASS] test_version_and_bounds\n";
    test_all_modes_roundtrip_and_zero_error_lossless();
    std::cout << "[PASS] test_all_modes_roundtrip_and_zero_error_lossless\n";
    test_thread_safety_zero_global_mutable_state();
    std::cout << "[PASS] test_thread_safety_zero_global_mutable_state\n";
    test_v1_wire_backwards_compatibility();
    std::cout << "[PASS] test_v1_wire_backwards_compatibility\n";
    test_batch_prefetch_api();
    std::cout << "[PASS] test_batch_prefetch_api\n";
    test_worst_case_bernoulli_and_med3d_overflow_safety();
    std::cout << "[PASS] test_worst_case_bernoulli_and_med3d_overflow_safety\n";
    test_adversarial_corrupt_and_forged_checksum_fuzz();
    std::cout << "[PASS] test_adversarial_corrupt_and_forged_checksum_fuzz (600 forged-CRC + OOM/truncation vectors across v1 & v2)\n";
    std::cout << "ALL C++ SCROLLCODEC V2.1 TESTS PASSED!\n";
    return 0;
}
