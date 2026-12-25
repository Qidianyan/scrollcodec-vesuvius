// Compile & zero-copy round-trip smoke test for the VC3D C++ codec shim.
#include "utils/scrollcodec_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::cerr << "VC3D SHIM FAIL line " << __LINE__ << ": " #c "\n";  \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

int main() {
    constexpr std::size_t kVol = 128u * 128u * 128u;
    std::vector<std::byte> raw(kVol);
    for (std::size_t i = 0; i < kVol; ++i) {
        raw[i] = static_cast<std::byte>((i * 13u + (i >> 7) * 7u) & 0xFFu);
    }

    // 1. Lossless bit-exact zero-copy decode into ChunkCache-style slab
    auto ll = utils::scrollcodec_encode(raw, {utils::ScrollCodecMode::Lossless, 0.0f});
    CHECK(utils::is_scrollcodec_frame(ll));
    std::vector<std::byte> cache_slot(kVol);
    utils::scrollcodec_decode_into(ll, cache_slot);
    CHECK(cache_slot == raw);

    // 2. Lossy LBT32 q=8 decode
    auto ly = utils::scrollcodec_encode(raw, {utils::ScrollCodecMode::LBT32, 8.0f});
    CHECK(utils::is_scrollcodec_frame(ly));
    auto dec = utils::scrollcodec_decode(ly, kVol);
    CHECK(dec.size() == kVol);

    // 3. Multi-threaded batch zero-copy decode (simulating VC3D ChunkCache prefetch)
    std::vector<std::byte> batch_out0(kVol), batch_out1(kVol);
    std::vector<std::span<const std::byte>> in_spans = {ll, ly};
    std::vector<std::span<std::byte>> out_spans = {batch_out0, batch_out1};
    utils::scrollcodec_decode_batch_into(in_spans, out_spans, 2);
    CHECK(batch_out0 == raw);
    CHECK(batch_out1 == dec);

    // 4. Mode parser check
    CHECK(utils::parse_scrollcodec_mode("lossless") == utils::ScrollCodecMode::Lossless);
    CHECK(utils::parse_scrollcodec_mode("lbt32") == utils::ScrollCodecMode::LBT32);
    CHECK(utils::parse_scrollcodec_mode("dct32") == utils::ScrollCodecMode::DCT32);

    std::cout << "[PASS] VC3D C++ codec shim compile + zero-copy single & batch decode_into smoke test\n";
    return 0;
}
