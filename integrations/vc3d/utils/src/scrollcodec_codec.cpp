#include "utils/scrollcodec_codec.hpp"
#include "scrollcodec_c.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace utils {

ScrollCodecMode parse_scrollcodec_mode(std::string_view mode_str) {
    if (mode_str == "lossless" || mode_str == "ll") return ScrollCodecMode::Lossless;
    if (mode_str == "dct32") return ScrollCodecMode::DCT32;
    if (mode_str == "lbt32" || mode_str == "lossy" || mode_str.empty()) {
        return ScrollCodecMode::LBT32;
    }
    throw std::invalid_argument("Unsupported ScrollCodec mode: " + std::string(mode_str));
}

bool is_scrollcodec_frame(std::span<const std::byte> data) noexcept {
    if (data.size() < SCROLLCODEC_FRAME_HEADER_BYTES) return false;
    scrollcodec_frame_info_t info{};
    return scrollcodec_inspect_frame(
               reinterpret_cast<const uint8_t *>(data.data()),
               data.size(),
               /*verify_checksum=*/0,
               &info) == SCROLLCODEC_OK;
}

std::vector<std::byte> scrollcodec_encode(
    std::span<const std::byte> input,
    const ScrollCodecParams &params) {
    if (input.size() != SCROLLCODEC_CHUNK_VOXELS) {
        throw std::invalid_argument(
            "scrollcodec_encode: expected 128^3 uint8 chunk (2,097,152 bytes), got " +
            std::to_string(input.size()));
    }
    std::vector<std::byte> out(scrollcodec_max_encoded_size());
    std::size_t out_len = 0;
    const float q = (params.mode == ScrollCodecMode::Lossless) ? 0.0f : params.q;
    const int rc = scrollcodec_encode_128(
        reinterpret_cast<const uint8_t *>(input.data()),
        input.size(),
        static_cast<uint8_t>(params.mode),
        q,
        reinterpret_cast<uint8_t *>(out.data()),
        out.size(),
        &out_len);
    if (rc != SCROLLCODEC_OK) {
        throw std::runtime_error(
            std::string("scrollcodec_encode failed: ") + scrollcodec_strerror(rc));
    }
    out.resize(out_len);
    return out;
}

std::vector<std::byte> scrollcodec_decode(
    std::span<const std::byte> input,
    std::size_t expected_output_size) {
    if (expected_output_size != SCROLLCODEC_CHUNK_VOXELS) {
        throw std::invalid_argument(
            "scrollcodec_decode: expected 2,097,152-byte output buffer for 128^3 chunk");
    }
    std::vector<std::byte> out(expected_output_size);
    scrollcodec_decode_into(input, out);
    return out;
}

void scrollcodec_decode_into(
    std::span<const std::byte> input,
    std::span<std::byte> output) {
    if (output.size() < SCROLLCODEC_CHUNK_VOXELS) {
        throw std::invalid_argument(
            "scrollcodec_decode_into: output span smaller than 128^3 (2,097,152 bytes)");
    }
    const int rc = scrollcodec_decode_128(
        reinterpret_cast<const uint8_t *>(input.data()),
        input.size(),
        reinterpret_cast<uint8_t *>(output.data()),
        output.size());
    if (rc != SCROLLCODEC_OK) {
        throw std::runtime_error(
            std::string("scrollcodec_decode_into failed: ") + scrollcodec_strerror(rc));
    }
}

void scrollcodec_decode_batch_into(
    std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs,
    std::uint32_t num_threads) {
    if (inputs.size() != outputs.size()) {
        throw std::invalid_argument("scrollcodec_decode_batch_into: input/output count mismatch");
    }
    const std::size_t n = inputs.size();
    if (n == 0) return;
    std::vector<const uint8_t *> frame_ptrs(n);
    std::vector<std::size_t> frame_lens(n);
    std::vector<uint8_t *> dst_ptrs(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (outputs[i].size() < SCROLLCODEC_CHUNK_VOXELS) {
            throw std::invalid_argument("scrollcodec_decode_batch_into: output slab smaller than 128^3");
        }
        frame_ptrs[i] = reinterpret_cast<const uint8_t *>(inputs[i].data());
        frame_lens[i] = inputs[i].size();
        dst_ptrs[i]   = reinterpret_cast<uint8_t *>(outputs[i].data());
    }
    const int rc = scrollcodec_decode_batch_128(
        frame_ptrs.data(), frame_lens.data(), dst_ptrs.data(), n, num_threads, nullptr);
    if (rc != SCROLLCODEC_OK) {
        throw std::runtime_error(
            std::string("scrollcodec_decode_batch_into failed: ") + scrollcodec_strerror(rc));
    }
}

} // namespace utils
