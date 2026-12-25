#pragma once

// Drop-in ScrollCodec (SC3D) codec wrapper for Volume Cartographer 3D (VC3D / ScrollPrize/villa).
// Mirrors volume-cartographer/utils/include/utils/volcomp_codec.hpp so VcDataset,
// ZarrArray, and ZarrChunkFetcher / ChunkCache dispatch on an identical C++20 surface.
//
// Chunk atom: fixed 128^3 uint8 (2,097,152 bytes). Every SC3D frame starts with
// the 4-byte "SC3D" magic, carries its own mode + FNV-1a payload checksum, and
// decodes strictly from its own byte range with ZERO cross-chunk dependency and
// ZERO global mutable state (safe across concurrent ChunkCache worker threads).

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace utils {

enum class ScrollCodecMode : uint8_t {
    Lossless = 0, // Bit-exact (0 max error)
    DCT32    = 3, // High-speed 32^3 3D DCT-II
    LBT32    = 4  // Recommended lossy: 32^3 Lapped Biorthogonal DCT-II
};

struct ScrollCodecParams {
    ScrollCodecMode mode = ScrollCodecMode::LBT32;
    float q = 8.0f; // Ignored for Lossless; [0.5, 255.0] for lossy
};

// Parse mode string ("lossless", "lbt32", "lossy", "dct32") from Zarr v3 metadata.
ScrollCodecMode parse_scrollcodec_mode(std::string_view mode_str);

// Fast O(1) magic check ("SC3D" v1 or v2, 128^3) without full decode.
bool is_scrollcodec_frame(std::span<const std::byte> data) noexcept;

// Encode a 128^3 uint8 chunk (2,097,152 bytes) into a self-contained SC3D frame.
std::vector<std::byte> scrollcodec_encode(
    std::span<const std::byte> input,
    const ScrollCodecParams &params = {});

// Decode a self-contained SC3D frame into a newly allocated 2,097,152-byte buffer.
std::vector<std::byte> scrollcodec_decode(
    std::span<const std::byte> input,
    std::size_t expected_output_size = 128u * 128u * 128u);

// Zero-copy decode directly into a caller-owned ChunkCache / VcDataset slab.
void scrollcodec_decode_into(
    std::span<const std::byte> input,
    std::span<std::byte> output);

// Multi-threaded batch zero-copy decode for parallel ChunkCache / vc_reader prefetch.
void scrollcodec_decode_batch_into(
    std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs,
    std::uint32_t num_threads = 0);

} // namespace utils
