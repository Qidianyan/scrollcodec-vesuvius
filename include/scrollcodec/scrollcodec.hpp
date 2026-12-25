#pragma once

#include "lossless.hpp"
#include "lossy_adct.hpp"
#include "lossy_dct32.hpp"
#include "lossy_w97.hpp"
#include "types.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sc {

// ============================================================================
// Unified Self-Describing Independent-Chunk Wire Format: SC3D v1
//
// Chunk Frame Header (12 bytes):
//   [0..3]  magic = "SC3D"
//   [4]     version = 1
//   [5]     mode: 0 = Lossless (SC3D-LL), 1 = Lossy W97 (SC3D-W97), 2 = Lossy ADCT16
//   [6..7]  chunk_dim = 128 (u16 LE)
//   [8..11] crc32c / payload_checksum (FNV-1a 32-bit over payload for corruption detection!)
//   [12..]  mode-specific self-contained payload (ZERO cross-chunk state!)
// ============================================================================

enum class CodecMode : uint8_t {
    Lossless = 0,
    LossyW97 = 1,
    LossyADCT = 2,
    LossyDCT32 = 3,
    LossyLBT32 = 4
};

static constexpr size_t kFrameHeaderBytes = 12;

inline uint32_t fnv1a_32(const uint8_t *data, size_t len) noexcept {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

inline bool encode_chunk(const uint8_t *src, CodecMode mode, float q, std::vector<uint8_t> &frame) {
    std::vector<uint8_t> payload;
    uint8_t wire_ver = 1;
    bool ok = false;
    if (mode == CodecMode::Lossless || q <= 0.0f) {
        mode = CodecMode::Lossless;
        wire_ver = 2;
        ok = lossless_encode_payload_v2(src, payload);
    } else if (mode == CodecMode::LossyW97) {
        ok = lossy_w97_encode_payload(src, q, payload);
    } else if (mode == CodecMode::LossyADCT) {
        ok = lossy_adct_encode_payload(src, q, payload);
    } else if (mode == CodecMode::LossyDCT32) {
        wire_ver = 2;
        ok = lossy_dct32_encode_payload_v2(src, q, false, payload);
    } else if (mode == CodecMode::LossyLBT32) {
        wire_ver = 2;
        ok = lossy_dct32_encode_payload_v2(src, q, true, payload);
    }
    if (!ok) return false;

    // Hard worst-case size bound across ALL modes (including adversarial noise at q=0.5):
    // If any lossy encoder expands beyond raw chunk size, fall back cleanly to bit-exact
    // Lossless RAW passthrough (12 + 1 + 2,097,152 = 2,097,165 bytes <= max_encoded_size).
    if (mode != CodecMode::Lossless && payload.size() > kChunkVoxels + 1u) {
        mode = CodecMode::Lossless;
        wire_ver = 1;
        payload.clear();
        payload.reserve(kChunkVoxels + 1u);
        payload.push_back(0x01u);
        payload.insert(payload.end(), src, src + kChunkVoxels);
    }

    frame.clear();
    frame.reserve(kFrameHeaderBytes + payload.size());
    frame.push_back('S');
    frame.push_back('C');
    frame.push_back('3');
    frame.push_back('D');
    frame.push_back(wire_ver);
    frame.push_back(static_cast<uint8_t>(mode));
    put_u16(frame, static_cast<uint16_t>(kChunkDim));
    put_u32(frame, fnv1a_32(payload.data(), payload.size()));
    frame.insert(frame.end(), payload.begin(), payload.end());
    return true;
}

enum class DecodeStatus : int {
    Ok = 0,
    InvalidHeader = -6,
    UnsupportedVersion = -7,
    InvalidMode = -3,
    ChecksumMismatch = -8,
    CorruptStream = -9
};

struct FrameHeaderInfo {
    uint8_t version = 0;
    uint8_t mode = 0;
    uint16_t chunk_dim = 0;
    uint32_t checksum_fnv1a = 0;
    size_t payload_bytes = 0;
};

inline DecodeStatus inspect_frame(const uint8_t *frame, size_t len, bool verify_checksum,
                                  FrameHeaderInfo *out_info = nullptr) noexcept {
    if (!frame || len < kFrameHeaderBytes) return DecodeStatus::InvalidHeader;
    if (frame[0] != 'S' || frame[1] != 'C' || frame[2] != '3' || frame[3] != 'D') {
        return DecodeStatus::InvalidHeader;
    }
    if (frame[4] != 1 && frame[4] != 2) return DecodeStatus::UnsupportedVersion;
    const uint8_t mode_u8 = frame[5];
    if (mode_u8 > static_cast<uint8_t>(CodecMode::LossyLBT32)) {
        return DecodeStatus::InvalidMode;
    }
    const uint16_t dim = static_cast<uint16_t>(frame[6]) |
                         (static_cast<uint16_t>(frame[7]) << 8);
    if (dim != kChunkDim) return DecodeStatus::InvalidHeader;
    const uint32_t expected_crc = static_cast<uint32_t>(frame[8]) |
                                  (static_cast<uint32_t>(frame[9]) << 8) |
                                  (static_cast<uint32_t>(frame[10]) << 16) |
                                  (static_cast<uint32_t>(frame[11]) << 24);
    const uint8_t *payload = frame + kFrameHeaderBytes;
    const size_t payload_len = len - kFrameHeaderBytes;
    if (verify_checksum && fnv1a_32(payload, payload_len) != expected_crc) {
        return DecodeStatus::ChecksumMismatch;
    }
    if (out_info) {
        out_info->version = frame[4];
        out_info->mode = mode_u8;
        out_info->chunk_dim = dim;
        out_info->checksum_fnv1a = expected_crc;
        out_info->payload_bytes = payload_len;
    }
    return DecodeStatus::Ok;
}

inline DecodeStatus decode_chunk_ex(const uint8_t *frame, size_t len, uint8_t *dst,
                                    CodecMode *out_mode = nullptr) {
    FrameHeaderInfo info{};
    DecodeStatus st = inspect_frame(frame, len, true, &info);
    if (st != DecodeStatus::Ok) return st;

    const uint8_t *payload = frame + kFrameHeaderBytes;
    const size_t payload_len = info.payload_bytes;
    if (out_mode) *out_mode = static_cast<CodecMode>(info.mode);

    bool ok = false;
    if (info.mode == static_cast<uint8_t>(CodecMode::Lossless)) {
        ok = (info.version == 2)
                 ? lossless_decode_payload_v2(payload, payload_len, dst)
                 : lossless_decode_payload(payload, payload_len, dst);
    } else if (info.mode == static_cast<uint8_t>(CodecMode::LossyW97)) {
        if (info.version != 1) return DecodeStatus::UnsupportedVersion;
        ok = lossy_w97_decode_payload(payload, payload_len, dst);
    } else if (info.mode == static_cast<uint8_t>(CodecMode::LossyADCT)) {
        if (info.version != 1) return DecodeStatus::UnsupportedVersion;
        ok = lossy_adct_decode_payload(payload, payload_len, dst);
    } else if (info.mode == static_cast<uint8_t>(CodecMode::LossyDCT32) ||
               info.mode == static_cast<uint8_t>(CodecMode::LossyLBT32)) {
        ok = (info.version == 2)
                 ? lossy_dct32_decode_payload_v2(payload, payload_len, dst)
                 : lossy_dct32_decode_payload(payload, payload_len, dst);
    } else {
        return DecodeStatus::InvalidMode;
    }
    return ok ? DecodeStatus::Ok : DecodeStatus::CorruptStream;
}

inline bool decode_chunk(const uint8_t *frame, size_t len, uint8_t *dst, CodecMode *out_mode = nullptr) {
    return decode_chunk_ex(frame, len, dst, out_mode) == DecodeStatus::Ok;
}

// ============================================================================
// Random-Access Indexed Multi-Chunk Archive (SCAR v1)
// Mirrors Zarr v3 sharding_indexed semantics: trailing index of (offset, size, name)
// Decoding chunk i seeks & reads STRICTLY bytes [offset_i, offset_i + size_i)!
// ============================================================================
struct ArchiveEntry {
    std::string name;
    uint64_t offset = 0;
    uint64_t size = 0;
};

inline bool write_archive(const std::string &path,
                          const std::vector<std::string> &names,
                          const std::vector<std::vector<uint8_t>> &frames) {
    if (names.size() != frames.size()) return false;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const char magic[8] = {'S', 'C', 'A', 'R', 'V', '1', 0, 0};
    ofs.write(magic, 8);
    uint64_t cur_off = 8;

    std::vector<ArchiveEntry> entries;
    entries.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        ofs.write(reinterpret_cast<const char *>(frames[i].data()),
                  static_cast<std::streamsize>(frames[i].size()));
        entries.push_back({names[i], cur_off, static_cast<uint64_t>(frames[i].size())});
        cur_off += frames[i].size();
    }

    // Trailing index (identical to Zarr v3 sharding_indexed index_location="end")
    uint64_t index_offset = cur_off;
    std::vector<uint8_t> idx_buf;
    put_u32(idx_buf, static_cast<uint32_t>(entries.size()));
    for (const auto &e : entries) {
        put_u64(idx_buf, e.offset);
        put_u64(idx_buf, e.size);
        put_u16(idx_buf, static_cast<uint16_t>(e.name.size()));
        idx_buf.insert(idx_buf.end(), e.name.begin(), e.name.end());
    }
    ofs.write(reinterpret_cast<const char *>(idx_buf.data()),
              static_cast<std::streamsize>(idx_buf.size()));

    // Footer: [u64 index_offset][u64 index_size]
    std::vector<uint8_t> footer;
    put_u64(footer, index_offset);
    put_u64(footer, static_cast<uint64_t>(idx_buf.size()));
    ofs.write(reinterpret_cast<const char *>(footer.data()), 16);
    return static_cast<bool>(ofs);
}

inline bool read_archive_index(const std::string &path, std::vector<ArchiveEntry> &entries) {
    entries.clear();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamoff total = ifs.tellg();
    if (total < 24) return false;
    const uint64_t total_u64 = static_cast<uint64_t>(total);

    ifs.seekg(0);
    char magic[8]{};
    ifs.read(magic, 8);
    if (!ifs || std::memcmp(magic, "SCARV1\0\0", 8) != 0) return false;

    ifs.seekg(total - 16);
    uint8_t fbuf[16];
    ifs.read(reinterpret_cast<char *>(fbuf), 16);
    if (!ifs) return false;
    const uint8_t *fp = fbuf;
    uint64_t idx_off = 0, idx_sz = 0;
    get_u64(fp, fbuf + 16, idx_off);
    get_u64(fp, fbuf + 16, idx_sz);
    constexpr uint64_t kMaxIndexBytes = 64ULL * 1024ULL * 1024ULL;
    if (idx_off < 8 || idx_off > total_u64 - 16 || idx_sz > kMaxIndexBytes ||
        idx_sz != (total_u64 - 16 - idx_off)) {
        return false;
    }

    ifs.seekg(static_cast<std::streamoff>(idx_off));
    std::vector<uint8_t> ibuf(static_cast<size_t>(idx_sz));
    ifs.read(reinterpret_cast<char *>(ibuf.data()), static_cast<std::streamsize>(idx_sz));
    if (!ifs) return false;
    const uint8_t *p = ibuf.data(), *end = ibuf.data() + ibuf.size();
    uint32_t cnt = 0;
    if (!get_u32(p, end, cnt) || cnt > 1000000u) return false;
    entries.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        ArchiveEntry e;
        uint16_t nlen = 0;
        if (!get_u64(p, end, e.offset) || !get_u64(p, end, e.size) || !get_u16(p, end, nlen)) return false;
        if (static_cast<size_t>(end - p) < nlen) return false;
        if (e.offset < 8 || e.offset > idx_off || e.size > idx_off - e.offset ||
            e.size > kChunkVoxels + 65536u) {
            return false;
        }
        e.name.assign(reinterpret_cast<const char *>(p), nlen);
        p += nlen;
        entries.push_back(std::move(e));
    }
    return p == end;
}

// Strict single-chunk random-access decode: seeks directly to [offset_i, offset_i + size_i)
inline bool decode_archive_chunk_random_access(const std::string &path,
                                               size_t chunk_index,
                                               uint8_t *dst,
                                               size_t *out_bytes_read = nullptr) {
    std::vector<ArchiveEntry> entries;
    if (!read_archive_index(path, entries)) return false;
    if (chunk_index >= entries.size()) return false;
    const auto &e = entries[chunk_index];
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(static_cast<std::streamoff>(e.offset));
    std::vector<uint8_t> frame(e.size);
    ifs.read(reinterpret_cast<char *>(frame.data()), static_cast<std::streamsize>(e.size));
    if (!ifs) return false;
    if (out_bytes_read) *out_bytes_read = frame.size();
    return decode_chunk(frame.data(), frame.size(), dst);
}

} // namespace sc
