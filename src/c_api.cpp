#if !defined(SCROLLCODEC_STATIC) && !defined(SCROLLCODEC_BUILDING_SHARED)
#define SCROLLCODEC_BUILDING_SHARED 1
#endif
#include "scrollcodec_c.h"
#include "scrollcodec/scrollcodec.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

extern "C" {

const char *scrollcodec_version(void) {
    return SCROLLCODEC_VERSION_STRING;
}

uint32_t scrollcodec_version_number(void) {
    return (SCROLLCODEC_VERSION_MAJOR << 16) |
           (SCROLLCODEC_VERSION_MINOR << 8) |
           SCROLLCODEC_VERSION_PATCH;
}

size_t scrollcodec_max_encoded_size(void) {
    return static_cast<size_t>(SCROLLCODEC_MAX_ENCODED_SIZE);
}

const char *scrollcodec_strerror(int status) {
    switch (status) {
        case SCROLLCODEC_OK:                      return "ok";
        case SCROLLCODEC_ERR_NULL_ARG:            return "null pointer argument";
        case SCROLLCODEC_ERR_INVALID_SIZE:        return "invalid input voxel length (expected 2,097,152 bytes for 128^3 uint8)";
        case SCROLLCODEC_ERR_INVALID_MODE:        return "invalid codec mode (expected 0..4)";
        case SCROLLCODEC_ERR_INVALID_Q:           return "invalid quality parameter q (expected 0 for lossless or [0.5, 255.0] for lossy)";
        case SCROLLCODEC_ERR_BUFFER_TOO_SMALL:    return "output buffer capacity too small";
        case SCROLLCODEC_ERR_INVALID_HEADER:      return "invalid SC3D frame header or chunk dimension";
        case SCROLLCODEC_ERR_UNSUPPORTED_VERSION: return "unsupported SC3D frame format version";
        case SCROLLCODEC_ERR_CHECKSUM_MISMATCH:   return "SC3D payload FNV-1a checksum mismatch (corrupted frame)";
        case SCROLLCODEC_ERR_CORRUPT_STREAM:      return "corrupt or truncated SC3D bitstream payload";
        case SCROLLCODEC_ERR_INTERNAL:            return "internal encoder/decoder error";
        default:                                  return "unknown scrollcodec error";
    }
}

int scrollcodec_inspect_frame(const uint8_t *frame,
                              size_t frame_len,
                              int verify_checksum,
                              scrollcodec_frame_info_t *out_info) {
    if (!frame) return SCROLLCODEC_ERR_NULL_ARG;
    try {
        sc::FrameHeaderInfo info{};
        sc::DecodeStatus st = sc::inspect_frame(frame, frame_len, verify_checksum != 0, &info);
        if (st != sc::DecodeStatus::Ok) return static_cast<int>(st);
        if (out_info) {
            out_info->version = info.version;
            out_info->mode = info.mode;
            out_info->chunk_dim = info.chunk_dim;
            out_info->checksum_fnv1a = info.checksum_fnv1a;
            out_info->payload_bytes = info.payload_bytes;
        }
        return SCROLLCODEC_OK;
    } catch (...) {
        return SCROLLCODEC_ERR_INTERNAL;
    }
}

int scrollcodec_encode_128(const uint8_t *src_voxels,
                           size_t src_len,
                           uint8_t mode,
                           float q,
                           uint8_t *dst_buf,
                           size_t dst_cap,
                           size_t *out_len) {
    if (!src_voxels || !out_len) return SCROLLCODEC_ERR_NULL_ARG;
    if (src_len != sc::kChunkVoxels) return SCROLLCODEC_ERR_INVALID_SIZE;
    if (mode > static_cast<uint8_t>(sc::CodecMode::LossyLBT32)) {
        return SCROLLCODEC_ERR_INVALID_MODE;
    }
    if (!std::isfinite(q)) return SCROLLCODEC_ERR_INVALID_Q;
    if (mode == static_cast<uint8_t>(sc::CodecMode::Lossless)) {
        if (q < 0.0f) return SCROLLCODEC_ERR_INVALID_Q;
        q = 0.0f;
    } else {
        if (q < 0.5f || q > 255.0f) return SCROLLCODEC_ERR_INVALID_Q;
    }
    if (!dst_buf && dst_cap > 0) return SCROLLCODEC_ERR_NULL_ARG;

    try {
        std::vector<uint8_t> frame;
        if (!sc::encode_chunk(src_voxels, static_cast<sc::CodecMode>(mode), q, frame)) {
            return SCROLLCODEC_ERR_INTERNAL;
        }
        *out_len = frame.size();
        if (!dst_buf || frame.size() > dst_cap) {
            return SCROLLCODEC_ERR_BUFFER_TOO_SMALL;
        }
        std::memcpy(dst_buf, frame.data(), frame.size());
        return SCROLLCODEC_OK;
    } catch (...) {
        return SCROLLCODEC_ERR_INTERNAL;
    }
}

int scrollcodec_decode_128(const uint8_t *frame,
                           size_t frame_len,
                           uint8_t *dst_voxels,
                           size_t dst_cap) {
    if (!frame || !dst_voxels) return SCROLLCODEC_ERR_NULL_ARG;
    if (dst_cap < sc::kChunkVoxels) return SCROLLCODEC_ERR_BUFFER_TOO_SMALL;
    try {
        sc::DecodeStatus st = sc::decode_chunk_ex(frame, frame_len, dst_voxels);
        return static_cast<int>(st);
    } catch (...) {
        return SCROLLCODEC_ERR_INTERNAL;
    }
}

int scrollcodec_decode_batch_128(const uint8_t * const *frames,
                                 const size_t *frame_lens,
                                 uint8_t * const *dst_chunks,
                                 size_t n_chunks,
                                 uint32_t num_threads,
                                 int *out_statuses) {
    if (n_chunks == 0) return SCROLLCODEC_OK;
    if (!frames || !frame_lens || !dst_chunks) return SCROLLCODEC_ERR_NULL_ARG;

    try {
        std::vector<int> local_status(n_chunks, SCROLLCODEC_OK);
        int *statuses = out_statuses ? out_statuses : local_status.data();

        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        uint32_t workers = (num_threads == 0) ? hw : num_threads;
        if (workers > n_chunks) workers = static_cast<uint32_t>(n_chunks);

        auto run_one = [&](size_t i) {
            statuses[i] = scrollcodec_decode_128(
                frames[i], frame_lens[i], dst_chunks[i], sc::kChunkVoxels);
        };

        if (workers <= 1) {
            for (size_t i = 0; i < n_chunks; ++i) run_one(i);
        } else {
            std::atomic<size_t> next_idx{0};
            auto worker_fn = [&]() {
                for (;;) {
                    size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_chunks) break;
                    run_one(i);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(workers - 1);
            for (uint32_t t = 1; t < workers; ++t) pool.emplace_back(worker_fn);
            worker_fn();
            for (auto &th : pool) th.join();
        }

        for (size_t i = 0; i < n_chunks; ++i) {
            if (statuses[i] != SCROLLCODEC_OK) return statuses[i];
        }
        return SCROLLCODEC_OK;
    } catch (...) {
        return SCROLLCODEC_ERR_INTERNAL;
    }
}

int scrollcodec_encode_batch_128(const uint8_t * const *src_chunks,
                                 uint8_t mode,
                                 float q,
                                 uint8_t * const *dst_bufs,
                                 const size_t *dst_caps,
                                 size_t *out_lens,
                                 size_t n_chunks,
                                 uint32_t num_threads,
                                 int *out_statuses) {
    if (n_chunks == 0) return SCROLLCODEC_OK;
    if (!src_chunks || !dst_bufs || !dst_caps || !out_lens) return SCROLLCODEC_ERR_NULL_ARG;

    try {
        std::vector<int> local_status(n_chunks, SCROLLCODEC_OK);
        int *statuses = out_statuses ? out_statuses : local_status.data();

        uint32_t hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        uint32_t workers = (num_threads == 0) ? hw : num_threads;
        if (workers > n_chunks) workers = static_cast<uint32_t>(n_chunks);

        auto run_one = [&](size_t i) {
            statuses[i] = scrollcodec_encode_128(
                src_chunks[i], sc::kChunkVoxels, mode, q,
                dst_bufs[i], dst_caps[i], &out_lens[i]);
        };

        if (workers <= 1) {
            for (size_t i = 0; i < n_chunks; ++i) run_one(i);
        } else {
            std::atomic<size_t> next_idx{0};
            auto worker_fn = [&]() {
                for (;;) {
                    size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_chunks) break;
                    run_one(i);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(workers - 1);
            for (uint32_t t = 1; t < workers; ++t) pool.emplace_back(worker_fn);
            worker_fn();
            for (auto &th : pool) th.join();
        }

        for (size_t i = 0; i < n_chunks; ++i) {
            if (statuses[i] != SCROLLCODEC_OK) return statuses[i];
        }
        return SCROLLCODEC_OK;
    } catch (...) {
        return SCROLLCODEC_ERR_INTERNAL;
    }
}

int sc_encode_chunk(const uint8_t *src, uint8_t mode, float q,
                    uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (!src || !dst || !out_len) return SCROLLCODEC_ERR_NULL_ARG;
    if (mode > static_cast<uint8_t>(sc::CodecMode::LossyLBT32)) {
        return SCROLLCODEC_ERR_INVALID_MODE;
    }
    if (mode != static_cast<uint8_t>(sc::CodecMode::Lossless) && q == 0.0f) {
        mode = static_cast<uint8_t>(sc::CodecMode::Lossless);
    }
    return scrollcodec_encode_128(src, sc::kChunkVoxels, mode, q, dst, dst_cap, out_len);
}

int sc_decode_chunk(const uint8_t *frame, size_t frame_len, uint8_t *dst, size_t dst_cap) {
    return scrollcodec_decode_128(frame, frame_len, dst, dst_cap);
}

} // extern "C"
