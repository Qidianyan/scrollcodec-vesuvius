#ifndef SCROLLCODEC_C_H
#define SCROLLCODEC_C_H

/*
 * ScrollCodec (SC3D) — Stable, Thread-Safe C ABI (v2.0.0)
 *
 * Independently decodable 128^3 uint8 volumetric CT codec for the
 * Vesuvius Challenge (Zarr v3 sharding_indexed / VC3D / Python ctypes).
 *
 * Guarantees:
 *   - Strict zero cross-chunk dependency: decoding chunk i reads ONLY chunk i's
 *     own compressed byte stream.
 *   - Zero global mutable state: every function is fully re-entrant and
 *     thread-safe across concurrent caller threads.
 *   - Strict bounds checking & FNV-1a payload integrity verification: malformed,
 *     truncated, or corrupted bitstreams return explicit negative error codes
 *     without crashing or over-reading memory.
 *
 * License: MIT (see LICENSE)
 */

#include <stddef.h>
#include <stdint.h>

#if defined(SCROLLCODEC_STATIC)
  #define SCROLLCODEC_API
#elif defined(_WIN32) || defined(__CYGWIN__)
  #if defined(SCROLLCODEC_BUILDING_SHARED)
    #define SCROLLCODEC_API __declspec(dllexport)
  #else
    #define SCROLLCODEC_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define SCROLLCODEC_API __attribute__((visibility("default")))
#else
  #define SCROLLCODEC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SCROLLCODEC_VERSION_MAJOR 2u
#define SCROLLCODEC_VERSION_MINOR 0u
#define SCROLLCODEC_VERSION_PATCH 0u
#define SCROLLCODEC_VERSION_STRING "2.0.0"

#define SCROLLCODEC_CHUNK_DIM 128u
#define SCROLLCODEC_CHUNK_VOXELS 2097152u /* 128 * 128 * 128 bytes (2 MiB) */
#define SCROLLCODEC_FRAME_HEADER_BYTES 12u
#define SCROLLCODEC_MAX_ENCODED_SIZE (SCROLLCODEC_CHUNK_VOXELS + 65536u)

typedef enum scrollcodec_mode_e {
    SCROLLCODEC_MODE_LOSSLESS     = 0, /* Bit-exact (0 max error) 3D OLS + 16-ctx rANS */
    SCROLLCODEC_MODE_LOSSY_W97    = 1, /* Ablation: 4-level 3D CDF 9/7 wavelet */
    SCROLLCODEC_MODE_LOSSY_ADCT16 = 2, /* Ablation: 16^3 orientation-adaptive DCT */
    SCROLLCODEC_MODE_LOSSY_DCT32  = 3, /* High-speed 32^3 3D DCT-II + 4^3 CG rANS */
    SCROLLCODEC_MODE_LOSSY_LBT32  = 4  /* Recommended lossy: 32^3 Lapped Biorthogonal DCT + CG rANS */
} scrollcodec_mode_t;

typedef enum scrollcodec_status_e {
    SCROLLCODEC_OK                      =  0,
    SCROLLCODEC_ERR_NULL_ARG            = -1,
    SCROLLCODEC_ERR_INVALID_SIZE        = -2,
    SCROLLCODEC_ERR_INVALID_MODE        = -3,
    SCROLLCODEC_ERR_INVALID_Q           = -4,
    SCROLLCODEC_ERR_BUFFER_TOO_SMALL    = -5,
    SCROLLCODEC_ERR_INVALID_HEADER      = -6,
    SCROLLCODEC_ERR_UNSUPPORTED_VERSION = -7,
    SCROLLCODEC_ERR_CHECKSUM_MISMATCH   = -8,
    SCROLLCODEC_ERR_CORRUPT_STREAM      = -9,
    SCROLLCODEC_ERR_INTERNAL            = -10
} scrollcodec_status_t;

typedef struct scrollcodec_frame_info_s {
    uint8_t  version;
    uint8_t  mode;
    uint16_t chunk_dim;
    uint32_t checksum_fnv1a;
    size_t   payload_bytes;
} scrollcodec_frame_info_t;

/* Return null-terminated semantic version string (e.g. "2.0.0"). */
SCROLLCODEC_API const char *scrollcodec_version(void);

/* Return packed version integer: (major << 16) | (minor << 8) | patch. */
SCROLLCODEC_API uint32_t scrollcodec_version_number(void);

/* Return safe upper bound in bytes for a compressed 128^3 SC3D frame. */
SCROLLCODEC_API size_t scrollcodec_max_encoded_size(void);

/* Return human-readable static string for any scrollcodec_status_t code. */
SCROLLCODEC_API const char *scrollcodec_strerror(int status);

/*
 * Inspect a compressed SC3D frame header without decompressing the volume.
 * Verifies magic ("SC3D"), version (1), mode (0..4), chunk_dim (128), and
 * optionally validates payload FNV-1a checksum when verify_checksum != 0.
 */
SCROLLCODEC_API int scrollcodec_inspect_frame(
    const uint8_t *frame,
    size_t frame_len,
    int verify_checksum,
    scrollcodec_frame_info_t *out_info);

/*
 * Encode a single 128^3 uint8 chunk (src_len MUST equal 2,097,152) into dst_buf.
 *
 * Parameters:
 *   src_voxels : Pointer to 128*128*128 row-major (Z,Y,X) uint8 voxel array.
 *   src_len    : Byte length of src_voxels (must be SCROLLCODEC_CHUNK_VOXELS).
 *   mode       : scrollcodec_mode_t (0=Lossless, 3=DCT32, 4=LBT32).
 *   q          : Quality parameter (ignored/0.0f for Lossless; [0.5, 255.0] for lossy, typical 8.0f).
 *   dst_buf    : Caller-allocated output buffer (recommend scrollcodec_max_encoded_size()).
 *   dst_cap    : Capacity of dst_buf in bytes.
 *   out_len    : Output encoded frame length in bytes. If SCROLLCODEC_ERR_BUFFER_TOO_SMALL
 *                is returned, *out_len receives the exact required byte size.
 *
 * Returns SCROLLCODEC_OK (0) on success, or negative scrollcodec_status_t on error.
 */
SCROLLCODEC_API int scrollcodec_encode_128(
    const uint8_t *src_voxels,
    size_t src_len,
    uint8_t mode,
    float q,
    uint8_t *dst_buf,
    size_t dst_cap,
    size_t *out_len);

/*
 * Decode a single self-contained SC3D frame into a 128^3 uint8 buffer.
 * Reads strictly [frame, frame + frame_len) with zero cross-chunk state.
 *
 * Parameters:
 *   frame      : Compressed SC3D frame bytes.
 *   frame_len  : Length of frame in bytes.
 *   dst_voxels : Caller-allocated output buffer (>= SCROLLCODEC_CHUNK_VOXELS bytes).
 *   dst_cap    : Capacity of dst_voxels in bytes.
 *
 * Returns SCROLLCODEC_OK (0) on success, or negative scrollcodec_status_t on error.
 */
SCROLLCODEC_API int scrollcodec_decode_128(
    const uint8_t *frame,
    size_t frame_len,
    uint8_t *dst_voxels,
    size_t dst_cap);

/* Backwards-compatible v1 C ABI shims */
SCROLLCODEC_API int sc_encode_chunk(
    const uint8_t *src,
    uint8_t mode,
    float q,
    uint8_t *dst,
    size_t dst_cap,
    size_t *out_len);

SCROLLCODEC_API int sc_decode_chunk(
    const uint8_t *frame,
    size_t frame_len,
    uint8_t *dst,
    size_t dst_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SCROLLCODEC_C_H */
