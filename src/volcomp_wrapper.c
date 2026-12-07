#include <stddef.h>
#include <stdint.h>
#include "../third_party/volcomp/volcomp.h"

size_t vc_ref_encode_bound(void) {
    return (size_t)VOLCOMP_ENCODE_BOUND;
}

int vc_ref_encode(const uint8_t *src, float q, uint8_t *dst, size_t dst_cap, size_t *out_n) {
    volcomp_status st = volcomp_encode(src, q, dst, dst_cap, out_n);
    return (st == VOLCOMP_OK) ? 0 : (int)st;
}

int vc_ref_decode(const uint8_t *src, size_t src_n, uint8_t *dst, size_t dst_cap) {
    volcomp_status st = volcomp_decode(src, src_n, dst, dst_cap);
    return (st == VOLCOMP_OK) ? 0 : (int)st;
}

int vc_ref_deblock(const uint8_t *src, size_t src_n, uint8_t *dst, size_t dst_cap) {
    volcomp_status st = volcomp_decode(src, src_n, dst, dst_cap);
    if (st != VOLCOMP_OK) return (int)st;
    float q = 8.0f;
    (void)volcomp_stream_q(src, src_n, &q);
    volcomp_deblock(dst, 128, 128, 128, q);
    return 0;
}
