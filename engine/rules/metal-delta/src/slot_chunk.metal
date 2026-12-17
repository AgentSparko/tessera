#include <metal_stdlib>

using namespace metal;

static inline uint slot_collect_chunk(
    device const uint *slots,
    device const uint *positions,
    uint s,
    uint start,
    uint rows,
    uint limit,
    threadgroup uint *r_out,
    threadgroup uint *pos_out,
    threadgroup uint &next_out) {
    uint cnt = 0u;
    uint r = start;
    while (r < rows && cnt < limit) {
        if (slots[r] == s) {
            r_out[cnt] = r;
            pos_out[cnt] = positions[r];
            cnt++;
        }
        r++;
    }
    next_out = r;
    return cnt;
}
