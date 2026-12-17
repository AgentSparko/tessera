#include <metal_stdlib>
using namespace metal;
static inline float rf_ue4m3(uint e) {
    if (e > 0x7Eu) return 0.0f;
    uint exp = e >> 3u, man = e & 7u;
    return exp == 0u ? float(man) * 0.0009765625f : as_type<float>(((exp + 119u) << 23u) | (man << 20u));
}
static inline float rf4_code(uint c) {
    uint m = c & 7u;
    int v = int(m > 4u ? (m * 2u - 4u) : m);
    return float((c & 8u) ? -v : v);
}
static inline float rf2_code(uint c) {
    uint q = c & 3u;
    return float((int(q & 2u) - 1) * (((q ^ (q >> 1u)) & 1u) ? 1 : 4));
}
template <typename V, bool TWO>
static inline void rf4_decode8(device const uchar *b, uint sub, thread float &sc, thread V &a, thread V &c) {
    uint hi = sub >> 1u, sh = hi * 4u, bo = (sub & 1u) * 8u;
    sc = rf_ue4m3(b[16u + (TWO ? hi : 0u)]);
    uchar4 p0 = uchar4(*(device const packed_uchar4 *)(b + bo));
    uchar4 p1 = uchar4(*(device const packed_uchar4 *)(b + bo + 4u));
    a = V(rf4_code(p0.x >> sh), rf4_code(p0.y >> sh), rf4_code(p0.z >> sh), rf4_code(p0.w >> sh));
    c = V(rf4_code(p1.x >> sh), rf4_code(p1.y >> sh), rf4_code(p1.z >> sh), rf4_code(p1.w >> sh));
}
template <typename V>
static inline void rf2_decode8(device const uchar *b, uint sub, thread float &sc, thread V &a, thread V &c) {
    sc = rf_ue4m3(b[8u + (sub >> 1u)]);
    uint b0 = b[sub * 2u], b1 = b[sub * 2u + 1u];
    a = V(rf2_code(b0), rf2_code(b0 >> 2u), rf2_code(b0 >> 4u), rf2_code(b0 >> 6u));
    c = V(rf2_code(b1), rf2_code(b1 >> 2u), rf2_code(b1 >> 4u), rf2_code(b1 >> 6u));
}
