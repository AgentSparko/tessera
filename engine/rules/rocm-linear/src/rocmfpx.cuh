// HIP v_perm LUT and E4M3 scale helpers for ROCmFPX.
#if defined(TESSERA_HIP)
namespace {
TESSERA_FN float rocm_ue4m3(u32 e) {
    if (e > 0x7Eu) return 0.0f;
    u32 exp = e >> 3u, man = e & 7u;
    return exp == 0u ? float(man) * 0.0009765625f : __uint_as_float(((exp + 119u) << 23u) | (man << 20u));
}
struct RocmFp4Lut { u32 v0, v1, v2, v3; };
TESSERA_FN RocmFp4Lut rocmfp4_scaled_lut(u32 rq) {
    u32 r3 = 3u * rq, r5 = 5u * rq, p1 = (rq + 4u) >> 3u, p2 = (rq + 2u) >> 2u, p3 = (r3 + 4u) >> 3u;
    u32 p4 = (rq + 1u) >> 1u, p6 = (r3 + 2u) >> 2u, p10 = (r5 + 2u) >> 2u;
    auto pk = [](u32 a, u32 b, u32 c, u32 d) { return (a & 0xFFu) | ((b & 0xFFu) << 8u) | ((c & 0xFFu) << 16u) | ((d & 0xFFu) << 24u); };
    return {pk(0u, p1, p2, p3), pk(p4, p6, rq, p10), pk(0u, 0u - p1, 0u - p2, 0u - p3), pk(0u - p4, 0u - p6, 0u - rq, 0u - p10)};
}
TESSERA_FN u32 rocmfp4_unpack4_lut(u32 q, const RocmFp4Lut& l) {
    u32 m = q & 0x07070707u;
    return __builtin_amdgcn_perm(__builtin_amdgcn_perm(l.v3, l.v2, m), __builtin_amdgcn_perm(l.v1, l.v0, m), 0x03020100u | ((q & 0x08080808u) >> 1u));
}
TESSERA_FN uint2 rocmfp4_unpack8_i8(u32 w4) {
    constexpr RocmFp4Lut u = {0x03020100u, 0x0A080604u, 0xFDFEFF00u, 0xF6F8FAFCu};
    return make_uint2(rocmfp4_unpack4_lut(w4, u), rocmfp4_unpack4_lut(w4 >> 4u, u));
}
TESSERA_FN u32 rocmfp2_scaled_lut(u32 rq) {
    u32 p1 = (rq + 2u) >> 2u;
    return ((0u - rq) & 0xFFu) | (((0u - p1) & 0xFFu) << 8u) | ((p1 & 0xFFu) << 16u) | ((rq & 0xFFu) << 24u);
}
TESSERA_FN u32 rocmfp2_unpack4_i8(u32 b, u32 lut = 0x0401FFFCu) {
    return __builtin_amdgcn_perm(0u, lut, (b & 3u) | (((b >> 2u) & 3u) << 8u) | (((b >> 4u) & 3u) << 16u) | (((b >> 6u) & 3u) << 24u));
}
}  // namespace
#endif
