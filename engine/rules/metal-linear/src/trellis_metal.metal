// tessera:safe_math
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint TM_HEAD = 16u;
constant uint TM_INPUT_SIDE = 2u;
constant uint TM_SIDE_MASK = 0xFFFFu;
constant uint TM_PAGED = 0x80000000u;
constant uint TM_TABLE = 24u;
constant uint TM_MIX_TABLE = 24u;
constant uint TM_MIX_ROW = 16u;
constant uint TM_MCG = 0xCBAC1FEDu;
constant uint TM_MUL1 = 0x83DCD12Du;
constant uint TM_PMCG2 = 0xBCA14C51u;
constant uint TM_PMUL1X_1 = 0x13755EC1u;
constant uint TM_PMUL1X_2 = 0xF8D9B559u;
constant float TM_INV_SQRT128 = 0.08838834764831844f;
constant uint TM_XS_STRIDE = 132u;
constant uint TM_WS_STRIDE = 20u;
constant uint TM_PF_WS_STRIDE = 18u;
constant uint TM_MAX_GROUP_EXPERTS = 1024u;

enum TmBook : uint {
    TM_BOOK_MCG = 0u,
    TM_BOOK_MUL1 = 1u,
    TM_BOOK_PMCGX = 2u,
    TM_BOOK_PMUL1X_F16 = 3u,
    TM_BOOK_PMUL1X = 4u,
    TM_BOOK_MUL1_F16 = 5u,
    TM_BOOK_PMUL1X_I8 = 6u,
};

static inline constexpr bool tm_is_pair(uint book) {
    return book == TM_BOOK_PMCGX || book == TM_BOOK_PMUL1X_F16 || book == TM_BOOK_PMUL1X
        || book == TM_BOOK_PMUL1X_I8;
}

// The accumulator factor: f16 books use `128 * half(0x1EEE)`.
template <uint BOOK>
static inline constexpr float tm_book_scale() {
    return (BOOK == TM_BOOK_PMUL1X_F16 || BOOK == TM_BOOK_MUL1_F16) ? 0.8662109375f : 1.0f;
}

// Rounds four half values (|v| < 448) to E4M3.
static inline half4 tm_round_e4m3_4(half4 v) {
    uint2 m_bits = (as_type<uint2>(v) & 0x7C007C00u) + 0x1E001E00u;
    half4 m = max(as_type<half4>(m_bits), half4(3.0h));
    return (v + m) - m;
}

// Register 128-point Walsh-Hadamard transform across one SIMD group.
static inline void tm_wht128(thread float v[4], uint lane, float scale) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    for (uint mask = 1u; mask < 32u; mask <<= 1u) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        for (uint i = 0u; i < 4u; i++) {
            float peer = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = peer + sign * v[i];
        }
    }
    for (uint i = 0u; i < 4u; i++) v[i] *= scale;
}

// Precomputed E4M3 half weights for mul1 byte sums.
constant ushort TM_MUL1_LUT[1024] = {
    0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC300u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC280u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,
    0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC200u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC180u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,
    0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC100u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,
    0xC080u,0xC080u,0xC080u,0xC080u,0xC080u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xC000u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF80u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,
    0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBF00u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE80u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBE00u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD80u,0xBD00u,0xBD00u,0xBD00u,
    0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBD00u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC80u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBC00u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB80u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,0xBB00u,
    0xBB00u,0xBB00u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA80u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xBA00u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB980u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB900u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB880u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB800u,0xB780u,0xB780u,0xB780u,0xB780u,0xB780u,0xB700u,0xB700u,0xB700u,0xB700u,
    0xB680u,0xB680u,0xB680u,0xB680u,0xB680u,0xB600u,0xB600u,0xB600u,0xB600u,0xB600u,0xB580u,0xB580u,0xB580u,0xB580u,0xB500u,0xB500u,0xB500u,0xB500u,0xB500u,0xB480u,0xB480u,0xB480u,0xB480u,0xB400u,0xB400u,0xB400u,0xB400u,0xB380u,0xB380u,0xB300u,0xB300u,0xB300u,0xB280u,0xB280u,0xB200u,0xB200u,0xB180u,0xB180u,0xB180u,0xB100u,0xB100u,0xB080u,0xB080u,0xB000u,0xB000u,0xAF80u,0xAF00u,0xAE80u,0xAE00u,0xAD80u,0xAD80u,0xAD00u,0xAC80u,0xAC00u,0xAB00u,0xAA80u,0xA980u,0xA880u,0xA780u,0xA580u,0xA400u,0xA000u,0x9800u,0x1E00u,
    0x2200u,0x2480u,0x2680u,0x2800u,0x2900u,0x2A00u,0x2A80u,0x2B80u,0x2C00u,0x2C80u,0x2D00u,0x2D80u,0x2E00u,0x2E80u,0x2F00u,0x2F00u,0x2F80u,0x3000u,0x3080u,0x3080u,0x3080u,0x3100u,0x3100u,0x3180u,0x3180u,0x3200u,0x3200u,0x3200u,0x3280u,0x3280u,0x3300u,0x3300u,0x3380u,0x3380u,0x3380u,0x3400u,0x3400u,0x3400u,0x3480u,0x3480u,0x3480u,0x3480u,0x3480u,0x3500u,0x3500u,0x3500u,0x3500u,0x3580u,0x3580u,0x3580u,0x3580u,0x3580u,0x3600u,0x3600u,0x3600u,0x3600u,0x3600u,0x3680u,0x3680u,0x3680u,0x3680u,0x3700u,0x3700u,0x3700u,
    0x3700u,0x3700u,0x3780u,0x3780u,0x3780u,0x3780u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3800u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3880u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3900u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3980u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A00u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3A80u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,
    0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B00u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3B80u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C00u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3C80u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,0x3D00u,
    0x3D00u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3D80u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E00u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3E80u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,
    0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F00u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x3F80u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4000u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,
    0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4080u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,0x4100u,
    0x4100u,0x4100u,0x4100u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4180u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,
    0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4200u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4280u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,0x4300u,
};

// Decodes four mul1 E4M3 weights via half FMA.
static inline half4 tm_mul1_lut4(uint4 s) {
    half4 h = as_type<half4>(ushort4(s) | ushort4(0x6400u));
    return tm_round_e4m3_4(fma(h, half4(as_type<half>(ushort(0x1EEEu))),
                                  half4(as_type<half>(ushort(0xC931u)))));
}
static inline half4 tm_mul1_lut4_tg(uint4 s, threadgroup const ushort *lut) {
    return half4(as_type<half>(lut[s.x]), as_type<half>(lut[s.y]),
                 as_type<half>(lut[s.z]), as_type<half>(lut[s.w]));
}

static inline constexpr bool tm_uses_lut(uint book) {
    return book == TM_BOOK_MUL1 || book == TM_BOOK_PMUL1X;
}

static inline void tm_load_mul1_lut(threadgroup ushort *lut, uint tid) {
    #pragma unroll
    for (uint i = tid; i < 1024u; i += 256u) lut[i] = TM_MUL1_LUT[i];
}

template <uint BOOK>
static inline half4 tm_decode_quad(
    uint a, uint b, uint c, uint d, threadgroup const ushort *lut = nullptr) {
    if constexpr (BOOK == TM_BOOK_MUL1 || BOOK == TM_BOOK_MUL1_F16) {
        uint4 z = uint4(a, b, c, d) * TM_MUL1;
        uint4 t = (z & 0x00FF00FFu) + ((z >> 8u) & 0x00FF00FFu);
        uint4 s = (t & 0xFFFFu) + (t >> 16u);
        if constexpr (BOOK == TM_BOOK_MUL1_F16) {
            return as_type<half4>(ushort4(s) | ushort4(0x4800u)) - half4(11.984375h);
        }
        return lut ? tm_mul1_lut4_tg(s, lut) : tm_mul1_lut4(s);
    } else {
        uint4 h = ((uint4(a, b, c, d) * TM_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 h0 = as_type<half2>(h.x), h1 = as_type<half2>(h.y);
        half2 h2 = as_type<half2>(h.z), h3 = as_type<half2>(h.w);
        half4 lo = half4(h0.x, h1.x, h2.x, h3.x);
        half4 hi = half4(h0.y, h1.y, h2.y, h3.y);
        return tm_round_e4m3_4(lo + hi);
    }
}

static inline half4 tm_decode_pmcgx2(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 x = ((w * TM_MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint2 y = ((w * TM_PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return tm_round_e4m3_4(as_type<half4>(x) + as_type<half4>(y).yxwz);
}

// Crossed byte sums of two pmul1x pairs, in pair order.
static inline uint4 tm_pmul1x_sums(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 x1 = w * TM_PMUL1X_1;
    uint2 x2 = w * TM_PMUL1X_2;
    uint2 lo = (x1 & 0x00FF00FFu) + ((x1 >> 8u) & 0x00FF00FFu);
    uint2 hi = (x2 & 0x00FF00FFu) + ((x2 >> 8u) & 0x00FF00FFu);
    uint2 s0 = (lo & 0xFFFFu) + (hi >> 16u);
    uint2 s1 = (lo >> 16u) + (hi & 0xFFFFu);
    return uint4(s0.x, s1.x, s0.y, s1.y);
}

// The same sums, one pair per word.
static inline uint2 tm_pmul1x_f16_sums(uint w0, uint w1) {
    uint2 w = uint2(w0, w1);
    uint2 a = w * TM_PMUL1X_1;
    uint2 b = rotate(w * TM_PMUL1X_2, uint2(16u));
    return ((a & 0x00FF00FFu) + (b & 0x00FF00FFu))
        + (((a >> 8u) & 0x00FF00FFu) + ((b >> 8u) & 0x00FF00FFu));
}

// Exact `(sum - 510) / 128` via half `0x4800 | sum`.
static inline half4 tm_decode_pmul1x_f16_2(uint w0, uint w1) {
    half4 h = as_type<half4>(tm_pmul1x_f16_sums(w0, w1) | 0x48004800u);
    return h - half4(11.984375h);
}

// Two pairs as int8 `(S - 510) / 4`, ties to zero.
static inline vec<int8_t, 4> tm_decode_pmul1x_i8_2(uint w0, uint w1) {
    uint2 t = tm_pmul1x_f16_sums(w0, w1) + 0x00030003u;
    uint2 u = (((t + ((~t >> 9u) & 0x00010001u)) >> 2u) & 0x00FF00FFu) ^ 0x00800080u;
    return as_type<vec<int8_t, 4>>(ushort2(u | (u >> 8u)));
}

static inline half4 tm_decode_pmul1x2(uint w0, uint w1, threadgroup const ushort *lut = nullptr) {
    uint4 s = tm_pmul1x_sums(w0, w1);
    return lut ? tm_mul1_lut4_tg(s, lut) : tm_mul1_lut4(s);
}

template <uint BOOK>
static inline auto tm_decode_pair2(uint w0, uint w1, threadgroup const ushort *lut = nullptr) {
    if constexpr (BOOK == TM_BOOK_PMUL1X) return tm_decode_pmul1x2(w0, w1, lut);
    else if constexpr (BOOK == TM_BOOK_PMUL1X_F16) return tm_decode_pmul1x_f16_2(w0, w1);
    else if constexpr (BOOK == TM_BOOK_PMUL1X_I8) return tm_decode_pmul1x_i8_2(w0, w1);
    else return tm_decode_pmcgx2(w0, w1);
}

struct TmWordMap {
    ushort i0;
    ushort i1;
    ushort i2;
    uint sh;
};

template <uint K2, uint BOOK>
static inline TmWordMap tm_word_map(uint lane) {
    constexpr uint ring = 128u * K2;
    constexpr uint words = 4u * K2;
    uint b0 = tm_is_pair(BOOK) ? (K2 * (4u * lane + 1u) + ring - 20u) % ring
                               : ((8u * lane + 1u) * (K2 >> 1u) + ring - 16u) % ring;
    uint i0 = b0 >> 5u;
    uint i1 = (i0 + 1u) % words;
    return {ushort(i0), ushort(i1), ushort((i1 + 1u) % words), b0 & 31u};
}

template <uint BITS, uint OFF>
static inline uint tm_extract(uint hi, uint lo) {
    constexpr uint mask = (1u << BITS) - 1u;
    if constexpr (OFF == 0u) {
        return hi >> (32u - BITS);
    } else if constexpr (OFF <= 32u - BITS) {
        return extract_bits(hi, 32u - BITS - OFF, BITS);
    } else if constexpr (OFF >= 32u) {
        return extract_bits(lo, 64u - BITS - OFF, BITS);
    } else {
        return ((hi << (OFF - (32u - BITS))) | (lo >> (64u - BITS - OFF))) & mask;
    }
}

// Decodes a tile from ring words at offset `sh`.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_words(
    uint w0, uint w1, uint sh, uint rsh, uint rsh3, thread V &wa, thread V &wb,
    threadgroup const ushort *lut = nullptr, uint w2 = 0u) {
    if constexpr (tm_is_pair(BOOK)) {
        // Four 20-bit fields, `K2` bits apart.
        uint e0, e1, e2, e3;
        if constexpr (K2 == 8u) {
            e0 = ((w0 << 8u) | (w1 >> 24u)) & 0xFFFFFu;
            e1 = ((w0 << 16u) | (w1 >> 16u)) & 0xFFFFFu;
            e2 = extract_bits(w1, 8u, 20u);
            e3 = w1 & 0xFFFFFu;
        } else if constexpr (K2 == 6u) {
            // This book's offsets here are 2, 10, 18 or 26.
            uint hi = (w0 << sh) | (w1 >> rsh);
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 6u, 20u);
            e2 = hi & 0xFFFFFu;
            e3 = ((hi << 6u) & 0xFFFFFu) | ((w1 >> rsh3) & 0x3Fu);
        } else if constexpr (K2 == 4u) {
            uint hi = (sh == 0u) ? w0 : ((w0 << 16u) | (w1 >> 16u));
            e0 = hi >> 12u;
            e1 = extract_bits(hi, 8u, 20u);
            e2 = extract_bits(hi, 4u, 20u);
            e3 = hi & 0xFFFFFu;
        } else {
            uint hi = (w0 << sh) | (w1 >> rsh);
            uint lo = (K2 == 9u) ? ((w1 << sh) | (w2 >> rsh)) : (w1 << sh);
            e0 = tm_extract<20u, 0u>(hi, lo);
            e1 = tm_extract<20u, K2>(hi, lo);
            e2 = tm_extract<20u, 2u * K2>(hi, lo);
            e3 = tm_extract<20u, 3u * K2>(hi, lo);
        }
        wa = tm_decode_pair2<BOOK>(e0, e1, lut);
        wb = tm_decode_pair2<BOOK>(e2, e3, lut);
    } else if constexpr (K2 == 8u) {
        uint hi = (w0 << 20u) | (w1 >> 12u);
        wa = tm_decode_quad<BOOK>(
            hi >> 16u, extract_bits(hi, 12u, 16u), extract_bits(hi, 8u, 16u), w1 >> 16u, lut);
        wb = tm_decode_quad<BOOK>(
            extract_bits(w1, 12u, 16u), extract_bits(w1, 8u, 16u),
            extract_bits(w1, 4u, 16u), w1 & 0xFFFFu, lut);
    } else {
        constexpr uint K = K2 >> 1u;
        uint hi = (sh == 0u) ? w0 : ((w0 << sh) | (w1 >> rsh));
        uint lo;
        if constexpr (K > 4u) lo = (sh == 0u) ? w1 : ((w1 << sh) | (w2 >> rsh));
        else lo = w1 << sh;
        wa = tm_decode_quad<BOOK>(
            tm_extract<16u, 0u>(hi, lo), tm_extract<16u, K>(hi, lo),
            tm_extract<16u, 2u * K>(hi, lo), tm_extract<16u, 3u * K>(hi, lo), lut);
        wb = tm_decode_quad<BOOK>(
            tm_extract<16u, 4u * K>(hi, lo), tm_extract<16u, 5u * K>(hi, lo),
            tm_extract<16u, 6u * K>(hi, lo), tm_extract<16u, 7u * K>(hi, lo), lut);
    }
}

// Decodes one SIMD-held tile word.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_tile(
    uint raw, TmWordMap wm, thread V &wa, thread V &wb,
    const threadgroup ushort *lut = nullptr) {
    uint w0 = simd_shuffle(raw, wm.i0);
    uint w1 = (K2 == 8u) ? raw : simd_shuffle(raw, wm.i1);
    uint sh = (K2 == 8u) ? 20u : wm.sh;
    tm_decode_words<K2, BOOK>(w0, w1, sh, 32u - sh, 26u - sh, wa, wb, lut);
}

// Loads direct L1 bit window for PMCGX K2=4 or K2=6.
template <uint K2>
static inline void tm_load_pmcgx_hilo(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread uint &hi, thread uint &lo) {
    if constexpr (K2 == 4u) {
        device const ushort *t16 = (device const ushort *)tp;
        hi = (uint(t16[pswap]) << 16u) | uint(t16[lswap]);
        lo = 0u;
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint w0 = t32[wm.i0], w1 = t32[wm.i1];
        hi = (w0 << wm.sh) | (w1 >> rsh);
        lo = w1 << wm.sh;
    }
}

// Decodes two pair-book quads from direct L1 bit window.
template <uint K2, uint BOOK>
static inline void tm_decode_pmcgx_hilo(uint hi, uint lo, thread half4 &wa, thread half4 &wb) {
    if constexpr (K2 == 4u) {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 8u, 20u));
        wb = tm_decode_pair2<BOOK>(extract_bits(hi, 4u, 20u), hi & 0xFFFFFu);
    } else {
        wa = tm_decode_pair2<BOOK>(hi >> 12u, extract_bits(hi, 6u, 20u));
        wb = tm_decode_pair2<BOOK>(hi & 0xFFFFFu, ((hi << 6u) | (lo >> 26u)) & 0xFFFFFu);
    }
}

// Direct L1 tile decoder without simd_shuffle.
template <uint K2, uint BOOK>
static inline void tm_decode_tile_direct(
    device const uchar *tp, TmWordMap wm, uint rsh, uint lswap, uint pswap,
    thread half4 &wa, thread half4 &wb, threadgroup const ushort *lut = nullptr) {
    if constexpr (tm_is_pair(BOOK) && (K2 == 4u || K2 == 6u)) {
        uint hi, lo;
        tm_load_pmcgx_hilo<K2>(tp, wm, rsh, lswap, pswap, hi, lo);
        tm_decode_pmcgx_hilo<K2, BOOK>(hi, lo, wa, wb);
    } else {
        device const uint *t32 = (device const uint *)tp;
        uint sh = (K2 == 8u) ? 20u : wm.sh;
        uint w2 = (K2 > 8u) ? t32[wm.i2] : 0u;
        tm_decode_words<K2, BOOK>(t32[wm.i0], t32[wm.i1], sh, 32u - sh, 26u - sh, wa, wb, lut, w2);
    }
}

// Weight blocks split `p` of `ks` reads for output `ob`.
struct TmWalk {
    uint blocks;
    uint first;
    ulong stride;
    device const uchar *at;
};

template <uint K2>
static inline TmWalk tm_walk(device const uchar *w, uint n, uint k, uint ks, uint ob, uint p) {
    uint total = k >> 7u;
    uint base_b = total / ks;
    uint rem_b = total % ks;
    uint blocks = base_b + (p < rem_b ? 1u : 0u);
    uint first = p * base_b + min(p, rem_b);
    uint side = *(device const uint *)(w + 8u);
    bool input_side = (side & TM_SIDE_MASK) == TM_INPUT_SIDE;
    device const uchar *base =
        (side & TM_PAGED) ? (w + *(device const ulong *)(w + TM_TABLE)) : (w + TM_HEAD);
    ulong local = input_side ? (ulong(first) * (n >> 1u) + ulong(ob) * 64u)
                             : (ulong(ob) * (k >> 1u) + ulong(first) * 64u);
    ulong stride = (input_side ? ulong(n >> 1u) : 64ull) * ulong(16u * K2);
    return {blocks, first, stride, base + local * (16u * K2)};
}

// Scales four inputs by `sc`, then rotates by Hadamard.
static inline float4 tm_turn_in(float4 x, float4 sc, uint lane) {
    float v[4] = {x.x * sc.x, x.y * sc.y, x.z * sc.z, x.w * sc.w};
    tm_wht128(v, lane, TM_INV_SQRT128);
    return float4(v[0], v[1], v[2], v[3]);
}

// Rotates four outputs by Hadamard, then scales by `sc`.
static inline float4 tm_turn_out(float4 y, float4 sc, uint lane) {
    float v[4] = {y.x, y.y, y.z, y.w};
    tm_wht128(v, lane, TM_INV_SQRT128);
    return float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
}

static inline void tm_put4(threadgroup float *dst, float4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}
static inline void tm_put4(threadgroup half *dst, float4 v) {
    half4 h = half4(v);
    dst[0] = h.x; dst[1] = h.y; dst[2] = h.z; dst[3] = h.w;
}

static inline float4 tm_get4(threadgroup const float *src) {
    return float4(src[0], src[1], src[2], src[3]);
}

static inline void tm_put_swiz(threadgroup half *dst, half4 v) {
    dst[0] = v.x; dst[1] = v.y; dst[4] = v.z; dst[5] = v.w;
}

// Loads packed tile words for lane `lane`.
template <uint K2>
static inline void tm_fetch_tile(
    device const uint *tiles, uint at, uint lane, TmWordMap wm,
    thread uint &a, thread uint &b, thread uint &c) {
    if constexpr (K2 == 8u) {
        a = tiles[at + lane];
    } else {
        a = tiles[at + wm.i0];
        b = tiles[at + wm.i1];
        if constexpr (K2 > 8u) c = tiles[at + wm.i2];
    }
}

// Decodes fetched tile words into two weight quads.
template <uint K2, uint BOOK, typename V>
static inline void tm_decode_fetched(
    uint a, uint b, uint c, TmWordMap wm, uint sh, uint rsh, uint rsh3,
    thread V &wa, thread V &wb, threadgroup const ushort *lut = nullptr) {
    if constexpr (K2 == 8u) tm_decode_tile<8u, BOOK>(a, wm, wa, wb, lut);
    else tm_decode_words<K2, BOOK>(a, b, sh, rsh, rsh3, wa, wb, lut, (K2 > 8u) ? c : 0u);
}

// Stages four input blocks per barrier, then streams their tiles.
template <uint K2, uint BOOK>
static inline void tm_dec1_run(
    device const float *x, device const float *scale, bool turned, TmWalk walk, TmWordMap wm,
    uint simd, uint lane, threadgroup half xs[4][128], thread float &acc0, thread float &acc1,
    threadgroup const ushort *lut = nullptr) {
    constexpr uint tw = 4u * K2;
    uint rr = lane & 3u, put = ((lane >> 2u) << 4u) + ((lane & 1u) << 3u) + (lane & 2u);
    uint sh = (K2 == 8u) ? 20u : wm.sh, rsh = 32u - sh, rsh3 = 26u - sh;
    device const uchar *gb = walk.at;
    for (uint c0 = 0u; c0 < walk.blocks; c0 += 4u) {
        uint nb = min(4u, walk.blocks - c0);
        if (c0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd < nb) {
            uint col = ((c0 + simd) << 7u) + (lane << 2u);
            float4 v = *(device const float4 *)(x + col);
            if (turned) v = tm_turn_in(v, *(device const float4 *)(scale + col), lane);
            tm_put_swiz(&xs[simd][put], half4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < nb; b++) {
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            device const uint *tiles = (device const uint *)gb;
            uint ra[8], rb[8], rc[8];
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                tm_fetch_tile<K2>(tiles, (u * 8u + simd) * tw, lane, wm, ra[u], rb[u], rc[u]);
            }
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                half4 wa, wb;
                tm_decode_fetched<K2, BOOK>(ra[u], rb[u], rc[u], wm, sh, rsh, rsh3, wa, wb, lut);
                half4 xv = *(threadgroup const half4 *)(&xs[b][u * 16u + (rr << 2u)]);
                h0 = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0));
                h1 = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1));
            }
            acc0 += float(h0.x) + float(h0.y);
            acc1 += float(h1.x) + float(h1.y);
            gb += walk.stride;
        }
    }
}

static inline float4 tm_from_bf16_4(ushort4 q) {
    return as_type<float4>(uint4(q) << 16u);
}

static inline ushort4 tm_to_bf16_4(float4 v) {
    uint4 b = as_type<uint4>(v);
    return ushort4((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static inline ushort tm_to_bf16_1(float v) {
    uint b = as_type<uint>(v);
    return ushort((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}

static inline float4 tm_load_x4(device const float *x, ulong off, bool bf16) {
    if (bf16) return tm_from_bf16_4(*(device const ushort4 *)((device const ushort *)x + off));
    return *(device const float4 *)(x + off);
}

static inline void tm_store_y4(device float *out, ulong off, float4 v, bool bf16) {
    if (bf16) *(device ushort4 *)((device ushort *)out + off) = tm_to_bf16_4(v);
    else *(device float4 *)(out + off) = v;
}

// Stages input block `b` for every `step`-th row.
template <uint TM, bool INDEXED, typename E, uint XS_S>
static inline void tm_pf_stage(
    device const float *x, device const float *su, uint k, uint b, uint r0, uint nr,
    uint repeat, bool turned, uint simd, uint step, uint lane,
    threadgroup E xs[TM * 8u][XS_S], threadgroup const uint *row_ids, bool x_bf16 = false) {
    uint col = (b << 7u) + (lane << 2u);
    float4 sc = turned ? *(device const float4 *)(su + col) : float4(1.0f);
    for (uint r = simd; r < TM * 8u; r += step) {
        float4 v = float4(0.0f);
        if (r < nr) {
            uint xr = INDEXED ? (row_ids[r] / repeat) : (r0 + r);
            v = tm_load_x4(x, ulong(xr) * k + col, x_bf16);
            if (turned) v = tm_turn_in(v, sc, lane);
        }
        tm_put4(&xs[r][lane << 2u], v);
    }
}

// Exact erf-GELU matching codegen f_erf_val.
static inline float4 tm_gelu4(float4 x) {
    float4 z = x * 0.7071067811865475f;
    float4 a = abs(z);
    float4 t = 1.0f / (1.0f + 0.3275911f * a);
    float4 p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t
        + 0.254829592f) * t;
    float4 m = 1.0f - p * exp(-(a * a));
    return 0.5f * x * (1.0f + select(m, -m, z < 0.0f));
}

static inline float4 tm_epi_act4(float4 y, uint epi) {
    if (epi & 2u) return tm_gelu4(y);
    if (epi & 4u) {
        float4 u = clamp(0.7978846f * (y + 0.044715f * y * y * y), -8.0f, 8.0f);
        return 0.5f * y * (1.0f + tanh(u));
    }
    return y;
}

// Hoisted half4 input transform for prefill.
kernel void tm_turn_in_pf(
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]], constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    if (row >= m) {
        if (turned & 2u) out[(ulong(row) * k + col) >> 2u] = half4(0.0h);
        return;
    }
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (turned & 4u) != 0u);
    if (turned & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    out[(ulong(row) * k + col) >> 2u] = half4(xv);
}

// Pre-swizzled half4 input transform for M <= 8 decode.
kernel void tm_turn_in_swiz(
    device const float *x [[buffer(0)]], device const float *suh [[buffer(1)]],
    device half4 *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &k [[buffer(4)]], constant uint &turned [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint simd = tid >> 5u, lane = tid & 31u, row = tg.y * 8u + simd, blk = tg.x;
    if (row >= m || blk >= (k >> 7u)) return;
    uint col = (blk << 7u) + (lane << 2u);
    float4 xv = tm_load_x4(x, ulong(row) * k + col, (turned & 4u) != 0u);
    if (turned & 1u) xv = tm_turn_in(xv, *(device const float4 *)(suh + col), lane);
    half2 a0 = half2(half(xv.x), half(xv.y));
    half2 a1 = half2(half(xv.z), half(xv.w));
    half2 b0 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a0), ushort(2u)));
    half2 b1 = as_type<half2>(simd_shuffle_xor(as_type<uint>(a1), ushort(2u)));
    uint wu = lane >> 2u;
    uint whi = (lane >> 1u) & 1u;
    uint rr = ((lane & 1u) << 1u) | whi;
    half4 packed = whi ? half4(b1, a1) : half4(a0, b0);
    out[ulong(blk * m + row) * 32u + (wu << 2u) + rr] = packed;
}

// Accumulates one tile into half2 decode accumulators.
template <uint M>
static inline void tm_dec_fma(
    device const half4 *xb, uint u, half4 wa, half4 wb,
    thread half2 h0[M], thread half2 h1[M]) {
    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        half4 xv = xb[r * 32u + (u << 2u)];
        h0[r] = fma(xv.xy, wa.xy, fma(xv.zw, wa.zw, h0[r]));
        h1[r] = fma(xv.xy, wb.xy, fma(xv.zw, wb.zw, h1[r]));
    }
}

// Barrier-free low-register decode for M in 1..=8.
template <uint K2, uint BOOK, uint M>
static inline void tm_decM_swiz_body(
    device const half4 *xh4, device const uchar *w, device const float *svh,
    device const float *bias, device float *out,
    uint n, uint k, uint ks, uint turned, uint tg_x, uint tid,
    threadgroup float os[M < 4u ? M : 4u][128],
    threadgroup ushort *mul1_lut = nullptr) {
    constexpr uint tb = 16u * K2;
    uint nblk = n >> 7u, ob = tg_x % nblk, p = tg_x / nblk;
    if (ob >= nblk || p >= ks) return;
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<K2>(w, n, k, ks, ob, p);
    bool turn_out = (turned & 2u) != 0u, scale_out = (turned & 4u) != 0u;
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    if constexpr (BOOK == TM_BOOK_MUL1 && M == 8u) {
        if (mul1_lut) {
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) mul1_lut[tid * 4u + j] = TM_MUL1_LUT[tid * 4u + j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float acc0[M], acc1[M];
    #pragma unroll
    for (uint r = 0u; r < M; r++) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

    for (uint b = 0u; b < walk.blocks; b++) {
        half2 h0[M], h1[M];
        #pragma unroll
        for (uint r = 0u; r < M; r++) { h0[r] = half2(0.0h); h1[r] = half2(0.0h); }
        device const half4 *xb = xh4 + ulong((walk.first + b) * M) * 32u + rr;
        if constexpr (tm_is_pair(BOOK) && (K2 == 4u || K2 == 6u) && M <= 2u) {
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                uint hi, lo;
                tm_load_pmcgx_hilo<K2>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
                half4 wa, wb;
                tm_decode_pmcgx_hilo<K2, BOOK>(hi, lo, wa, wb);
                tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
            }
        } else if constexpr (tm_is_pair(BOOK) && K2 == 4u && M == 3u) {
            #pragma unroll(4)
            for (uint u = 0u; u < 8u; u++) {
                uint hi, lo;
                tm_load_pmcgx_hilo<4u>(gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, hi, lo);
                half4 wa, wb;
                tm_decode_pmcgx_hilo<4u, BOOK>(hi, lo, wa, wb);
                tm_dec_fma<3u>(xb, u, wa, wb, h0, h1);
            }
        } else if constexpr (K2 == 8u) {
            device const uint *tiles = (device const uint *)gb;
            constexpr uint CHUNK = (M <= 4u) ? 8u : 4u;
            for (uint u0 = 0u; u0 < 8u; u0 += CHUNK) {
                uint rw[CHUNK];
                #pragma unroll
                for (uint j = 0u; j < CHUNK; j++) rw[j] = tiles[((u0 + j) * 8u + simd) * 32u + lane];
                #pragma unroll
                for (uint j = 0u; j < CHUNK; j++) {
                    half4 wa, wb;
                    tm_decode_tile<8u, BOOK>(rw[j], wm, wa, wb, mul1_lut);
                    tm_dec_fma<M>(xb, u0 + j, wa, wb, h0, h1);
                }
            }
        } else {
            for (uint u = 0u; u < 8u; u++) {
                half4 wa, wb;
                tm_decode_tile_direct<K2, BOOK>(
                    gb + (u * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb,
                    (BOOK == TM_BOOK_MUL1 && M == 8u) ? mul1_lut : nullptr);
                tm_dec_fma<M>(xb, u, wa, wb, h0, h1);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < M; r++) {
            acc0[r] += float(h0[r].x) + float(h0[r].y);
            acc1[r] += float(h1[r].x) + float(h1[r].y);
        }
        gb += walk.stride;
    }

    #pragma unroll
    for (uint r = 0u; r < M; r++) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1u));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(2u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1u));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(2u));
        acc0[r] *= tm_book_scale<BOOK>();
        acc1[r] *= tm_book_scale<BOOK>();
    }

    uint lcol = (simd << 4u) + cc;
    uint epi = (turned >> 4u) & 7u;
    bool y_bf16 = (turned & 512u) != 0u;
    bool bias_bf16 = (turned & 1024u) != 0u;
    if (ks > 1u) {
        if (rr == 0u) {
            device float *pp = out + (ulong(ob) * ks + p) * M * 128u;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                pp[ulong(r) * 128u + lcol] = acc0[r];
                pp[ulong(r) * 128u + lcol + 8u] = acc1[r];
            }
        }
    } else if (!turn_out) {
        if (rr == 0u) {
            uint c0 = (ob << 7u) + lcol;
            uint c1 = c0 + 8u;
            float b0 = (epi & 1u) ? (bias_bf16 ? as_type<float>(uint(((device const ushort *)bias)[c0]) << 16u) : bias[c0]) : 0.0f;
            float b1 = (epi & 1u) ? (bias_bf16 ? as_type<float>(uint(((device const ushort *)bias)[c1]) << 16u) : bias[c1]) : 0.0f;
            #pragma unroll
            for (uint r = 0u; r < M; r++) {
                float4 v = tm_epi_act4(float4(acc0[r] + b0, acc1[r] + b1, 0.0f, 0.0f), epi);
                if (y_bf16) {
                    device ushort *obuf = (device ushort *)out;
                    obuf[ulong(r) * n + c0] = tm_to_bf16_1(v.x);
                    obuf[ulong(r) * n + c1] = tm_to_bf16_1(v.y);
                } else {
                    out[ulong(r) * n + c0] = v.x;
                    out[ulong(r) * n + c1] = v.y;
                }
            }
        }
    } else {
        constexpr uint OS_R = (M < 4u) ? M : 4u;
        uint base = (ob << 7u) + (lane << 2u);
        float4 sc = (scale_out && simd < OS_R) ? *(device const float4 *)(svh + base) : float4(1.0f);
        float4 b4 = ((epi & 1u) && simd < OS_R) ? tm_load_x4(bias, base, bias_bf16) : float4(0.0f);
        #pragma unroll
        for (uint r0 = 0u; r0 < M; r0 += OS_R) {
            if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rr == 0u) {
                #pragma unroll
                for (uint dr = 0u; dr < OS_R; dr++) {
                    if (r0 + dr < M) {
                        os[dr][lcol] = acc0[r0 + dr];
                        os[dr][lcol + 8u] = acc1[r0 + dr];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd < OS_R && r0 + simd < M) {
                float4 y = tm_turn_out(tm_get4(&os[simd][lane << 2u]), sc, lane);
                tm_store_y4(out, ulong(r0 + simd) * n + base, tm_epi_act4(y + b4, epi), y_bf16);
            }
        }
    }
}

// Stages one tile and runs 8x8 MMA substeps.
template <uint TM, uint WS_STRIDE, uint XS_STRIDE>
static inline void tm_pf_mma_step(
    threadgroup half *wown, uint wt0, uint wt1, half4 wa, half4 wb,
    threadgroup const half *xs, uint u, thread simdgroup_float8x8 acc[TM][2]) {
    *(threadgroup half2 *)(wown + wt0) = wa.xy;
    *(threadgroup half2 *)(wown + wt0 + 8u) = wa.zw;
    *(threadgroup half2 *)(wown + wt1) = wb.xy;
    *(threadgroup half2 *)(wown + wt1 + 8u) = wb.zw;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
        simdgroup_half8x8 tb0, tb1;
        simdgroup_load(tb0, wown + k8, WS_STRIDE, ulong2(0ul), true);
        simdgroup_load(tb1, wown + 8u * WS_STRIDE + k8, WS_STRIDE, ulong2(0ul), true);
        #pragma unroll
        for (uint tm = 0u; tm < TM; tm++) {
            simdgroup_half8x8 ta;
            simdgroup_load(ta, xs + (tm * 8u) * XS_STRIDE + u * 16u + k8, XS_STRIDE);
            simdgroup_multiply_accumulate(acc[tm][0], ta, tb0, acc[tm][0]);
            simdgroup_multiply_accumulate(acc[tm][1], ta, tb1, acc[tm][1]);
        }
    }
}

// Runs `NU` decoded weight tiles against staged `xs`.
template <uint K2, uint BOOK, uint TM, uint XS_S, uint NU>
static inline void tm_pf_kchunk(
    device const uchar *gb, uint u0, uint simd, uint lane, TmWordMap wm,
    uint rsh, uint lswap, uint pswap, threadgroup half *wown, uint wt0, uint wt1,
    threadgroup const half *xs, thread simdgroup_float8x8 acc[TM][2]) {
    constexpr uint tb = 16u * K2;
    if constexpr (K2 == 8u && TM <= 2u) {
        device const uint *tiles = (device const uint *)gb;
        uint rw[NU];
        #pragma unroll
        for (uint j = 0u; j < NU; j++) rw[j] = tiles[((u0 + j) * 8u + simd) * 32u + lane];
        #pragma unroll
        for (uint j = 0u; j < NU; j++) {
            half4 wa, wb;
            tm_decode_tile<8u, BOOK>(rw[j], wm, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
        }
    } else if constexpr (K2 == 8u) {
        device const uint *tiles = (device const uint *)gb;
        uint rw = tiles[(u0 * 8u + simd) * 32u + lane];
        for (uint j = 0u; j < NU; j++) {
            uint rw_nxt = (j + 1u < NU) ? tiles[((u0 + j + 1u) * 8u + simd) * 32u + lane] : 0u;
            half4 wa, wb;
            tm_decode_tile<8u, BOOK>(rw, wm, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
            rw = rw_nxt;
        }
    } else {
        for (uint j = 0u; j < NU; j++) {
            half4 wa, wb;
            tm_decode_tile_direct<K2, BOOK>(gb + ((u0 + j) * 8u + simd) * tb, wm, rsh, lswap, pswap, wa, wb);
            tm_pf_mma_step<TM, TM_PF_WS_STRIDE, XS_S>(wown, wt0, wt1, wa, wb, xs, j, acc);
        }
    }
}

template <uint TM> static inline void tm_zero_acc(thread simdgroup_float8x8 acc[TM][2]) {
    for (uint tm = 0u; tm < TM; tm++) acc[tm][0] = acc[tm][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
}
// Dense prefill matmul with 8x8 half->f32 simdgroup MMA.
template <uint K2, uint BOOK, uint TM, bool HALF_IN, uint XS_S = TM_XS_STRIDE>
static inline void tm_pf_dense_body(
    device const float *x, device const uchar *w, device const float *suh, device const float *svh,
    device const float *bias, device float *out, uint m, uint n, uint k, uint ks, uint turned,
    uint tg_x, uint tg_y, uint tid,
    threadgroup half xs[TM * 8u][XS_S], threadgroup half ws[8][16 * TM_PF_WS_STRIDE]) {
    constexpr uint bm = TM * 8u;
    uint nblk = n >> 7u, ob = tg_x % nblk, p = tg_x / nblk, r0 = tg_y * bm;
    if (ob >= nblk || p >= ks || r0 >= m) return;
    uint nr = min(bm, m - r0);
    uint simd = tid >> 5u, lane = tid & 31u, cc = lane >> 2u, rr = lane & 3u;
    TmWalk walk = tm_walk<K2>(w, n, k, ks, ob, p);
    bool turn_in = !HALF_IN && ((turned & 1u) != 0u);
    device const uchar *gb = walk.at;
    TmWordMap wm = tm_word_map<K2, BOOK>(lane);
    uint rsh = 32u - wm.sh, lswap = lane ^ 1u, pswap = ((lane + 31u) & 31u) ^ 1u;
    simdgroup_float8x8 acc[TM][2];
    tm_zero_acc<TM>(acc);
    uint wt0 = cc * TM_PF_WS_STRIDE + (rr << 1u), wt1 = (cc + 8u) * TM_PF_WS_STRIDE + (rr << 1u);
    threadgroup half *wown = ws[simd];

    for (uint b = 0u; b < walk.blocks; b++) {
        uint kb = walk.first + b;
        if constexpr (HALF_IN && XS_S < 128u) {
            device const half *xh = (device const half *)x;
            uint r_off = lane >> 4u, c_off = (lane & 15u) << 2u;
            for (uint kh = 0u; kh < 2u; kh++) {
                if (b > 0u || kh > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                uint col = (kb << 7u) + (kh << 6u) + c_off;
                for (uint r = simd * 2u + r_off; r < bm; r += 16u)
                    *(threadgroup half4 *)(&xs[r][c_off]) =
                        (r < nr) ? *(device const half4 *)(xh + ulong(r0 + r) * k + col) : half4(0.0h);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm_pf_kchunk<K2, BOOK, TM, XS_S, 4u>(
                    gb, kh * 4u, simd, lane, wm, rsh, lswap, pswap, wown, wt0, wt1, &xs[0][0], acc);
            }
        } else {
            if (b > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (HALF_IN) {
                device const half *xh = (device const half *)x;
                uint col = (kb << 7u) + (lane << 2u);
                for (uint r = simd; r < bm; r += 8u)
                    *(threadgroup half4 *)(&xs[r][lane << 2u]) =
                        (r < nr) ? *(device const half4 *)(xh + ulong(r0 + r) * k + col) : half4(0.0h);
            } else {
                tm_pf_stage<TM, false, half, XS_S>(
                    x, suh, k, kb, r0, nr, 1u, turn_in, simd, 8u, lane, xs, nullptr, (turned & 256u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm_pf_kchunk<K2, BOOK, TM, XS_S, 8u>(
                gb, 0u, simd, lane, wm, rsh, lswap, pswap, wown, wt0, wt1, &xs[0][0], acc);
        }
        gb += walk.stride;
    }

    threadgroup float *os = (threadgroup float *)&xs[0][0];
    uint base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 2u) != 0u, rot_out = HALF_IN && ((turned & 128u) != 0u);
    bool y_bf16 = (turned & 512u) != 0u, bias_bf16 = (turned & 1024u) != 0u;
    uint epi = (turned >> 4u) & 7u;
    float4 sc = ((turned & 4u) != 0u) ? *(device const float4 *)(svh + base) : float4(1.0f);
    float4 b4 = (epi & 1u) ? tm_load_x4(bias, base, bias_bf16) : float4(0.0f);
    float4 sn = rot_out ? *(device const float4 *)(suh + base) : float4(1.0f);
    for (uint tm = 0u; tm < TM; tm++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc[tm][0], os + simd * 16u, 128u);
        simdgroup_store(acc[tm][1], os + simd * 16u + 8u, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r = tm * 8u + simd;
        if (r < nr) {
            float4 y = tm_get4(os + simd * 128u + (lane << 2u)) * tm_book_scale<BOOK>();
            if (ks > 1u) {
                *(device float4 *)(out + (ulong(ob) * ks + p) * m * 128u + ulong(r0 + r) * 128u
                    + (lane << 2u)) = y;
            } else {
                if (turn_out) y = tm_turn_out(y, sc, lane);
                float4 v = tm_epi_act4(y + b4, epi);
                if (rot_out) {
                    v = tm_turn_in(v, sn, lane);
                    *(device half4 *)((device half *)out + ulong(r0 + r) * n + base) = half4(v);
                } else {
                    tm_store_y4(out, ulong(r0 + r) * n + base, v, y_bf16);
                }
            }
        }
    }
}

#define TM_ARGS \
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], \
    device const float *suh [[buffer(2)]], device const float *svh [[buffer(3)]], \
    device float *out [[buffer(4)]], constant uint &m [[buffer(5)]], \
    constant uint &n [[buffer(6)]], constant uint &k [[buffer(7)]], \
    constant uint &ks [[buffer(8)]], constant uint &bits [[buffer(9)]], \
    constant uint &book [[buffer(10)]], constant uint &turned [[buffer(11)]], \
    device const float *bias [[buffer(12)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define TM_DEC_DEF(NAME, K, BOOK, M) \
    kernel void NAME(TM_ARGS) { \
        (void)m; (void)suh; (void)bits; (void)book; \
        threadgroup float os[(M) < 4u ? (M) : 4u][128]; \
        threadgroup ushort lut[((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? 1024u : 1u]; \
        tm_decM_swiz_body<K, BOOK, M>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, os, \
            ((BOOK) == TM_BOOK_MUL1 && (M) == 8u) ? lut : nullptr); \
    }

#define TM_PF_SH(TM, HI) \
    constexpr uint xs_s = ((HI) && (TM) == 8u) ? 68u : TM_XS_STRIDE; \
    threadgroup half xs[(TM) * 8u][xs_s]; threadgroup half ws[8][16 * TM_PF_WS_STRIDE];

#define TM_PF_DEF(NAME, K2, BOOK, TM, HI) \
    kernel void NAME(TM_ARGS) { \
        (void)bits; (void)book; TM_PF_SH(TM, HI) \
        tm_pf_dense_body<K2, BOOK, TM, HI, xs_s>(x, w, suh, svh, bias, out, m, n, k, ks, turned, tg.x, tg.y, tid, xs, ws); \
    }

// One book and width: decode `d1..d8`, prefill `pf16..pf64`.
#define TM_DENSE_SET(PFX, KN, K2, BOOK) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d1, K2, BOOK, 1u) TM_DEC_DEF(tm_##PFX##_##KN##_d2, K2, BOOK, 2u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d3, K2, BOOK, 3u) TM_DEC_DEF(tm_##PFX##_##KN##_d4, K2, BOOK, 4u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d5, K2, BOOK, 5u) TM_DEC_DEF(tm_##PFX##_##KN##_d6, K2, BOOK, 6u) \
    TM_DEC_DEF(tm_##PFX##_##KN##_d7, K2, BOOK, 7u) TM_DEC_DEF(tm_##PFX##_##KN##_d8, K2, BOOK, 8u) \
    TM_PF_DEF(tm_##PFX##_##KN##_pf16, K2, BOOK, 2u, false) \
    TM_PF_DEF(tm_##PFX##_##KN##_pf32, K2, BOOK, 4u, true) \
    TM_PF_DEF(tm_##PFX##_##KN##_pf64, K2, BOOK, 8u, true)
#define TM_DENSE_BOOK(PFX, BOOK) \
    TM_DENSE_SET(PFX, k2, 4u, BOOK) TM_DENSE_SET(PFX, k3, 6u, BOOK) TM_DENSE_SET(PFX, k4, 8u, BOOK)
TM_DENSE_BOOK(mcg, TM_BOOK_MCG) TM_DENSE_BOOK(mul1, TM_BOOK_MUL1)
TM_DENSE_BOOK(pmcgx, TM_BOOK_PMCGX) TM_DENSE_BOOK(pmul1xf16, TM_BOOK_PMUL1X_F16)
TM_DENSE_SET(pmul1xf16, k2p5, 5u, TM_BOOK_PMUL1X_F16)

#define TM_DISPATCH_K2(BOOK, VAL, CALL, ...) \
    if ((VAL) == 4u) { CALL(4u, BOOK, __VA_ARGS__); } \
    else if ((VAL) == 6u) { CALL(6u, BOOK, __VA_ARGS__); } \
    else if ((VAL) == 8u) { CALL(8u, BOOK, __VA_ARGS__); } \
    else { \
        if constexpr (tm_is_pair(BOOK)) { \
            if ((VAL) == 3u) { CALL(3u, BOOK, __VA_ARGS__); } \
            else if ((VAL) == 5u) { CALL(5u, BOOK, __VA_ARGS__); } \
            else { if constexpr ((BOOK) == TM_BOOK_PMUL1X_F16) { CALL(9u, BOOK, __VA_ARGS__); } } \
        } else if constexpr ((BOOK) == TM_BOOK_MUL1_F16) { \
            if ((VAL) == 10u) { CALL(10u, BOOK, __VA_ARGS__); } \
            else { CALL(12u, BOOK, __VA_ARGS__); } \
        } \
    }

#define TM_BOOK_SWITCH(CALL, ...) \
    if (book == TM_BOOK_PMCGX) { CALL(TM_BOOK_PMCGX, __VA_ARGS__) } \
    else if (book == TM_BOOK_PMUL1X) { CALL(TM_BOOK_PMUL1X, __VA_ARGS__) } \
    else if (book == TM_BOOK_PMUL1X_F16) { CALL(TM_BOOK_PMUL1X_F16, __VA_ARGS__) } \
    else if (book == TM_BOOK_MUL1) { CALL(TM_BOOK_MUL1, __VA_ARGS__) } \
    else { CALL(TM_BOOK_MCG, __VA_ARGS__) }

#define TM_CALL_DM(K2, BOOK, M) \
    tm_decM_swiz_body<K2, BOOK, M>((device const half4 *)x, w, svh, bias, out, n, k, ks, turned, tg.x, tid, os)
#define TM_DISPATCH_K_DM(BOOK, M) TM_DISPATCH_K2(BOOK, bits, TM_CALL_DM, M)
#define TM_GEN_DM(M) \
    kernel void tm_gen_any_d##M(TM_ARGS) { \
        (void)m; (void)suh; threadgroup float os[(M##u) < 4u ? (M##u) : 4u][128]; \
        TM_BOOK_SWITCH(TM_DISPATCH_K_DM, M##u) \
    }
TM_GEN_DM(1) TM_GEN_DM(2) TM_GEN_DM(3) TM_GEN_DM(4)
TM_GEN_DM(5) TM_GEN_DM(6) TM_GEN_DM(7) TM_GEN_DM(8)

#define TM_CALL_PF(K2, BOOK, TM, HI) \
    tm_pf_dense_body<K2, BOOK, TM, HI, xs_s>(x, w, suh, svh, bias, out, m, n, k, ks, turned, tg.x, tg.y, tid, xs, ws)
#define TM_DISPATCH_PF(BOOK, TM, HI) TM_DISPATCH_K2(BOOK, bits, TM_CALL_PF, TM, HI)
#define TM_GEN_PF(NAME, TM, HI) \
    kernel void NAME(TM_ARGS) { \
        TM_PF_SH(TM, HI) TM_BOOK_SWITCH(TM_DISPATCH_PF, TM, HI) \
    }
TM_GEN_PF(tm_gen_any_pf16, 2u, false) TM_GEN_PF(tm_gen_any_pf32, 4u, true) TM_GEN_PF(tm_gen_any_pf64, 8u, true)

#define TM_M1F_DM(M) \
    kernel void tm_m1f_any_d##M(TM_ARGS) { \
        (void)m; (void)suh; (void)book; threadgroup float os[(M##u) < 4u ? (M##u) : 4u][128]; \
        TM_DISPATCH_K_DM(TM_BOOK_MUL1_F16, M##u) \
    }
TM_M1F_DM(1) TM_M1F_DM(2) TM_M1F_DM(3) TM_M1F_DM(4)
TM_M1F_DM(5) TM_M1F_DM(6) TM_M1F_DM(7) TM_M1F_DM(8)

#define TM_M1F_PF(NAME, TM, HI) \
    kernel void NAME(TM_ARGS) { \
        (void)book; TM_PF_SH(TM, HI) TM_DISPATCH_PF(TM_BOOK_MUL1_F16, TM, HI) \
    }
TM_M1F_PF(tm_m1f_any_pf16, 2u, false) TM_M1F_PF(tm_m1f_any_pf32, 4u, true) TM_M1F_PF(tm_m1f_any_pf64, 8u, true)

// Sums split-K partials in order and applies output rotation.
kernel void tm_reduce(
    device const float *part [[buffer(0)]], device const float *svh [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint &m [[buffer(3)]],
    constant uint &n [[buffer(4)]], constant uint &ks [[buffer(5)]],
    constant uint &turned [[buffer(6)]], device const float *bias [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint nwarps [[simdgroups_per_threadgroup]]) {
    uint ob = tg.x;
    if (ob >= (n >> 7u)) return;
    uint simd = tid >> 5u, lane = tid & 31u, base = (ob << 7u) + (lane << 2u);
    bool turn_out = (turned & 1u) != 0u, scale_out = (turned & 2u) != 0u;
    bool y_bf16 = (turned & 32u) != 0u, bias_bf16 = (turned & 64u) != 0u;
    uint epi = (turned >> 2u) & 7u, rpt = (turned >> 8u) ? (turned >> 8u) : 64u;
    float4 sc = scale_out ? *(device const float4 *)(svh + base) : float4(1.0f);
    float4 b4 = (epi & 1u) ? tm_load_x4(bias, base, bias_bf16) : float4(0.0f);
    uint r0 = tg.y * rpt, r1 = min(m, r0 + rpt);
    for (uint r = r0 + simd; r < r1; r += nwarps) {
        device const float *pb = part + ulong(ob) * ks * m * 128u + ulong(r) * 128u + (lane << 2u);
        float4 sum = float4(0.0f);
        for (uint p = 0u; p < ks; p++) sum += *(device const float4 *)(pb + ulong(p) * m * 128u);
        if (turn_out) sum = tm_turn_out(sum, sc, lane);
        tm_store_y4(out, ulong(r) * n + base, tm_epi_act4(sum + b4, epi), y_bf16);
    }
}
