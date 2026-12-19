// FITQ 1.0 trellis codebook decode and metadata helpers.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_FITQ_H
#define TESSERA_TRELLIS_FITQ_H

namespace tessera {
namespace trellis {
namespace fitq {

// Decodes a FITQ form_kind into code id `0..7`.
TESSERA_FN bool from_form_kind(u32 form_kind, u32* code_out) {
    if (form_kind < FORM_FITQ_T2 || form_kind > FORM_FITQ_PLAIN8) return false;
    *code_out = form_kind - FORM_FITQ_T2;
    return true;
}

TESSERA_FN u32 tile_words(u32 code_id) {
    switch (code_id) {
        case 0u: return 16u;
        case 1u: return 20u;
        case 2u: return 24u;
        case 3u: return 28u;
        case 4u: return 32u;
        case 5u: return 40u;
        case 6u: return 48u;
        default: return 64u;
    }
}

TESSERA_FN int centre256(u32 code_id) {
    switch (code_id) {
        case 0u:
        case 1u:
        case 2u: return 32347;
        case 3u: return 5376;
        case 4u: return 7296;
        case 5u: return 29312;
        case 6u: return 28800;
        default: return 32768;
    }
}

TESSERA_FN u32 stream_bytes(u32 code_id, u32 n, u32 k) {
    if (code_id == 7u) return n * k;
    return (n >> 4u) * (k >> 4u) * tile_words(code_id) * 4u;
}

TESSERA_FN u32 syav_k(u32 phase) {
    return (phase == 0u) ? 0x229C08B7u
         : (phase == 1u) ? 0x1721C301u
         : (phase == 2u) ? 0x1CBE79B1u
                         : 0xEF93FDEDu;
}

TESSERA_FN u32 k0(u32 phase) {
    return (phase == 0u) ? 0xA4B0A0D3u
         : (phase == 1u) ? 0x56A38BFBu
         : (phase == 2u) ? 0x67BC822Du
                         : 0xED744423u;
}

TESSERA_FN u32 k1(u32 phase) {
    return (phase == 0u) ? 0xCA260199u
         : (phase == 1u) ? 0xE0A3BAE7u
         : (phase == 2u) ? 0x30541CA5u
                         : 0x6764AA37u;
}

// Loop-invariant decode offsets for one tile step `0..63`.
struct step {
    u32 wi;
    u32 wn;
    u32 sh;
    u32 k0;
    u32 k1;
    u32 wf0;
    u32 fsh0;
    u32 fm0;
    u32 wf1;
    u32 fsh1;
    u32 fm1;
};

template <int CODE>
TESSERA_FN step make_step(u32 st) {
    step s = {};
    u32 phase = st & 3u;
    u32 ks = (CODE <= 2) ? (8u + 2u * u32(CODE)) : ((CODE == 3) ? 6u : 8u);
    u32 b_bits = 64u * ks;
    u32 nw = b_bits >> 5u;
    u32 l_bits = (CODE == 3) ? 24u : 32u;
    u32 start = (st + 1u) * ks + b_bits - l_bits;
    if (start >= b_bits) start -= b_bits;
    s.wi = start >> 5u;
    s.wn = (s.wi + 1u == nw) ? 0u : (s.wi + 1u);
    s.sh = start & 31u;
    if constexpr (CODE <= 2) {
        s.k0 = syav_k(phase);
    } else {
        s.k0 = k0(phase);
        s.k1 = k1(phase);
    }
    if constexpr (CODE == 3) {
        s.wf0 = 12u + (st >> 2u);
        s.fsh0 = 2u * (st & 3u);
    } else if constexpr (CODE == 4) {
        s.wf0 = 16u + (st >> 2u);
        s.fsh0 = 2u * (st & 3u);
    } else if constexpr (CODE == 5) {
        u32 g = st >> 3u;
        u32 r = st & 7u;
        if (r < 6u) {
            s.wf0 = 16u + 3u * g + (r >> 1u);
            s.fsh0 = (r & 1u) ? 3u : 0u;
            s.fm0 = 0x07070707u;
            s.wf1 = s.wf0;
            s.fsh1 = 0u;
            s.fm1 = 0u;
        } else if (r == 6u) {
            s.wf0 = 16u + 3u * g;
            s.fsh0 = 6u;
            s.fm0 = 0x03030303u;
            s.wf1 = 16u + 3u * g + 1u;
            s.fsh1 = 4u;
            s.fm1 = 0x04040404u;
        } else {
            s.wf0 = 16u + 3u * g + 1u;
            s.fsh0 = 7u;
            s.fm0 = 0x01010101u;
            s.wf1 = 16u + 3u * g + 2u;
            s.fsh1 = 5u;
            s.fm1 = 0x06060606u;
        }
    } else if constexpr (CODE == 6) {
        s.wf0 = 16u + (st >> 1u);
        s.fsh0 = (st & 1u) ? 4u : 0u;
    }
    return s;
}

// Decodes 4 packed u8 weights for one tile step.
template <int CODE, bool HI = false>
TESSERA_FN u32 decode_step(const u32* tile, const step& s) {
    constexpr u32 NW = (CODE == 0) ? 16u
                     : (CODE == 1) ? 20u
                     : (CODE == 2) ? 24u
                     : (CODE == 3) ? 12u
                                   : 16u;
    constexpr u32 HALF = NW >> 1u;
    u32 wi = HI ? ((s.wi >= HALF) ? (s.wi - HALF) : (s.wi + HALF)) : s.wi;
    u32 wn = HI ? ((s.wn >= HALF) ? (s.wn - HALF) : (s.wn + HALF)) : s.wn;
    u32 x = shf_l(ldg(tile + wn), ldg(tile + wi), s.sh);
    if constexpr (CODE <= 2) {
        u32 r1 = x * s.k0;
        return (r1 & 0x87878787u) * 0x11u + r1;
    } else if constexpr (CODE == 3) {
        x >>= 8u;
        u32 a = x * s.k0;
        u32 cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
        u32 fv = (ldg(tile + s.wf0 + (HI ? 8u : 0u)) >> s.fsh0) & 0x03030303u;
        return cv + 4u * fv;
    } else {
        u32 a = x * s.k0;
        u32 b = x * s.k1;
        u32 cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        if constexpr (CODE == 4) {
            u32 fv = (ldg(tile + s.wf0 + (HI ? 8u : 0u)) >> s.fsh0) & 0x03030303u;
            return cv + 4u * fv;
        } else if constexpr (CODE == 5) {
            u32 d = HI ? 12u : 0u;
            u32 fv = ((ldg(tile + s.wf0 + d) >> s.fsh0) & s.fm0)
                   | ((ldg(tile + s.wf1 + d) >> s.fsh1) & s.fm1);
            return 4u * cv + 7u * fv;
        } else {
            u32 fv = (ldg(tile + s.wf0 + (HI ? 16u : 0u)) >> s.fsh0) & 0x0F0F0F0Fu;
            return 4u * cv + 3u * fv;
        }
    }
}

TESSERA_FN float epilogue(int acc, int suma, float amax, u32 code_id, int c256, float unit,
                          float sr) {
    if (code_id == 7u) {
        return (float(acc) - 128.0f * float(suma)) * (amax / 127.0f) * sr;
    }
    return (256.0f * float(acc) - float(c256) * float(suma))
         * (amax / 127.0f) * unit * sr * (1.0f / 256.0f);
}

// Pluggable codebook policy for FITQ 1.0 tiled and plain-8 streams.
template <int CODE>
struct Book {
    static constexpr bool UNSIGNED_W = true;
    static constexpr bool DIRECT_BYTES = (CODE == 7);
    static constexpr u32 TILE_WORDS = (CODE == 0) ? 16u
                                    : (CODE == 1) ? 20u
                                    : (CODE == 2) ? 24u
                                    : (CODE == 3) ? 28u
                                    : (CODE == 4) ? 32u
                                    : (CODE == 5) ? 40u
                                    : (CODE == 6) ? 48u
                                                  : 64u;
    static constexpr int C256 = (CODE <= 2) ? 32347
                              : (CODE == 3) ? 5376
                              : (CODE == 4) ? 7296
                              : (CODE == 5) ? 29312
                              : (CODE == 6) ? 28800
                                            : 32768;
    using state_t = step;

    TESSERA_FN static u32 stream_len(u32 n, u32 k) {
        return stream_bytes(u32(CODE), n, k);
    }

    TESSERA_FN static state_t make_state(u32 r_lo, u32 lane4) {
        if constexpr (DIRECT_BYTES) {
            return {};
        } else {
            return make_step<CODE>((r_lo << 2u) | lane4);
        }
    }

    TESSERA_FN static u32 decode_lo(const u32* tile, const state_t& st) {
        return decode_step<CODE, false>(tile, st);
    }

    TESSERA_FN static u32 decode_hi(const u32* tile, const state_t& st) {
        return decode_step<CODE, true>(tile, st);
    }

    TESSERA_FN static float epilogue(int acc, int suma, float amax, float unit, float sr) {
        return fitq::epilogue(acc, suma, amax, u32(CODE), C256, unit, sr);
    }
};

}  // namespace fitq
}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_FITQ_H
