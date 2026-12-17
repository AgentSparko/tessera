// Peak reductions that the HIP argmax texts share.

#include <tessera/1/core>

using namespace tessera;

namespace {

TESSERA_FN float argmax_neg_inf() {
    return __uint_as_float(0xff800000u);
}

TESSERA_FN void argmax_update(float v, u32 i, float& best, u32& arg) {
    if ((v > best) || (v == best && i < arg)) {
        best = v;
        arg = i;
    }
}

// Value of `v` in lane `lane ^ mask`.
TESSERA_FN int argmax_xor(int v, u32 mask) {
#if defined(__GFX12__)
    return static_cast<int>(prim::wave_xor_u32(static_cast<u32>(v), mask));
#else
    u32 lane = (threadIdx.x & 31u) ^ mask;
    return __builtin_amdgcn_ds_bpermute(int(lane << 2u), v);
#endif
}

TESSERA_FN void argmax_wave_best(float& val, u32& idx, u32 start_mask) {
    #pragma unroll
    for (u32 mask = start_mask; mask > 0u; mask >>= 1u) {
        float ov = __builtin_bit_cast(float, argmax_xor(__builtin_bit_cast(int, val), mask));
        u32 oi = u32(argmax_xor(int(idx), mask));
        argmax_update(ov, oi, val, idx);
    }
}

// The first mask that folds `warps` lanes into lane zero.
constexpr u32 argmax_fold(u32 warps) {
    u32 mask = 16u;
    while (mask >= warps && mask > 0u) mask >>= 1u;
    return mask;
}

// Reduces (val, idx) across a block of WARPS lane groups.
template <u32 WARPS>
TESSERA_FN void argmax_block_best(float& val, u32& idx, u32 width, float* sm_v, u32* sm_i) {
    argmax_wave_best(val, idx, 16u);
    u32 lane = threadIdx.x & 31u;
    u32 warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        sm_v[warp] = val;
        sm_i[warp] = idx;
    }
    __syncthreads();
    if (warp == 0u) {
        val = (lane < WARPS) ? sm_v[lane] : argmax_neg_inf();
        idx = (lane < WARPS) ? sm_i[lane] : width;
        argmax_wave_best(val, idx, argmax_fold(WARPS));
    }
}

// Block winner index, or `width` when none.
template <u32 WARPS>
TESSERA_FN u32 argmax_block(float best, u32 arg, u32 width) {
    __shared__ float sm_v[WARPS];
    __shared__ u32 sm_i[WARPS];
    argmax_block_best<WARPS>(best, arg, width, sm_v, sm_i);
    return arg;
}

// Reduces one row's chunk peaks and writes its token.
template <u32 WARPS, typename Peak>
TESSERA_FN void argmax_peaks(
    Peak peak, u32* out, u32 row, u32 width, u32 parts, u32 first, u32 whole) {
    float best = argmax_neg_inf();
    u32 arg = width;
    for (u32 p = threadIdx.x; p < parts; p += WARPS * 32u) {
        float v = 0.0f;
        u32 i = peak(p, v);
        if (i < width) argmax_update(v, i, best, arg);
    }
    arg = argmax_block<WARPS>(best, arg, width);
    if (threadIdx.x == 0u) {
        out[row] = (arg < width) ? (first + arg) : whole;
    }
}

template <bool BF16>
TESSERA_FN float rocm_load1(const u8* p, u64 idx) {
    if constexpr (BF16) return prim::from_bf16(reinterpret_cast<const u16*>(p)[idx]);
    return reinterpret_cast<const float*>(p)[idx];
}

template <bool BF16>
TESSERA_FN void rocm_store1(u8* p, u64 idx, float v) {
    if constexpr (BF16) reinterpret_cast<u16*>(p)[idx] = prim::to_bf16(v);
    else reinterpret_cast<float*>(p)[idx] = v;
}

}  // namespace
