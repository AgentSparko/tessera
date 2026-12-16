// RDNA 3/3.5 packed f16 dot products for trellis decode.

#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if defined(TESSERA_HIP)

// Accumulates two f16x2 weight rows against two f16x2 inputs.
TESSERA_FN void dot_frag_f16(const u32 fa[4], const trellis::f16x2* x, float& acc0, float& acc1) {
    for (u32 i = 0u; i < 4u; i++) {
        float& acc = (i & 1u) ? acc1 : acc0;
        auto w = __builtin_bit_cast(trellis::f16x2, fa[i]);
        acc = __builtin_amdgcn_fdot2(w, x[i >> 1u], acc, false);
    }
}

#endif
