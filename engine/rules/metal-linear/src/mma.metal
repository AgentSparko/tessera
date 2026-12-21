#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// Loads B tile `j` at depth `kk`, stored by rows or columns.
template <uint SB, bool BT, typename MT, typename PB>
static inline void ml_mma_load_b(thread MT &t, PB b, uint j, uint kk) {
    if constexpr (BT) {
        simdgroup_load(t, b + (j * 8u) * SB + kk, SB, ulong2(0, 0), true);
    } else {
        simdgroup_load(t, b + kk * SB + j * 8u, SB, ulong2(0, 0), false);
    }
}

// Adds one BK slice of 8x8 tile products to `acc`.
template <typename MT, uint TM, uint TN, uint BK, uint SA, uint SB, bool BT, typename PA, typename PB>
static inline void ml_mma_kblock(PA a, PB b, thread simdgroup_float8x8 (&acc)[TM][TN]) {
    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
        if constexpr (TM == 1u) {
            MT ta, tb[TN];
            simdgroup_load(ta, a + kk, SA);
            #pragma unroll
            for (uint j = 0u; j < TN; j++) ml_mma_load_b<SB, BT>(tb[j], b, j, kk);
            #pragma unroll
            for (uint j = 0u; j < TN; j++) simdgroup_multiply_accumulate(acc[0][j], ta, tb[j], acc[0][j]);
        } else if constexpr (TM >= TN) {
            MT tb[TN];
            #pragma unroll
            for (uint j = 0u; j < TN; j++) ml_mma_load_b<SB, BT>(tb[j], b, j, kk);
            #pragma unroll
            for (uint i = 0u; i < TM; i++) {
                MT ta;
                simdgroup_load(ta, a + (i * 8u) * SA + kk, SA);
                #pragma unroll
                for (uint j = 0u; j < TN; j++) simdgroup_multiply_accumulate(acc[i][j], ta, tb[j], acc[i][j]);
            }
        } else {
            MT ta[TM];
            #pragma unroll
            for (uint i = 0u; i < TM; i++) simdgroup_load(ta[i], a + (i * 8u) * SA + kk, SA);
            #pragma unroll
            for (uint j = 0u; j < TN; j++) {
                MT tb;
                ml_mma_load_b<SB, BT>(tb, b, j, kk);
                #pragma unroll
                for (uint i = 0u; i < TM; i++) simdgroup_multiply_accumulate(acc[i][j], ta[i], tb, acc[i][j]);
            }
        }
    }
}
