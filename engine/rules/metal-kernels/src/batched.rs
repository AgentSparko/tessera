//! Coalesced decode and tiled prefill for batched matmuls on Metal.

tessera_lower::kernel_module! {
    file = "batched.metal",
    base = tessera_kernels::batched,
    rule = "batched_metal",
    names = ["batched_metal", "batched_metal_mma"],
    decode = [
        "bm_dec_m1",
        "bm_dec_m2",
        "bm_dec_m3",
        "bm_dec_m4",
        "bm_dec_m5",
        "bm_dec_m6",
        "bm_dec_m7",
        "bm_dec_m8",
    ],
    tiled = "bm_mma_f32",
    tiled_f16 = "bm_mma_f16",
}
