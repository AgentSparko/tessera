//! Fused low-rank gate, blend and norm on CUDA.

tessera_lower::kernel_module! {
    file = "gate_mm.cu",
    base = tessera_fused::gate_mm,
    rule = "cuda_gate",
    needs = [fp16_tile],
    name = "cuda_gate_mm_norm",
    entries = [
        "cuda_gate_mm_norm_r8_32_k",
        "cuda_gate_mm_norm_r8_64_k",
        "cuda_gate_mm_norm_r8_128_k",
    ],
}
