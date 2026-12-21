//! Fused dual-RMS concat and MXFP8 `Gate::down` on CUDA.

tessera_lower::kernel_module! {
    file = "gate_down.cu",
    base = tessera_fused::gate_down,
    rule = "cuda_gate_down_mxfp8",
    needs = [mxfp8_tile],
    name = "cuda_gate_down_mxfp8",
    entries = [
        "cuda_gatedown_f32_b4n16",
        "cuda_gatedown_mx8_b8n16",
        "cuda_gatedown_mx8_b16n64",
    ],
}
