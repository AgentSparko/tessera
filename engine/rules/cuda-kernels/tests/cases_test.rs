//! JSON lowering cases under `tests/cases` for `tessera-cuda-kernels`.
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_cuda_kernels as _;
use tessera_fused as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rocm_kernels as _;
tessera_rule_cases::cases_shards!(
    attn_res_cases_match: "attn_res.json" => ["attn_res_cuda", "attn_res_rocm"];
    gate_cases_match: "gate.json" => ["cuda_gate", "rocm_gate"];
    gate_down_cases_match: "gate_down.json" => ["cuda_gate_down_mxfp8"];
    hc_mix_cases_match: "hc_mix.json" => ["cuda_hc_down_inject", "cuda_hc_up_mix", "rocm_hc_up_mix"];
    hc_post_cases_match: "hc_post.json" => ["cuda_hc_post", "cuda_hc_post_norm", "cuda_hc_post_norm_inject"];
    mm_bf16_narrow_cases_match: "mm_bf16_narrow.json" => ["cuda_mm_bf16_narrow"];
    norm_gate_cases_match: "norm_gate.json" => ["norm_gate_cuda"];
    route_cases_match: "route.json" => ["cuda_route", "rocm_route"];
    shared_mlp_cases_match: "shared_mlp.json" => ["shared_down_scaled_cuda", "shared_swiglu_cuda"];
    ssm_gate_norm_cases_match: "ssm_gate_norm.json" => ["cuda_ssm_gate_norm"];
    top_k_cases_match: "top_k.json" => ["fast_top_k"];
);
