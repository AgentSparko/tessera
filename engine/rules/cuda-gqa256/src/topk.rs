//! Split-width radix top-k for wide rows on CUDA.

tessera_lower::kernel_module! {
    file = "topk.cu",
    base = tessera_kernels::topk,
    rule = "fast_top_k",
    names = [
        "fast_top_k_hist",
        "fast_top_k_filter",
        "fast_top_k",
        "fast_top_k_row",
        "fast_top_k_row_wide",
        "fast_top_k_row_full",
    ],
    entries = [
        "tessera_topk_hist",
        "tessera_topk_filter",
        "tessera_topk_finish",
        "tessera_topk_row",
        "tessera_topk_row_wide",
        "tessera_topk_row_full",
    ],
}
