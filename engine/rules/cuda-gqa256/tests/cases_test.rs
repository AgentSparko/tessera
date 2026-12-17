//! The JSON lowering cases in `tests/cases`.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;

tessera_rule_cases::cases_test!(
    cases_match,
    ["fast_gqa256_attend", "fast_gqa256_f32_attend", "fast_top_k"]
);
