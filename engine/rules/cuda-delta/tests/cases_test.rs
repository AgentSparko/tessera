//! The JSON lowering cases in `tests/cases`.

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_kernels as _;

tessera_rule_cases::cases_test!(
    cases_match,
    ["conv_span_cuda", "cuda_delta", "cuda_delta_wy", "cuda_ssm"]
);
