//! Allocation-free u32 loop-wrap boundary tests.
use crate::shared_mlp::{
    MAX_K as SMLP_MAX_K, MAX_ROWS as SMLP_MAX_ROWS, MAX_SITU_M, WeightKind,
    check_single_row_bounds, check_situ_bounds, situ_work,
};
#[test]
fn smlp_bounds_reject_wrap() {
    for kind in [WeightKind::Bf16, WeightKind::Mxfp8, WeightKind::Int4] {
        assert!(check_single_row_bounds(kind, 1, 0xffff_ffe0).is_none());
        assert!(check_single_row_bounds(kind, 1, 0xffff_ff00).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K + 1).is_none());
        assert!(check_single_row_bounds(kind, u32::MAX as usize, 32).is_none());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS + 1, 32).is_none());
        assert!(check_single_row_bounds(kind, 0, 32).is_none());
        assert!(check_single_row_bounds(kind, 1, 0).is_none());
        assert!(check_single_row_bounds(kind, 1, 33).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K & !31).is_some());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS, 32).is_some());
        assert!(check_situ_bounds(kind, 0, 32, 32).is_none());
        assert!(check_situ_bounds(kind, MAX_SITU_M + 1, 32, 32).is_none());
        assert!(check_situ_bounds(kind, MAX_SITU_M, 32, 32).is_some());
    }
    assert!(check_situ_bounds(WeightKind::Mxfp8, 8, 1 << 31, 1 << 30).is_some());
    assert!(situ_work(8, 1 << 31, 1 << 30).is_finite());
}
