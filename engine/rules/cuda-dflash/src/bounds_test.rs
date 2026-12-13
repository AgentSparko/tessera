//! Allocation-free u32 loop-wrap boundary tests.

use crate::kimi_attn_res::{
    MAX_ROWS as KAR_MAX_ROWS, MAX_WIDTH as KAR_MAX_WIDTH, check_bounds as check_kar_bounds,
};

#[test]
fn kar_bounds_reject() {
    assert!(check_kar_bounds(0, 1, 128).is_none());
    assert!(check_kar_bounds(1, 0, 128).is_none());
    assert!(check_kar_bounds(1, 32, 128).is_none());
    assert!(check_kar_bounds(1, 1, 0).is_none());
    assert!(check_kar_bounds(1, 1, 6).is_none());
    assert!(check_kar_bounds(1, 1, KAR_MAX_WIDTH + 4).is_none());
    assert!(check_kar_bounds(KAR_MAX_ROWS + 1, 1, 7168).is_none());
    assert!(check_kar_bounds(1024, 8, 7168).is_some());
    assert!(check_kar_bounds(KAR_MAX_ROWS, 1, 128).is_some());
    assert!(check_kar_bounds(1, 1, KAR_MAX_WIDTH & !3).is_some());
}
