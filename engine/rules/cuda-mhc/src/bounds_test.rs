//! Allocation-free u32 loop-wrap boundary tests.
use crate::norm_gate::{
    MAX_ROWS as NG_MAX_ROWS, MAX_WIDTH as NG_MAX_WIDTH, SMALL_ROW_LIMIT, check_bounds,
};
#[test]
fn norm_bounds_reject_wrap() {
    assert!(check_bounds(1, 0xffff_fffc).is_none());
    assert!(check_bounds(1, 0xffff_ff80).is_none());
    assert!(check_bounds(1, NG_MAX_WIDTH + 1).is_none());
    assert!(check_bounds(u32::MAX as usize, 128).is_none());
    assert!(check_bounds(NG_MAX_ROWS + 1, 128).is_none());
    assert!(check_bounds(0, 128).is_none());
    assert!(check_bounds(1, 0).is_none());
    assert!(check_bounds(1, 6).is_none());
    assert_eq!(check_bounds(1, NG_MAX_WIDTH & !3), Some(1));
    assert_eq!(check_bounds(SMALL_ROW_LIMIT, 128), Some(1));
    assert_eq!(check_bounds(NG_MAX_ROWS, 128), Some(4));
}
