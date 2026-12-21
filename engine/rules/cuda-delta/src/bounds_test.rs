//! Allocation-free u32 loop-wrap boundary tests.
use crate::delta_tree_wy::{MAX_ROWS as TWY_R, MAX_WIDTH as TWY_W, check_twy_bounds};
use crate::norm_gate::{
    MAX_ROWS as NG_MAX_ROWS, MAX_WIDTH as NG_MAX_WIDTH, SMALL_ROW_LIMIT, check_bounds,
};
#[test]
fn twy_bounds_reject_wrap() {
    let (q, b, m) = ([32, 16, 128, 128], [2, 0], [32, 16, 128, TWY_W]);
    let ok = |s, d, r, o| check_twy_bounds(s, d, r, o);
    assert!(ok(0, q, 16, b).is_none() && ok(1, [32, 12, 128, 128], 16, b).is_none());
    assert!(ok(1, [32, 16, 128, TWY_W + 8], 16, b).is_none() && ok(1, q, 1, b).is_none());
    assert!(ok(1, q, 33, [2, 32]).is_none() && ok(1, q, TWY_R + 1, b).is_none());
    assert!(ok(1, q, 16, [4, 0]).is_some() && ok(1, m, TWY_R, [4, 0]).is_some());
}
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
