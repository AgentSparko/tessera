//! Allocation-free u32 loop-wrap boundary tests.
use crate::delta_tree_wy::{MAX_ROWS as TWY_R, MAX_WIDTH as TWY_W, check_twy_bounds};
#[test]
fn twy_bounds_reject_wrap() {
    let (q, b, m) = ([32, 16, 128, 128], [2, 0], [32, 16, 128, TWY_W]);
    let ok = |s, d, r, o| check_twy_bounds(s, d, r, o);
    assert!(ok(0, q, 16, b).is_none() && ok(1, [32, 12, 128, 128], 16, b).is_none());
    assert!(ok(1, [32, 16, 128, TWY_W + 8], 16, b).is_none() && ok(1, q, 1, b).is_none());
    assert!(ok(1, q, 33, [2, 32]).is_none() && ok(1, q, TWY_R + 1, b).is_none());
    assert!(ok(1, q, 16, [4, 0]).is_some() && ok(1, m, TWY_R, [4, 0]).is_some());
}
