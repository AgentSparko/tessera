//! Bounds checks of the CUDA kernels this crate includes.

use crate::kda_ab;

#[test]
fn kda_bounds_reject_wrap() {
    let big = 1usize << 30;
    let over = (u32::MAX as usize) + 1;
    assert!(kda_ab::check_decay_bounds(1, 2048, 128, 128, 2).is_some());
    assert!(kda_ab::check_decay_bounds(32, big, big, 128, 2).is_none());
    assert!(kda_ab::check_decay_bounds(1, over, 128, 128, 2).is_none());
    assert!(kda_ab::check_bfa_bounds(1, 128, 16, 7168).is_some());
    assert!(kda_ab::check_bfa_bounds(8, big, 16, big * 2).is_none());
    assert!(kda_ab::check_bfa_bounds(1, over, 16, 128).is_none());
}
