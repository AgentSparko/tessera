//! Launch-bound and knob-range checks.

#[test]
fn knobs_and_bounds() {
    use tessera_device::Backend;
    use tessera_lower::module::bare_bounds;
    for src in [
        crate::relu2::MOE_RELU2_PF,
        crate::shared_relu2::SHARED_RELU2,
    ] {
        assert_eq!(bare_bounds(src, Backend::Cuda), 0);
    }
    let mut kn = tessera_lower::Knobs::default();
    for (k, v) in [
        ("picked_trellis_relu2_prefill:up_min_blocks", 3),
        ("trellis_shared_relu2:evict", 2),
        ("cuda_picked_mxfp4:evict", 3),
        ("cuda_picked_mxfp4:bf16_narrow_n", 1025),
    ] {
        assert!(kn.set(k, v).is_err());
    }
}

#[test]
fn picked_mxfp4_rejects_wrap() {
    use crate::picked_mxfp4 as pm;
    assert!(pm::check_bounds(0, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 0, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 0, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 48, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 0, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 0, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 0, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 3, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 1, 1, 0).is_none());
    assert!(pm::check_bounds(pm::MAX_ROWS + 1, 64, 32, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, pm::MAX_N + 1, 32, 4, pm::MAX_N + 1, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, pm::MAX_K + 1, 4, 64, 0, 1, 0).is_none());
    assert!(pm::check_bounds(8, 64, 32, 4, 64, 0, 1, 1usize << 32).is_none());
    assert!(pm::check_bounds(8, 4096, 8192, 256, 4096, 0, 8, 0).is_some());
    assert!(pm::check_bounds(512, 8192, 4096, 32, 8192, 0, 1, 64).is_some());
    assert_eq!(pm::max_tiles(16, 4), Some(9));
    assert_eq!(pm::max_tiles(16, 256), Some(16));
    assert!(pm::meta_len(512, 32).is_some());
    assert!(pm::meta_len(512, 2048).is_some());
}
