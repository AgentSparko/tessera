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
    ] {
        assert!(kn.set(k, v).is_err());
    }
}
