//! Launch-bound and knob-range checks.

#[test]
fn knobs_and_bounds() {
    use tessera_device::Backend;
    use tessera_kernel_registry::module::bare_bounds;
    assert_eq!(bare_bounds(crate::relu2::MOE_RELU2_PF, Backend::Cuda), 0);
    let mut kn = tessera_lower::Knobs::default();
    assert!(
        kn.set("picked_trellis_relu2_prefill:up_min_blocks", 3)
            .is_err()
    );
}
