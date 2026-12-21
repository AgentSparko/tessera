use tessera_engine_settings::Memory::Device;
use tessera_lower::Plan;

#[test]
fn sizer_stage_fits_reserve() {
    let mut pl = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    let a = 1u64 << 30;
    (pl.memory, pl.integrated) = (1u64 << 60, true);
    let mut r = crate::sizer::passive(&Plan::default(), pl.clone(), "test", |_| {});
    let bm = r.base_mut();
    (bm.budget, bm.device_memory) = (crate::run::Base::new(Device, &pl).budget, true);
    bm.record_reserve(a, a / 2, 0, a);
    let sf = |x, av| crate::sizer::stage_fits_at(r.as_ref(), (x, 0), [0; 5], ((a, 0), av));
    assert!(sf(a / 4, Some(a)) == Some(a / 4 + a / 2) && sf(a * 3 / 5, Some(a)).is_none());
    assert!(sf(1, Some(0)).is_none() && sf(a, None) == Some(0));
}
