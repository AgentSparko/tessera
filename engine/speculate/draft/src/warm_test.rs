use crate::speculate::TapJob;
use crate::speculate_test::{loaded, spec};
use tessera_engine::Settings;
use tessera_engine_hooks::TapsIn;
use tessera_models::dflash;

#[test]
fn warm_drafter_deep_sampled() {
    let sp = spec(16, 16, 2, true);
    let g = dflash::stepper::<()>(&dflash::Config::toy(&sp, 4, 0, 2, 32768));
    let mut dr = loaded(&g, 32768, 4, 43, &Settings::default());
    dr.warm(1024).unwrap();
    let warmed = dr.cached_plans();
    let w = dr.tap_width();
    let (w_gumbel, w_mixed) = (
        dr.draft_wants_for(true, false),
        dr.draft_wants_for(true, true),
    );
    let (taps4, taps12) = (vec![0.1f32; 4 * w], vec![0.1f32; 12 * w]);

    // Solo sampled draft across shallow and deep contexts.
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 7004, 7000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();
    dr.run_taps(0, 1, 20004, 20000, TapsIn::Host(&taps4), w_gumbel)
        .unwrap();

    // Mixed batch with suffix-bypass flush at deep context.
    let job = |slot, anchor, start, ctx_pos| TapJob {
        slot,
        anchor,
        start,
        ctx_pos,
        taps: TapsIn::Host(&taps12),
        gumbel: None,
    };
    dr.run_taps_batch(&[job(0, 1, 20012, 20000), job(1, 2, 7012, 7000)], w_mixed)
        .unwrap();
    assert_eq!(dr.cached_plans(), warmed);
}
