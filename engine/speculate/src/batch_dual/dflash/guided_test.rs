use super::BatchDFlash;
use crate::spec_len::{CostModel, SpecLen};
use tessera_engine::testing::{float_weights, host_settings, open_target, req};
use tessera_engine::{Penalties, Recipe, Request, Steps};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate_cases::testing::target_spec;
use tessera_speculate_draft::Drafter;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn run_guided_case(reqs: Vec<Request>) -> (bool, u64) {
    let mut cfg = Config::toy(3, 48);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Masked, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let settings = host_settings();
    let mut te = open_target(&tg, &weights(&tg, &mut Noise(197)), 48, &settings);
    let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &Recipe::default(), &settings).unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_spec_len(SpecLen::adaptive(3, CostModel::dual_dflash()));
    for r in reqs {
        batch.submit(r, Box::new(|_| true));
    }
    while batch.step().unwrap() {}
    (
        batch.draft.timing.has_measurements(),
        batch.cfg.adaptive.cost_observations(),
    )
}

#[test]
fn guided_records_timing() {
    let (p0, p1) = ([2u32, 5, 1, 4, 3], [4u32, 1, 6, 2, 7]);
    let pen = Penalties {
        presence: 1.5,
        ..Default::default()
    };
    let guided = || {
        let mut g = req(&p0, 20);
        (g.guide, g.min_tokens) = (pen.guide(&p0), 16);
        g
    };
    // Lone guided slot, then guided beside plain.
    let (has_solo, obs_solo) = run_guided_case(vec![guided()]);
    assert!(has_solo, "single guided slot must populate StepTiming");
    assert!(obs_solo > 0, "single guided slot must observe step cost");
    let (_, obs_mixed) = run_guided_case(vec![guided(), req(&p1, 20)]);
    assert!(obs_mixed > 0, "mixed guided batch must observe step cost");
}
