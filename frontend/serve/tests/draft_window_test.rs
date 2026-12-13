//! Integration test for sliding-window drafter tap capping and `--draft`.
use tessera_engine::decoder::stepper;
use tessera_engine::shared::Swiglu;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, open_target, req,
};
use tessera_engine::{Drafter, Norm, Recipe, Speculate};
use tessera_models::decoder;
use tessera_models::dflash::{self, TargetSpec};
use tessera_serve::start::Options;
use tessera_testkit::{Noise, weights};
#[test]
fn window_caps_taps() {
    let mut opts = Options::default();
    assert!(opts.flag("--draft", "/tmp/drafter".into()).is_some());
    let mut t_cfg = decoder::Config::toy(1, 48);
    t_cfg.tied = false;
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let spec = TargetSpec {
        vocab: t_cfg.stack.vocab,
        hidden: t_cfg.stack.hidden,
        layers: t_cfg.stack.layers,
        tied: false,
    };
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 20);
    d_cfg.sliding_window = Some(6);
    let d_graph = dflash::stepper::<Norm>(&d_cfg);
    let tw = weights(&t_graph, &mut Noise(61));
    let dw = float_weights(&d_graph, 67);
    let settings = host_settings();
    let prompt: Vec<u32> = (0..18).map(|i| (i * 3 + 1) % 16).collect();
    let want = gen_ids(
        &mut open_target(&t_graph, &tw, 48, &settings),
        req(&prompt, 6),
    );
    let mut target = open_target(&t_graph, &tw, 48, &settings);
    let mut drafter = Drafter::open(d_graph, 20, 4, 0, &Recipe::default(), &settings).unwrap();
    drafter.load(&dw).unwrap();
    assert_eq!(drafter.sliding_window(), Some(6));
    for chunk in [None, Some(5)] {
        let mut s = Speculate::new(&mut target, &mut drafter).unwrap();
        if let Some(rows) = chunk {
            s = s.with_prefill_chunk(rows);
        }
        let mut got = Vec::new();
        let st = s
            .generate(req(&prompt, 6), &mut |e| {
                got.push(e);
                true
            })
            .unwrap();
        assert!(st.dflash_steps > 0);
        assert_eq!(collect_ids(&got), want);
    }
}
