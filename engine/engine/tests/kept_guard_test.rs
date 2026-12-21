//! Kept-cache plans, bounded KV guards and unembed picks.

use tessera_engine::{Pins, Recipe};
use tessera_rules as _;

#[test]
fn split_kept_multi_step() {
    use std::collections::HashSet;
    use tessera_engine::drama3::{Config, tower_stepper, tts_stepper};
    use tessera_engine::shared::PlainExperts;
    use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
    use tessera_lower::{Device, lower};
    let cfg = Config::small();
    let dev = Device::default();
    let sizes = [(Seqs, 2), (Rows, 1), (Context, 16), (Segments, 1)];
    // Single-step graph packs kept tensors into one arena.
    let single = lower(&tts_stepper::<PlainExperts>(&cfg), 0, &sizes, &dev).unwrap();
    let single_bufs: HashSet<u32> = single.kept.iter().map(|(_, s)| s.buffer).collect();
    assert!(single.kept.len() > 1);
    assert_eq!(single_bufs.len(), 1);
    // Multi-step graph gives each kept tensor its own buffer.
    let tower = tower_stepper(&cfg.tower, 2, 16);
    for entry in [0, 1] {
        let plan = lower(&tower, entry, &sizes, &dev).unwrap();
        let bufs: HashSet<u32> = plan.kept.iter().map(|(_, s)| s.buffer).collect();
        assert!(plan.kept.len() > 1);
        assert_eq!(bufs.len(), plan.kept.len());
        assert!(plan.kept.iter().all(|(_, s)| s.offset == 0));
    }
}

#[test]
fn bounded_rejects_int4() {
    use tessera_engine::form::INT4_FORM;
    use tessera_engine::testing::small_band;
    use tessera_engine::{Engine, Pick, Settings};
    let (g, _) = tessera_engine::testing::toy_decoder(1, 256, 5);
    let recipe = Recipe {
        pins: Pins::default().kept(INT4_FORM),
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let cfg = small_band();
    let err = Engine::open_bounded(g, 256, &recipe, &settings, cfg)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("float kept cache"), "{err}");
}

#[test]
fn mistral5_unembed_topk_lp() {
    use tessera_engine::testing::{host_settings, open_target};
    use tessera_engine_hooks::{Hooks, top1_lp};
    use tessera_interp::{Tensor, run};
    use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper};
    use tessera_testkit::{Noise, argmax, weights};

    let mut cfg = Config::mistral5_small();
    cfg.stack.ffn = 512;
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let g = stepper::<Moe>(&cfg);
    let tws = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &tws, cfg.stack.max_context as usize, &host_settings());
    assert_eq!(engine.draft_vocab_cap(), Some(cfg.stack.vocab as usize));
    let hid = cfg.stack.hidden as usize;
    let h_vals: Vec<f32> = (0..hid).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let full = run(&g, &tws, 1, &[Tensor::f32(vec![1, hid], h_vals.clone())]).unwrap();
    let full_logits = full[1].floats().unwrap();
    for limit in [32usize, 8] {
        let slice = &full_logits[..limit];
        let mut sorted = slice.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let want_id = argmax(slice) as u32;
        let k = if limit >= 16 { 16 } else { limit };
        let want_lp = top1_lp(sorted.first().copied(), sorted[..k].iter().copied());
        let (ids_no, lp_no) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), false)
            .unwrap();
        assert_eq!(ids_no, [want_id], "limit={limit} no_lp");
        assert!(lp_no.is_none());
        let (ids_lp, lp) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), true)
            .unwrap();
        assert_eq!(ids_lp, [want_id], "limit={limit} with_lp");
        let got_lp = lp.unwrap()[0];
        assert!(
            (got_lp - want_lp).abs() < 1e-4,
            "limit={limit}: got={got_lp} want={want_lp}"
        );
    }
}
