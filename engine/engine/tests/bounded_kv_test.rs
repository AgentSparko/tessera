//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::testing::{host_settings, row};
use tessera_engine::{
    Allowed, Batch, BoundedKvConfig, BoundedKvMode, Engine, Event, Fair, Recipe, Request, Row,
    Sampling, Weight,
};
use tessera_models::decoder::{self, Scales};
use tessera_models::shared::{Stack, Swiglu};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

/// Warmup matches full KV and compaction works in `Batch`.
#[test]
fn bounded_warmup_compact_batch() {
    let mut stack = Stack::small(256, 64, 256);
    (stack.vocab, stack.max_seqs, stack.max_context) = (128, 1, 2048);
    (stack.layers, stack.heads) = (2, 4);
    let cfg = decoder::Config {
        stack,
        kv_heads: 2,
        rope_theta: 10_000.0,
        eps: 1e-6,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: false,
    };
    let g = decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&cfg);
    let ws: Vec<_> = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let open_w = |s: &tessera_engine::Settings, b: Option<BoundedKvConfig>| -> Engine {
        let rec = Recipe::default();
        let mut e = match b {
            Some(c) => Engine::open_bounded(g.clone(), 2048, &rec, s, c).unwrap(),
            None => Engine::open(g.clone(), 2048, &rec, s).unwrap(),
        };
        e.load(&ws).unwrap();
        e
    };
    let mk = |mode| {
        let mut c = BoundedKvConfig::default();
        (c.mode, c.sinks, c.merged, c.window, c.slack) = (mode, 64, 64, 64, 64);
        c
    };
    let (cfg_m, cfg_s) = (mk(BoundedKvMode::Merge), mk(BoundedKvMode::Streaming));
    let c_max = cfg_m.c_max();
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let full_bytes = open_w(&host_settings(), None).global_kv_bytes();
    for s in runs() {
        let host = s.gpu().is_none();
        let want = open_w(&s, None).last_logits(&rows[..c_max]).unwrap().0;
        for cfg in [cfg_s, cfg_m] {
            let mut b = open_w(&s, Some(cfg));
            let got = b.last_logits(&rows[..c_max]).unwrap().0;
            let rel = max_abs_diff(&got, &want) / want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(
                rel < 1e-5 && (host || rel == 0.0) && b.bounded_stats(0).unwrap().compactions == 0
            );
            b.reset_slot(0);
            let (logits, vocab) = b.last_logits(&rows).unwrap();
            let st = b.bounded_stats(0).unwrap();
            assert!(logits.len() == vocab && logits.iter().all(|v| v.is_finite()));
            assert!(st.t_true == 600 && st.t_frame <= c_max && st.compactions >= 5);
            assert_eq!(st.global_kv_bytes * 8, full_bytes);
        }
    }
    let mut eng = open_w(&host_settings(), Some(cfg_m));
    eng.warm_at(64, true, 64).unwrap();
    let run_one = |e: &mut Engine, tokens: Vec<u32>, max_tokens: usize| -> Vec<u32> {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut batch = Batch::new(e, Box::new(Fair));
        batch.budget(96);
        let sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 16,
            seed: Some(7),
            ..Sampling::default()
        };
        let req = Request {
            tokens,
            max_tokens,
            sampling,
            ..Request::default()
        };
        batch.submit(req, Box::new(move |ev| tx.send(ev).is_ok()));
        while batch.step().unwrap() {}
        rx.try_iter()
            .filter_map(|ev| match ev {
                Event::Token(id) => Some(id),
                _ => None,
            })
            .collect()
    };
    let long: Vec<u32> = (0..540).map(|i| ((i * 13 + 7) % 60 + 1) as u32).collect();
    assert_eq!(run_one(&mut eng, long, 6).len(), 6);
    assert_eq!(eng.bounded_stats(0).unwrap().t_frame, 0);
    assert_eq!(run_one(&mut eng, (3..15).collect(), 4).len(), 4);
    let g_ids = eng
        .last_guided(&rows[..16], &[Allowed::Few(vec![2, 5, 9])])
        .unwrap();
    assert!([2, 5, 9].contains(&g_ids[0]));
}
