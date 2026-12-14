//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{host_settings, loopback_links, row, two_place};
use tessera_engine::{
    Allowed, Batch, BoundedKvConfig, BoundedKvMode, Engine, Event, Fair, Recipe, Request, Row,
    Sampling, Weight,
};
use tessera_models::decoder::{self, Scales};
use tessera_models::shared::{Stack, Swiglu};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

type Setup = (tessera_graph::Graph, Vec<Weight>);

/// A small decoder with `seqs` slots and its noise weights.
fn model(seqs: u64, head_dim: u64) -> Setup {
    let mut stack = Stack::small(4 * head_dim, head_dim, 4 * head_dim);
    (stack.vocab, stack.max_seqs, stack.max_context) = (128, seqs, 2048);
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
    let ws = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    (g, ws)
}

fn open_w((g, ws): &Setup, s: &tessera_engine::Settings, b: Option<BoundedKvConfig>) -> Engine {
    let rec = Recipe::default();
    let mut e = match b {
        Some(c) => Engine::open_bounded(g.clone(), 2048, &rec, s, c).unwrap(),
        None => Engine::open(g.clone(), 2048, &rec, s).unwrap(),
    };
    e.load(ws).unwrap();
    e
}

/// Runs `prompts`: each answer's tokens and kept rows.
fn drive(
    b: &mut Batch<'_>,
    prompts: &[Vec<u32>],
    max_tokens: usize,
    sampling: Sampling,
) -> Vec<(Vec<u32>, usize)> {
    let rxs: Vec<_> = prompts
        .iter()
        .map(|tokens| {
            let (tx, rx) = std::sync::mpsc::channel();
            let req = Request {
                tokens: tokens.clone(),
                max_tokens,
                sampling,
                ..Request::default()
            };
            b.submit(req, Box::new(move |ev| tx.send(ev).is_ok()));
            rx
        })
        .collect();
    while b.step().unwrap() {}
    let fold = |(mut toks, mut kept): (Vec<u32>, usize), ev| {
        match ev {
            Event::Token(id) => toks.push(id),
            Event::Kept(n) => kept = n,
            _ => {}
        }
        (toks, kept)
    };
    rxs.into_iter()
        .map(|rx| rx.try_iter().fold((Vec::new(), 0), fold))
        .collect()
}

fn mk(mode: BoundedKvMode) -> BoundedKvConfig {
    let mut c = BoundedKvConfig::default();
    (c.mode, c.sinks, c.merged, c.window, c.slack) = (mode, 64, 64, 64, 64);
    c
}

/// Warmup matches full KV and compaction works in `Batch`.
#[test]
fn bounded_compact_batch() {
    let m = model(1, 64);
    let (cfg_m, cfg_s) = (mk(BoundedKvMode::Merge), mk(BoundedKvMode::Streaming));
    let c_max = cfg_m.c_max();
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let full_bytes = open_w(&m, &host_settings(), None).global_kv_bytes();
    for s in runs() {
        let host = s.gpu().is_none();
        let want = open_w(&m, &s, None).last_logits(&rows[..c_max]).unwrap().0;
        for cfg in [cfg_s, cfg_m] {
            let mut b = open_w(&m, &s, Some(cfg));
            let got = b.last_logits(&rows[..c_max]).unwrap().0;
            let rel = max_abs_diff(&got, &want) / want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(
                rel < 1e-5 && (host || rel == 0.0) && b.bounded_stats(0).unwrap().compactions == 0,
                "host={host}, mode={:?}, relative error={rel:e}",
                cfg.mode
            );
            b.reset_slot(0);
            let (logits, vocab) = b.last_logits(&rows).unwrap();
            let st = b.bounded_stats(0).unwrap();
            assert!(logits.len() == vocab && logits.iter().all(|v| v.is_finite()));
            assert!(st.t_true == 600 && st.t_frame <= c_max && st.compactions >= 5);
            assert_eq!(st.global_kv_bytes * 8, full_bytes);
        }
    }
    let mut eng = open_w(&m, &host_settings(), Some(cfg_m));
    eng.warm_at(64, true, 64).unwrap();
    let mut recipe = Recipe::default();
    recipe.shape.parse("tiled:band=4").unwrap();
    eng.probe()
        .explain(&recipe, tessera_engine::Launch::Prefill(64))
        .unwrap();
    assert!(eng.retune(&recipe).unwrap());
    let run_one = |e: &mut Engine, tokens: Vec<u32>, max_tokens: usize| -> Vec<u32> {
        let mut batch = Batch::new(e, Box::new(Fair));
        batch.budget(96);
        let sampling = Sampling {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 16,
            seed: Some(7),
            ..Sampling::default()
        };
        drive(&mut batch, &[tokens], max_tokens, sampling)
            .remove(0)
            .0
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

/// Reuse keeps only the immutable sink+pinned band after compaction.
#[test]
fn bounded_reuse_prefix() {
    let m = model(2, 16);
    let tok = |i: usize, salt: usize| ((i * 13 + salt) % 60 + 1) as u32;
    let shared: Vec<u32> = (0..400).map(|i| tok(i, 7)).collect();
    let prompt = |salt: usize| -> Vec<u32> {
        let mut t = shared.clone();
        t.extend((0..40).map(|i| tok(i, salt)));
        t
    };
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let mut cfg = mk(mode);
        cfg.pinned = 64;
        let fixed = cfg.fixed();
        assert!(fixed < shared.len() && cfg.c_max() < shared.len());
        let cold = |t: &[u32]| {
            let mut e = open_w(&m, &host_settings(), Some(cfg));
            let mut b = Batch::new(&mut e, Box::new(Fair));
            b.budget(96);
            drive(&mut b, &[t.to_vec()], 8, Sampling::default()).remove(0)
        };
        let mut e = open_w(&m, &host_settings(), Some(cfg));
        let mut b = Batch::new(&mut e, Box::new(Fair));
        b.budget(96);
        b.reuse();
        assert!(matches!(b.live_open(), Err(tessera_engine::Error::Live(_))));
        let go = |b: &mut Batch<'_>, p: &[Vec<u32>]| drive(b, p, 8, Sampling::default());
        let (a, other) = (prompt(1), prompt(2));
        // A differing continuation starts on the band and decodes cold.
        let first = go(&mut b, std::slice::from_ref(&a)).remove(0);
        assert_eq!((first.1, &first.0), (0, &cold(&a).0));
        let hit = go(&mut b, std::slice::from_ref(&other)).remove(0);
        assert_eq!((hit.1, &hit.0), (fixed, &cold(&other).0));
        let again = go(&mut b, &[a]).remove(0);
        assert_eq!((again.1, &again.0), (fixed, &first.0));
        // Two slots at once: nothing leaks between their frames.
        let both = go(&mut b, &[other, prompt(3)]);
        assert!(both.iter().all(|r| r.1 <= fixed));
        assert_eq!(both[0].0, hit.0);
        assert_eq!(both[1].0, cold(&prompt(3)).0);
        assert!(b.totals().unwrap().hits >= 3);
    }
}

/// A rank over `links`, or the engine alone.
fn opened(links: Option<[Sockets; 2]>, mode: BoundedKvMode) -> Engine {
    let (g, stored) = model(1, 16);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let place = two_place(false);
            let at = (&recipe, &settings);
            Engine::open_ranked_bounded(g, 2048, at, place, sums, control, mk(mode)).unwrap()
        }
        None => Engine::open_bounded(g, 2048, &recipe, &settings, mk(mode)).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Ranks compact their own heads in step with the lead.
#[test]
fn bounded_ranks() {
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let follower = std::thread::spawn(move || {
            opened(Some([s1, c1]), mode).follow().unwrap();
        });
        let mut lead = opened(Some([s0, c0]), mode);
        let mut alone = opened(None, mode);
        // The second pass starts from a reset slot.
        for _ in 0..2 {
            let (got, _) = lead.last_logits(&rows).unwrap();
            let (want, _) = alone.last_logits(&rows).unwrap();
            let top = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(max_abs_diff(&got, &want) / top < 1e-2);
            let cursors = |e: &Engine| {
                let s = e.bounded_stats(0).unwrap();
                (s.t_true, s.t_frame, s.compactions)
            };
            assert_eq!(cursors(&lead), cursors(&alone));
            assert!(cursors(&lead).2 >= 5);
            lead.reset_slot(0);
            alone.reset_slot(0);
        }
        assert!(lead.global_kv_bytes() < alone.global_kv_bytes());
        lead.dismiss().unwrap();
        follower.join().unwrap();
    }
}
