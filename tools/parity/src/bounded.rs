//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::testing::{host_settings, row};
use tessera_engine::{
    Allowed, Batch, BoundedKvConfig, BoundedKvMode, Compute, Engine, Event, Fair, Graph, Launch,
    Op, Pins, Recipe, Request, Role, Row, Sampling, Weight, form::BF16_FORM,
};
use tessera_lower::{Device, Platform, Settings};
use tessera_run_device::testing::runs;
use tessera_testkit::max_abs_diff;

type Setup = (tessera_graph::Graph, Vec<Weight>);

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

/// A small frame that compacts every 64 rows.
pub fn frame(mode: BoundedKvMode) -> BoundedKvConfig {
    let mut c = BoundedKvConfig::default();
    (c.mode, c.sinks, c.merged, c.window, c.slack) = (mode, 64, 64, 64, 64);
    c
}

/// Warmup matches full KV and compaction works in `Batch`.
pub fn bounded_compact_batch(m: Setup) {
    let (cfg_m, cfg_s) = (frame(BoundedKvMode::Merge), frame(BoundedKvMode::Streaming));
    let cfg_z = BoundedKvConfig {
        bias_scale: 0.0,
        ..cfg_m
    };
    let c_max = cfg_m.c_max();
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let full_bytes = open_w(&m, &host_settings(), None).global_kv_bytes();
    for s in runs() {
        let host = s.gpu().is_none();
        let want = open_w(&m, &s, None).last_logits(&rows[..c_max]).unwrap().0;
        for cfg in [cfg_s, cfg_z, cfg_m] {
            let mut b = open_w(&m, &s, Some(cfg));
            let got = b.last_logits(&rows[..c_max]).unwrap().0;
            let rel = max_abs_diff(&got, &want) / want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(
                rel < 1e-5 && (host || rel == 0.0) && b.bounded_stats(0).unwrap().compactions == 0,
                "host={host}, mode={:?}, bias={}, relative error={rel:e}",
                cfg.mode,
                cfg.bias_scale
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
pub fn bounded_reuse_prefix(m: Setup) {
    let tok = |i: usize, salt: usize| ((i * 13 + salt) % 60 + 1) as u32;
    let shared: Vec<u32> = (0..400).map(|i| tok(i, 7)).collect();
    let prompt = |salt: usize| -> Vec<u32> {
        let mut t = shared.clone();
        t.extend((0..40).map(|i| tok(i, salt)));
        t
    };
    for mode in [BoundedKvMode::Streaming, BoundedKvMode::Merge] {
        let mut cfg = frame(mode);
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

/// Checks `Role::SlotBias` gating and fast `sm_121` attention selection.
pub fn bounded_bias_gate(graphs: [(&str, Graph); 3]) {
    let mk = |mode, bias_scale| BoundedKvConfig {
        bias_scale,
        ..frame(mode)
    };
    assert!(!mk(BoundedKvMode::Streaming, 1.0).uses_slot_bias());
    assert!(!mk(BoundedKvMode::Streaming, 0.0).uses_slot_bias());
    assert!(!mk(BoundedKvMode::Merge, 0.0).uses_slot_bias());
    assert!(!mk(BoundedKvMode::Merge, -0.0).uses_slot_bias());
    assert!(!mk(BoundedKvMode::Merge, f32::NAN).uses_slot_bias());
    assert!(!mk(BoundedKvMode::Merge, -1.0).uses_slot_bias());
    assert!(mk(BoundedKvMode::Merge, 1.0).uses_slot_bias());
    assert!(mk(BoundedKvMode::Merge, 0.5).uses_slot_bias());

    let plat = Platform::preset("cuda", "sm_121").unwrap();
    let bf16 = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let sm121 = Device::guess(&Settings::default()).on(plat);
    let cfgs = [
        mk(BoundedKvMode::Streaming, 1.0),
        mk(BoundedKvMode::Merge, 0.0),
        mk(BoundedKvMode::Merge, 1.0),
    ];
    let rules = |eng: &Engine, launch: Launch| -> Vec<&'static str> {
        let mut probe = eng.probe();
        probe.cost = sm121.clone();
        probe
            .explain(&bf16, launch)
            .unwrap()
            .plan
            .steps
            .iter()
            .map(|s| s.rule)
            .collect()
    };
    let host = host_settings();
    let base_rec = Recipe::default();
    for (name, base) in graphs {
        for cfg in cfgs {
            let eng = Engine::open_bounded(base.clone(), 2560, &base_rec, &host, cfg).unwrap();
            let g = eng.probe().graph().clone();
            let want = cfg.uses_slot_bias();
            let has = |r| g.entries[0].inputs.iter().any(|p| p.role == r);
            let biased = g
                .nodes
                .iter()
                .filter(|n| matches!(&n.op, Op::Attend(a) if a.slot_bias))
                .count();
            assert!(eng.bounded_plan().is_some() && has(Role::FramePositions), "{name}");
            assert_eq!(has(Role::SlotBias), want, "{name}");
            assert_eq!(biased > 0, want, "{name}");
            assert!(g.dims.iter().any(|d| d.name.as_str() == "FrameContext"), "{name}");

            let dec = rules(&eng, Launch::Decode(1));
            let fast = !want;
            match name {
                "gqa128" => {
                    assert_eq!(dec.contains(&"fast_gqa_attend"), fast, "{dec:?}");
                    assert!(!fast || !dec.contains(&"cuda_decode_sunk"), "{dec:?}");
                }
                "gemma4" => {
                    assert_eq!(dec.contains(&"fast_gqa512_decode"), fast, "{dec:?}");
                    let pre = rules(&eng, Launch::Prefill(64));
                    assert_eq!(pre.contains(&"fast_flash512_cuda"), fast, "{pre:?}");
                }
                "mla" => assert_eq!(dec.contains(&"fast_mla_attend"), fast, "{dec:?}"),
                _ => unreachable!(),
            }
        }
    }
}
