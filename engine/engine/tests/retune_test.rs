//! Recipe retuning and live prefix coalescing tests.

use tessera_engine::comm::Transport;
use tessera_engine::kv::KvConfig;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, kept_k, loopback_links, open_engine, req,
    row, run_reuse, toy_decoder, two_place,
};
use tessera_engine::{Batch, Engine, Event, Fair, Knobs, Row};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Dtype, Pins, Recipe, Settings, Wires, kept};
use tessera_models::mla;
use tessera_run_device::testing::runs;

#[test]
fn retune_rejects_incompatible() {
    let (graph, w) = toy_decoder(1, 16, 67);
    let base = Recipe {
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let bad_weights = Recipe {
        pins: Pins {
            weights: BF16_FORM,
            ..Pins::all(F32_FORM)
        },
        ..base.clone()
    };
    let bad_kept = Recipe {
        dtype: vec![Dtype::parse("@kept=bf16").unwrap()],
        ..base.clone()
    };
    let bad_layout = Recipe {
        kept: Engine::paged_layout(),
        ..base.clone()
    };
    let mut bad_mixed = base.clone();
    bad_mixed.pins.mixed.insert("w0".into(), vec![2, 4]);
    for settings in runs() {
        let mut engine = open_engine(&graph, &w, 16, &base, &settings);
        let want = gen_ids(&mut engine, req(&[3, 9, 4], 5));
        for bad in [&bad_weights, &bad_kept, &bad_layout, &bad_mixed] {
            assert!(!engine.retune(bad).unwrap());
        }
        assert_eq!(gen_ids(&mut engine, req(&[3, 9, 4], 5)), want);
    }
    check_ranked_retune();
}

fn check_ranked_retune() {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.layers = 2;
    cfg.stack.max_context = 4096;
    let graph = mla::stepper::<mla::RotatedMoe>(&cfg);
    let settings = host_settings();
    let mut base = Recipe {
        pins: Pins::default().default_native(),
        ..Recipe::default()
    };
    base.shape.parse("ranks:own_rows=4").unwrap();
    let knob = |k: &str| {
        let mut r = base.clone();
        r.shape.parse(k).unwrap();
        r
    };
    let fast = knob("tiled:band=4");
    let mut bad_sum = base.clone();
    bad_sum.dtype.push(Dtype::parse("@sum=bf16").unwrap());
    let cases: Vec<(Recipe, Recipe, bool)> = std::iter::once((fast.clone(), fast.clone(), true))
        .chain(
            [
                knob("arx_sum:max_grid=12"),
                knob("arx_sum:multi_lane_bytes=98304"),
                knob("arx_sum:two_rank_bytes=16384"),
                knob("grid_sum:threads=256"),
                knob("p2p_sum:threads=128"),
                knob("shard:min_gather_elems=4000000"),
                knob("ranks:own_rows=0"),
                knob("ranks:own_rows=2"),
                knob("ranks:split_rows=0"),
                knob("batch:rows=8"),
                bad_sum,
            ]
            .into_iter()
            .map(|r| (r.clone(), r, false)),
        )
        .chain(std::iter::once((
            fast.clone(),
            knob("arx_sum:max_grid=12"),
            false,
        )))
        .collect();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let prefill = [row(0, 5, 0), row(0, 7, 1), row(0, 9, 2), row(0, 2, 3)];
    let decode = [row(0, 4, 4)];
    let open = |s, c| {
        let (ctl, cfg): (Box<dyn Transport>, _) = (Box::new(c), (&base, &settings));
        let mut e = Engine::open_ranked(graph.clone(), 16, cfg, two_place(false), s, ctl).unwrap();
        e.ready().unwrap();
        e.load(&float_weights(&graph, 3)).unwrap();
        e
    };
    std::thread::scope(|sc| {
        let follower = sc.spawn(|| {
            let mut e = open(s1, c1);
            let mut idx = 0;
            while e.heed().unwrap().is_some() {
                let (_, ref r, want) = cases[idx];
                assert_eq!(e.retune(r).unwrap(), want);
                idx += 1;
            }
            assert_eq!(idx, cases.len());
        });
        let fresh = || {
            let mut e = Engine::open(graph.clone(), 16, &fast, &settings).unwrap();
            e.load(&float_weights(&graph, 3)).unwrap();
            e
        };
        let mut lead = open(s0, c0);
        for (idx, (r, _, want)) in cases.iter().enumerate() {
            lead.tune_ranks(&[idx as u8]).unwrap();
            assert_eq!(lead.retune(r).unwrap(), *want);
            if idx == 0 {
                let mut alone = fresh();
                assert_eq!(lead.step(&prefill).unwrap(), alone.step(&prefill).unwrap());
                assert_eq!(lead.step(&decode).unwrap(), alone.step(&decode).unwrap());
            }
        }
        // Ranks remain usable after fallback and mismatch rounds.
        let mut alone = fresh();
        assert_eq!(lead.step(&prefill).unwrap(), alone.step(&prefill).unwrap());
        assert_eq!(lead.step(&decode).unwrap(), alone.step(&decode).unwrap());
        lead.dismiss().unwrap();
        follower.join().unwrap();
    });
}

fn step_both(engine: &mut Engine) -> Vec<f32> {
    let seq0: Vec<Row> = (0..4).map(|i| row(0, i + 1, i)).collect();
    let seq1: Vec<Row> = (0..4).map(|i| row(1, 9 - i, i)).collect();
    let _ = engine.step(&seq0).unwrap();
    let _ = engine.step(&seq1).unwrap();
    engine.last_logits(&[row(0, 5, 4), row(1, 5, 4)]).unwrap().0
}

fn alias_slots(engine: &mut Engine, prefix: &[u32]) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let submit = |batch: &mut Batch<'_>, tokens: Vec<u32>| {
        batch.submit(req(&tokens, 2), Box::new(|_| true));
    };
    submit(&mut batch, [prefix, &[1, 2]].concat());
    while batch.step().unwrap() {}
    submit(&mut batch, [prefix, &[3, 4]].concat());
    submit(&mut batch, [prefix, &[5, 6]].concat());
    while batch.step().unwrap() {}
}

#[test]
fn retune_resets_prefix() {
    let (g, w) = toy_decoder(2, 64, 67);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let prefix: Vec<u32> = (0..16).map(|i| 1 + i % 7).collect();
    for settings in runs() {
        let mut engine = open_engine(&g, &w, 64, &base, &settings);
        // Alias physical page 0 across slots 0 and 1.
        alias_slots(&mut engine, &prefix);
        let mut clean_base = open_engine(&g, &w, 64, &base, &settings);
        assert_ne!(step_both(&mut engine), step_both(&mut clean_base));
        assert!(engine.retune(&bf16).unwrap());
        // Direct step proves retune unaliased lanes without Batch::new.
        let mut clean = open_engine(&g, &w, 64, &bf16, &settings);
        assert_eq!(step_both(&mut engine), step_both(&mut clean));
        let exact_toks = run_reuse(&mut open_engine(&g, &w, 64, &base, &settings), &prompt, 3);
        assert!(engine.retune(&base).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
        // Attached disk KV falls back to full reload.
        engine
            .set_kv_store(&KvConfig::parse("ram:,size=16M;ram:,size=16M").unwrap())
            .unwrap();
        assert!(!engine.retune(&bf16).unwrap());
        assert_eq!(run_reuse(&mut engine, &prompt, 3), exact_toks);
    }
}

#[test]
fn inflight_batch_coalesce() {
    let (g, w) = toy_decoder(4, 128, 41);
    let make = |rows: usize, extra: Option<&str>| {
        let mut shape = Knobs::default();
        shape.parse("batch:prefill_rows=32").unwrap();
        shape.parse("coalesce:min_prefix=32").unwrap();
        if let Some(f) = extra {
            shape.parse(f).unwrap();
        }
        Recipe {
            kept: &kept::PAGED16,
            kept_rows: Some(rows),
            shape,
            ..Recipe::default()
        }
    };
    let (recipe, s) = (make(256, None), Settings::default());
    let shared: Vec<u32> = (0..52).map(|i| (i % 15) as u32 + 1).collect();
    let p0 = [shared.as_slice(), &[3u32; 12]].concat();
    let p1 = [shared.as_slice(), &[9u32; 12]].concat();
    let short = vec![2u32, 4, 6, 8];
    let cold: Vec<Vec<u32>> = [&p0, &p1, &short]
        .iter()
        .map(|p| gen_ids(&mut open_engine(&g, &w, 128, &recipe, &s), req(p, 3)))
        .collect();
    let record = |b: &mut Batch<'_>, tok: &[u32], max: usize| {
        let (tx, rx) = std::sync::mpsc::channel();
        b.submit(req(tok, max), Box::new(move |e| tx.send(e).is_ok()));
        rx
    };
    let done = |v: &[Event]| v.iter().any(|e| matches!(e, Event::Done(_)));
    // Simultaneous cold burst with unrelated short request behind follower.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let rxs: Vec<_> = [&p0, &p1, &short]
        .iter()
        .map(|p| record(&mut batch, p, 3))
        .collect();
    // Step 1 admits leader and short, holding follower.
    assert!(batch.step().unwrap());
    let mut evs: Vec<Vec<Event>> = rxs.iter().map(|r| r.try_iter().collect()).collect();
    assert!(!collect_ids(&evs[2]).is_empty() && kept_k(&evs[1]).is_none());
    while batch.step().unwrap() {}
    for (ev, rx) in evs.iter_mut().zip(&rxs) {
        ev.extend(rx.try_iter());
    }
    assert_eq!(kept_k(&evs[1]), Some(48));
    assert_eq!(evs.iter().map(|e| collect_ids(e)).collect::<Vec<_>>(), cold);
    // Pre-cut leader preemption unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=80")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let dec = record(&mut batch, &[7u32; 64], 2);
    batch.submit(req(&p0, 3), Box::new(|_| true));
    let fol = record(&mut batch, &p1, 3);
    // Step 2 preempts p0 before the cut.
    assert!(batch.step().unwrap() && batch.step().unwrap());
    let mut fol_evs: Vec<Event> = fol.try_iter().collect();
    assert!(done(&dec.try_iter().collect::<Vec<_>>()));
    assert_eq!(
        (
            batch.running(),
            batch.totals().unwrap().pool.live_runs,
            kept_k(&fol_evs)
        ),
        (1, 0, None)
    );
    while batch.step().unwrap() {}
    fol_evs.extend(fol.try_iter());
    assert_eq!(collect_ids(&fol_evs), cold[1]);
    // Context retirement re-admits a queued follower.
    let mut eng = open_engine(&g, &w, 128, &make(128, Some("batch:rows=32")), &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let full0: Vec<u32> = (0..128).map(|i| (i % 15) as u32 + 1).collect();
    let mut full1 = full0.clone();
    full1[100] = 16;
    batch.submit(req(&full0, 2), Box::new(|_| true));
    let ctx_rx = record(&mut batch, &full1, 2);
    while batch.step().unwrap() {}
    assert!(done(&ctx_rx.try_iter().collect::<Vec<_>>()));
    // Leader abort unblocks held follower cleanly.
    let mut eng = open_engine(&g, &w, 128, &recipe, &s);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    batch.submit(req(&p0, 4), Box::new(|e| !matches!(e, Event::Token(_))));
    let abort_rx = record(&mut batch, &p1, 3);
    while batch.step().unwrap() {}
    assert_eq!(
        collect_ids(&abort_rx.try_iter().collect::<Vec<_>>()),
        cold[1]
    );
}

#[test]
fn place_split_threshold() {
    use tessera_graph::{Op, PathSeg, Placement, Row as GraphRow, Stage};
    let mut cfg = mla::Config::glm53(4, 16);
    cfg.stack.layers = 1;
    cfg.dense_layers = 1;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let (place, pins, wires) = (two_place(false), Pins::all(F32_FORM), Wires::default());
    let ag = Op::Row(GraphRow(vec![Stage::AllGather]));
    let is_kv_a = |p: &[PathSeg]| matches!(p.last(), Some(PathSeg::Field(s)) if s == "kv_a");
    let def = place.split(&g, (&pins, &wires, &Knobs::default())).unwrap();
    let mut high = Knobs::default();
    high.parse("shard:min_gather_elems=4000000").unwrap();
    let rep = place.split(&g, (&pins, &wires, &high)).unwrap();
    let def_w = def.weights.iter().find(|w| is_kv_a(&w.path)).unwrap();
    let rep_w = rep.weights.iter().find(|w| is_kv_a(&w.path)).unwrap();
    assert!(matches!(
        def_w.ty.placement,
        Placement::Split { axis: 0, .. }
    ));
    assert_eq!(rep_w.ty.placement, Placement::Replicated);
    assert_eq!(
        def.nodes.iter().filter(|n| n.op == ag).count(),
        rep.nodes.iter().filter(|n| n.op == ag).count() + 1
    );
}
