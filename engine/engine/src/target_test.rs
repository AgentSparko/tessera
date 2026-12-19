//! Unit tests for ranked speculative plan selection.

use crate::target::{can_queue_commit, decide_plan};
use crate::testing::{float_weights, loopback_links, open_ranked_target, row, two_place};
use crate::{Engine, Error, Hooks, Recipe, Row};
use tessera_engine_comm::Sockets;
use tessera_graph::{Graph, Role};
use tessera_lower::{Cache, Error as Le, Scoped, Settings, Wants};
use tessera_models::{mla, mtp};
use tessera_run::Error as Re;

type P = Result<usize, Error>;
fn vote(r0: (P, P), r1: (P, P)) -> (Result<bool, Error>, Result<bool, Error>) {
    let [[mut c0, mut c1], _] = loopback_links();
    let t = std::thread::spawn(move || decide_plan(Some(&mut c1), r1.0, r1.1));
    (decide_plan(Some(&mut c0), r0.0, r0.1), t.join().unwrap())
}

#[test]
fn ranked_plan_votes() {
    let u = || Err(Error::Lower(Le::Unbound));
    let is_u = |r: Result<bool, Error>| matches!(r, Err(Error::Lower(Le::Unbound)));
    let is_d = |r: Result<bool, Error>| matches!(r, Err(Error::Run(Re::OutputsDisagree)));
    for (r0, r1, w) in [
        ((Ok(10), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (u(), Ok(15)), true),
        ((Ok(20), Ok(15)), (Ok(10), u()), false),
        ((Ok(10), Ok(15)), (Ok(20), Ok(15)), true),
    ] {
        let (a, b) = vote(r0, r1);
        assert_eq!((a.unwrap(), b.unwrap()), (w, w));
    }
    let (a, b) = vote((Ok(10), u()), (u(), Ok(15)));
    assert!(is_u(a) && is_u(b));
    let (a, b) = vote((Ok(10), Ok(15)), (u(), u()));
    assert!(is_d(a) && is_u(b));
}

fn open_rank(g: Graph, s: Sockets, c: Sockets) -> Engine {
    let (w, set) = (float_weights(&g, 7), Settings::default());
    open_ranked_target(g, 16, &set, two_place(false), (Box::new(s), c), &w)
}

#[test]
fn ranked_taps_plans() {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 16);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let g = mla::stepper::<mla::Moe>(&cfg);
    let r = |i| row(0, i + 1, i);
    let (rows, [[s0, s1], [c0, c1]]) = (vec![r(0), r(1), r(2), r(3)], loopback_links());
    let (g1, r1) = (g.clone(), rows.clone());
    let t = std::thread::spawn(move || {
        let mut e = open_rank(g1, s1, c1);
        let mut sc = Scoped::default();
        (sc.at, sc.barred) = ("tail".into(), vec!["argmax".into()]);
        let mut rec = Recipe::default();
        rec.scoped.push(sc);
        (e.device, e.plans) = (e.device.clone().with(&rec), Cache::default());
        let both = Wants::roles(&e.graph, e.full, &[Role::Tokens, Role::Taps]);
        assert!(e.steps(&r1, &[3], both).is_err());
        let b = e.step_taps_only(&r1).unwrap();
        e.fill_local(&r1).unwrap();
        let out = b.into_host(e.runner.as_ref(), e.taps.unwrap()).unwrap();
        let mut bad = Recipe::default();
        (bad.favor, bad.require_favored) = (Some("x".into()), true);
        (e.device, e.plans) = (e.device.clone().with(&bad), Cache::default());
        (out, e.step_taps_only(&r1).err())
    });
    let mut e0 = open_rank(g, s0, c0);
    let b0 = e0.step_taps_only(&rows).unwrap();
    e0.fill_local(&rows).unwrap();
    let out0 = b0.into_host(e0.runner.as_ref(), e0.taps.unwrap()).unwrap();
    let (err0, (out1, err1)) = (e0.step_taps_only(&rows).err(), t.join().unwrap());
    assert!(out0 == out1 && matches!(err0, Some(Error::Run(Re::OutputsDisagree))));
    assert!(matches!(err1, Some(Error::Lower(Le::FavoredUnused(_)))));
}

#[test]
fn cached_prefill_plans() {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 1024);
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    let g = mla::stepper::<mla::Moe>(&cfg);
    let w = float_weights(&g, 11);
    let mut e = Engine::open(g, 1024, &Recipe::default(), &Settings::default()).unwrap();
    e.load(&w).unwrap();
    e.warm(4, true).unwrap();
    let warmed = e.plans.len();
    let span = |base: u32| -> Vec<Row> { (0..4).map(|i| row(0, i + 1, base + i)).collect() };
    // Warmed Context=256 reuses Taps for fill and taps.
    e.fill_local(&span(0)).unwrap();
    let _ = e.step_taps_only(&span(4)).unwrap();
    assert_eq!(e.plans.len(), warmed);
    // Next Context=512 bucket lowers one plan, not two.
    e.fill_local(&span(256)).unwrap();
    let _ = e.step_taps_only(&span(260)).unwrap();
    assert_eq!(e.plans.len(), warmed + 1);
}

#[test]
fn warm_stateful_verify() {
    use tessera_models::qwen4_exp::{self, Moe};
    let mut cfg = qwen4_exp::Config::tiny();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (10, 64);
    cfg.stack.taps = vec![1];
    let g = qwen4_exp::stepper::<Moe>(&cfg);
    let w = float_weights(&g, 17);
    let mut e = Engine::open(g, 64, &Recipe::default(), &Settings::default()).unwrap();
    e.load(&w).unwrap();
    e.set_ple(crate::PleStore::open(crate::testing::ple_table().1).unwrap());
    e.warm(9, false).unwrap();
    e.warm(16, false).unwrap();
    let warmed = e.plans.len();
    let batch = |s, n| -> Vec<Row> { (0..n).map(|i| row(i % s, i + 1, i / s)).collect() };
    e.step_taps(&batch(10, 16)).unwrap();
    for (s, n) in [(10, 16), (1, 9), (2, 16), (4, 16), (8, 16)] {
        let rows = batch(s, n);
        e.step_verify_local(&rows, false).unwrap();
        e.step_verify_local(&rows, true).unwrap();
    }
    assert_eq!(e.plans.len(), warmed);
    let hid = vec![0.1f32; cfg.stack.hidden as usize];
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    let ptr1 = e.kept_plan.as_ref().unwrap().steps.as_ptr();
    e.ensure_kept_plan().unwrap();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert_eq!(e.kept_plan.as_ref().unwrap().steps.as_ptr(), ptr1);
    e.ensure_kept_plan().unwrap();
    e.kept_plan.as_mut().unwrap().weights.clear();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert!(!e.kept_plan.as_ref().unwrap().weights.is_empty());
    e.kept_plan.as_mut().unwrap().id = 0;
    e.ensure_kept_plan().unwrap();
    let ptr0 = e.kept_plan.as_ref().unwrap().steps.as_ptr();
    e.pick_hidden_ext(None, Some(&hid), 1, None, false).unwrap();
    assert_ne!(e.kept_plan.as_ref().unwrap().steps.as_ptr(), ptr0);
}

#[test]
fn commit_queue_mapped_tables() {
    use tessera_lower::kernels::Map;
    use tessera_lower::{KernelRef, Plan, Slot, Step};
    use tessera_mem::Buffer;
    use tessera_run::held::{Held, Holds};
    use tessera_testkit::TestBuf;
    let s = |b| Slot::floats(b, 4);
    let tbl = s(3);
    let mut step = Step {
        kernel: KernelRef::new(Map::plain(Vec::new())),
        rule: "group_pool",
        site: None,
        reads: vec![s(0)],
        write: s(1),
        also: vec![s(2)],
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: Some(tbl),
        index_table: None,
    };
    let plan = Plan {
        buffers: vec![16, 16, 16, 32],
        zones: vec![0; 4],
        table: Some(tbl),
        steps: vec![step.clone()],
        ..Plan::default()
    };
    let bind = |f: fn(u32, usize, Holds) -> Buffer| {
        let mut h = Held::default();
        h.bind(&plan, |z, n, k| Ok(f(z, n, k))).unwrap();
        h
    };
    let priv_h = bind(|z, n, _| Buffer::new(z, TestBuf::new(vec![0; n], false)));
    assert!(can_queue_commit(&plan.steps, &priv_h));
    // Fenced host-mapped control buffers (unified memory) remain queueable.
    let fenced_h = bind(|z, n, k| Buffer::new(z, TestBuf::new(vec![0; n], k == Holds::Control)));
    assert!(fenced_h.get(tbl).backing().mapped().is_some());
    assert!(can_queue_commit(&plan.steps, &fenced_h));
    // Unfenced host-mapped page table or index_table vetoes async queue.
    let host_h = bind(|z, n, k| match k {
        Holds::Control => Buffer::host(z, n),
        _ => Buffer::new(z, TestBuf::new(vec![0; n], false)),
    });
    assert!(!can_queue_commit(&plan.steps, &host_h));
    (step.table, step.index_table) = (None, Some(tbl));
    assert!(!can_queue_commit(&[step], &host_h));
}

#[test]
fn open_refuses_plans() {
    let g = || crate::testing::toy_decoder(1, 16, 0).0;
    let open = |memory| {
        let settings = Settings {
            memory,
            ..tessera_run::testing::host()
        };
        Engine::open(g(), 16, &Recipe::default(), &settings)
    };
    let refused = open(crate::Memory::Bytes(1024));
    assert!(matches!(
        refused,
        Err(crate::Error::Run(tessera_run::Error::OverBudget { .. }))
    ));
    assert!(open(crate::Memory::Off).is_ok());
    let mut keyed = g();
    keyed.entries[0].inputs[2].role = Role::Keys;
    let refused = Engine::open(keyed, 16, &Recipe::default(), &tessera_run::testing::host());
    assert!(matches!(
        refused,
        Err(crate::Error::Port {
            entry: 0,
            role: Role::Keys
        })
    ));
}

#[test]
fn warm_suffix_verify() {
    use tessera_models::{decoder, shared::Swiglu};
    let mut cfg = decoder::Config::toy(4, 128);
    cfg.stack.taps = vec![1];
    let g = decoder::stepper::<tessera_trace::Norm, Swiglu>(&cfg);
    let w = float_weights(&g, 29);
    for (suf_max, count, bucket) in [(32, 33, 40), (64, 65, 96)] {
        let mut r = Recipe::default();
        r.shape
            .parse(&format!("spec:suffix_max={suf_max}"))
            .unwrap();
        let mut e = Engine::open(g.clone(), 128, &r, &tessera_run::testing::host()).unwrap();
        e.load(&w).unwrap();
        assert_eq!(e.launch_bucket(count), bucket);
        e.warm(bucket, false).unwrap();
        let warmed = e.plans.len();
        for s in [1, 2, 4] {
            let rows: Vec<_> = (0..count as u32)
                .map(|i| row(i % s, i + 1, i / s))
                .collect();
            e.step_verify_local(&rows, false).unwrap();
            e.step_verify_local(&rows, true).unwrap();
        }
        assert_eq!(e.plans.len(), warmed, "suf_max={suf_max}");
    }
}

#[test]
fn warm_deep_contexts() {
    let (g, _) = crate::testing::toy_decoder(2, 65536, 0);
    let mut e = Engine::open(g, 65536, &Recipe::default(), &tessera_run::testing::host()).unwrap();
    // Prefills, tail splits, and decodes expand, others stay shallow.
    let d: &[usize] = &[1024, 4096, 8192, 16384, 32768, 65536];
    for (rows, prefill, ctx, want) in [
        (8192, true, 8192, &d[2..]),
        (1024, true, 1024, d),
        (64, true, 64, &[64, 4096, 8192, 16384, 32768, 65536][..]),
        (64, true, 8192, &[8192][..]),
        (512, true, 512, &[512][..]),
        (1, false, 1, &[1, 4096, 8192, 16384, 32768, 65536][..]),
        (4, false, 1, &[1, 8192, 32768, 65536][..]),
        (1, false, 8192, &[8192][..]),
    ] {
        assert_eq!(e.warm_contexts(rows, prefill, ctx), want);
    }
    (e.recurrent, e.zigzag_ratio) = (true, 2);
    assert_eq!(
        e.warm_contexts(2, false, 1),
        [1, 4096, 8192, 16384, 32768, 65536]
    );
    for (st, r, w) in [(false, 1, 1), (true, 1, 0), (true, 2, 1), (true, 0, 0)] {
        (e.used_attn, e.stateful, e.zigzag_ratio) = (true, st, r);
        assert_eq!(e.can_zigzag(), w == 1);
    }

    // Active chunks and non-pow2 contexts expand to self.context.
    for (ctx, chunk, want) in [
        (
            196_608usize,
            512usize,
            &[512, 4096, 8192, 16384, 32768, 65536, 131_072, 196_608][..],
        ),
        (
            458_752,
            256,
            &[
                256, 4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 458_752,
            ][..],
        ),
    ] {
        let (g, _) = crate::testing::toy_decoder(2, ctx as u64, 0);
        let mut e =
            Engine::open(g, ctx, &Recipe::default(), &tessera_run::testing::host()).unwrap();
        e.set_prefill_chunk(Some(chunk));
        assert_eq!(e.warm_contexts(chunk, true, chunk), want);
        assert_eq!(e.warm_contexts(1, false, 1).last().copied(), Some(ctx));
    }

    // Sizer matches Held stepped scratch rounding past 256 MiB.
    let a = tessera_lower::Plan {
        inputs: vec![tessera_lower::Slot::floats(0, 16)],
        buffers: vec![64, 300 << 20],
        ..Default::default()
    };
    let b = tessera_lower::Plan {
        inputs: vec![
            tessera_lower::Slot::floats(0, 16),
            tessera_lower::Slot::floats(1, 16),
        ],
        buffers: vec![64, 64, 300 << 20],
        ..Default::default()
    };
    let host = tessera_run::testing::host();
    let guard = tessera_run::sizer::sizing();
    let mut sizer_run = tessera_run::open(a.clone(), &host).unwrap();
    sizer_run.replan(&b).unwrap();
    let sized = guard.sized().scratch;
    drop((sizer_run, guard));
    let mut real = tessera_run::open(a, &host).unwrap();
    real.replan(&b).unwrap();
    assert_eq!(sized, real.held().total());
    assert_eq!(sized, 128 + (320 << 20));
}
