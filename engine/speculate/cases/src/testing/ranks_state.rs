//! Ranked recurrent state and PLE replay parity tests.

use std::sync::{Arc, Mutex};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::testing::{
    batch_events, collect_ids, float_weights, host_settings, kept_k, loopback_links, ple_table,
    row, two_place,
};
use tessera_engine::{Batch, Engine, Error, Fair, PleStore, Row};
use tessera_engine_hooks::{
    self as hk, Head, Hooks, Kept, StateOp, encode_launch, encode_state_frame,
};
use tessera_graph::Graph;
use tessera_lower::{Recipe, Settings, Wants, kept};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_models::{inkling2 as ik, qwen4_exp as q4};
use tessera_trace::Norm;

fn open_ctl(g: fn() -> Graph, l: Option<(Sockets, Box<dyn Transport>)>, r: &Recipe) -> Engine {
    let settings = Settings {
        profile: Some(1),
        ..host_settings()
    };
    let g = g();
    let stored = float_weights(&g, 3);
    let mut engine = match l {
        Some((s, c)) => Engine::open_ranked(g, 16, (r, &settings), two_place(false), s, c).unwrap(),
        None => Engine::open(g, 16, r, &settings).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

fn open_pair(graph: fn() -> Graph, links: Option<[Sockets; 2]>, recipe: &Recipe) -> Engine {
    open_ctl(graph, links.map(|[s, c]| (s, Box::new(c) as _)), recipe)
}

fn with_ranks(
    graph: fn() -> Graph,
    recipe: &Recipe,
    tune: impl Fn(&mut Engine) + Send + Clone + 'static,
    body: impl FnOnce(&mut Engine, &mut Engine),
) -> Engine {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let theirs = recipe.clone();
    let tune_f = tune.clone();
    let follower = std::thread::spawn(move || {
        let mut e = open_pair(graph, Some([s1, c1]), &theirs);
        tune_f(&mut e);
        e.follow().unwrap();
    });
    let mut lead = open_pair(graph, Some([s0, c0]), recipe);
    tune(&mut lead);
    let mut alone = open_pair(graph, None, recipe);
    body(&mut lead, &mut alone);
    lead.dismiss().unwrap();
    follower.join().unwrap();
    lead
}

fn is_wire<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::Wire))
}

fn same_logits(lead: &mut Engine, alone: &mut Engine, slot: u32, pos: u32) -> bool {
    let q = [row(slot, 12, pos)];
    let (x, y) = (
        lead.last_logits(&q).unwrap().0,
        alone.last_logits(&q).unwrap().0,
    );
    tessera_testkit::max_abs_diff(&x, &y) < 1e-4
}

fn check_reuse(lead: &mut Engine, alone: &mut Engine, modulo: u32) {
    let (mut lb, mut ab) = (
        Batch::new(lead, Box::new(Fair)),
        Batch::new(alone, Box::new(Fair)),
    );
    lb.reuse();
    ab.reuse();
    let mut run = |prompt: &[u32], kept| {
        let (e, b) = (
            batch_events(&mut lb, prompt, 3),
            batch_events(&mut ab, prompt, 3),
        );
        assert_eq!((kept_k(&e), collect_ids(&e)), (kept, collect_ids(&b)));
        collect_ids(&e)
    };
    let p1 = [&[1, 3, 5, 2, 7][..], &run(&[1, 3, 5, 2, 7], None), &[9]].concat();
    let mut p2 = [&p1[..], &run(&p1, Some(p1.len() - 2))].concat();
    p2[p1.len()] = (p2[p1.len()] + 1) % modulo + 1;
    run(&p2, Some(p1.len()));
}

/// Verifies ranked recurrent snapshot and PLE replay parity.
pub fn ranks_replay_snaps() {
    fn ink() -> Graph {
        let mut c = ik::Config::small();
        c.stack.steps = tessera_engine::Steps::Masked;
        ik::stepper::<ik::Plain>(&c)
    }
    fn q3m() -> Graph {
        let mut c = Config::qwen3_small();
        c.stack.steps = tessera_engine::Steps::Masked;
        stepper::<Norm, Swiglu>(&c)
    }
    let (mut r, z, v) = (Recipe::default(), [row(0, 2, 0)], [vec![2], vec![2]]);
    let pick = |e: &mut Engine| is_wire(e.pick_hidden_ext(None, Some(&[0.0]), 1, None, false));
    let blocked = |e: &mut Engine| {
        is_wire(e.sync_min(4))
            && is_wire(e.fill_local(&z))
            && is_wire(e.start_slice(&z, 1))
            && is_wire(Hooks::resize_kv_pool(e, 2))
    };
    let step_eq =
        |l: &mut Engine, a: &mut Engine, q: &[Row]| l.step(q).unwrap() == a.step(q).unwrap();
    let peek = move |e: &mut Engine| e.logits_local(&z, &[0], false, true).is_ok();
    let save = |l: &mut Engine, a: &mut Engine, s| {
        l.copy_state(0, 4, s).unwrap() && a.copy_state(0, 4, s).unwrap()
    };

    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn(move || {
        let d = Recipe::default();
        let mut e = open_pair(ink, Some([s1, c1]), &d);
        assert!(e.heed().unwrap().as_deref() == Some(b"1") && !e.retune(&d).unwrap());
        assert!(e.heed().unwrap().as_deref() == Some(b"2") && e.retune(&d).unwrap());
        assert!(e.follow().is_ok() && Hooks::copy_state(&mut e, 0, 5, true).unwrap());
        assert!(peek(&mut e) && e.follow().is_ok() && e.commit(1).is_ok() && e.follow().is_ok());
    });
    let mut l = open_pair(ink, Some([s0, c0]), &r);
    let mut a = open_pair(ink, None, &r);
    check_reuse(&mut l, &mut a, 50);
    l.clear_state_snaps(99, &[]);
    assert!(!l.copy_state(99, 4, true).unwrap() && step_eq(&mut l, &mut a, &z));
    assert!(save(&mut l, &mut a, true) && step_eq(&mut l, &mut a, &[row(0, 8, 1)]));
    assert!(l.restore_state(1, 0, 4).unwrap() && a.restore_state(1, 0, 4).unwrap());
    assert!(same_logits(&mut l, &mut a, 1, 1) && l.tune_ranks(b"1").is_ok());
    assert!(save(&mut l, &mut a, true) && !l.retune(&r).unwrap() && blocked(&mut l));
    assert!(
        is_wire(l.logits_local(&z, &[0], false, false))
            && is_wire(Hooks::copy_state(&mut l, 0, 5, true))
    );
    assert!(is_wire(Hooks::told(&mut l, b"x")) && step_eq(&mut l, &mut a, &[row(0, 16, 2)]));
    assert!(save(&mut l, &mut a, false) && l.tune_ranks(b"2").is_ok());
    assert!(l.retune(&r).unwrap() && a.retune(&r).unwrap() && same_logits(&mut l, &mut a, 0, 2));
    assert!(l.dismiss().is_ok() && Hooks::copy_state(&mut l, 0, 5, true).unwrap());
    assert!(peek(&mut l) && peek(&mut a) && save(&mut l, &mut a, true));
    assert!(
        is_wire(l.commit(1))
            && is_wire(l.commit_rows(&[true]))
            && pick(&mut l)
            && l.dismiss().is_ok()
    );
    assert!(is_wire(Hooks::resize_kv_pool(&mut l, 2)));
    assert!(l.commit(1).is_ok() && a.commit(1).is_ok());
    assert!(same_logits(&mut l, &mut a, 0, 1) && l.restore_state(0, 0, 4).unwrap());
    assert!(a.restore_state(0, 0, 4).unwrap() && same_logits(&mut l, &mut a, 0, 3));
    assert!(l.dismiss().is_ok() && follower.join().is_ok() && l.restore_state(1, 0, 4).unwrap());
    Hooks::clear_state_snaps(&mut l, 0, &[]);
    assert!(
        is_wire(l.dismiss()) && is_wire(Hooks::restore_state(&mut l, 0, 0, 4)) && blocked(&mut l)
    );
    assert!(is_wire(l.step(&z)) && is_wire(l.copy_state(0, 4, true)));

    let (ple_path, cfg) = ple_table();
    let ple = move |e: &mut Engine| e.set_ple(PleStore::open(cfg.clone()).unwrap());
    with_ranks(
        q3m,
        &r,
        |_| {},
        |l, _| {
            assert!(l.scores(&z, &[0], &v[..1]).is_ok() && l.scores(&z, &[], &[]).is_err());
            assert!(l.scores(&z, &[1], &v[..1]).is_err() && l.scores(&z, &[0, 0], &v).is_err());
        },
    );
    let qwen = || {
        let mut c = q4::Config::tiny();
        c.stack.taps = vec![1];
        c.stack.steps = tessera_engine::Steps::Masked;
        q4::stepper::<q4::Moe>(&c)
    };
    let hid = vec![0.1f32; q4::Config::tiny().stack.hidden as usize];
    let [[s0, s1], [c0, c1]] = loopback_links();
    let pf = ple.clone();
    let qf = std::thread::spawn(move || {
        let mut e = open_pair(qwen, Some([s1, c1]), &Recipe::default());
        pf(&mut e);
        assert!(e.follow().is_ok() && peek(&mut e) && e.follow().is_ok());
        assert!(e.commit(1).is_ok() && e.follow().is_ok());
    });
    struct Tap(Sockets, Arc<Mutex<Vec<Vec<u8>>>>);
    impl Transport for Tap {
        fn rank(&self) -> u32 {
            self.0.rank()
        }
        fn ranks(&self) -> u32 {
            self.0.ranks()
        }
        fn exchange(&mut self, m: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
            self.1.lock().unwrap().push(m.to_vec());
            self.0.exchange(m)
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut ql = open_ctl(qwen, Some((s0, Box::new(Tap(c0, seen.clone())))), &r);
    let mut qa = open_pair(qwen, None, &r);
    ple(&mut ql);
    ple(&mut qa);
    check_reuse(&mut ql, &mut qa, 30);
    ql.hint_next_ple(vec![row(0, 1, 1), row(0, 2, 2)]);
    ql.hint_next_ple(vec![row(0, 9, 1), row(0, 10, 3)]);
    ql.hint_next_ple(vec![row(0, 1, 15), row(0, 2, 16)]);
    ql.seed_ple(99, &[1]);
    ql.seed_ple(0, &[1, 3, 5]);
    qa.seed_ple(0, &[1, 3, 5]);
    seen.lock().unwrap().clear();
    assert!(same_logits(&mut ql, &mut qa, 0, 3));
    ql.hint_next_ple(vec![row(0, 5, 1), row(0, 7, 2)]);
    assert!(same_logits(&mut ql, &mut qa, 0, 4));
    Hooks::hint_next_ple(&mut ql, vec![row(0, 7, 2)]);
    assert!(same_logits(&mut ql, &mut qa, 0, 5));
    ql.hint_next_ple(vec![row(0, 9, 3)]);
    assert!(ql.dismiss().is_ok());
    let mut got = Vec::new();
    for b in seen.lock().unwrap().drain(..) {
        if let Some(l) = b.strip_prefix(&[0; 4]).and_then(hk::decode_launch) {
            got.push((0u8, l.state_ops));
        } else if let Some(r) = b.strip_prefix(&[6, 0, 0, 0]) {
            got.push((6u8, hk::decode_state_frame(r).unwrap()));
        }
    }
    let hp = got[0].1.iter().any(|o| matches!(o, StateOp::HintPle(..)));
    assert!(got[0].0 == 0 && !hp && got[0].1.contains(&StateOp::SeedPle(0, vec![1, 3, 5])));
    let h1 = StateOp::HintPle(0, 1, vec![5, 7]);
    let h2 = StateOp::HintPle(0, 3, vec![9]);
    assert_eq!(got[1..], [(0, vec![h1]), (0, vec![]), (6, vec![h2])]);
    assert!(peek(&mut ql) && peek(&mut qa) && save(&mut ql, &mut qa, true));
    assert!(
        is_wire(ql.commit(1))
            && is_wire(ql.pick_hidden_ext(None, Some(&hid), 1, None, false))
            && ql.dismiss().is_ok()
    );
    assert!(ql.commit(1).is_ok() && qa.commit(1).is_ok() && same_logits(&mut ql, &mut qa, 0, 1));
    assert!(ql.dismiss().is_ok() && qf.join().is_ok());
    assert!(peek(&mut qa) && qa.pick_hidden_ext(None, Some(&hid), 1, None, false).is_ok());
    assert!(is_wire(qa.commit(1)));
    ql.seed_ple(0, &[1, 3, 4]);
    Hooks::seed_ple(&mut ql, 0, &[1, 3, 5]);
    assert!(is_wire(ql.step(&z)) && std::fs::remove_file(ple_path).is_ok());

    r.kept = &kept::PAGED16;
    let mut pl = with_ranks(ink, &r, |_| {}, |l, a| check_reuse(l, a, 50));
    let mut k = Kept::paged(2, 16, 4, 16);
    assert!(pl.copy_state(0, 4, true).unwrap());
    Hooks::clear_state_snaps(&mut pl, 0, &[]);
    assert!(is_wire(pl.grow_kept(&mut k, &z)) && k.pages(0).is_none_or(<[u32]>::is_empty));

    let (n, c) = (Wants::NONE, StateOp::Clear(0, vec![]));
    let oob = StateOp::HintPle(0, 15, vec![1, 2]);
    let [[_, s1], [mut c0, c1]] = loopback_links();
    let enc = |h, o: &[StateOp]| [vec![0; 4], encode_launch(&z, &[0], &h, n, &[], &[], o)].concat();
    let bads = [
        vec![0; 4],
        vec![6, 0, 0, 0, 1, 0, 0, 0, 99, 0, 0, 0],
        enc(Head::Full(Some(vec![])), std::slice::from_ref(&c)),
        enc(Head::Full(None), &[c.clone(), StateOp::Restore(1, 0, 6)]),
        encode_state_frame(6, &[c.clone(), StateOp::Restore(1, 0, 4)]),
        enc(Head::Full(None), &[c.clone(), oob.clone()]),
        encode_state_frame(6, &[c, oob]),
    ];
    let bad_f = std::thread::spawn(move || {
        let mut e = open_pair(ink, Some([s1, c1]), &Recipe::default());
        assert!(Hooks::copy_state(&mut e, 0, 4, true).unwrap());
        for i in 0..7 {
            let r = e.heed();
            assert!(match i {
                5.. => matches!(r, Err(Error::RowPlace)),
                _ => is_wire(r) == (i < 2),
            });
            assert!(Hooks::restore_state(&mut e, 0, 0, 4).unwrap());
        }
    });
    assert!(bads.iter().all(|b| c0.exchange(b).is_ok()) && bad_f.join().is_ok());
}

/// Verifies 2-rank ERNIE-5.5 paged warm prefix replay parity.
pub fn ranks_ernie_warm_replay() {
    use tessera_models::ernie55;

    let mut cfg = ernie55::Config::ernie55_small();
    cfg.stack.max_context = 32;
    let g = ernie55::stepper::<ernie55::Moe>(&cfg);
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let settings = host_settings();
    let open = |g: Graph, links: Option<[Sockets; 2]>, recipe: &Recipe| {
        let stored = float_weights(&g, 7);
        let mut e = match links {
            Some([sums, ctrl]) => Engine::open_ranked(
                g,
                32,
                (recipe, &settings),
                two_place(false),
                sums,
                Box::new(ctrl) as Box<dyn Transport>,
            ),
            None => Engine::open(g, 32, recipe, &settings),
        }
        .unwrap();
        e.load(&stored).unwrap();
        e
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = std::thread::spawn({
        let (g, recipe, settings) = (g.clone(), recipe.clone(), settings.clone());
        move || {
            let stored = float_weights(&g, 7);
            let mut e = Engine::open_ranked(
                g,
                32,
                (&recipe, &settings),
                two_place(false),
                s1,
                Box::new(c1) as Box<dyn Transport>,
            )
            .unwrap();
            e.load(&stored).unwrap();
            e.follow()
        }
    });
    let mut lead = open(g.clone(), Some([s0, c0]), &recipe);
    let mut alone = open(g, None, &recipe);
    let (mut lb, mut ab) = (
        Batch::new(&mut lead, Box::new(Fair)),
        Batch::new(&mut alone, Box::new(Fair)),
    );
    lb.budget(6);
    ab.budget(6);
    lb.reuse();
    ab.reuse();
    // Cold multi-chunk prefill saves HCA snaps, warm replay restores them.
    let p1: Vec<u32> = (1..=20).collect();
    let (e1, a1) = (batch_events(&mut lb, &p1, 3), batch_events(&mut ab, &p1, 3));
    assert_eq!((kept_k(&e1), collect_ids(&e1)), (None, collect_ids(&a1)));
    let (e2, a2) = (batch_events(&mut lb, &p1, 3), batch_events(&mut ab, &p1, 3));
    assert!(kept_k(&e2).is_some_and(|k| k > 0));
    assert_eq!(
        (kept_k(&e2), collect_ids(&e2)),
        (kept_k(&a2), collect_ids(&a2))
    );
    // Diverging tail reuses warm prefix with COW partial-page copy.
    let mut p2 = p1.clone();
    p2[19] = 42;
    let (e3, a3) = (batch_events(&mut lb, &p2, 3), batch_events(&mut ab, &p2, 3));
    assert!(kept_k(&e3).is_some_and(|k| k > 0));
    assert_eq!(
        (kept_k(&e3), collect_ids(&e3)),
        (kept_k(&a3), collect_ids(&a3))
    );
    drop(lb);
    lead.dismiss().unwrap();
    follower.join().unwrap().unwrap();
}
