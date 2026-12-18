//! Collective KV resize protocol edge-case tests.
use super::target_spec;
use super::tp_kv_grow::{
    CollectiveKvHooks, ResizeGate, dflash_pair, dfly_graphs, load_dfly, open_target, paged_recipe,
    req,
};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tessera_engine::kv::{Aged, Error as KvError, PageCopy};
use tessera_engine::testing::{float_weights, gen_ids, host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, VisualPrompt, VisualSpan};
use tessera_engine_hooks::{
    Allowed, Edit, Error, Head, Hooks, Kept, Lanes, Pick, Row, TapsBuf, VerifyOut, sample::Sampler,
};
use tessera_lower::Slot;
use tessera_models::{dflash, mla, mtp};
use tessera_run::{Error as RunError, Profile, Run};
use tessera_speculate::{
    BatchCore, BatchDFlash, BatchDfly, BatchMtp, CostModel, DflyDrafter, Drafter, DualSelector,
    KeptPeer, ModeTokens, MtpDrafter, SpecLen, check_ranked_pool, dual_grow_kv_pool,
    dual_shrink_pool, finish_admit_grow, grow_admit_pool,
};
type ResizeFn = Box<dyn FnMut(usize) -> Result<usize, Error> + Send>;
struct Link(Sender<usize>, Receiver<usize>);
fn pair_links() -> [Link; 2] {
    let ((tx0, rx1), (tx1, rx0)) = (channel(), channel());
    [Link(tx0, rx0), Link(tx1, rx1)]
}
struct StubHooks {
    rank: Option<u32>,
    link: Link,
    lanes: Option<Lanes>,
    min: usize,
    max: usize,
    on_resize: Option<ResizeFn>,
}
macro_rules! stub_todo {
    ($($sig:tt)*) => { $($sig)* { unimplemented!() } };
}
macro_rules! stub_fns {
    ($(fn $name:ident(&$self:ident $(, $a:ident: $t:ty)*) -> $r:ty => $body:expr;)*) => {
        $(fn $name(&$self $(, $a: $t)*) -> $r { $body })*
    };
}
impl Hooks for StubHooks {
    stub_fns! {
        fn context(&self) -> usize => 64;
        fn slots(&self) -> usize => 2;
        fn words(&self) -> Option<usize> => None;
        fn edits_fit(&self, _n: usize) -> bool => false;
        fn stateful(&self) -> bool => false;
        fn tap_width(&self) -> Option<usize> => None;
        fn draft_taps(&self) -> Result<usize, Error> => Err(Error::Taps);
        fn rank(&self) -> Option<u32> => self.rank;
        fn lanes(&self) -> Option<&Lanes> => self.lanes.as_ref();
        fn min_pool_pages(&self) -> usize => self.min;
        fn max_pool_pages(&self) -> usize => self.max;
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }
    fn resize_kv_pool(&mut self, target: usize) -> Result<usize, Error> {
        let got = match &mut self.on_resize {
            Some(f) => f(target)?,
            None => target.clamp(self.min, self.max),
        };
        if let Some(l) = &mut self.lanes {
            l.set_pool(got);
        }
        Ok(got)
    }
    fn sync_min(&mut self, v: usize) -> Result<usize, Error> {
        self.link.0.send(v).map_err(|_| Error::Wire)?;
        let other = self
            .link
            .1
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| Error::Wire)?;
        Ok(v.min(other))
    }
    stub_todo!(fn runner(&self) -> &dyn Run);
    stub_todo!(fn copy_from(&mut self, _: Slot, _: usize, _: u64, _: usize) -> Result<(), Error>);
    stub_todo!(fn edited(&self, _: &[&Allowed], _: &[&[Edit]]) -> Result<Head, Error>);
    stub_todo!(fn settle(&mut self) -> Result<(), Error>);
    stub_todo!(fn told(&mut self, _: &[u8]) -> Result<Option<Vec<u8>>, Error>);
    stub_todo!(fn take_held(&mut self) -> Option<Profile>);
    stub_todo!(fn sync(&mut self, _: bool, _: u32) -> Result<bool, Error>);
    stub_todo!(fn commit(&mut self, _: usize) -> Result<(), Error>);
    stub_todo!(fn grow_kept(&mut self, _: &mut Kept, _: &[Row]) -> Result<(), Error>);
    stub_todo!(fn copy_kept_pages(&mut self, _: usize, _: &[PageCopy], _: Option<bool>) -> Result<(), Error>);
    stub_todo!(fn restore_kv(&mut self, _: Option<&mut Kept>, _: u32, _: &[u32], _: usize, _: bool) -> Result<usize, Error>);
    stub_todo!(fn spill_kv(&mut self, _: Option<&Kept>, _: u32, _: &[u32], _: bool));
    stub_todo!(fn fill_local(&mut self, _: &[Row]) -> Result<(), Error>);
    stub_todo!(fn step_taps_only(&mut self, _: &[Row]) -> Result<TapsBuf, Error>);
    stub_todo!(fn step_verify_rows(&mut self, _: &[Row], _: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>);
    stub_todo!(fn prefill_pick(&mut self, _: &[Row], _: &mut Sampler) -> Result<(u32, TapsBuf), Error>);
    stub_todo!(fn logits_local(&mut self, _: &[Row], _: &[u32], _: bool, _: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>);
    stub_todo!(fn launch_local(&mut self, _: &[Row], _: &[u32], _: Head, _: bool, _: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>);
}
struct StubPeer {
    lanes: Lanes,
    min: usize,
    max: usize,
    on_resize: Option<ResizeFn>,
}
impl KeptPeer for StubPeer {
    stub_fns! {
        fn peer_lanes(&self) -> Option<&Lanes> => Some(&self.lanes);
        fn peer_min_pages(&self) -> usize => self.min;
        fn peer_max_pages(&self) -> usize => self.max;
    }
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
        Some(&mut self.lanes)
    }
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
        let got = match &mut self.on_resize {
            Some(f) => f(target)?,
            None => target.clamp(self.min, self.max),
        };
        self.lanes.set_pool(got);
        Ok(got)
    }
    fn peer_copy_pages(&mut self, _: usize, _: &[PageCopy]) -> Result<(), Error> {
        Ok(())
    }
}
fn two_ranks<T: Send + 'static>(run: impl Fn(u32, Link) -> T + Send + Sync + 'static) -> (T, T) {
    let [l0, l1] = pair_links();
    let run = std::sync::Arc::new(run);
    let r1 = std::sync::Arc::clone(&run);
    let f = std::thread::spawn(move || r1(1, l1));
    (run(0, l0), f.join().unwrap())
}
fn over_budget() -> Error {
    Error::Run(tessera_run::Error::OverBudget {
        planned: 1,
        budget: 0,
    })
}
fn hooks(rank: u32, link: Link, lanes: Lanes, on_resize: Option<ResizeFn>) -> StubHooks {
    StubHooks {
        rank: Some(rank),
        link,
        lanes: Some(lanes),
        min: 1,
        max: 8,
        on_resize,
    }
}
/// Mixed paged/split layouts agree before branching without deadlock.
pub fn tp_mixed_layout() {
    let (a, b) = two_ranks(|rank, link| {
        let l = match rank {
            0 => Lanes::new(16, 8, 2, 4),
            _ => Lanes::new_split(16, 8, 2, 4, 2),
        };
        let mut h = hooks(rank, link, l, None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let g = dual_grow_kv_pool(&mut c, &mut (), 6, true).unwrap();
        let req = finish_admit_grow(&mut c, &mut (), 6, true);
        dual_shrink_pool(&mut c, &mut ()).unwrap();
        (g, matches!(req, Err(Error::Kept(KvError::NoRoom(_)))))
    });
    assert_eq!((a, b), ((false, true), (false, true)));
}
/// Peer capacity failure rolls back target and fatal errors propagate.
pub fn tp_peer_rollback() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 1), None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 1),
            min: 1,
            max: 8,
            on_resize: (rank == 1).then(|| Box::new(|_| Err(over_budget())) as ResizeFn),
        };
        let cap = dual_grow_kv_pool(&mut c, &mut p, 3, true).unwrap();
        let after_cap = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        p.on_resize = (rank == 1).then(|| Box::new(|_| Err(Error::Wire)) as ResizeFn);
        let fatal = dual_grow_kv_pool(&mut c, &mut p, 3, true);
        let after_fatal = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        (cap, after_cap, fatal.is_err(), after_fatal)
    });
    assert_eq!(a, (false, (1, 1), true, (1, 1)));
    assert_eq!(b, (false, (1, 1), true, (1, 1)));
}
/// Failed rollback fails closed with `Inconsistent` on all ranks.
pub fn tp_rollback_inconsistent() {
    let (a, b) = two_ranks(|rank, link| {
        let on_t = (rank == 1).then(|| {
            Box::new(|t: usize| if t == 4 { Err(over_budget()) } else { Ok(t) }) as ResizeFn
        });
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 4), on_t);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 4),
            min: 1,
            max: 8,
            on_resize: (rank == 1).then(|| Box::new(|_| Err(over_budget())) as ResizeFn),
        };
        matches!(
            dual_shrink_pool(&mut c, &mut p),
            Err(Error::Run(tessera_run::Error::Inconsistent))
        )
    });
    assert_eq!((a, b), (true, true));
}
/// Heterogeneous peer minima share one floor so later growth succeeds.
pub fn tp_peer_min_shrink() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 4), None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 4),
            min: if rank == 0 { 1 } else { 2 },
            max: 8,
            on_resize: None,
        };
        dual_shrink_pool(&mut c, &mut p).unwrap();
        let shrunk = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        assert!(finish_admit_grow(&mut c, &mut p, 2, true).unwrap());
        let g2 = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        assert!(finish_admit_grow(&mut c, &mut p, 3, true).unwrap());
        let g3 = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        (shrunk, g2, g3)
    });
    assert_eq!((a, b), (((1, 2), (2, 2), (4, 4)), ((1, 2), (2, 2), (4, 4))));
}
/// Open check rejects mismatched layouts and starting pool sizes.
pub fn tp_open_pool_mismatch() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(
            rank,
            link,
            match rank {
                0 => Lanes::new(16, 8, 2, 1),
                _ => Lanes::new_split(16, 8, 2, 1, 2),
            },
            None,
        );
        let base = [2, 64, 2, 0, 0, 0, 0, 2, 64, 4, 3, 0, 32, 0, 0, 0, 0, 0];
        let split_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(Lanes::new(16, 8, 2, 1));
        let p_diff = StubPeer {
            lanes: Lanes::new(16, 8, 2, if rank == 0 { 1 } else { 2 }),
            min: 1,
            max: 8,
            on_resize: None,
        };
        let pages_err = matches!(
            check_ranked_pool(&mut h, &p_diff, base, Ok(())),
            Err(Error::Rows)
        );
        let p_same = StubPeer {
            lanes: Lanes::new(16, 8, 2, 1),
            min: 1,
            max: 8,
            on_resize: None,
        };
        let mut ok = split_err && pages_err;
        for (idx, v0, v1) in [
            (0, 2, (1usize << 32) + 2),
            (1, 64, 32),
            (2, 4, 1),
            (7, 1, 2),
            (10, 3, 2),
            (11, 0, 17),
            (12, 0, 32),
        ] {
            let mut alt = base;
            alt[idx] = if rank == 0 { v0 } else { v1 };
            ok &= matches!(
                check_ranked_pool(&mut h, &p_same, alt, Ok(())),
                Err(Error::Rows)
            );
        }
        ok && check_ranked_pool(&mut h, &p_same, base, Ok(())).is_ok()
    });
    assert_eq!((a, b), (true, true));
}
/// Unranked idle OOM returns `NoRoom` while busy returns `Ok(false)`.
pub fn tp_unranked_required_cap() {
    let [link, _] = pair_links();
    let mut h = StubHooks {
        rank: None,
        link,
        lanes: Some(Lanes::new(16, 8, 2, 1)),
        min: 1,
        max: 8,
        on_resize: Some(Box::new(|_| Err(over_budget()))),
    };
    let mut c = BatchCore::new(&mut h, 2, 64, true);
    assert!(!grow_admit_pool(&mut c, &mut (), 3, false).unwrap());
    assert!(matches!(
        grow_admit_pool(&mut c, &mut (), 3, true),
        Err(Error::Kept(KvError::NoRoom(_)))
    ));
}
fn split_tiered(kv: usize, host: usize) -> Lanes {
    let mut l = Lanes::new_split(16, 8, 2, kv, 8);
    if host > 0 {
        l.enable_tier(host, Box::new(Aged::default()));
    }
    l
}
/// Open check distinguishes split-only, split+tiered, and physical capacities.
pub fn tp_open_tier_mismatch() {
    let (a, b) = two_ranks(|rank, link| {
        let kv = if rank == 0 { 4 } else { 1 };
        let mut h = hooks(rank, link, split_tiered(kv, 8), None);
        assert_eq!(h.lanes.as_ref().unwrap().pages(), 8);
        let base = [2, 64, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let vram_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(4, if rank == 0 { 0 } else { 4 }));
        let mode_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(2, if rank == 0 { 8 } else { 10 }));
        assert_eq!(h.lanes.as_ref().unwrap().pages(), 8);
        let host_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(2, 8));
        let same_ok = check_ranked_pool(&mut h, &(), base, Ok(())).is_ok();
        (vram_err, mode_err, host_err, same_ok)
    });
    assert_eq!((a, b), ((true, true, true, true), (true, true, true, true)));
}
enum Midrun {
    None,
    Tokens(ModeTokens),
    MaxK(usize),
}
struct TpEnv {
    tg: Graph,
    dg: Graph,
    recipe: Recipe,
    settings: tessera_engine::Settings,
    gate: Arc<ResizeGate>,
}
fn tp_env(tg: &Graph, dg: &Graph) -> (TpEnv, TpEnv) {
    let (recipe, settings, gate) = (paged_recipe(), host_settings(), ResizeGate::new());
    let f = TpEnv {
        tg: tg.clone(),
        dg: dg.clone(),
        recipe: recipe.clone(),
        settings: settings.clone(),
        gate: Arc::clone(&gate),
    };
    let l = TpEnv {
        tg: tg.clone(),
        dg: dg.clone(),
        recipe,
        settings,
        gate,
    };
    (l, f)
}
fn run_dflash_spec_case(
    tg: &Graph,
    dg: &Graph,
    prompt: &[u32],
    want: &[u32],
    (lead_sl, fol_sl): (SpecLen, SpecLen),
    (lead_toks, fol_toks): (ModeTokens, ModeTokens),
    midrun: Midrun,
) -> SpecLen {
    let ((le, fe), [[s0, s1], [c0, c1]]) = (tp_env(tg, dg), loopback_links());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&fe.tg, 197, (&fe.recipe, &fe.settings), ts, Box::new(c1));
        let o = (&Recipe::default(), &fe.settings);
        let mut dr =
            Drafter::open_ranked(fe.dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
        dr.load(&float_weights(&fe.dg, 199)).unwrap();
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(fe.gate));
        let mut b = BatchDFlash::new(&mut h, &mut dr)
            .unwrap()
            .with_spec_len(fol_sl)
            .with_mode_tokens(fol_toks);
        let res = b.follow();
        let snap = (
            b.cfg.adaptive.tokens().clone(),
            *b.cfg.spec_len.timing(),
            b.cfg.spec_len.clone(),
            b.cfg.adaptive.cost_observations(),
            b.cfg.adaptive.step_cost(4).to_bits(),
        );
        (res, h.resizes, snap)
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&le.tg, 197, (&le.recipe, &le.settings), ts, Box::new(c0));
    let o = (&Recipe::default(), &le.settings);
    let mut dr =
        Drafter::open_ranked(le.dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
    dr.load(&float_weights(&le.dg, 199)).unwrap();
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(le.gate));
    let (got, l_snap) = {
        let mut b = BatchDFlash::new(&mut h, &mut dr)
            .unwrap()
            .with_spec_len(lead_sl)
            .with_mode_tokens(lead_toks);
        if !matches!(midrun, Midrun::None) {
            b.submit(req(prompt, 4), Box::new(|_| true));
            while b.step().unwrap() {}
            b = match midrun {
                Midrun::None => b,
                Midrun::Tokens(t) => b.with_mode_tokens(t),
                Midrun::MaxK(k) => b.with_knobs(|c, n| (c == "spec" && n == "max_k").then_some(k)),
            };
        }
        let toks = Arc::new(Mutex::new(Vec::<u32>::new()));
        let sink = Arc::clone(&toks);
        b.submit(
            req(prompt, 6),
            Box::new(move |ev| {
                if let Event::Token(t) = ev {
                    sink.lock().unwrap().push(t);
                }
                true
            }),
        );
        while b.step().unwrap() {}
        let snap = (
            b.cfg.adaptive.tokens().clone(),
            *b.cfg.spec_len.timing(),
            b.cfg.spec_len.clone(),
            b.cfg.adaptive.cost_observations(),
            b.cfg.adaptive.step_cost(4).to_bits(),
        );
        (toks.lock().unwrap().clone(), snap)
    };
    let l_rs = h.resizes;
    let _ = te.dismiss();
    let (f_res, f_rs, f_snap) = f.join().unwrap();
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert_eq!(l_snap.0, f_snap.0);
    assert_eq!(l_snap.2, f_snap.2);
    assert_eq!((l_snap.3, l_snap.4), (f_snap.3, f_snap.4));
    let (mut l_timing, mut f_timing) = (l_snap.1, f_snap.1);
    assert_eq!(l_timing, f_timing);
    // Count-1 wire parity: next identical sample must transition identically.
    assert_eq!(
        l_timing.observe_verify(2, 10.0),
        f_timing.observe_verify(2, 10.0)
    );
    assert_eq!(l_timing, f_timing);
    l_snap.2
}
/// First Step syncs SpecLen, timing, and ModeTokens across ranks.
pub fn tp_dflash_spec_boundary() {
    let (tg, dg, _) = dflash_pair();
    let settings = host_settings();
    let prompt: Vec<u32> = (0..14).map(|i| ((i * 5) % 11) + 1).collect();
    let mut base = Engine::open(tg.clone(), 64, &Recipe::default(), &settings).unwrap();
    base.load(&float_weights(&tg, 197)).unwrap();
    let want = gen_ids(&mut base, req(&prompt, 6));
    run_dflash_spec_case(
        &tg,
        &dg,
        &prompt,
        &want,
        (SpecLen::fixed(1), SpecLen::fixed(3)),
        (ModeTokens::default(), ModeTokens::default()),
        Midrun::None,
    );
    let mut warm = SpecLen::adaptive(3, CostModel::dflash());
    for (rows, ms) in [(2, 10.0), (3, 100.0), (4, 100.0)] {
        warm.observe_verify(rows, ms);
        warm.observe_verify(rows, ms);
    }
    let cold = SpecLen::adaptive(3, CostModel::dflash());
    let mut toks = ModeTokens {
        tool_open: vec![3],
        tool_close: vec![4],
        ..Default::default()
    };
    toks.backticks.insert(5, "```".to_owned());
    run_dflash_spec_case(
        &tg,
        &dg,
        &prompt,
        &want,
        (warm, cold.clone()),
        (toks.clone(), ModeTokens::default()),
        Midrun::None,
    );
    // Single count-1 observation stays synced after wire round-trip.
    let mut single = SpecLen::adaptive(3, CostModel::dflash());
    single.observe_verify(2, 10.0);
    run_dflash_spec_case(
        &tg,
        &dg,
        &prompt,
        &want,
        (single, cold.clone()),
        (ModeTokens::default(), ModeTokens::default()),
        Midrun::None,
    );
    // Mid-run mode tokens reset adaptive state on both ranks.
    run_dflash_spec_case(
        &tg,
        &dg,
        &prompt,
        &want,
        (cold.clone(), cold),
        (ModeTokens::default(), ModeTokens::default()),
        Midrun::Tokens(toks),
    );
    // Mid-run with_knobs resyncs fixed max_k from 3 to 1.
    let tuned = run_dflash_spec_case(
        &tg,
        &dg,
        &prompt,
        &want,
        (SpecLen::fixed(3), SpecLen::fixed(3)),
        (ModeTokens::default(), ModeTokens::default()),
        Midrun::MaxK(1),
    );
    assert_eq!(tuned.max_k(), 1);
    // Open rejects mismatched stage_cap, causal, and d2t on both ranks.
    let ((le, fe), [[s0, s1], [c0, c1]]) = (tp_env(&tg, &dg), loopback_links());
    let (d2t_a, d2t_b): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (0..32).rev().collect());
    let da = d2t_a.clone();
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&fe.tg, 197, (&fe.recipe, &fe.settings), ts, Box::new(c1));
        let o = (&Recipe::default(), &fe.settings);
        let mut dr =
            Drafter::open_ranked(fe.dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(fe.gate));
        dr.set_stage_cap(32);
        let e1 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
        dr.set_causal(false);
        let e2 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
        dr.set_d2t(d2t_b).unwrap();
        let e3 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
        dr.set_d2t(da).unwrap();
        [e1, e2, e3, BatchDFlash::new(&mut h, &mut dr).is_ok()]
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&le.tg, 197, (&le.recipe, &le.settings), ts, Box::new(c0));
    let o = (&Recipe::default(), &le.settings);
    let mut dr =
        Drafter::open_ranked(le.dg.clone(), 64, 4, 0, o, two_place(false), ds, None).unwrap();
    assert!(matches!(dr.set_d2t(vec![0, 1, 2, 3]), Err(Error::Rows)));
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(le.gate));
    dr.set_stage_cap(0);
    let e1 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
    dr.set_stage_cap(32);
    dr.set_causal(true);
    let e2 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
    dr.set_causal(false);
    dr.set_d2t(d2t_a).unwrap();
    let e3 = matches!(BatchDFlash::new(&mut h, &mut dr), Err(Error::Rows));
    let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap();
    let got = Arc::new(Mutex::new(None));
    let g = Arc::clone(&got);
    let mut r = req(&[1, 2], 4);
    r.min_tokens = 1;
    b.submit(
        r,
        Box::new(move |ev| {
            if let Event::Done(why) = ev {
                *g.lock().unwrap() = Some(why);
            }
            true
        }),
    );
    assert_eq!((*got.lock().unwrap(), b.busy()), (None, true));
    assert_eq!(
        ([e1, e2, e3, true], f.join().unwrap()),
        ([true; 4], [true; 4])
    );
}
/// MTP paused re-admission uses rank 0's broadcast headroom policy.
pub fn tp_mtp_paused_headroom() {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (3, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let tw = float_weights(&tg, 211);
    let (p_a, p_b, p_c): (Vec<u32>, Vec<u32>, Vec<u32>) = (
        (0..14).map(|i| (i % 7) + 1).collect(),
        (0..14).map(|i| ((i * 2) % 7) + 1).collect(),
        (0..28).map(|i| ((i * 3) % 7) + 1).collect(),
    );
    let settings = host_settings();
    let mut base = Engine::open(tg.clone(), 64, &Recipe::default(), &settings).unwrap();
    base.load(&tw).unwrap();
    let want = [
        gen_ids(&mut base, req(&p_a, 24)),
        gen_ids(&mut base, req(&p_b, 4)),
        gen_ids(&mut base, req(&p_c, 6)),
    ];
    let ((le, fe), [[s0, s1], [c0, c1]]) = (tp_env(&tg, &dg), loopback_links());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&fe.tg, 211, (&fe.recipe, &fe.settings), ts, Box::new(c1));
        let mut dr = MtpDrafter::open_ranked(
            fe.dg.clone(),
            64,
            (&fe.recipe, &fe.settings),
            two_place(false),
            ds,
        )
        .unwrap();
        dr.load(&float_weights(&fe.dg, 223)).unwrap();
        dr.lanes_mut().unwrap().set_pool(4);
        let mut h = CollectiveKvHooks::new(&mut te, 4, Some(fe.gate));
        h.max_pages = 4;
        let mut b = BatchMtp::new(&mut h, &mut dr, 2).unwrap();
        let res = b.follow();
        (res, b.digest())
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&le.tg, 211, (&le.recipe, &le.settings), ts, Box::new(c0));
    let mut dr = MtpDrafter::open_ranked(
        le.dg.clone(),
        64,
        (&le.recipe, &le.settings),
        two_place(false),
        ds,
    )
    .unwrap();
    dr.load(&float_weights(&le.dg, 223)).unwrap();
    dr.lanes_mut().unwrap().set_pool(4);
    let mut h = CollectiveKvHooks::new(&mut te, 4, Some(le.gate));
    h.max_pages = 4;
    let (got, l_dig, paused_and_resumed) = {
        let mut b = BatchMtp::new(&mut h, &mut dr, 2)
            .unwrap()
            .with_admit_headroom(0);
        type Track = Arc<Mutex<(Vec<u32>, bool)>>;
        let outs: [Track; 3] = Default::default();
        for (ask, out) in [req(&p_a, 24), req(&p_b, 4), req(&p_c, 6)]
            .into_iter()
            .zip(outs.iter())
        {
            let sink = Arc::clone(out);
            b.submit(
                ask,
                Box::new(move |ev| {
                    let mut st = sink.lock().unwrap();
                    if let Event::Token(t) = ev {
                        st.0.push(t);
                    } else if matches!(ev, Event::Done(_)) {
                        st.1 = true;
                    }
                    true
                }),
            );
        }
        let (mut saw_pause, mut resumed_busy) = (false, false);
        while b.step().unwrap() {
            let live = outs.iter().filter(|o| !o.lock().unwrap().1).count();
            let kept = b.core.kept.as_ref().unwrap();
            let seated = (0..3).filter(|&s| kept.pages(s).is_some()).count();
            if b.core.waiting.is_empty() && seated < live {
                saw_pause = true;
            }
            if saw_pause && !outs[0].lock().unwrap().1 && seated == live && live >= 2 {
                resumed_busy = true;
            }
        }
        (
            outs.map(|o| o.lock().unwrap().0.clone()),
            b.digest(),
            saw_pause && resumed_busy,
        )
    };
    let _ = te.dismiss();
    let (f_res, f_dig) = f.join().unwrap();
    assert!(f_res.is_ok(), "{f_res:?}");
    assert!(paused_and_resumed, "expected busy paused re-admission");
    assert_eq!(got, want);
    assert_eq!(l_dig, f_dig);
}
pub(super) fn dual_graphs(seqs: u64, df_slots: u64) -> (Graph, Graph, Graph) {
    let mut tc = mla::Config::deepseek_small();
    (tc.stack.max_seqs, tc.stack.max_context) = (seqs, 64);
    let spec = target_spec(tc.stack.vocab, tc.stack.hidden, tc.stack.layers, false);
    let dc = dflash::Config::toy(&spec, 4, 0, df_slots, 64);
    tc.stack.taps = dc
        .tap_layers()
        .into_iter()
        .chain([mtp::tap_layer(&tc)])
        .collect();
    (
        mla::stepper::<mla::Moe>(&tc),
        dflash::stepper::<()>(&dc),
        mtp::stepper::<mla::Moe>(&mtp::config(&tc, false)),
    )
}
fn check_dual_open_tp(
    seqs: u64,
    df_slots: u64,
    sel0: DualSelector,
    sel1: DualSelector,
    want_ok: bool,
) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (tg, dg, mg) = dual_graphs(seqs, df_slots);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, mg_f, r_f, s_f) = (
        tg.clone(),
        dg.clone(),
        mg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let [ts, ms] = Drafter::share_transport(ts);
        let mut t = Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
            .unwrap();
        let o = (&Recipe::default(), &s_f);
        let mut d = Drafter::open_ranked(dg_f, 64, 4, 0, o, two_place(false), ds, None).unwrap();
        let mut m = MtpDrafter::open_ranked(mg_f, 64, (&r_f, &s_f), two_place(false), ms).unwrap();
        let res = BatchMtp::new_dual(&mut t, &mut d, &mut m, 2, sel1);
        if want_ok {
            res.is_ok()
        } else {
            matches!(res, Err(Error::Rows))
        }
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let [ts, ms] = Drafter::share_transport(ts);
    let mut t0 = Engine::open_ranked(
        tg,
        64,
        (&recipe, &settings),
        two_place(false),
        ts,
        Box::new(c0),
    )
    .unwrap();
    let o = (&Recipe::default(), &settings);
    let mut d0 = Drafter::open_ranked(dg, 64, 4, 0, o, two_place(false), ds, None).unwrap();
    let mut m0 =
        MtpDrafter::open_ranked(mg, 64, (&recipe, &settings), two_place(false), ms).unwrap();
    let res0 = BatchMtp::new_dual(&mut t0, &mut d0, &mut m0, 2, sel0);
    let ok0 = if want_ok {
        res0.is_ok()
    } else {
        matches!(res0, Err(Error::Rows))
    };
    assert_eq!((ok0, f.join().unwrap()), (true, true));
}
/// Dual open checks DualSelector parity and partial DFlash slots.
pub fn tp_dual_selector_slots() {
    let s1 = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2));
    let s3 = DualSelector::new(SpecLen::fixed(3), SpecLen::fixed(2));
    check_dual_open_tp(2, 2, s1.clone(), s3, false);
    check_dual_open_tp(2, 2, s1.clone(), s1, true);
    let s2 = DualSelector::new(SpecLen::fixed(2), SpecLen::fixed(2));
    check_dual_open_tp(4, 2, s2.clone(), s2.clone(), false);
    check_dual_open_tp(4, 1, s2.clone(), s2, true);
    let d_lo = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2)).with_dwell(2);
    let d_hi = d_lo.clone().with_dwell((1usize << 32) + 2);
    check_dual_open_tp(2, 2, d_lo, d_hi, false);
}
fn open_ranked_dfly(
    env: &TpEnv,
    mask: u32,
    ds: Box<dyn tessera_engine::comm::Transport>,
) -> DflyDrafter {
    let mut dr = DflyDrafter::open_ranked(
        env.dg.clone(),
        64,
        mask,
        (&env.recipe, &env.settings),
        two_place(false),
        ds,
    )
    .unwrap();
    load_dfly(&mut dr, &float_weights(&env.dg, 19));
    dr
}
fn run_dfly_tp_pair<T>(
    tg: &Graph,
    dg: &Graph,
    mask: u32,
    (lead_reuse, fol_reuse, drift_hash): (bool, bool, bool),
    drive: impl FnOnce(&mut BatchDfly<'_>) -> T,
) -> (T, Vec<usize>, Result<(), Error>, Vec<usize>) {
    let ((le, fe), [[s0, s1], [c0, c1]]) = (tp_env(tg, dg), loopback_links());
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&fe.tg, 7, (&fe.recipe, &fe.settings), ts, Box::new(c1));
        let mut dr = open_ranked_dfly(&fe, mask, ds);
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(fe.gate));
        let mut b = BatchDfly::new(&mut h, &mut dr).unwrap();
        assert!(!fol_reuse || b.reuse());
        b.core.hash ^= u32::from(drift_hash);
        (b.follow(), h.resizes)
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&le.tg, 7, (&le.recipe, &le.settings), ts, Box::new(c0));
    let mut dr = open_ranked_dfly(&le, mask, ds);
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(le.gate));
    let out = {
        let mut b = BatchDfly::new(&mut h, &mut dr).unwrap();
        assert!(!lead_reuse || b.reuse());
        drive(&mut b)
    };
    let l_rs = h.resizes;
    let _ = te.dismiss();
    let (f_res, f_rs) = f.join().unwrap();
    (out, l_rs, f_res, f_rs)
}
fn check_dfly_step_err(lead_reuse: bool, fol_reuse: bool, drift_hash: bool) {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let flags = (lead_reuse, fol_reuse, drift_hash);
    let (r0, _, r1, _) = run_dfly_tp_pair(&tg, &dg, dcfg.mask_token, flags, |b| {
        b.submit(req(&[1, 2, 3, 4], 2), Box::new(|_| true));
        b.step()
    });
    let ok = |e: Option<&Error>| {
        matches!(
            (drift_hash, e),
            (true, Some(Error::Run(RunError::OutputsDisagree))) | (false, Some(Error::Rows))
        )
    };
    assert!(ok(r0.as_ref().err()) && ok(r1.as_ref().err()));
}
/// Ranked DFly rejects asymmetric reuse and hash drift lockstep.
pub fn tp_dfly_reuse_mismatch() {
    check_dfly_step_err(true, false, false);
    check_dfly_step_err(false, true, false);
    check_dfly_step_err(true, true, true);
}
/// Ranked DFly replays visual prompts without stale text-prefix reuse.
pub fn tp_dfly_visual_replay() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let settings = host_settings();
    let prompt: Vec<u32> = (0..12).map(|i| (i % 7) + 1).collect();
    let hidden = dcfg.hidden as usize;
    let vis = VisualPrompt {
        embeddings: vec![0.25; 4 * hidden],
        hidden,
        spans: vec![VisualSpan {
            pos: 2,
            len: 4,
            embed_off: 0,
            grid_h: 2,
            grid_w: 2,
            row_stride: 2,
        }],
    };
    let mut base = Engine::open(tg.clone(), 64, &Recipe::default(), &settings).unwrap();
    base.load(&float_weights(&tg, 7)).unwrap();
    let mut vreq = req(&prompt, 4);
    vreq.visual = Some(vis.clone());
    let want = gen_ids(&mut base, vreq);
    let (got, l_rs, f_res, f_rs) =
        run_dfly_tp_pair(&tg, &dg, dcfg.mask_token, (true, true, false), |b| {
            b.submit(req(&prompt, 4), Box::new(|_| true));
            while b.step().unwrap() {}
            let mut vr = req(&prompt, 4);
            vr.visual = Some(vis);
            let out = Arc::new(Mutex::new(Vec::<u32>::new()));
            let sink = Arc::clone(&out);
            b.submit(
                vr,
                Box::new(move |ev| {
                    if let Event::Token(t) = ev {
                        sink.lock().unwrap().push(t);
                    }
                    true
                }),
            );
            while b.step().unwrap() {}
            out.lock().unwrap().clone()
        });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
}
