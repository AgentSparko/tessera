//! Distributed tree-verify fallback and multi-slot transition checks.

use crate::testing::{open_drafter, sink, target_spec};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, open_engine, req, two_place,
};
use tessera_engine::{Engine, Event, Recipe};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Allowed, Edit, Error, Head, Hooks, Kept, Pick, Row, TapsBuf, VerifyOut, VisualPrompt,
};
use tessera_graph::Graph;
use tessera_lower::Slot;
use tessera_models::{dflash, mla};
use tessera_run::{Profile, Run};
use tessera_speculate::{BatchDFlash, Drafter};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[derive(Default)]
struct Spy {
    hits: AtomicUsize,
    calls: AtomicUsize,
    big: AtomicUsize,
    slots: Mutex<Vec<u32>>,
    resizes: Mutex<Vec<usize>>,
}

struct TreeHooks<'a>(&'a mut Engine, u8, Arc<Spy>, Option<Lanes>);

macro_rules! fwd {
    () => {};
    (fn $n:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&self $(, $a: $t)*) -> $r { Hooks::$n(self.0 $(, $a)*) }
        fwd!($($rest)*);
    };
    (fn $n:ident(&mut self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&mut self $(, $a: $t)*) -> $r { Hooks::$n(self.0 $(, $a)*) }
        fwd!($($rest)*);
    };
}

impl Hooks for TreeHooks<'_> {
    fwd! {
        fn context(&self) -> usize; fn slots(&self) -> usize; fn words(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool; fn stateful(&self) -> bool;
        fn tap_width(&self) -> Option<usize>; fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>; fn rank(&self) -> Option<u32>;
        fn lanes_mut(&mut self) -> Option<&mut Lanes>;
        fn runner(&self) -> &dyn Run; fn copy_from(&mut self, d: Slot, o: usize, s: u64, b: usize) -> Result<(), Error>;
        fn edited(&self, a: &[&Allowed], e: &[&[Edit]]) -> Result<Head, Error>; fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, Error>; fn sync_min(&mut self, v: usize) -> Result<usize, Error>;
        fn set_slot_visual(&mut self, s: u32, v: Option<VisualPrompt>) -> (); fn set_slot_visual_local(&mut self, s: u32, v: Option<VisualPrompt>) -> ();
        fn take_slot_visual_local(&mut self, s: u32) -> Option<VisualPrompt>; fn clear_slot_visual_local(&mut self, s: u32) -> ();
        fn has_slot_visual(&self, s: u32) -> bool; fn slot_visual_cut(&self, s: u32, l: usize) -> usize;
        fn take_held(&mut self) -> Option<Profile>; fn sync(&mut self, s: bool, h: u32) -> Result<bool, Error>;
        fn commit(&mut self, r: usize) -> Result<(), Error>; fn commit_rows(&mut self, k: &[bool]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, p: usize, c: &[tessera_engine::kv::PageCopy], sp: Option<bool>) -> Result<(), Error>;
        fn restore_kv(&mut self, k: Option<&mut Kept>, s: u32, t: &[u32], sk: usize, l: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, k: Option<&Kept>, s: u32, h: &[u32], l: bool) -> ();
        fn kv_prefix_local(&self, t: &[u32], s: usize) -> Option<(usize, usize)>;
        fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>; fn step_taps_only(&mut self, r: &[Row]) -> Result<TapsBuf, Error>;
        fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn prefill_pick(&mut self, r: &[Row], s: &mut Sampler) -> Result<(u32, TapsBuf), Error>;
        fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, pk: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
        fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, pk: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
        fn has_tree_verify(&self) -> bool; fn compact_kv(&mut self, s: &[u32], a: &[u32], b: &[u32]) -> Result<(), Error>;
    }
    fn lanes(&self) -> Option<&Lanes> {
        self.3.as_ref().or_else(|| Hooks::lanes(self.0))
    }
    fn min_pool_pages(&self) -> usize {
        self.3
            .as_ref()
            .map_or_else(|| Hooks::min_pool_pages(self.0), |_| 1)
    }
    fn max_pool_pages(&self) -> usize {
        self.3
            .as_ref()
            .map_or_else(|| Hooks::max_pool_pages(self.0), |_| 8)
    }
    fn resize_kv_pool(&mut self, t: usize) -> Result<usize, Error> {
        let Some(v) = &mut self.3 else {
            return Hooks::resize_kv_pool(self.0, t);
        };
        let got = t.clamp(1, 8);
        *v = Lanes::new(v.page, 8, self.0.slots(), got);
        self.2.resizes.lock().unwrap().push(got);
        Ok(got)
    }
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        let cross = rows[0].position > 0 && rows.iter().any(|r| r.position >= 16);
        let hit = match self.1 {
            0 => false,
            4 => cross,
            5 | 6 => cross && kept.pool_pages() < 6,
            _ => rows.len() > 4 && rows[0].position > 0,
        };
        if hit {
            let n = self.2.hits.fetch_add(1, Ordering::SeqCst);
            if self.1 != 3 || n == 0 {
                return Err(match self.1 {
                    1 => Error::Kept(tessera_engine::kv::Error::TierFull),
                    3..=6 => Error::Kept(tessera_engine::kv::Error::NoRoom(1)),
                    _ => Error::Wire,
                });
            }
        }
        Hooks::grow_kept(self.0, kept, rows)
    }
    fn step_tree_verify(
        &mut self,
        r: &[Row],
        rp: &[u32],
        m: &[u32],
        p: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.2.calls.fetch_add(1, Ordering::SeqCst);
        if r.len() > 4 {
            self.2.big.fetch_add(1, Ordering::SeqCst);
        }
        if let Some(first) = r.first() {
            self.2.slots.lock().unwrap().push(first.slot);
        }
        Hooks::step_tree_verify(self.0, r, rp, m, p)
    }
}

fn tree_pair(seqs: u64, ctx: u64) -> (Graph, Graph) {
    let mut c = mla::Config::glm53_small();
    (
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.taps,
        c.tree_verify,
    ) = (seqs, ctx, vec![2], true);
    let spec = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false);
    let mut d = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    d.target_layers = vec![2];
    d.selector = Some(dflash::SelectorConfig {
        rank: 4,
        top_k: 3,
        svd_rank: None,
    });
    (
        mla::stepper::<mla::RotatedMoe>(&c),
        dflash::stepper::<Norm>(&d),
    )
}

fn tree_knob(cat: &str, name: &str) -> Option<usize> {
    match (cat, name) {
        ("spec", "tree_budget") => Some(8),
        ("spec", "tree_width") => Some(2),
        _ => None,
    }
}

fn open_local((tg, dg): &(Graph, Graph), (ts, ds): (u64, u64)) -> (Engine, Drafter) {
    let (s, r) = (host_settings(), Recipe::default());
    (
        open_engine(tg, &weights(tg, &mut Noise(ts)), 48, &r, &s),
        open_drafter(dg, &weights(dg, &mut Noise(ds)), 48, 4, 0, &s),
    )
}

fn open_tp(
    (tg, dg): &(Graph, Graph),
    (sum, ctl): (Box<dyn Transport>, Box<dyn Transport>),
) -> (Engine, Drafter) {
    let (mut r, s, [ts, ds]) = (
        Recipe::default(),
        host_settings(),
        Drafter::share_transport(sum),
    );
    r.kept = &tessera_lower::kept::PAGED16;
    let mut te = Engine::open_ranked(tg.clone(), 48, (&r, &s), two_place(true), ts, ctl).unwrap();
    te.load(&float_weights(tg, 211)).unwrap();
    let dr_r = (&Recipe::default(), &s);
    let mut dr =
        Drafter::open_ranked(dg.clone(), 48, 4, 0, dr_r, two_place(false), ds, None).unwrap();
    dr.load(&float_weights(dg, 223)).unwrap();
    (te, dr)
}

fn solo_run(g: &(Graph, Graph), seeds: (u64, u64), prompt: &[u32], max: usize) -> Vec<u32> {
    let (mut te, mut dr) = open_local(g, seeds);
    let (mut b, (tx, rx)) = (BatchDFlash::new(&mut te, &mut dr).unwrap(), sink());
    b.submit(req(prompt, max), tx);
    while b.step().unwrap() {}
    collect_ids(&rx.try_iter().collect::<Vec<_>>())
}

fn run_tp_fault(fault: u8) {
    let graphs = tree_pair(2, 48);
    // Faults 4-6 cross page 0 for tree and linear.
    let p1 =
        &[3u32, 9, 4, 11, 2, 7, 5, 12, 14, 1, 8, 6, 3, 9, 4][..if fault >= 4 { 15 } else { 12 }];
    let p2 = [7u32, 2, 12, 5];
    let want = |p| (fault != 2 && fault != 4).then(|| solo_run(&graphs, (211, 223), p, 6));
    let ((want1, want2), p1, (done_tx, done_rx)) =
        ((want(p1), want(&p2)), p1.to_vec(), mpsc::channel());
    std::thread::spawn(move || {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (spy0, spy1) = (Arc::new(Spy::default()), Arc::new(Spy::default()));
        let (g1, spy1_f) = (graphs.clone(), spy1.clone());
        let follower = std::thread::spawn(move || {
            let (mut te, mut dr) = open_tp(&g1, (Box::new(s1), Box::new(c1)));
            let v = (fault >= 5).then(|| Lanes::new(16, 8, 2, if fault == 5 { 3 } else { 5 }));
            let mut h = TreeHooks(&mut te, fault, spy1_f, v);
            BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob)
                .follow()
        });
        let ld = |a: &AtomicUsize| a.load(Ordering::SeqCst);
        let (mut te, mut dr) = open_tp(&graphs, (Box::new(s0), Box::new(c0)));
        let (mut ids1, mut ids2, mut b1) = (Vec::new(), Vec::new(), (0, 0));
        let res0 = {
            let v = (fault >= 5).then(|| Lanes::new(16, 8, 2, if fault == 5 { 3 } else { 5 }));
            let mut h = TreeHooks(&mut te, 0, spy0.clone(), v);
            let mut b = BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob);
            let run = |b: &mut BatchDFlash<'_>, p: &[u32]| -> Result<Vec<u32>, Error> {
                let (tx, rx) = sink();
                b.submit(req(p, 6), tx);
                while b.step()? {}
                Ok(collect_ids(&rx.try_iter().collect::<Vec<_>>()))
            };
            run(&mut b, &p1).and_then(|a| {
                ids1 = a;
                if fault == 3 {
                    b1 = (ld(&spy0.big), ld(&spy1.big));
                    ids2 = run(&mut b, &p2)?;
                }
                Ok(())
            })
        };
        if res0.is_ok() {
            te.dismiss().unwrap();
        }
        let res1 = follower.join().unwrap();
        let big = (ld(&spy0.big), ld(&spy1.big));
        let calls = (ld(&spy0.calls), ld(&spy1.calls));
        let rs = (
            spy0.resizes.lock().unwrap().clone(),
            spy1.resizes.lock().unwrap().clone(),
        );
        let _ = done_tx.send((
            (res0, res1),
            (ids1, ids2),
            ld(&spy1.hits),
            big,
            (big.0 - b1.0, big.1 - b1.1),
            calls,
            rs,
        ));
    });
    let ((res0, res1), (ids1, ids2), hits, big, big2, calls, rs) = done_rx
        .recv_timeout(Duration::from_secs(20))
        .expect("distributed tree fallback timed out");
    assert!(
        hits >= 1 && big.0 == big.1 && calls.0 == calls.1,
        "hits={hits} big={big:?}"
    );
    if fault == 2 || fault == 4 {
        assert!(res0.is_err() && res1.is_err() && big == (0, 0) && (fault != 4 || hits >= 2));
    } else {
        res0.and(res1).unwrap();
        assert_eq!(Some(ids1), want1);
        match fault {
            1 => assert_eq!(big, (0, 0)),
            5 => assert_eq!((hits, rs), (2, (vec![6, 1], vec![6, 1]))),
            6 => assert_eq!((hits, rs), (2, (vec![8, 1], vec![8, 1]))),
            _ => assert!(
                Some(ids2) == want2 && big2.0 >= 1 && big2.0 == big2.1,
                "req2={big2:?}"
            ),
        }
    }
}

/// Checks ranked tree fallback, asymmetric growth recovery, and error sync.
pub fn tp_tree_fallback_sync() {
    (1..=6).for_each(run_tp_fault);
}

/// Checks overlap silence and nonzero-slot tree drafting.
pub fn slot_transition_nonzero_tree() {
    let (graphs, p0, p1) = (tree_pair(2, 48), [3u32, 9, 4, 11], [7u32, 2, 12, 5]);
    let (want0, want1) = (
        solo_run(&graphs, (227, 229), &p0, 8),
        solo_run(&graphs, (227, 229), &p1, 18),
    );
    let ((mut te, mut dr), spy) = (open_local(&graphs, (227, 229)), Arc::new(Spy::default()));
    let mut h = TreeHooks(&mut te, 0, spy.clone(), None);
    let mut b = BatchDFlash::new(&mut h, &mut dr)
        .unwrap()
        .with_knobs(tree_knob);
    let ((tx0, rx0), (tx1, rx1)) = (sink(), sink());
    b.submit(req(&p0, 8), tx0);
    let (mut evs0, mut evs1, calls) = (Vec::new(), Vec::new(), || spy.calls.load(Ordering::SeqCst));
    while calls() == 0 {
        assert!(b.step().unwrap());
        evs0.extend(rx0.try_iter());
    }
    let done = |evs: &[Event]| evs.iter().any(|e| matches!(e, Event::Done(_)));
    assert!(!done(&evs0), "req 0 finished before overlap");
    let before_p1 = calls();
    b.submit(req(&p1, 18), tx1);
    let mut after_p0 = None;
    while b.step().unwrap() {
        evs0.extend(rx0.try_iter());
        evs1.extend(rx1.try_iter());
        if after_p0.is_none() && done(&evs0) {
            after_p0 = Some(calls());
        }
    }
    evs0.extend(rx0.try_iter());
    evs1.extend(rx1.try_iter());
    let (after_p0, slots) = (after_p0.unwrap(), spy.slots.lock().unwrap().clone());
    assert!(
        before_p1 >= 1 && after_p0 == before_p1 && slots.len() > after_p0,
        "slots={slots:?}"
    );
    assert!(
        slots[..before_p1].iter().all(|&s| s == 0) && slots[after_p0..].iter().all(|&s| s == 1)
    );
    assert_eq!((collect_ids(&evs0), collect_ids(&evs1)), (want0, want1));
}

pub fn tp4_conv_proj_parity() {
    use tessera_graph::{DType, Parts, PathSeg, Placement};
    use tessera_interp::{Tensor, run, run_ranks};
    use tessera_models::dflash::{SelectorConfig, stepper};
    use tessera_trace::Norm;
    let spec = tessera_models::dflash::TargetSpec {
        vocab: 32,
        hidden: 32,
        layers: 2,
        tied: false,
    };
    let mut cfg = tessera_models::dflash::Config::toy(&spec, 4, 31, 1, 32);
    let s = &mut cfg.stack;
    (s.hidden, s.heads, cfg.kv_heads, s.head_dim, s.ffn) = (32, 4, 4, 8, 64);
    cfg.conv = Some(tessera_models::dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    cfg.selector = Some(SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let (g, parts) = (stepper::<Norm>(&cfg), Parts::even(4));
    let sg = tessera_models::dflash_shard::shard(&g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::F32);
    let mut n = 0;
    for w in &sg.weights {
        if PathSeg::dotted(&w.path).ends_with(".kernel_projection") {
            assert!(matches!(w.ty.placement, Placement::Split { axis: 0, .. }));
            let r = w.ty.shape.0[0].value(&sg.dims, &|_| None).unwrap() as usize;
            assert_eq!(parts.counts(r).unwrap()[0] * 4, r);
            n += 1;
        }
    }
    assert_eq!(n, 2);
    let ws = tessera_testkit::weights(&g, &mut tessera_testkit::Noise(42));
    let (pos, tw): (Vec<u32>, usize) = ((4..8).collect(), cfg.tap_width() as usize);
    let feeds = [
        Tensor::u32(vec![4], vec![3, 31, 31, 31]),
        Tensor::u32(vec![4], pos.clone()),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], pos),
        Tensor::f32(vec![4, tw], vec![0.125; 4 * tw]),
        Tensor::u32(vec![8], (0..8).collect()),
        Tensor::u32(vec![8], vec![0; 8]),
    ];
    let r0 = run(&g, &ws, 0, &feeds).unwrap();
    let r4 = run_ranks(&sg, &ws, 0, &feeds, 4).unwrap();
    assert_eq!(r0[0].indices().unwrap(), r4[0].indices().unwrap());
    let (a, b) = (r0[1].floats().unwrap(), r4[1].floats().unwrap());
    assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4));
}
