//! Distributed tree-verify fallback and multi-slot transition checks.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;
use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, float_weights, host_settings, loopback_links, open_engine, req, two_place,
};
use tessera_engine::{Engine, Event, Recipe};
use tessera_engine_hooks::{Error, Head, Hooks, Kept, Pick, Row, TapsBuf, VerifyOut, lanes::Lanes};
use tessera_graph::Graph;
use tessera_models::{dflash, mla};
use tessera_speculate::{BatchDFlash, Drafter};
use tessera_speculate_cases::testing::{open_drafter, sink, target_spec};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[derive(Default)]
struct Spy {
    cnt: [AtomicUsize; 3],
    log: Mutex<(Vec<u32>, Vec<usize>)>,
}
struct TreeHooks<'a> {
    inner: &'a mut Engine,
    fault: u8,
    spy: Arc<Spy>,
    virt: Option<Lanes>,
}
impl Hooks for TreeHooks<'_> {
    tessera_speculate_cases::fwd_hooks_common!(@no_grow);
    tessera_speculate_cases::fwd_hooks_common! { @m
        fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>;
        fn step_taps_only(&mut self, r: &[Row]) -> Result<TapsBuf, Error>;
        fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, pk: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
        fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, pk: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
        fn compact_kv(&mut self, s: &[u32], a: &[u32], b: &[u32]) -> Result<(), Error>;
    }
    fn lanes(&self) -> Option<&Lanes> {
        self.virt.as_ref().or_else(|| Hooks::lanes(self.inner))
    }
    fn min_pool_pages(&self) -> usize {
        if self.virt.is_some() {
            1
        } else {
            Hooks::min_pool_pages(self.inner)
        }
    }
    fn max_pool_pages(&self) -> usize {
        if self.virt.is_some() {
            8
        } else {
            Hooks::max_pool_pages(self.inner)
        }
    }
    fn resize_kv_pool(&mut self, t: usize) -> Result<usize, Error> {
        let Some(v) = &mut self.virt else {
            return Hooks::resize_kv_pool(self.inner, t);
        };
        let got = t.clamp(1, 8);
        *v = Lanes::new(v.page, 8, self.inner.slots(), got);
        self.spy.log.lock().unwrap().1.push(got);
        Ok(got)
    }
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        let cross = rows[0].position > 0 && rows.iter().any(|r| r.position >= 16);
        let hit = match self.fault {
            0 => false,
            4 => cross,
            5 | 6 => cross && kept.pool_pages() < 6,
            _ => rows.len() > 4 && rows[0].position > 0,
        };
        if hit && (self.fault != 3 || self.spy.cnt[0].fetch_add(1, SeqCst) == 0) {
            if self.fault != 3 {
                self.spy.cnt[0].fetch_add(1, SeqCst);
            }
            return Err(match self.fault {
                1 => Error::Kept(tessera_engine::kv::Error::TierFull),
                3..=6 => Error::Kept(tessera_engine::kv::Error::NoRoom(1)),
                _ => Error::Wire,
            });
        }
        Hooks::grow_kept(self.inner, kept, rows)
    }
    fn step_tree_verify(
        &mut self,
        r: &[Row],
        rp: &[u32],
        m: &[u32],
        p: &[Pick],
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        self.spy.cnt[1].fetch_add(1, SeqCst);
        if r.len() > 4 {
            self.spy.cnt[2].fetch_add(1, SeqCst);
        }
        if let Some(f) = r.first() {
            self.spy.log.lock().unwrap().0.push(f.slot);
        }
        Hooks::step_tree_verify(self.inner, r, rp, m, p)
    }
}
fn tree_pair() -> (Graph, Graph) {
    let mut c = mla::Config::glm53_small();
    (
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.taps,
        c.tree_verify,
    ) = (2, 48, vec![2], true);
    let sp = target_spec(c.stack.vocab, c.stack.hidden, c.stack.layers, false);
    let mut d = dflash::Config::toy(&sp, 4, 0, 2, 48);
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
fn tree_knob(c: &str, n: &str) -> Option<usize> {
    match (c, n) {
        ("spec", "tree_budget") => Some(8),
        ("spec", "tree_width") => Some(2),
        _ => None,
    }
}
fn open_local((tg, dg): &(Graph, Graph), (ts, ds): (u64, u64)) -> (Engine, Drafter) {
    let (s, r) = (host_settings(), Recipe::default());
    let te = open_engine(tg, &weights(tg, &mut Noise(ts)), 48, &r, &s);
    (
        te,
        open_drafter(dg, &weights(dg, &mut Noise(ds)), 48, 4, 0, &s),
    )
}
fn open_tp(
    (tg, dg): &(Graph, Graph),
    sum: Box<dyn Transport>,
    ctl: Box<dyn Transport>,
) -> (Engine, Drafter) {
    let (mut r, s, [ts, ds]) = (
        Recipe::default(),
        host_settings(),
        Drafter::share_transport(sum),
    );
    r.kept = &tessera_lower::kept::PAGED16;
    let mut te = Engine::open_ranked(tg.clone(), 48, (&r, &s), two_place(true), ts, ctl).unwrap();
    te.load(&float_weights(tg, 211)).unwrap();
    let dr_r = Recipe::default();
    let mut dr = Drafter::open_ranked(
        dg.clone(),
        48,
        4,
        0,
        (&dr_r, &s),
        two_place(false),
        ds,
        None,
    )
    .unwrap();
    dr.load(&float_weights(dg, 223)).unwrap();
    (te, dr)
}
fn run_one(b: &mut BatchDFlash<'_>, p: &[u32], max: usize) -> Result<Vec<u32>, Error> {
    let (tx, rx) = sink();
    b.submit(req(p, max), tx);
    while b.step()? {}
    Ok(collect_ids(&rx.try_iter().collect::<Vec<_>>()))
}
fn solo_run(g: &(Graph, Graph), seeds: (u64, u64), p: &[u32], max: usize) -> Vec<u32> {
    let (mut te, mut dr) = open_local(g, seeds);
    run_one(&mut BatchDFlash::new(&mut te, &mut dr).unwrap(), p, max).unwrap()
}
fn run_tp_fault(fault: u8) {
    let g = tree_pair();
    let p1 =
        &[3u32, 9, 4, 11, 2, 7, 5, 12, 14, 1, 8, 6, 3, 9, 4][..if fault >= 4 { 15 } else { 12 }];
    let p2 = [7u32, 2, 12, 5];
    let want = |p| (fault != 2 && fault != 4).then(|| solo_run(&g, (211, 223), p, 6));
    let ((w1, w2), p1, (tx, rx)) = ((want(p1), want(&p2)), p1.to_vec(), mpsc::channel());
    std::thread::spawn(move || {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (sp0, sp1) = (Arc::new(Spy::default()), Arc::new(Spy::default()));
        let (g1, sp1_f) = (g.clone(), sp1.clone());
        let mk_v =
            move || (fault >= 5).then(|| Lanes::new(16, 8, 2, if fault == 5 { 3 } else { 5 }));
        let fol = std::thread::spawn(move || {
            let (mut te, mut dr) = open_tp(&g1, Box::new(s1), Box::new(c1));
            let mut h = TreeHooks {
                inner: &mut te,
                fault,
                spy: sp1_f,
                virt: mk_v(),
            };
            BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob)
                .follow()
        });
        let (mut te, mut dr) = open_tp(&g, Box::new(s0), Box::new(c0));
        let (mut i1, mut i2, mut b1) = (Vec::new(), Vec::new(), (0, 0));
        let r0 = {
            let mut h = TreeHooks {
                inner: &mut te,
                fault: 0,
                spy: sp0.clone(),
                virt: mk_v(),
            };
            let mut b = BatchDFlash::new(&mut h, &mut dr)
                .unwrap()
                .with_knobs(tree_knob);
            run_one(&mut b, &p1, 6).and_then(|a| {
                i1 = a;
                if fault == 3 {
                    b1 = (sp0.cnt[2].load(SeqCst), sp1.cnt[2].load(SeqCst));
                    i2 = run_one(&mut b, &p2, 6)?;
                }
                Ok(())
            })
        };
        if r0.is_ok() {
            te.dismiss().unwrap();
        }
        let r1 = fol.join().unwrap();
        let pair = |i: usize| (sp0.cnt[i].load(SeqCst), sp1.cnt[i].load(SeqCst));
        let big = pair(2);
        let rs = (
            sp0.log.lock().unwrap().1.clone(),
            sp1.log.lock().unwrap().1.clone(),
        );
        let _ = tx.send((
            (r0, r1),
            (i1, i2),
            sp1.cnt[0].load(SeqCst),
            big,
            (big.0 - b1.0, big.1 - b1.1),
            pair(1),
            rs,
        ));
    });
    let ((r0, r1), (i1, i2), hits, big, big2, calls, rs) =
        rx.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(hits >= 1 && big.0 == big.1 && calls.0 == calls.1);
    if fault == 2 || fault == 4 {
        assert!(r0.is_err() && r1.is_err() && big == (0, 0) && (fault != 4 || hits >= 2));
    } else {
        r0.and(r1).unwrap();
        assert_eq!(Some(i1), w1);
        match fault {
            1 => assert_eq!(big, (0, 0)),
            5 | 6 => {
                let wr = vec![if fault == 5 { 6 } else { 8 }, 1];
                assert_eq!((hits, rs), (2, (wr.clone(), wr)));
            }
            _ => assert!(Some(i2) == w2 && big2.0 >= 1 && big2.0 == big2.1),
        }
    }
}
/// Checks ranked tree fallback, asymmetric growth recovery, and slot transitions.
#[test]
fn dflash_tree_and_conv() {
    (1..=6).for_each(run_tp_fault);
    let (g, p0, p1) = (tree_pair(), [3u32, 9, 4, 11], [7u32, 2, 12, 5]);
    let (w0, w1) = (
        solo_run(&g, (227, 229), &p0, 8),
        solo_run(&g, (227, 229), &p1, 18),
    );
    let ((mut te, mut dr), spy) = (open_local(&g, (227, 229)), Arc::new(Spy::default()));
    let mut h = TreeHooks {
        inner: &mut te,
        fault: 0,
        spy: spy.clone(),
        virt: None,
    };
    let mut b = BatchDFlash::new(&mut h, &mut dr)
        .unwrap()
        .with_knobs(tree_knob);
    let ((tx0, rx0), (tx1, rx1)) = (sink(), sink());
    b.submit(req(&p0, 8), tx0);
    let (mut e0, mut e1) = (Vec::new(), Vec::new());
    while spy.cnt[1].load(SeqCst) == 0 {
        assert!(b.step().unwrap());
        e0.extend(rx0.try_iter());
    }
    let done = |e: &[Event]| e.iter().any(|x| matches!(x, Event::Done(_)));
    assert!(!done(&e0));
    let before = spy.cnt[1].load(SeqCst);
    b.submit(req(&p1, 18), tx1);
    let mut after = None;
    while b.step().unwrap() {
        e0.extend(rx0.try_iter());
        e1.extend(rx1.try_iter());
        if after.is_none() && done(&e0) {
            after = Some(spy.cnt[1].load(SeqCst));
        }
    }
    e0.extend(rx0.try_iter());
    e1.extend(rx1.try_iter());
    let (after, slots) = (after.unwrap(), spy.log.lock().unwrap().0.clone());
    assert!(before >= 1 && after == before && slots.len() > after);
    assert!(slots[..before].iter().all(|&s| s == 0) && slots[after..].iter().all(|&s| s == 1));
    assert_eq!((collect_ids(&e0), collect_ids(&e1)), (w0, w1));
}

#[test]
fn ling32_flash_stepper() {
    use tessera_graph::{EntryKind, Role, verify};
    use tessera_models::bailing::{self, Config, Mixing, RotatedMoe};
    let mut cfg = Config::ling32_flash(1, 4096);
    let cnt = |m| cfg.layers.iter().filter(|&&k| k == m).count();
    assert_eq!((cnt(Mixing::Kda), cnt(Mixing::Mla)), (63, 9));
    let has = |g: &Graph, r| {
        g.entries
            .iter()
            .any(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == r))
    };
    cfg.base.tree_verify = false;
    let plain = bailing::stepper::<RotatedMoe>(&cfg);
    assert!(verify(&plain).is_ok() && !has(&plain, Role::TreeMeta));
    (cfg.base.stack.taps, cfg.base.tree_verify) = (vec![12, 24, 36, 48, 60], true);
    let tree = bailing::stepper::<RotatedMoe>(&cfg);
    assert!(
        verify(&tree).is_ok()
            && has(&tree, Role::TreeMeta)
            && has(&tree, Role::TreeParents)
            && has(&tree, Role::CompactSrc)
    );
}
