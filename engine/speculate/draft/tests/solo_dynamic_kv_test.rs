//! Regression tests for solo speculative dynamic KV pool growth.

use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, float_weights, gen_ids, host_settings, loopback_links, open_engine, req, two_place,
};
use tessera_engine::{
    Allowed, Edit, Engine, Error, Event, Guide, Reason, Recipe, Row, Settings, Tensor,
};
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{Head, Hooks, Kept, Lanes, Pick, TapsBuf, VerifyOut};
use tessera_graph::Graph;
use tessera_kv::PageCopy;
use tessera_lower::Slot;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::keys::{Keys, Offered};
use tessera_models::shared::Swiglu;
use tessera_models::{mla, mtp};
use tessera_run::{Error as RunErr, GpuError, Profile, Run};
use tessera_speculate::{DflySpeculate, DualSpeculate, MtpSpeculate, SpecStats, Speculate};
use tessera_speculate_cases::testing::{open_drafter, open_mtp, spec_events, target_spec};
use tessera_speculate_draft::{DflyDrafter, Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

type LogitsRes = Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
type VerifyRes = Result<(VerifyOut, TapsBuf), Error>;
type LaunchRes = Result<(Vec<u32>, Option<TapsBuf>), Error>;
type Xport = Box<dyn Transport>;

#[derive(Clone, Copy)]
enum Fault {
    Budget,
    AllocOom,
    FatalGpu,
}

/// Target hooks shim starting a paged pool below `max_pages`.
struct DynHooks<'a> {
    inner: &'a mut Engine,
    view: Lanes,
    max_pages: usize,
    oom_above: Option<usize>,
    fault: Fault,
}

impl<'a> DynHooks<'a> {
    fn new(inner: &'a mut Engine, max_pages: usize) -> Self {
        let l = inner.lanes().expect("paged target");
        let slots = inner.slots();
        let entries = slots * inner.context().div_ceil(l.page);
        let view = Lanes::new(l.page, entries, slots, 2);
        Self {
            inner,
            view,
            max_pages,
            oom_above: None,
            fault: Fault::Budget,
        }
    }

    fn sync_view(&mut self) {
        let p: Vec<_> = self
            .view
            .pending()
            .into_iter()
            .map(|(o, v)| (o, v.to_vec()))
            .collect();
        if !p.is_empty() {
            if let Some(l) = self.inner.lanes_mut() {
                l.apply(&p);
            }
            let _ = self.view.take_dirty();
        }
    }

    fn check_rows(&mut self, rows: &[Row]) {
        let cap = self.view.pages() * self.view.page;
        assert!(rows.iter().all(|r| (r.position as usize) < cap));
        self.sync_view();
    }
}

macro_rules! fwd_hooks {
    () => {};
    (fn $n:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&self $(, $a: $t)*) -> $r { Hooks::$n(self.inner $(, $a)*) }
        fwd_hooks!($($rest)*);
    };
    (fn $n:ident(&mut self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&mut self $(, $a: $t)*) -> $r { Hooks::$n(self.inner $(, $a)*) }
        fwd_hooks!($($rest)*);
    };
    (chk fn $n:ident(&mut self, $r0:ident: &[Row] $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $n(&mut self, $r0: &[Row] $(, $a: $t)*) -> $r {
            self.check_rows($r0);
            Hooks::$n(self.inner, $r0 $(, $a)*)
        }
        fwd_hooks!($($rest)*);
    };
}

impl Hooks for DynHooks<'_> {
    fwd_hooks! {
        fn context(&self) -> usize;
        fn slots(&self) -> usize;
        fn words(&self) -> Option<usize>;
        fn vocab(&self) -> Option<usize>;
        fn vocab_width(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool;
        fn stateful(&self) -> bool;
        fn exact_tail_reusable(&self) -> bool;
        fn exact_tail_slack(&self) -> usize;
        fn tap_width(&self) -> Option<usize>;
        fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>;
        fn has_ple(&self) -> bool;
        fn has_tree_verify(&self) -> bool;
        fn rank(&self) -> Option<u32>;
        fn runner(&self) -> &dyn Run;
        fn agree_sums_range(&mut self, v: u64) -> Result<(u64, u64), Error>;
        fn agree_sums_bytes(&mut self, b: &[u8]) -> Result<bool, Error>;
        fn agree_sums_prep(&mut self, r: Result<(), RunErr>) -> Result<(), RunErr>;
        fn copy_from(&mut self, d: Slot, o: usize, s: u64, n: usize) -> Result<(), Error>;
        fn edited(&self, a: &[&Allowed], e: &[&[Edit]]) -> Result<Head, Error>;
        fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, Error>;
        fn take_held(&mut self) -> Option<Profile>;
        fn sync(&mut self, st: bool, h: u32) -> Result<bool, Error>;
        fn commit(&mut self, r: usize) -> Result<(), Error>;
        fn grow_kept(&mut self, k: &mut Kept, r: &[Row]) -> Result<(), Error>;
        fn copy_kept_pages(&mut self, p: usize, c: &[PageCopy], s: Option<bool>) -> Result<(), Error>;
        fn restore_kv(&mut self, k: Option<&mut Kept>, s: u32, t: &[u32], sk: usize, l: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, k: Option<&Kept>, s: u32, h: &[u32], l: bool) -> ();
        fn sync_min(&mut self, v: usize) -> Result<usize, Error>;
        chk fn fill_local(&mut self, r: &[Row]) -> Result<(), Error>;
        chk fn step_taps_only(&mut self, r: &[Row]) -> Result<TapsBuf, Error>;
        chk fn step_verify_rows(&mut self, r: &[Row], p: &[Pick]) -> VerifyRes;
        chk fn prefill_pick(&mut self, r: &[Row], s: &mut Sampler) -> Result<(u32, TapsBuf), Error>;
        chk fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> LogitsRes;
        chk fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, k: bool) -> LaunchRes;
    }
    fn lanes(&self) -> Option<&Lanes> {
        Some(&self.view)
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        Some(&mut self.view)
    }
    fn min_pool_pages(&self) -> usize {
        2
    }
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let cur = self.view.pages();
        let got = target_pages.clamp(2, self.max_pages);
        if got > cur && self.oom_above.is_some_and(|cap| got > cap) {
            return Err(match self.fault {
                Fault::Budget => Error::Run(RunErr::OverBudget {
                    planned: got as u64,
                    budget: cur as u64,
                }),
                Fault::AllocOom => Error::Run(RunErr::Gpu(GpuError::Gpu("buffer allocation"))),
                Fault::FatalGpu => Error::Run(RunErr::Gpu(GpuError::Gpu("command buffer"))),
            });
        }
        self.view.set_pool(got);
        Ok(got)
    }
}

fn paged() -> Recipe {
    Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    }
}

fn done(evs: &[Event]) -> Option<Reason> {
    evs.iter().rev().find_map(|e| match *e {
        Event::Done(r) => Some(r),
        _ => None,
    })
}

fn seq(len: usize, mul: u32) -> Vec<u32> {
    (0..len as u32).map(|i| ((i * mul) % 13) + 1).collect()
}

fn toy_pair(slots: u64, block: usize) -> (Graph, Graph) {
    let mut cfg = Config::toy(slots, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let dc = dflash::Config::toy(&spec, block as u64, 0, slots, 64);
    (stepper::<Norm, Swiglu>(&cfg), dflash::stepper::<Norm>(&dc))
}

fn try_df(
    g: (&Graph, &Graph),
    w: (&[Tensor], &[Tensor]),
    (block, max_p, chunk): (usize, usize, Option<usize>),
    cfg: impl FnOnce(&mut DynHooks<'_>),
    r: tessera_engine::Request,
) -> Result<(Vec<Event>, usize), Error> {
    let s = host_settings();
    let mut te = open_engine(g.0, w.0, 64, &paged(), &s);
    let mut dr = open_drafter(g.1, w.1, 64, block, 0, &s);
    let mut h = DynHooks::new(&mut te, max_p);
    cfg(&mut h);
    let mut sp = Speculate::new(&mut h, &mut dr)?;
    if let Some(c) = chunk {
        sp = sp.with_prefill_chunk(c);
    }
    let mut evs = Vec::new();
    sp.generate(r, &mut |e| {
        evs.push(e);
        true
    })?;
    Ok((evs, h.view.pages()))
}

struct BurstGuide {
    delay: bool,
    seen: bool,
    toks: Vec<u32>,
    pos: usize,
}

impl Guide for BurstGuide {
    fn allowed(&mut self) -> Result<Allowed, Box<dyn std::error::Error + Send + Sync>> {
        if (!self.delay || self.seen)
            && let Some(&t) = self.toks.get(self.pos)
        {
            return Ok(Allowed::One(t));
        }
        Ok(Allowed::Any)
    }
    fn accept(&mut self, tok: u32) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if self.delay && !self.seen {
            self.seen = true;
        } else if let Some(&w) = self.toks.get(self.pos) {
            if tok != w {
                return Err("unexpected token".into());
            }
            self.pos += 1;
        }
        Ok(())
    }
}

fn check_ok(evs: &[Event], want: &[u32], pages: usize) {
    assert_eq!(done(evs), Some(Reason::Length));
    assert_eq!(collect_ids(evs), want);
    assert!(pages >= 3);
}

#[test]
fn solo_dflash_grows() {
    let (s, pl, ps) = (host_settings(), seq(40, 5), seq(24, 3));
    for slots in [1usize, 2] {
        let (tg, dg) = toy_pair(slots as u64, 4);
        let (tw, dw) = (weights(&tg, &mut Noise(211)), weights(&dg, &mut Noise(213)));
        let mut base = open_engine(&tg, &tw, 64, &Recipe::default(), &s);
        let (wl, ws) = (
            gen_ids(&mut base, req(&pl, 10)),
            gen_ids(&mut base, req(&ps, 16)),
        );
        for (p, n, want, scr) in [(&pl[..], 10, &wl, slots == 1), (&ps[..], 16, &ws, false)] {
            let set = |h: &mut DynHooks<'_>| {
                if scr {
                    h.view.set(0, &[1, 0, 3, 2]);
                    h.sync_view();
                }
            };
            let (evs, pg) =
                try_df((&tg, &dg), (&tw, &dw), (4, slots * 4, None), set, req(p, n)).unwrap();
            check_ok(&evs, want, pg);
        }
    }
}

#[test]
fn solo_other_drafters_grow() {
    let (s, pl) = (host_settings(), seq(40, 5));
    for slots in [1usize, 2] {
        let mut mc = mla::Config::glm53_small();
        (mc.stack.max_seqs, mc.stack.max_context) = (slots as u64, 64);
        mc.stack.taps = vec![mtp::tap_layer(&mc)];
        let tg = mla::stepper::<mla::Moe>(&mc);
        let mg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
        let (tw, mw) = (weights(&tg, &mut Noise(223)), weights(&mg, &mut Noise(227)));
        let want = gen_ids(
            &mut open_engine(&tg, &tw, 64, &Recipe::default(), &s),
            req(&pl, 10),
        );
        for (d_ctx, n) in [(64usize, 10usize), (32, 6)] {
            if slots > 1 && d_ctx < 64 {
                continue;
            }
            let mut te = open_engine(&tg, &tw, 64, &paged(), &s);
            let mut dr = open_mtp(&mg, &mw, d_ctx, &s);
            let mut h = DynHooks::new(&mut te, slots * 4);
            let (evs, _) = spec_events(|e| {
                MtpSpeculate::new(&mut h, &mut dr, 2)
                    .unwrap()
                    .generate(req(&pl, n), e)
            });
            check_ok(&evs, &want[..n], h.view.pages());
        }
        mc.stack.taps = vec![1, mtp::tap_layer(&mc)];
        let dtg = mla::stepper::<mla::Moe>(&mc);
        let sp = target_spec(mc.stack.vocab, mc.stack.hidden, 1, false);
        let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&sp, 4, 0, slots as u64, 64));
        let (dtw, dw) = (
            weights(&dtg, &mut Noise(223)),
            weights(&dg, &mut Noise(229)),
        );
        let w2 = gen_ids(
            &mut open_engine(&dtg, &dtw, 64, &Recipe::default(), &s),
            req(&pl, 10),
        );
        let mut te2 = open_engine(&dtg, &dtw, 64, &paged(), &s);
        let mut dr2 = open_drafter(&dg, &dw, 64, 4, 0, &s);
        let mut mtp2 = open_mtp(&mg, &mw, 64, &s);
        let mut h2 = DynHooks::new(&mut te2, slots * 4);
        let (evs2, _) = spec_events(|e| {
            DualSpeculate::new(&mut h2, &mut dr2, &mut mtp2, 2)
                .unwrap()
                .generate(req(&pl, 10), e)
        });
        check_ok(&evs2, &w2, h2.view.pages());
    }
    let mut cfg = hy4::Config::hy4_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 64);
    let js = format!(
        r#"{{"dfly_num_hidden_layers":1,"dfly_target_kv_layers":[1],"dfly_mask_token_id":{}}}"#,
        cfg.stack.vocab - 1
    );
    let off = [Offered::parse("config.json", &js).unwrap()];
    let dcfg = dfly::DflyConfig::read(&mut Keys::new(&off), &cfg, 3).unwrap();
    let mut pcfg = cfg.clone();
    pcfg.stack.taps.clear();
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    let (pg, tg, dg) = (
        hy4::stepper::<PlainLatent>(&pcfg),
        hy4::stepper::<PlainLatent>(&cfg),
        dfly::stepper(&dcfg),
    );
    let (tw, dw) = (float_weights(&pg, 233), float_weights(&dg, 239));
    let mut base = Engine::open(pg, 64, &Recipe::default(), &s).unwrap();
    base.load(&tw).unwrap();
    let want = gen_ids(&mut base, req(&pl, 8));
    let mut te = Engine::open(tg, 64, &paged(), &s).unwrap();
    te.load(&tw).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, &Recipe::default(), &s).unwrap();
    for (at, w) in dw.iter().enumerate() {
        dr.load_weight(at as u32, w).unwrap();
    }
    let mut h = DynHooks::new(&mut te, 4);
    let (evs, _) = spec_events(|e| {
        DflySpeculate::new(&mut h, &mut dr)
            .unwrap()
            .generate(req(&pl, 8), e)
    });
    check_ok(&evs, &want, h.view.pages());
}

#[test]
fn solo_guided_oom_faults() {
    let (s, p29, p40, p24) = (host_settings(), seq(29, 3), seq(40, 5), seq(24, 3));
    let (tg, dg) = toy_pair(1, 4);
    let (tw, dw) = (weights(&tg, &mut Noise(241)), weights(&dg, &mut Noise(251)));
    let mut base = open_engine(&tg, &tw, 64, &Recipe::default(), &s);
    for (delay, toks, ch) in [
        (false, vec![2, 4, 6, 8, 10], None),
        (true, vec![2, 3, 4, 5, 6, 7, 8, 9], Some(4)),
    ] {
        let mk = || {
            let mut r = req(&p29, 12);
            r.guide = Some(Box::new(BurstGuide {
                delay,
                seen: false,
                toks: toks.clone(),
                pos: 0,
            }));
            r
        };
        let want = gen_ids(&mut base, mk());
        let (evs, pg) = try_df((&tg, &dg), (&tw, &dw), (4, 4, ch), |_| {}, mk()).unwrap();
        check_ok(&evs, &want, pg);
    }
    let (w4, w24) = (
        gen_ids(&mut base, req(&p40, 4)),
        gen_ids(&mut base, req(&p24, 20)),
    );
    for fault in [Fault::Budget, Fault::AllocOom] {
        let set = |h: &mut DynHooks<'_>| (h.oom_above, h.fault) = (Some(3), fault);
        let (evs, p) = try_df((&tg, &dg), (&tw, &dw), (4, 4, None), set, req(&p40, 4)).unwrap();
        check_ok(&evs, &w4, p);
        assert_eq!(p, 3);
    }
    let set_f = |h: &mut DynHooks<'_>| (h.oom_above, h.fault) = (Some(0), Fault::FatalGpu);
    let err = try_df((&tg, &dg), (&tw, &dw), (4, 4, None), set_f, req(&p40, 4));
    assert!(matches!(err, Err(Error::Run(RunErr::Gpu(_)))));
    let o0 = |h: &mut DynHooks<'_>| h.oom_above = Some(0);
    let (evs, _) = try_df((&tg, &dg), (&tw, &dw), (4, 4, None), o0, req(&p24, 20)).unwrap();
    let got = collect_ids(&evs);
    assert_eq!(done(&evs), Some(Reason::Context));
    assert!(!got.is_empty() && got.len() <= 9 && got == w24[..got.len()]);
    let p32 = seq(32, 5);
    let (_, dg17) = toy_pair(1, 17);
    let dw17 = weights(&dg17, &mut Noise(271));
    let ww = gen_ids(&mut base, req(&p32, 20));
    let o3 = |h: &mut DynHooks<'_>| h.oom_above = Some(3);
    let (evw, pw) = try_df((&tg, &dg17), (&tw, &dw17), (17, 4, None), o3, req(&p32, 20)).unwrap();
    assert_eq!((done(&evw), pw), (Some(Reason::Context), 3));
    assert_eq!(collect_ids(&evw), ww[..17]);
}

fn open_tp_eng(g: &Graph, s: &Settings, ts: Xport, c: Xport, seed: u64) -> Engine {
    let mut te =
        Engine::open_ranked(g.clone(), 64, (&paged(), s), two_place(false), ts, c).unwrap();
    te.load(&float_weights(g, seed)).unwrap();
    te
}

fn run_tp<F, L>(tg: &Graph, seed: u64, oom: bool, follow: F, lead: L) -> (Vec<Event>, usize, usize)
where
    F: FnOnce(&mut DynHooks<'_>, Xport, &Settings) + Send + 'static,
    L: FnOnce(
        &mut DynHooks<'_>,
        Xport,
        &Settings,
        &mut dyn FnMut(Event) -> bool,
    ) -> Result<SpecStats, Error>,
{
    let (s, [[s0, s1], [c0, c1]]) = (host_settings(), loopback_links());
    let (tg_f, s_f) = (tg.clone(), s.clone());
    let h = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_tp_eng(&tg_f, &s_f, ts, Box::new(c1), seed);
        let mut hooks = DynHooks::new(&mut te, 4);
        hooks.oom_above = oom.then_some(0);
        follow(&mut hooks, ds, &s_f);
        hooks.view.pages()
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_tp_eng(tg, &s, ts, Box::new(c0), seed);
    let mut hooks = DynHooks::new(&mut te, 4);
    let (evs, _) = spec_events(|e| lead(&mut hooks, ds, &s, e));
    let lp = hooks.view.pages();
    te.dismiss().unwrap();
    (evs, lp, h.join().unwrap())
}

#[test]
fn solo_tp_grow_rollback() {
    let (s, pl) = (host_settings(), seq(40, 5));
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (1, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let mut base = Engine::open(tg.clone(), 64, &Recipe::default(), &s).unwrap();
    base.load(&float_weights(&tg, 293)).unwrap();
    let want = gen_ids(&mut base, req(&pl, 8));
    let mk = |g: &Graph, st: &Settings, ds: Xport| {
        let mut dr =
            MtpDrafter::open_ranked(g.clone(), 64, (&paged(), st), two_place(false), ds).unwrap();
        dr.load(&float_weights(g, 307)).unwrap();
        dr
    };
    for oom in [false, true] {
        let dg_f = dg.clone();
        let (evs, lp, fp) = run_tp(
            &tg,
            293,
            oom,
            move |h, ds, sf| {
                let mut dr = mk(&dg_f, sf, ds);
                MtpSpeculate::new(h, &mut dr, 2).unwrap().follow().unwrap();
            },
            |h, ds, sl, e| {
                let mut dr = mk(&dg, sl, ds);
                MtpSpeculate::new(h, &mut dr, 2)
                    .unwrap()
                    .generate(req(&pl, 8), e)
            },
        );
        if oom {
            assert_eq!((done(&evs), lp, fp), (Some(Reason::Context), 2, 2));
            assert!(collect_ids(&evs).is_empty());
        } else {
            check_ok(&evs, &want, lp);
            assert_eq!(lp, fp);
        }
    }
}
