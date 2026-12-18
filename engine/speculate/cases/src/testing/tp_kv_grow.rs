//! 2-rank collective speculative KV growth and shrink tests.
use crate::testing::drive::Many;
use crate::testing::{ids_of, ranks, run_all, run_each, sink, target_spec};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::kv::Aged;
use tessera_engine::testing::{float_weights, gen_ids, host_settings, req, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, Weight};
use tessera_engine_hooks::{Error, Hooks, Lanes};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::shared::Swiglu;
use tessera_models::{mla, mtp};
use tessera_speculate::{BatchDFlash, BatchDfly, BatchMtp, DflyDrafter, Drafter, MtpDrafter};
use tessera_trace::Norm;
pub(super) fn vocab_of(g: &Graph) -> u32 {
    let d = g
        .dims
        .iter()
        .find(|d| d.name == tessera_graph::DimName::Vocab);
    d.unwrap().size.max() as u32
}
fn over_budget(p: usize) -> Error {
    Error::Run(tessera_run::Error::OverBudget {
        planned: p as u64,
        budget: 0,
    })
}
fn gate_res(fail: bool, p: usize) -> Result<(), Error> {
    (!fail).then_some(()).ok_or_else(|| over_budget(p))
}
/// Prompt ids `(i * mul) % 7 + 1` for `i` below `len`.
pub fn ramp(len: u32, mul: u32) -> Vec<u32> {
    (0..len).map(|i| ((i * mul) % 7) + 1).collect()
}
pub(super) const SHORT: [u32; 6] = [1, 2, 3, 4, 5, 6];
/// Greedy answers of a plain 64-row engine.
pub fn greedy(
    g: &Graph,
    seed: u64,
    s: &Settings,
    asks: impl IntoIterator<Item = Request>,
) -> Vec<Vec<u32>> {
    let mut base = Engine::open(g.clone(), 64, &Recipe::default(), s).unwrap();
    base.load(&float_weights(g, seed)).unwrap();
    asks.into_iter().map(|r| gen_ids(&mut base, r)).collect()
}
/// Rank 0 runs `r` with `run` as rank 1 follows.
pub(super) fn lockstep<R>(
    open: impl Fn(u32, Sockets, Sockets) -> R + Sync,
    r: Request,
    run: impl Fn(&mut R, Option<Request>) -> Result<(), Error> + Sync,
) -> [Result<(), Error>; 2] {
    let (a, b) = ranks(open, |x| run(x, Some(r)), |x| run(x, None));
    [a, b]
}
/// Asserts each result is the error `$p`.
macro_rules! rejects {
    ($res:expr, $p:pat) => {
        for e in $res {
            assert!(matches!(e, Err($p)), "{e:?}");
        }
    };
}
pub(super) use rejects;
/// Enables a host tier of `pages` on `lanes`.
pub(super) fn tier(lanes: &mut Lanes, pages: usize) {
    lanes.enable_tier(pages, Box::new(Aged::default()));
}
type DoneSink = (
    Arc<Mutex<(Vec<u32>, bool)>>,
    Box<dyn FnMut(Event) -> bool + Send>,
);
pub(super) fn done_sink() -> DoneSink {
    let evs = Arc::new(Mutex::new((Vec::new(), false)));
    let sink = Arc::clone(&evs);
    let cb = Box::new(move |ev| {
        let mut s = sink.lock().unwrap();
        match ev {
            Event::Token(t) => s.0.push(t),
            Event::Done(_) => s.1 = true,
            _ => {}
        }
        true
    });
    (evs, cb)
}
/// Models `Rank::replan -> agree_replan` collective barrier on resize.
pub(super) struct ResizeGate {
    state: Mutex<GateState>,
    cv: Condvar,
}
#[derive(Default)]
struct GateState {
    epoch: u64,
    votes: [Option<(usize, bool)>; 2],
    last_fail: bool,
    fault: Option<String>,
}
impl ResizeGate {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState::default()),
            cv: Condvar::new(),
        })
    }
    fn agree(&self, rank: usize, target: usize, fail: bool) -> Result<(), Error> {
        let mut g = self.state.lock().unwrap();
        if let Some(msg) = &g.fault {
            panic!("resize gate faulted: {msg}");
        }
        let my_epoch = g.epoch;
        g.votes[rank] = Some((target, fail));
        let peer = 1 - rank;
        if g.votes[peer].is_some() {
            let (t0, f0) = g.votes[0].unwrap();
            let (t1, f1) = g.votes[1].unwrap();
            if t0 != t1 {
                let msg = format!("mismatched resize target: rank0={t0} rank1={t1}");
                g.fault = Some(msg.clone());
                self.cv.notify_all();
                panic!("{msg}");
            }
            let any_fail = f0 || f1;
            g.last_fail = any_fail;
            g.epoch += 1;
            g.votes = [None, None];
            self.cv.notify_all();
            return gate_res(any_fail, target);
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while g.epoch == my_epoch && g.fault.is_none() {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let msg = format!(
                    "deadlock: rank {rank} entered resize_kv_pool({target}) collective without peer"
                );
                g.fault = Some(msg.clone());
                self.cv.notify_all();
                panic!("{msg}");
            }
            g = self.cv.wait_timeout(g, rem).unwrap().0;
        }
        if let Some(msg) = &g.fault {
            panic!("resize gate faulted: {msg}");
        }
        gate_res(g.last_fail, target)
    }
}
/// Target hooks shim enforcing collective `resize_kv_pool` agreement.
pub(super) struct CollectiveKvHooks<'a> {
    inner: &'a mut Engine,
    min_pages: usize,
    pub(super) max_pages: usize,
    gate: Option<Arc<ResizeGate>>,
    fail_over: Option<usize>,
    pub(super) fail_wire: bool,
    pub(super) anchor_xor: u32,
    pub(super) resizes: Vec<usize>,
}
impl<'a> CollectiveKvHooks<'a> {
    fn build(
        inner: &'a mut Engine,
        (min_pages, max_pages): (usize, usize),
        gate: Option<Arc<ResizeGate>>,
        anchor_xor: u32,
    ) -> Self {
        Self {
            inner,
            min_pages,
            max_pages,
            gate,
            anchor_xor,
            fail_over: None,
            fail_wire: false,
            resizes: Vec::new(),
        }
    }
    pub(super) fn new(
        inner: &'a mut Engine,
        min_pages: usize,
        gate: Option<Arc<ResizeGate>>,
    ) -> Self {
        let max_pages = inner.lanes().expect("paged target").pages();
        inner.lanes_mut().expect("paged target").set_pool(min_pages);
        Self::build(inner, (min_pages, max_pages), gate, 0)
    }
    pub(super) fn with_xor(inner: &'a mut Engine, anchor_xor: u32) -> Self {
        let bounds = (inner.min_pool_pages(), inner.max_pool_pages());
        Self::build(inner, bounds, None, anchor_xor)
    }
}
impl Hooks for CollectiveKvHooks<'_> {
    crate::fwd_hooks_common!();
    fn lanes(&self) -> Option<&Lanes> {
        Hooks::lanes(self.inner)
    }
    fn min_pool_pages(&self) -> usize {
        self.min_pages
    }
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn launch_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        hd: tessera_engine_hooks::Head,
        t: bool,
        pk: bool,
    ) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let (mut ids, taps) = Hooks::launch_local(self.inner, rows, p, hd, t, pk)?;
        if self.anchor_xor != 0
            && let Some(first) = ids.first_mut()
        {
            *first ^= self.anchor_xor;
        }
        Ok((ids, taps))
    }
    fn logits_local(
        &mut self,
        rows: &[tessera_engine_hooks::Row],
        p: &[u32],
        t: bool,
        pk: bool,
    ) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), Error> {
        let (mut l, v, taps) = Hooks::logits_local(self.inner, rows, p, t, pk)?;
        if self.anchor_xor != 0 && v > 0 && l.len() >= v {
            l[self.anchor_xor as usize % v] += 1000.0;
        }
        Ok((l, v, taps))
    }
    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        let cur = self.inner.lanes().expect("paged target").pages();
        let new = target_pages.clamp(self.min_pages, self.max_pages);
        if new == cur {
            return Ok(cur);
        }
        if self.fail_wire {
            return Err(Error::Wire);
        }
        let fail = self.fail_over.is_some_and(|cap| new > cap);
        if let Some(gate) = &self.gate {
            let rank = self.inner.rank().expect("ranked") as usize;
            gate.agree(rank, new, fail)?;
        } else if fail {
            return Err(over_budget(new));
        }
        self.inner.lanes_mut().expect("paged target").set_pool(new);
        self.resizes.push(new);
        Ok(new)
    }
}
pub fn paged_recipe() -> Recipe {
    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    recipe
}
pub(super) fn load_dfly(dr: &mut DflyDrafter, w: &[Weight]) {
    for (at, weight) in w.iter().enumerate() {
        dr.load_weight(at as u32, weight).unwrap();
    }
}
pub(super) fn open_target(
    tg: &Graph,
    seed: u64,
    opts: (&Recipe, &Settings),
    sum: impl Transport + 'static,
    ctl: Box<dyn Transport>,
) -> Engine {
    let mut te = Engine::open_ranked(tg.clone(), 64, opts, two_place(false), sum, ctl).unwrap();
    te.load(&float_weights(tg, seed)).unwrap();
    te
}
/// Opens a ranked DFlash drafter, loaded when `seed` is set.
pub(super) fn ranked_dflash(
    dg: &Graph,
    seed: Option<u64>,
    rs: (&Recipe, &Settings),
    ds: Box<dyn Transport>,
) -> Drafter {
    let mut dr =
        Drafter::open_ranked(dg.clone(), 64, 4, 0, rs, two_place(false), ds, None).unwrap();
    if let Some(seed) = seed {
        dr.load(&float_weights(dg, seed)).unwrap();
    }
    dr
}
/// Asserts 48-row ranked DFlash drafters on these recipes fail.
pub(super) fn open_rejects(dg: &Graph, recipes: [&Recipe; 2], st: &Settings) {
    let open = |rank: u32, s: Sockets, _| {
        let (r, p) = ((recipes[rank as usize], st), two_place(false));
        Drafter::open_ranked(dg.clone(), 48, 4, 0, r, p, Box::new(s), None).is_err()
    };
    assert_eq!(ranks(open, |e| *e, |e| *e), (true, true));
}
/// Opens a ranked target and DFlash drafter, one sum link.
pub fn dflash_rank(
    (tg, dg): (&Graph, &Graph),
    (t_seed, d_seed): (u64, Option<u64>),
    (t_r, d_r, st): (&Recipe, &Recipe, &Settings),
    (sum, ctl): (Sockets, Sockets),
) -> (Engine, Drafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let te = open_target(tg, t_seed, (t_r, st), ts, Box::new(ctl));
    (te, ranked_dflash(dg, d_seed, (d_r, st), ds))
}
/// Opens a ranked target and MTP drafter, one sum link.
pub fn mtp_rank(
    (tg, dg): (&Graph, &Graph),
    (t_seed, m_seed): (u64, u64),
    rs: (&Recipe, &Settings),
    (sum, ctl): (Sockets, Sockets),
) -> (Engine, MtpDrafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let te = open_target(tg, t_seed, rs, ts, Box::new(ctl));
    let mut dr = MtpDrafter::open_ranked(dg.clone(), 64, rs, two_place(false), ds).unwrap();
    dr.load(&float_weights(dg, m_seed)).unwrap();
    (te, dr)
}
/// Opens a ranked target and DFly drafter, one sum link.
pub(super) fn dfly_rank(
    (tg, dg, mask): (&Graph, &Graph, u32),
    rs: (&Recipe, &Settings),
    (sum, ctl): (Sockets, Sockets),
) -> (Engine, DflyDrafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let te = open_target(tg, 7, rs, ts, Box::new(ctl));
    let mut dr = DflyDrafter::open_ranked(dg.clone(), 64, mask, rs, two_place(false), ds).unwrap();
    load_dfly(&mut dr, &float_weights(dg, 19));
    (te, dr)
}
/// Toy decoder target with taps 1 and 2.
fn toy_target() -> (Graph, TargetSpec) {
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    (stepper::<Norm, Swiglu>(&cfg), spec)
}
fn toy_dflash(spec: &TargetSpec, slots: u64) -> dflash::Config {
    dflash::Config::toy(spec, 4, 0, slots, 64)
}
pub fn dflash_pair() -> (Graph, Graph) {
    let (tg, spec) = toy_target();
    (tg, dflash::stepper::<Norm>(&toy_dflash(&spec, 2)))
}
/// Asserts `rs` reached `min` pages and ended at 1.
pub fn grew(rs: &[usize], min: usize) {
    assert!(
        rs.iter().any(|&p| p >= min) && rs.last() == Some(&1),
        "{rs:?}"
    );
}
fn run_dflash_tp<T>(
    (tg, dg): (&Graph, &Graph),
    reuse: bool,
    f_cap: Option<usize>,
    drive: impl FnOnce(&mut BatchDFlash<'_>) -> T,
) -> (T, Vec<usize>, Result<(), Error>, Vec<usize>) {
    let (recipe, settings, gate) = (paged_recipe(), host_settings(), ResizeGate::new());
    let opts = (&recipe, &Recipe::default(), &settings);
    let ((out, l_rs), (f_res, f_rs)) = ranks(
        |_, s, c| dflash_rank((tg, dg), (197, Some(199)), opts, (s, c)),
        |(te, dr)| {
            let knob = te.knob_reader();
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            let out = {
                let mut b = BatchDFlash::new(&mut h, dr).unwrap().with_knobs(knob);
                assert!(!reuse || b.reuse());
                drive(&mut b)
            };
            let l_rs = h.resizes;
            let _ = te.dismiss();
            (out, l_rs)
        },
        |(te, dr)| {
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            if let Some(cap) = f_cap {
                h.max_pages = cap;
            }
            let mut b = BatchDFlash::new(&mut h, dr).unwrap();
            assert!(!reuse || b.reuse());
            (b.follow(), h.resizes)
        },
    );
    (out, l_rs, f_res, f_rs)
}
pub fn mtp_pair() -> (Graph, Graph) {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    (tg, dg)
}
fn run_mtp_tp<T>(
    (tg, dg): (&Graph, &Graph),
    f_fail_over: Option<usize>,
    drive: impl FnOnce(&mut BatchMtp<'_>) -> T,
) -> (T, Vec<usize>, Vec<usize>, (usize, usize)) {
    let (recipe, settings, gate) = (paged_recipe(), host_settings(), ResizeGate::new());
    let ((out, l_rs, l_pages), (f_res, f_rs, f_pages)) = ranks(
        |_, s, c| {
            let (te, mut dr) = mtp_rank((tg, dg), (211, 223), (&recipe, &settings), (s, c));
            dr.lanes_mut().unwrap().set_pool(1);
            (te, dr)
        },
        |(te, dr)| {
            let knob = te.knob_reader();
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            let out = {
                let mut b = BatchMtp::new(&mut h, dr, 2).unwrap().with_knobs(knob);
                drive(&mut b)
            };
            let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
            let _ = te.dismiss();
            (out, l_rs, l_pages)
        },
        |(te, dr)| {
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            h.fail_over = f_fail_over;
            let res = BatchMtp::new(&mut h, dr, 2).unwrap().follow();
            (res, h.resizes, dr.lanes().unwrap().pages())
        },
    );
    assert!(f_res.is_ok(), "{f_res:?}");
    (out, l_rs, f_rs, (l_pages, f_pages))
}
/// 2-rank `BatchDFlash` runs collective admit growth without deadlock.
pub fn tp_dflash_collective_grow() {
    let (tg, dg) = dflash_pair();
    let asks = || vec![req(&ramp(34, 3), 6), req(&ramp(14, 1), 6)];
    let want = greedy(&tg, 197, &Settings::default(), asks());
    let (got, l_rs, f_res, f_rs) =
        run_dflash_tp((&tg, &dg), false, None, |b| ids_of(&run_each(b, asks())));
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    grew(&l_rs, 3);
}
/// 2-rank `BatchMtp` runs collective admit growth without deadlock.
pub fn tp_mtp_collective_grow() {
    let (tg, dg) = mtp_pair();
    let asks = || vec![req(&ramp(34, 3), 6), req(&ramp(14, 1), 6)];
    let want = greedy(&tg, 211, &Settings::default(), asks());
    let (got, l_rs, f_rs, (l_pages, f_pages)) =
        run_mtp_tp((&tg, &dg), None, |b| ids_of(&run_each(b, asks())));
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    grew(&l_rs, 3);
    assert!(l_pages == f_pages && l_pages >= 3, "{l_pages} {f_pages}");
}
pub(super) fn dfly_pair_ext(
    t_ctx: u64,
    d_ctx: u64,
    multimodal: bool,
) -> (Graph, Graph, Graph, dfly::DflyConfig) {
    let mut cfg = hy4::Config::hy4_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (2, t_ctx);
    if multimodal {
        (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    }
    let st = &cfg.stack;
    let dcfg = dfly::DflyConfig {
        kfly_hid_ffn: 0,
        kfly_kv_ffn: 0,
        window: 2048,
        max_context: d_ctx,
        slots: 2,
        draft_k: 3,
        target_kv_layers: vec![1],
        mask_token: (st.vocab - 1) as u32,
        intermediate: 48,
        hc_intermediate: st.hidden,
        v_head: st.head_dim,
        heads: st.heads,
        hidden: st.hidden,
        vocab: st.vocab,
        layers: 1,
        q_lora: cfg.q_latent,
        kv_lora: cfg.latent,
        nope: cfg.nope,
        rope: cfg.rope,
        rope_theta: cfg.rope_theta_dsa,
        eps: cfg.eps,
        post_proj_norm: cfg.post_proj_norm,
    };
    let mut plain = cfg.clone();
    plain.stack.taps.clear();
    cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
    (
        hy4::stepper::<PlainLatent>(&plain),
        hy4::stepper::<PlainLatent>(&cfg),
        dfly::stepper(&dcfg),
        dcfg,
    )
}
pub(super) fn dfly_graphs() -> (Graph, Graph, Graph, dfly::DflyConfig) {
    dfly_pair_ext(64, 64, false)
}
/// Setup for both ranks of a gated `BatchDfly` run.
#[derive(Default)]
pub(super) struct DflyTp {
    pub(super) pool: Option<usize>,
    pub(super) cap: Option<usize>,
    pub(super) reuse: [bool; 2],
    pub(super) drift: bool,
}
fn dfly_hooks<'a>(
    te: &'a mut Engine,
    dr: &mut DflyDrafter,
    gate: &Arc<ResizeGate>,
    cap: Option<usize>,
) -> CollectiveKvHooks<'a> {
    let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(gate)));
    if let Some(c) = cap {
        dr.core.max_pool_pages = c;
        h.max_pages = c;
    }
    h
}
pub(super) fn run_dfly_tp<T>(
    gs: (&Graph, &Graph, u32),
    tp: DflyTp,
    drive: impl FnOnce(&mut BatchDfly<'_>) -> T,
) -> (T, Vec<usize>, usize, Result<(), Error>, Vec<usize>, usize) {
    let (recipe, settings, gate) = (paged_recipe(), host_settings(), ResizeGate::new());
    let open = |_, s, c| {
        let (te, mut dr) = dfly_rank(gs, (&recipe, &settings), (s, c));
        if let Some(pool) = tp.pool {
            dr.lanes_mut().unwrap().set_pool(pool);
        }
        (te, dr)
    };
    let ((got, l_rs, l_pages), (f_res, f_rs, f_pages)) = ranks(
        open,
        |(te, dr)| {
            let mut h = dfly_hooks(te, dr, &gate, tp.cap);
            let got = {
                let mut b = BatchDfly::new(&mut h, dr).unwrap();
                assert!(!tp.reuse[0] || b.reuse());
                drive(&mut b)
            };
            let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
            let _ = te.dismiss();
            (got, l_rs, l_pages)
        },
        |(te, dr)| {
            let mut h = dfly_hooks(te, dr, &gate, tp.cap);
            let mut b = BatchDfly::new(&mut h, dr).unwrap();
            assert!(!tp.reuse[1] || b.reuse());
            b.core.hash ^= u32::from(tp.drift);
            let res = b.follow();
            (res, h.resizes, dr.lanes().unwrap().pages())
        },
    );
    (got, l_rs, l_pages, f_res, f_rs, f_pages)
}
/// 2-rank `BatchDfly` runs collective admit growth without deadlock.
pub fn tp_dfly_collective_grow() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let asks = || vec![req(&ramp(34, 3), 5), req(&ramp(6, 1), 5)];
    let want = greedy(&plain_g, 7, &Settings::default(), asks());
    let tp = DflyTp {
        pool: Some(1),
        ..DflyTp::default()
    };
    let (got, l_rs, l_pages, f_res, f_rs, f_pages) =
        run_dfly_tp((&tg, &dg, dcfg.mask_token), tp, |b| {
            ids_of(&run_each(b, asks()))
        });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    grew(&l_rs, 3);
    assert!(l_pages == f_pages && l_pages >= 3, "{l_pages} {f_pages}");
}
/// Finishes a short ask with a long ask queued behind.
fn short_over_long(b: &mut dyn Many) -> Vec<u32> {
    let (evs, cb) = done_sink();
    b.put(req(&SHORT, 4), cb);
    assert!(b.round());
    b.put(req(&ramp(22, 3), 4), Box::new(|_| true));
    while !evs.lock().unwrap().1 {
        assert!(b.round());
    }
    evs.lock().unwrap().0.clone()
}
/// Heterogeneous follower cap keeps an active request alive.
pub fn tp_busy_cap_active() {
    let (tg, dg) = dflash_pair();
    let want_short = greedy(&tg, 197, &Settings::default(), [req(&SHORT, 4)]);
    let ((got_short, err_l), l_rs, err_f, f_rs) = run_dflash_tp((&tg, &dg), false, Some(1), |b| {
        let got = short_over_long(b);
        assert_eq!(b.core.waiting.len(), 1);
        (got, b.step())
    });
    assert_eq!(vec![got_short], want_short);
    for err in [err_l.map(drop), err_f] {
        assert!(matches!(
            err,
            Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))
        ));
    }
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
}
/// Collective follower OOM keeps active request alive without peer drift.
pub fn tp_mtp_target_oom() {
    let (tg, dg) = mtp_pair();
    let want_short = greedy(&tg, 211, &Settings::default(), [req(&SHORT, 4)]);
    let (got_short, l_rs, f_rs, dr_pages) = run_mtp_tp((&tg, &dg), Some(1), |b| {
        let got = short_over_long(b);
        assert_eq!(b.core.waiting.len(), 1);
        got
    });
    assert_eq!(vec![got_short], want_short);
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
    assert_eq!(dr_pages, (1, 1));
}
/// Queuing short then long defers growth until follower replays short.
pub fn tp_short_then_long() {
    let (tg, dg) = dflash_pair();
    let asks = || vec![req(&SHORT, 5), req(&ramp(22, 3), 5)];
    let want = greedy(&tg, 197, &Settings::default(), asks());
    let (got, l_rs, f_res, f_rs) = run_dflash_tp((&tg, &dg), true, None, |b| {
        let mut rxs = Vec::new();
        for ask in asks() {
            let (s, rx) = sink();
            b.submit(ask, s);
            rxs.push(rx);
        }
        assert!(b.step().unwrap());
        assert_eq!(b.core.kept.as_ref().unwrap().pool_pages(), 1);
        assert_eq!(b.core.waiting.len(), 1);
        while b.step().unwrap() {}
        let evs: Vec<Vec<Event>> = rxs.iter().map(|rx| rx.try_iter().collect()).collect();
        ids_of(&evs)
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(l_rs.iter().any(|&p| p >= 3), "{l_rs:?}");
}
/// Capped target opens with larger full-context DFly drafter pool.
pub fn dfly_capped_target_open() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let ask = || req(&ramp(18, 3), 5);
    let want = greedy(&plain_g, 7, &Settings::default(), [ask()]);
    let settings = host_settings();
    let d_recipe = paged_recipe();
    let mut t_recipe = paged_recipe();
    t_recipe.share_kept(64);
    let mut te = Engine::open(tg, 64, &t_recipe, &settings).unwrap();
    te.load(&float_weights(&plain_g, 7)).unwrap();
    let mut dr = DflyDrafter::open(dg.clone(), 64, dcfg.mask_token, &d_recipe, &settings).unwrap();
    load_dfly(&mut dr, &float_weights(&dg, 19));
    let t_pages = te.lanes().unwrap().pages();
    let d_pages = dr.lanes().unwrap().pages();
    assert!(
        t_pages < d_pages,
        "expected capped target: {t_pages} vs {d_pages}"
    );
    let got = ids_of(&run_all(
        &mut BatchDfly::new(&mut te, &mut dr).unwrap(),
        vec![ask()],
    ));
    assert_eq!(got, want);
    dr.lanes_mut().unwrap().set_pool(t_pages - 1);
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));
}
/// Whether `BatchMtp` rejects a target tiered to drafter pages.
fn mtp_tier_rejects(t: &mut Engine, d: &mut MtpDrafter) -> bool {
    tier(t.lanes_mut().unwrap(), d.lanes().unwrap().pages());
    matches!(BatchMtp::new(t, d, 2), Err(Error::Rows))
}
/// MTP and DFly reject tiered pools while DFlash opens.
pub fn dual_open_rejects_tiered() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (_, dfly_tg, dfly_dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(dfly_tg, 64, &recipe, &settings).unwrap();
    let mut dr = DflyDrafter::open(dfly_dg, 64, dcfg.mask_token, &recipe, &settings).unwrap();
    tier(te.lanes_mut().unwrap(), 8);
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));
    let (mtp_tg, mtp_dg) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg.clone(), 64, &recipe, &settings).unwrap();
    let pages = m_dr.lanes().unwrap().pages();
    tier(m_te.lanes_mut().unwrap(), pages);
    assert_eq!(m_te.lanes().unwrap().pages(), pages);
    assert!(matches!(
        BatchMtp::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
    let mut m_te2 = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    tier(m_dr.lanes_mut().unwrap(), pages);
    assert!(matches!(
        BatchMtp::new(&mut m_te2, &mut m_dr, 2),
        Err(Error::Rows)
    ));
    let open = |_, s, c| open_mtp_rank((&mtp_tg, &mtp_dg), (&recipe, &settings), (s, c));
    let tiered = |(t, d): &mut (Engine, MtpDrafter)| mtp_tier_rejects(t, d);
    assert_eq!(ranks(open, tiered, tiered), (true, true));
    let (df_tg, df_dg) = dflash_pair();
    let mut d_te = Engine::open(df_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(df_dg, 64, 4, 0, &Recipe::default(), &settings).unwrap();
    tier(d_te.lanes_mut().unwrap(), 8);
    assert!(BatchDFlash::new(&mut d_te, &mut d_dr).is_ok());
}
fn open_mtp_rank(
    (tg, dg): (&Graph, &Graph),
    opts: (&Recipe, &Settings),
    (sum, ctl): (Sockets, Sockets),
) -> (Engine, MtpDrafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let t = Engine::open_ranked(tg.clone(), 64, opts, two_place(false), ts, Box::new(ctl)).unwrap();
    let d = MtpDrafter::open_ranked(dg.clone(), 64, opts, two_place(false), ds).unwrap();
    (t, d)
}
/// Asymmetric constructor errors reject both ranks without hanging.
pub fn tp_open_asym_err() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (mtp_tg, mtp_dg) = mtp_pair();
    let mut plain_mc = mla::Config::glm53_small();
    (plain_mc.stack.max_seqs, plain_mc.stack.max_context) = (2, 64);
    let plain_tg = mla::stepper::<mla::Moe>(&plain_mc);
    let rows = |res| matches!(res, Err(Error::Rows));
    let open = |rank, s, c| {
        let tg = if rank == 0 { &mtp_tg } else { &plain_tg };
        open_mtp_rank((tg, &mtp_dg), (&recipe, &settings), (s, c))
    };
    let taps = ranks(
        open,
        |(t, d)| rows(BatchMtp::new(t, d, 2).map(drop)),
        |(t, d)| matches!(BatchMtp::new(t, d, 2), Err(Error::Taps)),
    );
    assert_eq!(taps, (true, true));
    let open = |_, s, c| open_mtp_rank((&mtp_tg, &mtp_dg), (&recipe, &settings), (s, c));
    let errs = ranks(
        open,
        |(t, d)| {
            let zero = rows(BatchMtp::new(t, d, 2).map(drop));
            let diff_d = rows(BatchMtp::new(t, d, 4).map(drop));
            (zero, diff_d, rows(BatchMtp::new(t, d, 2).map(drop)))
        },
        |(t, d)| {
            let zero = rows(BatchMtp::new(t, d, 0).map(drop));
            let diff_d = rows(BatchMtp::new(t, d, 1).map(drop));
            (zero, diff_d, mtp_tier_rejects(t, d))
        },
    );
    assert_eq!(errs, ((true, true, true), (true, true, true)));
    let (df_tg, spec) = toy_target();
    let dg = |c: dflash::Config| dflash::stepper::<Norm>(&c);
    let mut win_c = toy_dflash(&spec, 2);
    win_c.sliding_window = Some(16);
    for other in [toy_dflash(&spec, 1), toy_dflash(&spec, 6), win_c] {
        let pair = (dg(toy_dflash(&spec, 2)), dg(other));
        check_dflash_pair(&df_tg, pair, (&recipe, &settings));
    }
}
/// Mismatched DFlash drafters reject at ranked open on both ranks.
fn check_dflash_pair(df_tg: &Graph, (dg0, dg1): (Graph, Graph), (r, s): (&Recipe, &Settings)) {
    let open = |rank, sum, c: Sockets| {
        let [ts, ds] = Drafter::share_transport(Box::new(sum));
        let _t = Engine::open_ranked(df_tg.clone(), 64, (r, s), two_place(false), ts, Box::new(c))
            .unwrap();
        let dg = if rank == 0 { &dg0 } else { &dg1 };
        let o = (&Recipe::default(), s);
        let d = Drafter::open_ranked(dg.clone(), 64, 4, 0, o, two_place(false), ds, None);
        matches!(d, Err(Error::Rows))
    };
    assert_eq!(ranks(open, |ok| *ok, |ok| *ok), (true, true));
}
