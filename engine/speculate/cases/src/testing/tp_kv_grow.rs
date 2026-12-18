//! 2-rank collective speculative KV growth and shrink tests.
use crate::testing::{ids_of, run_each, target_spec};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tessera_engine::kv::Aged;
use tessera_engine::testing::{float_weights, gen_ids, host_settings, loopback_links, two_place};
use tessera_engine::{Engine, Event, Graph, Recipe, Request, Settings, Tensor, Weight};
use tessera_engine_hooks::{Error, Hooks, Lanes};
use tessera_models::decoder::{Config, stepper};
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::shared::Swiglu;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate::{BatchDFlash, BatchDfly, BatchMtp, DflyDrafter, Drafter, MtpDrafter};
use tessera_testkit::{Noise, weights};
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
fn open_base_engine(tg: &Graph, tw: &[Tensor]) -> Engine {
    tessera_engine::testing::open_engine(tg, tw, 64, &Recipe::default(), &Settings::default())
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
pub(super) fn req(tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        ..Request::default()
    }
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
pub(super) fn paged_recipe() -> Recipe {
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
    sum: impl tessera_engine::comm::Transport + 'static,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> Engine {
    let mut te = Engine::open_ranked(tg.clone(), 64, opts, two_place(false), sum, ctl).unwrap();
    te.load(&float_weights(tg, seed)).unwrap();
    te
}
pub(super) fn dflash_pair() -> (Graph, Graph, Vec<Tensor>) {
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let tg = stepper::<Norm, Swiglu>(&cfg);
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let tw = weights(&tg, &mut Noise(197));
    (tg, dg, tw)
}
fn run_dflash_tp<T>(
    tg: Graph,
    dg: Graph,
    reuse: bool,
    f_cap: Option<usize>,
    drive: impl FnOnce(&mut BatchDFlash<'_>) -> T,
) -> (T, Vec<usize>, Result<(), Error>, Vec<usize>) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = ResizeGate::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        Arc::clone(&gate),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 197, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr = Drafter::open_ranked(
            dg_f.clone(),
            64,
            4,
            0,
            (&Recipe::default(), &s_f),
            two_place(false),
            ds,
            None,
        )
        .unwrap();
        dr.load(&float_weights(&dg_f, 199)).unwrap();
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(g_f));
        if let Some(cap) = f_cap {
            h.max_pages = cap;
        }
        let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap();
        assert!(!reuse || b.reuse());
        (b.follow(), h.resizes)
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = Drafter::open_ranked(
        dg.clone(),
        64,
        4,
        0,
        (&Recipe::default(), &settings),
        two_place(false),
        ds,
        None,
    )
    .unwrap();
    dr.load(&float_weights(&dg, 199)).unwrap();
    let knob = te.knob_reader();
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(gate));
    let out = {
        let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap().with_knobs(knob);
        if reuse {
            assert!(b.reuse());
        }
        drive(&mut b)
    };
    let l_rs = h.resizes;
    let _ = te.dismiss();
    let (f_res, f_rs) = f.join().unwrap();
    (out, l_rs, f_res, f_rs)
}
pub(super) fn mtp_pair() -> (Graph, Graph, Vec<Tensor>) {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let tw = weights(&tg, &mut Noise(211));
    (tg, dg, tw)
}
fn run_mtp_tp<T>(
    tg: Graph,
    dg: Graph,
    use_gate: bool,
    f_fail_over: Option<usize>,
    drive: impl FnOnce(&mut BatchMtp<'_>) -> T,
) -> (T, Vec<usize>, Vec<usize>, (usize, usize)) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = use_gate.then(ResizeGate::new);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        gate.clone(),
    );
    let f = std::thread::spawn(move || {
        let (tw_f, dw_f) = (float_weights(&tg_f, 211), float_weights(&dg_f, 223));
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te =
            Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                .unwrap();
        te.load(&tw_f).unwrap();
        let mut dr = MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds).unwrap();
        dr.load(&dw_f).unwrap();
        dr.lanes_mut().unwrap().set_pool(1);
        let mut h = CollectiveKvHooks::new(&mut te, 1, g_f);
        h.fail_over = f_fail_over;
        let res = BatchMtp::new(&mut h, &mut dr, 2).unwrap().follow();
        (res, h.resizes, dr.lanes().unwrap().pages())
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 211, (&recipe, &settings), ts, Box::new(c0));
    let mut dr =
        MtpDrafter::open_ranked(dg.clone(), 64, (&recipe, &settings), two_place(false), ds)
            .unwrap();
    dr.load(&float_weights(&dg, 223)).unwrap();
    dr.lanes_mut().unwrap().set_pool(1);
    let knob = te.knob_reader();
    let mut h = CollectiveKvHooks::new(&mut te, 1, gate);
    let out = {
        let mut b = BatchMtp::new(&mut h, &mut dr, 2).unwrap().with_knobs(knob);
        drive(&mut b)
    };
    let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
    let _ = te.dismiss();
    let (f_res, f_rs, f_pages) = f.join().unwrap();
    assert!(f_res.is_ok(), "{f_res:?}");
    (out, l_rs, f_rs, (l_pages, f_pages))
}
/// 2-rank `BatchDFlash` runs collective admit growth without deadlock.
pub fn tp_dflash_collective_grow() {
    let (tg, dg, tw) = dflash_pair();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want = vec![
        gen_ids(&mut base, req(&p_long, 6)),
        gen_ids(&mut base, req(&p_edge, 6)),
    ];
    let (got, l_rs, f_res, f_rs) = run_dflash_tp(tg, dg, false, None, |b| {
        ids_of(&run_each(b, vec![req(&p_long, 6), req(&p_edge, 6)]))
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
}
/// 2-rank `BatchMtp` runs collective admit growth without deadlock.
pub fn tp_mtp_collective_grow() {
    let (tg, dg, tw) = mtp_pair();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = tessera_engine::testing::open_engine(
        &tg,
        &tw,
        64,
        &Recipe::default(),
        &Settings::default(),
    );
    let want = vec![
        gen_ids(&mut base, req(&p_long, 6)),
        gen_ids(&mut base, req(&p_edge, 6)),
    ];
    let (got, l_rs, f_rs, (l_pages, f_pages)) = run_mtp_tp(tg, dg, true, None, |b| {
        ids_of(&run_each(b, vec![req(&p_long, 6), req(&p_edge, 6)]))
    });
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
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
pub(super) fn run_dfly_tp<T>(
    (tg, dg, mask): (Graph, Graph, u32),
    cap: Option<usize>,
    need_reuse: bool,
    drive: impl FnOnce(&mut BatchDfly<'_>) -> T,
) -> (T, Vec<usize>, usize, Result<(), Error>, Vec<usize>, usize) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let gate = ResizeGate::new();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f, g_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        Arc::clone(&gate),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut te = open_target(&tg_f, 7, (&r_f, &s_f), ts, Box::new(c1));
        let mut dr =
            DflyDrafter::open_ranked(dg_f.clone(), 64, mask, (&r_f, &s_f), two_place(false), ds)
                .unwrap();
        load_dfly(&mut dr, &float_weights(&dg_f, 19));
        dr.lanes_mut().unwrap().set_pool(1);
        let mut h = CollectiveKvHooks::new(&mut te, 1, Some(g_f));
        if let Some(c) = cap {
            dr.core.max_pool_pages = c;
            h.max_pages = c;
        }
        let mut b = BatchDfly::new(&mut h, &mut dr).unwrap();
        assert!(!need_reuse || b.reuse());
        let res = b.follow();
        (res, h.resizes, dr.lanes().unwrap().pages())
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut te = open_target(&tg, 7, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = DflyDrafter::open_ranked(
        dg.clone(),
        64,
        mask,
        (&recipe, &settings),
        two_place(false),
        ds,
    )
    .unwrap();
    load_dfly(&mut dr, &float_weights(&dg, 19));
    dr.lanes_mut().unwrap().set_pool(1);
    let mut h = CollectiveKvHooks::new(&mut te, 1, Some(gate));
    if let Some(c) = cap {
        dr.core.max_pool_pages = c;
        h.max_pages = c;
    }
    let got = {
        let mut b = BatchDfly::new(&mut h, &mut dr).unwrap();
        assert!(!need_reuse || b.reuse());
        drive(&mut b)
    };
    let (l_rs, l_pages) = (h.resizes, dr.lanes().unwrap().pages());
    let _ = te.dismiss();
    let (f_res, f_rs, f_pages) = f.join().unwrap();
    (got, l_rs, l_pages, f_res, f_rs, f_pages)
}
/// 2-rank `BatchDfly` runs collective admit growth without deadlock.
pub fn tp_dfly_collective_grow() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let tw = float_weights(&plain_g, 7);
    let p_edge: Vec<u32> = (0..6).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..34).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &Settings::default()).unwrap();
    base.load(&tw).unwrap();
    let want = vec![
        gen_ids(&mut base, req(&p_long, 5)),
        gen_ids(&mut base, req(&p_edge, 5)),
    ];
    let (got, l_rs, l_pages, f_res, f_rs, f_pages) =
        run_dfly_tp((tg, dg, dcfg.mask_token), None, false, |b| {
            let mut out = Vec::new();
            for ask in [req(&p_long, 5), req(&p_edge, 5)] {
                let toks = Arc::new(Mutex::new(Vec::<u32>::new()));
                let sink = Arc::clone(&toks);
                b.submit(
                    ask,
                    Box::new(move |ev| {
                        if let Event::Token(t) = ev {
                            sink.lock().unwrap().push(t);
                        }
                        true
                    }),
                );
                while b.step().unwrap() {}
                out.push(toks.lock().unwrap().clone());
            }
            out
        });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(
        l_rs.iter().any(|&p| p >= 3) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
    assert!(l_pages == f_pages && l_pages >= 3, "{l_pages} {f_pages}");
}
/// Heterogeneous follower cap keeps an active request alive.
pub fn tp_busy_cap_active() {
    let (tg, dg, tw) = dflash_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let want_short = gen_ids(&mut open_base_engine(&tg, &tw), req(&p_short, 4));
    let ((got_short, err_l), l_rs, err_f, f_rs) = run_dflash_tp(tg, dg, false, Some(1), |b| {
        let (evs, cb) = done_sink();
        b.submit(req(&p_short, 4), cb);
        assert!(b.step().unwrap());
        b.submit(req(&p_long, 4), Box::new(|_| true));
        while !evs.lock().unwrap().1 {
            assert!(b.step().unwrap());
        }
        assert_eq!(b.core.waiting.len(), 1);
        let idle_err = b.step();
        (evs.lock().unwrap().0.clone(), idle_err)
    });
    assert_eq!(got_short, want_short);
    assert!(matches!(
        err_l,
        Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))
    ));
    assert!(matches!(
        err_f,
        Err(Error::Kept(tessera_engine::kv::Error::NoRoom(_)))
    ));
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
}
/// Collective follower OOM keeps active request alive without peer drift.
pub fn tp_mtp_target_oom() {
    let (tg, dg, tw) = mtp_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let want_short = gen_ids(&mut open_base_engine(&tg, &tw), req(&p_short, 4));
    let (got_short, l_rs, f_rs, dr_pages) = run_mtp_tp(tg, dg, true, Some(1), |b| {
        let (evs, cb) = done_sink();
        b.submit(req(&p_short, 4), cb);
        assert!(b.step().unwrap());
        b.submit(req(&p_long, 4), Box::new(|_| true));
        while !evs.lock().unwrap().1 {
            assert!(b.step().unwrap());
        }
        assert_eq!(b.core.waiting.len(), 1);
        evs.lock().unwrap().0.clone()
    });
    assert_eq!(got_short, want_short);
    assert!(l_rs.is_empty() && f_rs.is_empty(), "{l_rs:?} {f_rs:?}");
    assert_eq!(dr_pages, (1, 1));
}
/// Queuing short then long defers growth until follower replays short.
pub fn tp_short_then_long() {
    let (tg, dg, tw) = dflash_pair();
    let p_short: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = open_base_engine(&tg, &tw);
    let want = vec![
        gen_ids(&mut base, req(&p_short, 5)),
        gen_ids(&mut base, req(&p_long, 5)),
    ];
    let (got, l_rs, f_res, f_rs) = run_dflash_tp(tg, dg, true, None, |b| {
        let out = Arc::new(Mutex::new([Vec::<u32>::new(), Vec::<u32>::new()]));
        for (idx, ask) in [req(&p_short, 5), req(&p_long, 5)].into_iter().enumerate() {
            let sink = Arc::clone(&out);
            b.submit(
                ask,
                Box::new(move |ev| {
                    if let Event::Token(t) = ev {
                        sink.lock().unwrap()[idx].push(t);
                    }
                    true
                }),
            );
        }
        assert!(b.step().unwrap());
        assert_eq!(b.core.kept.as_ref().unwrap().pool_pages(), 1);
        assert_eq!(b.core.waiting.len(), 1);
        while b.step().unwrap() {}
        out.lock().unwrap().to_vec()
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert!(l_rs.iter().any(|&p| p >= 3), "{l_rs:?}");
}
/// Capped target opens with larger full-context DFly drafter pool.
pub fn dfly_capped_target_open() {
    let (plain_g, tg, dg, dcfg) = dfly_graphs();
    let (tw, dw) = (float_weights(&plain_g, 7), float_weights(&dg, 19));
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = Engine::open(plain_g, 64, &Recipe::default(), &Settings::default()).unwrap();
    base.load(&tw).unwrap();
    let want = gen_ids(&mut base, req(&prompt, 5));
    let settings = host_settings();
    let d_recipe = paged_recipe();
    let mut t_recipe = paged_recipe();
    t_recipe.share_kept(64);
    let mut te = Engine::open(tg, 64, &t_recipe, &settings).unwrap();
    te.load(&tw).unwrap();
    let mut dr = DflyDrafter::open(dg, 64, dcfg.mask_token, &d_recipe, &settings).unwrap();
    load_dfly(&mut dr, &dw);
    let t_pages = te.lanes().unwrap().pages();
    let d_pages = dr.lanes().unwrap().pages();
    assert!(
        t_pages < d_pages,
        "expected capped target: {t_pages} vs {d_pages}"
    );
    let got = {
        let mut b = BatchDfly::new(&mut te, &mut dr).unwrap();
        let toks = Arc::new(Mutex::new(Vec::<u32>::new()));
        let sink = Arc::clone(&toks);
        b.submit(
            req(&prompt, 5),
            Box::new(move |ev| {
                if let Event::Token(t) = ev {
                    sink.lock().unwrap().push(t);
                }
                true
            }),
        );
        while b.step().unwrap() {}
        toks.lock().unwrap().clone()
    };
    assert_eq!(got, want);
    dr.lanes_mut().unwrap().set_pool(t_pages - 1);
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));
}
/// MTP and DFly reject tiered pools while DFlash opens.
pub fn dual_open_rejects_tiered() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (_, dfly_tg, dfly_dg, dcfg) = dfly_graphs();
    let mut te = Engine::open(dfly_tg, 64, &recipe, &settings).unwrap();
    let mut dr = DflyDrafter::open(dfly_dg, 64, dcfg.mask_token, &recipe, &settings).unwrap();
    te.lanes_mut()
        .unwrap()
        .enable_tier(8, Box::new(Aged::default()));
    assert!(matches!(BatchDfly::new(&mut te, &mut dr), Err(Error::Rows)));
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let mut m_te = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    let mut m_dr = MtpDrafter::open(mtp_dg.clone(), 64, &recipe, &settings).unwrap();
    let pages = m_dr.lanes().unwrap().pages();
    m_te.lanes_mut()
        .unwrap()
        .enable_tier(pages, Box::new(Aged::default()));
    assert_eq!(m_te.lanes().unwrap().pages(), pages);
    assert!(matches!(
        BatchMtp::new(&mut m_te, &mut m_dr, 2),
        Err(Error::Rows)
    ));
    let mut m_te2 = Engine::open(mtp_tg.clone(), 64, &recipe, &settings).unwrap();
    m_dr.lanes_mut()
        .unwrap()
        .enable_tier(pages, Box::new(Aged::default()));
    assert!(matches!(
        BatchMtp::new(&mut m_te2, &mut m_dr, 2),
        Err(Error::Rows)
    ));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f = std::thread::spawn(move || {
        let [ts, ds] = Drafter::share_transport(Box::new(s1));
        let mut t = Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
            .unwrap();
        let mut d = MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds).unwrap();
        let p = d.lanes().unwrap().pages();
        t.lanes_mut()
            .unwrap()
            .enable_tier(p, Box::new(Aged::default()));
        matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Rows))
    });
    let [ts, ds] = Drafter::share_transport(Box::new(s0));
    let mut t0 = Engine::open_ranked(
        mtp_tg,
        64,
        (&recipe, &settings),
        two_place(false),
        ts,
        Box::new(c0),
    )
    .unwrap();
    let mut d0 =
        MtpDrafter::open_ranked(mtp_dg, 64, (&recipe, &settings), two_place(false), ds).unwrap();
    let p0 = d0.lanes().unwrap().pages();
    t0.lanes_mut()
        .unwrap()
        .enable_tier(p0, Box::new(Aged::default()));
    let r0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!((r0, f.join().unwrap()), (true, true));
    let (df_tg, df_dg, _) = dflash_pair();
    let mut d_te = Engine::open(df_tg, 64, &recipe, &settings).unwrap();
    let mut d_dr = Drafter::open(df_dg, 64, 4, 0, &Recipe::default(), &settings).unwrap();
    d_te.lanes_mut()
        .unwrap()
        .enable_tier(8, Box::new(Aged::default()));
    assert!(BatchDFlash::new(&mut d_te, &mut d_dr).is_ok());
}
fn open_mtp_rank(
    tg: Graph,
    dg: Graph,
    opts: (&Recipe, &Settings),
    sum: impl tessera_engine::comm::Transport + 'static,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, MtpDrafter) {
    let [ts, ds] = Drafter::share_transport(Box::new(sum));
    let t = Engine::open_ranked(tg, 64, opts, two_place(false), ts, ctl).unwrap();
    let d = MtpDrafter::open_ranked(dg, 64, opts, two_place(false), ds).unwrap();
    (t, d)
}
/// Asymmetric constructor errors reject both ranks without hanging.
pub fn tp_open_asym_err() {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (mtp_tg, mtp_dg, _) = mtp_pair();
    let mut plain_mc = mla::Config::glm53_small();
    (plain_mc.stack.max_seqs, plain_mc.stack.max_context) = (2, 64);
    let plain_tg = mla::stepper::<mla::Moe>(&plain_mc);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (dg_f, r_f, s_f) = (mtp_dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut t, mut d) = open_mtp_rank(plain_tg, dg_f, (&r_f, &s_f), s1, Box::new(c1));
        matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Taps))
    });
    let (mut t0, mut d0) = open_mtp_rank(
        mtp_tg.clone(),
        mtp_dg.clone(),
        (&recipe, &settings),
        s0,
        Box::new(c0),
    );
    let taps0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!((taps0, f.join().unwrap()), (true, true));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, s_f) = (
        mtp_tg.clone(),
        mtp_dg.clone(),
        recipe.clone(),
        settings.clone(),
    );
    let f2 = std::thread::spawn(move || {
        let (mut t, mut d) = open_mtp_rank(tg_f, dg_f, (&r_f, &s_f), s1, Box::new(c1));
        let zero = matches!(BatchMtp::new(&mut t, &mut d, 0), Err(Error::Rows));
        let diff_d = matches!(BatchMtp::new(&mut t, &mut d, 1), Err(Error::Rows));
        let p = d.lanes().unwrap().pages();
        t.lanes_mut()
            .unwrap()
            .enable_tier(p, Box::new(Aged::default()));
        let tier = matches!(BatchMtp::new(&mut t, &mut d, 2), Err(Error::Rows));
        (zero, diff_d, tier)
    });
    let (mut t0, mut d0) = open_mtp_rank(mtp_tg, mtp_dg, (&recipe, &settings), s0, Box::new(c0));
    let zero0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    let diff_d0 = matches!(BatchMtp::new(&mut t0, &mut d0, 4), Err(Error::Rows));
    let tier0 = matches!(BatchMtp::new(&mut t0, &mut d0, 2), Err(Error::Rows));
    assert_eq!(
        ((zero0, diff_d0, tier0), f2.join().unwrap()),
        ((true, true, true), (true, true, true))
    );
    check_dflash_slot_mismatch(&recipe, &settings);
}
fn check_dflash_pair(
    df_tg: &Graph,
    (dg0, dg1): (Graph, Graph),
    at_open: bool,
    (r, s): (&Recipe, &Settings),
) {
    let run = move |tg, dg, r: &Recipe, s: &Settings, tr, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(tr));
        let mut t = Engine::open_ranked(tg, 64, (r, s), two_place(false), ts, Box::new(c)).unwrap();
        let o = (&Recipe::default(), s);
        match Drafter::open_ranked(dg, 64, 4, 0, o, two_place(false), ds, None) {
            Err(Error::Rows) => at_open,
            Ok(mut d) => !at_open && matches!(BatchDFlash::new(&mut t, &mut d), Err(Error::Rows)),
            Err(_) => false,
        }
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, r_f, s_f) = (df_tg.clone(), r.clone(), s.clone());
    let f = std::thread::spawn(move || run(tg_f, dg1, &r_f, &s_f, s1, c1));
    assert_eq!(
        (run(df_tg.clone(), dg0, r, s, s0, c0), f.join().unwrap()),
        (true, true)
    );
}
fn check_dflash_slot_mismatch(recipe: &Recipe, settings: &Settings) {
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let df_tg = stepper::<Norm, Swiglu>(&cfg);
    let base_c = dflash::Config::toy(&spec, 4, 0, 2, 64);
    let dg_base = dflash::stepper::<Norm>(&base_c);
    let dg_s1 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 64));
    let dg_s6 = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 6, 64));
    let mut win_c = base_c;
    win_c.sliding_window = Some(16);
    let dg_win = dflash::stepper::<Norm>(&win_c);
    check_dflash_pair(&df_tg, (dg_base.clone(), dg_s1), true, (recipe, settings));
    check_dflash_pair(&df_tg, (dg_base.clone(), dg_s6), true, (recipe, settings));
    check_dflash_pair(&df_tg, (dg_base, dg_win), true, (recipe, settings));
}
