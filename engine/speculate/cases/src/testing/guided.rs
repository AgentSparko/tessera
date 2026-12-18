//! Guided decoding and penalties parity tests for `BatchDFlash`.

use super::helpers::{open_drafter, open_mtp, open_tp_dflash, open_tp_mtp};
use super::{mla_cfg, target_spec};
use tessera_engine::qwen4_exp::{self, Moe};
use tessera_engine::testing::{
    collect_ids, gen_events, gen_ids, host_settings, loopback_links, open_engine, open_target, req,
};
use tessera_engine::{
    Allowed, Engine, Event, Fault, Guide, Penalties, Prefix, Recipe, Request, Sampling, Steps,
};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_models::{dflash, mla, mtp};
use tessera_speculate::{BatchDFlash, BatchMtp, MtpSpeculate, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Guide that alternates allowed sets with a mid-stream forced span.
#[derive(Clone)]
struct SpanGuide {
    stage: usize,
    span: Vec<u32>,
    picks: Vec<Allowed>,
    forkable: bool,
}

impl Guide for SpanGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        let idx = if self.stage == 0 {
            0
        } else {
            self.stage.saturating_sub(1)
        };
        Ok(self.picks.get(idx).cloned().unwrap_or(Allowed::Any))
    }

    fn forced(&mut self) -> Vec<u32> {
        if self.stage == 1 && !self.span.is_empty() {
            self.stage = 2;
            return self.span.clone();
        }
        Vec::new()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        let allow = self.allowed()?;
        if !allow.allows(id) {
            return Err("disallowed".into());
        }
        self.stage += if self.stage == 0 && self.span.is_empty() {
            2
        } else {
            1
        };
        Ok(())
    }

    fn done(&self) -> bool {
        self.stage > self.picks.len()
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        self.forkable.then(|| Box::new(self.clone()) as _)
    }
}

/// Guide that emits a fixed prefix and finishes on admission.
#[derive(Clone)]
struct ImmediateGuide(Vec<u32>, bool);

impl Guide for ImmediateGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn forced(&mut self) -> Vec<u32> {
        if self.1 {
            return Vec::new();
        }
        self.1 = true;
        self.0.clone()
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Err("done".into())
    }

    fn done(&self) -> bool {
        self.1
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

fn submit_rx(
    reqs: Vec<Request>,
    mut submit: impl FnMut(Request, tessera_engine::Sink),
) -> Vec<std::sync::mpsc::Receiver<Event>> {
    reqs.into_iter()
        .map(|r| {
            let (tx, rx) = std::sync::mpsc::channel();
            submit(r, Box::new(move |e| tx.send(e).is_ok()));
            rx
        })
        .collect()
}

fn check_guided_batch(
    batch: &mut BatchDFlash<'_>,
    baseline: &mut Engine,
    reqs: impl Fn() -> Vec<Request>,
    tag: &str,
) {
    let wants: Vec<_> = reqs()
        .into_iter()
        .map(|r| gen_events(baseline, r))
        .collect();
    let rxs = submit_rx(reqs(), |r, s| batch.submit(r, s));
    while batch.step().unwrap() {}
    let keep = |e: &Event| !matches!(e, Event::Kept(_) | Event::Spec { .. });
    for (i, (rx, want)) in rxs.into_iter().zip(wants).enumerate() {
        let got: Vec<_> = rx.try_iter().filter(keep).collect();
        assert_eq!(
            (collect_ids(&got), got.len(), got.last()),
            (collect_ids(&want), want.len(), want.last()),
            "{tag} req {i}"
        );
    }
}

/// Guided `BatchDFlash` matches plain decoding across masks and penalties.
pub fn batch_dflash_guided() {
    let mut cfg = Config::toy(3, 48);
    cfg.tied = false;
    cfg.stack.steps = Steps::Masked;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (t_graph, d_graph) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw, settings) = (
        weights(&t_graph, &mut Noise(197)),
        weights(&d_graph, &mut Noise(199)),
        host_settings(),
    );
    let mut baseline = open_target(&t_graph, &tw, 48, &settings);
    let mut te = open_target(&t_graph, &tw, 48, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 48, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(6);
    batch.reuse();

    // Mixed batch: prefix span, sampled penalties, and unguided slot.
    let (mut sp, mut pen) = (Sampling::default(), Penalties::default());
    (sp.temperature, sp.top_p, sp.top_k, sp.seed, pen.presence) = (0.7, 0.95, 8, Some(7), 3.0);
    let p0 = [2u32, 5, 1, 4, 3];
    let p1 = [4u32, 1, 6, 2, 7];
    let plain1 = gen_ids(&mut baseline, req(&p1, 8));
    let stop1 = [plain1[0]];
    check_guided_batch(
        &mut batch,
        &mut baseline,
        || {
            let mut r0 = req(&p0, 14);
            r0.guide = Some(Box::new(Prefix(vec![1, 2, 3, 4, 5, 6, 7, 8])));
            let mut r1 = req(&p1, 10);
            r1.guide = pen.guide(&p1);
            (r1.sampling, r1.logprobs, r1.stop, r1.min_tokens) = (sp, Some(2), stop1.to_vec(), 4);
            vec![r0, r1, req(&p0, 8)]
        },
        "mixed",
    );

    // Device-greedy guided batch: long forced queue, early done, unforkable.
    let long_guide = SpanGuide {
        stage: 0,
        span: vec![2, 4, 6, 2, 4, 6, 2, 4],
        picks: vec![
            Allowed::Few(vec![1, 3, 5, 7]),
            Allowed::Few(vec![0, 2, 4, 6]),
            Allowed::Few(vec![1, 2, 3, 4]),
        ],
        forkable: true,
    };
    let unfork_guide = SpanGuide {
        stage: 0,
        span: Vec::new(),
        picks: vec![
            Allowed::Few(vec![1, 2, 3, 4]),
            Allowed::Few(vec![2, 3, 4, 5]),
            Allowed::Few(vec![0, 1, 2, 3]),
        ],
        forkable: false,
    };
    check_guided_batch(
        &mut batch,
        &mut baseline,
        || {
            let mut r0 = req(&p0, 16);
            r0.guide = Some(Box::new(long_guide.clone()));
            let mut r1 = req(&p1, 8);
            r1.guide = Some(Box::new(ImmediateGuide(vec![3, 5], false)));
            let mut r2 = req(&p0, 10);
            r2.guide = Some(Box::new(unfork_guide.clone()));
            vec![r0, r1, r2]
        },
        "scripts",
    );

    // Multi-span guide verifies GaaD cursor alignment across forced spans.
    #[derive(Clone)]
    struct MultiSpanGuide {
        stage: usize,
        picks: Vec<Allowed>,
        spans: Vec<Vec<u32>>,
    }
    impl Guide for MultiSpanGuide {
        fn allowed(&mut self) -> Result<Allowed, Fault> {
            Ok(self
                .picks
                .get(self.stage / 2)
                .cloned()
                .unwrap_or(Allowed::Any))
        }
        fn forced(&mut self) -> Vec<u32> {
            if self.stage % 2 == 1
                && let Some(s) = self.spans.get(self.stage / 2)
            {
                self.stage += 1;
                return s.clone();
            }
            Vec::new()
        }
        fn accept(&mut self, id: u32) -> Result<(), Fault> {
            if !self.allowed()?.allows(id) {
                return Err("disallowed".into());
            }
            self.stage += 1;
            Ok(())
        }
        fn done(&self) -> bool {
            self.stage >= self.picks.len() * 2
        }
        fn fork(&self) -> Option<Box<dyn Guide>> {
            Some(Box::new(self.clone()))
        }
    }
    let multi = MultiSpanGuide {
        stage: 0,
        picks: vec![
            Allowed::Few(vec![1, 2, 3, 4]),
            Allowed::Few(vec![0, 2, 4, 6]),
            Allowed::Few(vec![1, 3, 5, 7]),
        ],
        spans: vec![vec![2, 4], vec![6]],
    };
    check_guided_batch(
        &mut batch,
        &mut baseline,
        || {
            let mut r0 = req(&p0, 12);
            r0.guide = Some(Box::new(multi.clone()));
            let mut r1 = req(&p1, 12);
            r1.guide = Some(Box::new(multi.clone()));
            (r1.sampling, r1.logprobs) = (sp, Some(2));
            vec![r0, r1]
        },
        "multi_span",
    );

    // Follow-up unguided request stays clean after early-done reuse.
    check_guided_batch(&mut batch, &mut baseline, || vec![req(&p1, 8)], "after");
}

/// Stateful masked `BatchDFlash` matches plain guided decoding with reuse.
pub fn stateful_guided_dflash() {
    let mut cfg = qwen4_exp::Config::tiny();
    cfg.ple = None;
    cfg.stack.steps = Steps::Masked;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (3, 48);
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    cfg.stack.taps = d_cfg.tap_layers();
    let (t_graph, d_graph) = (
        qwen4_exp::stepper::<Moe>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw, settings) = (
        weights(&t_graph, &mut Noise(211)),
        weights(&d_graph, &mut Noise(223)),
        host_settings(),
    );
    let recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut baseline = open_target(&t_graph, &tw, 48, &settings);
    let mut te = open_engine(&t_graph, &tw, 48, &recipe, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 48, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(6);
    batch.reuse();

    let (mut sp, mut pen) = (Sampling::default(), Penalties::default());
    (sp.temperature, sp.top_p, sp.seed, pen.presence) = (0.8, 0.95, Some(13), 2.5);
    let p0 = [1u32, 3, 5, 2, 7];
    let p1 = [4u32, 9, 2, 6, 1];
    check_guided_batch(
        &mut batch,
        &mut baseline,
        || {
            let mut r0 = req(&p0, 12);
            r0.guide = Some(Box::new(Prefix(vec![2, 4, 6, 1, 3, 5])));
            let mut r1 = req(&p1, 10);
            (r1.guide, r1.sampling) = (pen.guide(&p1), sp);
            vec![r0, r1, req(&p0, 8)]
        },
        "stateful",
    );
    // Prefix reuse on a follow-up guided prompt matches plain decoding.
    let mut ext = p0.to_vec();
    ext.extend_from_slice(&[8, 9]);
    check_guided_batch(
        &mut batch,
        &mut baseline,
        || {
            let mut r = req(&ext, 10);
            r.guide = pen.guide(&ext);
            vec![r]
        },
        "stateful_reuse",
    );
}

/// Non-greedy penalties still speculate without `--guided` device masks.
pub fn unguided_host_penalties() {
    let settings = host_settings();
    let (mut sp, mut pen) = (Sampling::default(), Penalties::default());
    (sp.temperature, sp.top_p, sp.seed, pen.presence) = (0.7, 0.95, Some(7), 2.0);
    let (p0, p1) = ([2u32, 5, 1, 4, 3], [4u32, 1, 6, 2, 7]);
    let spec_drafted = |evs: &[Event]| -> usize {
        evs.iter()
            .filter_map(|e| match e {
                Event::Spec { drafted, .. } => Some(*drafted),
                _ => None,
            })
            .sum()
    };

    // Single-seq MtpSpeculate and mixed BatchMtp without Steps::Masked.
    let mut m_cfg = mla_cfg(false, 16);
    (m_cfg.stack.max_seqs, m_cfg.stack.max_context) = (3, 48);
    let t_graph = mla::stepper::<mla::Moe>(&m_cfg);
    let mtp_graph = mtp::stepper::<mla::Moe>(&mtp::config(&m_cfg, false));
    let tw = weights(&t_graph, &mut Noise(227));
    let mw = weights(&mtp_graph, &mut Noise(229));
    let mut base = open_target(&t_graph, &tw, 48, &settings);
    let mut te = open_target(&t_graph, &tw, 48, &settings);
    assert!(te.words().is_none() && !te.edits_fit(1));
    let mut dr = open_mtp(&mtp_graph, &mw, 48, &settings);
    let mut r_host = req(&p0, 10);
    (r_host.sampling, r_host.guide) = (sp, pen.guide(&p0));
    let want_host = gen_ids(&mut base, {
        let mut r = req(&p0, 10);
        (r.sampling, r.guide) = (sp, pen.guide(&p0));
        r
    });
    let mut evs = Vec::new();
    MtpSpeculate::new(&mut te, &mut dr, 2)
        .unwrap()
        .generate(r_host, &mut |e| {
            evs.push(e);
            true
        })
        .unwrap();
    assert_eq!(collect_ids(&evs), want_host, "mtp_spec host parity");
    assert!(
        spec_drafted(&evs) > 0,
        "mtp_spec should draft host penalties"
    );

    let mut r_gp = req(&p1, 8);
    r_gp.guide = pen.guide(&p1);
    let want_gp = gen_ids(&mut base, {
        let mut r = req(&p1, 8);
        r.guide = pen.guide(&p1);
        r
    });
    let mut g_evs = Vec::new();
    MtpSpeculate::new(&mut te, &mut dr, 2)
        .unwrap()
        .generate(r_gp, &mut |e| {
            g_evs.push(e);
            true
        })
        .unwrap();
    assert_eq!(collect_ids(&g_evs), want_gp, "mtp_spec greedy parity");

    let mut b_mtp = BatchMtp::new(&mut te, &mut dr, 2)
        .unwrap()
        .with_prefill_chunk(6);
    let mixed = || {
        let mut r0 = req(&p0, 6);
        (r0.sampling, r0.guide) = (sp, pen.guide(&p0));
        let mut r2 = req(&p1, 8);
        r2.guide = pen.guide(&p1);
        vec![r0, req(&p0, 10), r2]
    };
    let wants: Vec<_> = mixed().into_iter().map(|r| gen_ids(&mut base, r)).collect();
    let rxs = submit_rx(mixed(), |r, s| b_mtp.submit(r, s));
    while b_mtp.step().unwrap() {}
    for (i, (rx, want)) in rxs.into_iter().zip(wants).enumerate() {
        let got: Vec<_> = rx.try_iter().collect();
        assert_eq!(collect_ids(&got), want, "batch_mtp mixed req {i}");
    }

    // Mixed BatchDFlash without Steps::Masked also speculates host penalties.
    let mut cfg = Config::toy(3, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (dg_t, dg_d) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (dtw, ddw) = (
        weights(&dg_t, &mut Noise(233)),
        weights(&dg_d, &mut Noise(239)),
    );
    let mut d_base = open_target(&dg_t, &dtw, 48, &settings);
    let mut d_te = open_target(&dg_t, &dtw, 48, &settings);
    assert!(d_te.words().is_none() && !d_te.edits_fit(1));
    let mut d_dr = open_drafter(&dg_d, &ddw, 48, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut d_te, &mut d_dr)
        .unwrap()
        .with_prefill_chunk(6);
    let d_reqs = || {
        let mut r0 = req(&p0, 10);
        (r0.sampling, r0.guide) = (sp, pen.guide(&p0));
        let mut r2 = req(&p1, 8);
        r2.guide = pen.guide(&p1);
        vec![r0, req(&p0, 12), r2]
    };
    let d_wants: Vec<_> = d_reqs()
        .into_iter()
        .map(|r| gen_ids(&mut d_base, r))
        .collect();
    let d_rxs = submit_rx(d_reqs(), |r, s| batch.submit(r, s));
    while batch.step().unwrap() {}
    for (i, (rx, want)) in d_rxs.into_iter().zip(d_wants).enumerate() {
        let got: Vec<_> = rx.try_iter().collect();
        assert_eq!(collect_ids(&got), want, "batch_dflash mixed req {i}");
        if i == 0 {
            assert!(
                spec_drafted(&got) > 0,
                "batch_dflash should draft host penalties"
            );
        }
    }
}

/// `spec:draft_mode=1` bypasses MTP drafting on solo and batched paths.
pub fn mtp_draft_off() {
    struct Unforked;
    impl Guide for Unforked {
        fn allowed(&mut self) -> Result<Allowed, Fault> {
            Ok(Allowed::Any)
        }
        fn accept(&mut self, _: u32) -> Result<(), Fault> {
            Ok(())
        }
    }
    let mut c = qwen4_exp::Config::tiny();
    (c.stack.max_seqs, c.stack.max_context) = (4, 48);
    c.stack.taps = vec![qwen4_exp::mtp_tap_layer(&c)];
    let (tg, mg) = (
        qwen4_exp::stepper::<Moe>(&c),
        qwen4_exp::mtp_stepper::<Moe>(&qwen4_exp::mtp_config(&c)),
    );
    let (tw, mw) = (weights(&tg, &mut Noise(71)), weights(&mg, &mut Noise(73)));
    let open_t = || {
        let mut t = open_target(&tg, &tw, 48, &host_settings());
        t.set_ple(tessera_engine::PleStore::open(tessera_engine::testing::ple_table().1).unwrap());
        t
    };
    let mut profiled = host_settings();
    profiled.profile = Some(u64::MAX);
    let prompts = [(vec![1, 3, 5, 2, 7, 4, 6, 8], 5)];
    let want = super::helpers::greedy_answers(&mut open_t(), &prompts);
    let off = |_: &str, n: &str| {
        (n == "draft_mode")
            .then_some(1)
            .or((n == "suffix_min").then_some(0))
    };
    let mk = |n, g: bool| {
        let mut r = req(&prompts[0].0, n);
        r.guide = g.then(|| Box::new(Unforked) as Box<dyn Guide>);
        r
    };
    let (mut t, mut d) = (open_t(), open_mtp(&mg, &mw, 48, &host_settings()));
    let mut sp = MtpSpeculate::new(&mut t, &mut d, 2)
        .unwrap()
        .with_knobs(off);
    let (ev, stats) = super::spec_events(|e| sp.generate(mk(5, false), e));
    assert_eq!((collect_ids(&ev), stats.drafted), (want[0].clone(), 0));
    for (chunk, guided) in [(None, false), (Some(3), false), (Some(3), true)] {
        let (mut t, mut d) = (open_t(), open_mtp(&mg, &mw, 48, &profiled));
        let mut b = BatchMtp::new(&mut t, &mut d, 2).unwrap().with_knobs(off);
        if let Some(c) = chunk {
            b = b.with_prefill_chunk(c);
            b.reuse();
        }
        let (s, rx) = super::drive::sink();
        b.submit(mk(5, guided), s);
        assert!((0..32).any(|_| !b.step().unwrap()), "stalled {chunk:?}");
        let got: Vec<_> = rx.try_iter().collect();
        let d_n = tessera_speculate::SpecStats::from_events(&got).drafted;
        assert_eq!((collect_ids(&got), d_n), (want[0].clone(), 0));
        assert!(
            !guided || super::kept_count(&super::drive::run_all(&mut b, vec![mk(1, true)])[0]) == 0
        );
        drop(b);
        assert!(d.take_profile().unwrap().spent.is_empty());
    }
}

fn ranked_guided_reqs(stop1: u32, p0: &[u32], p1: &[u32]) -> (Vec<Request>, Vec<Request>) {
    let (mut sp, mut pen) = (Sampling::default(), Penalties::default());
    (sp.temperature, sp.top_p, sp.top_k, sp.seed, pen.presence) = (0.7, 0.95, 8, Some(7), 3.0);
    let mut r0 = req(p0, 14);
    r0.guide = Some(Box::new(Prefix(vec![1, 2, 3, 4, 5, 6, 7, 8])));
    let mut r1 = req(p1, 10);
    r1.guide = pen.guide(p1);
    (r1.sampling, r1.logprobs, r1.stop, r1.min_tokens) = (sp, Some(2), vec![stop1], 4);
    let r2 = req(p0, 8);
    let long_guide = SpanGuide {
        stage: 0,
        span: vec![2, 4, 6, 2, 4, 6, 2, 4],
        picks: vec![
            Allowed::Few(vec![1, 3, 5, 7]),
            Allowed::Few(vec![0, 2, 4, 6]),
            Allowed::Few(vec![1, 2, 3, 4]),
        ],
        forkable: true,
    };
    let unfork_guide = SpanGuide {
        stage: 0,
        span: Vec::new(),
        picks: vec![
            Allowed::Few(vec![1, 2, 3, 4]),
            Allowed::Few(vec![2, 3, 4, 5]),
            Allowed::Few(vec![0, 1, 2, 3]),
        ],
        forkable: false,
    };
    let mut s0 = req(p0, 16);
    s0.guide = Some(Box::new(long_guide));
    let mut s1 = req(p1, 8);
    s1.guide = Some(Box::new(ImmediateGuide(vec![3, 5], false)));
    let mut s2 = req(p0, 10);
    s2.guide = Some(Box::new(unfork_guide));
    (vec![r0, r1, r2], vec![s0, s1, s2])
}

fn check_solo_parity(want: &[Event], got: &[Event], tag: &str) {
    let keep = |e: &&Event| !matches!(e, Event::Kept(_) | Event::Spec { .. });
    let g: Vec<_> = got.iter().filter(keep).cloned().collect();
    let w: Vec<_> = want.iter().filter(keep).cloned().collect();
    assert_eq!(
        (collect_ids(&g), g.len(), g.last()),
        (collect_ids(&w), w.len(), w.last()),
        "{tag}"
    );
}

type TpLinks = (
    Box<dyn tessera_engine::comm::Transport>,
    tessera_engine::comm::Sockets,
);

fn run_tp<D>(
    open: impl Fn(TpLinks) -> (Engine, D) + Send + Sync,
    follow: impl FnOnce(&mut Engine, &mut D) + Send,
    lead: impl FnOnce(&mut Engine, &mut D),
) {
    let [[s0, s1], [c0, c1]] = loopback_links();
    std::thread::scope(|s| {
        let f = s.spawn(|| {
            let (mut te, mut dr) = open((Box::new(s1), c1));
            follow(&mut te, &mut dr);
        });
        let (mut te, mut dr) = open((Box::new(s0), c0));
        lead(&mut te, &mut dr);
        te.dismiss().unwrap();
        f.join().unwrap();
    });
}

/// 2-rank TP `BatchDFlash` and solo `Speculate` match guided baseline.
pub fn ranked_guided_dflash() {
    let mut cfg = Config::toy(3, 48);
    (cfg.tied, cfg.stack.steps, cfg.stack.taps) = (false, Steps::Masked, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 3, 48);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let settings = host_settings();
    let mut baseline = open_target(&tg, &weights(&tg, &mut Noise(197)), 48, &settings);
    let (p0, p1) = ([2u32, 5, 1, 4, 3], [4u32, 1, 6, 2, 7]);
    let stop1 = gen_ids(&mut baseline, req(&p1, 8))[0];
    let open = |links| open_tp_dflash((&tg, 197), (&dg, 199), 48, false, &settings, links);

    run_tp(
        open,
        |te, dr| {
            let mut batch = BatchDFlash::new(te, dr).unwrap().with_prefill_chunk(6);
            batch.reuse();
            batch.follow().unwrap();
        },
        |te, dr| {
            let mut batch = BatchDFlash::new(te, dr).unwrap().with_prefill_chunk(6);
            batch.reuse();
            check_guided_batch(
                &mut batch,
                &mut baseline,
                || ranked_guided_reqs(stop1, &p0, &p1).0,
                "tp_dflash_mixed",
            );
            check_guided_batch(
                &mut batch,
                &mut baseline,
                || ranked_guided_reqs(stop1, &p0, &p1).1,
                "tp_dflash_scripts",
            );
            check_guided_batch(
                &mut batch,
                &mut baseline,
                || vec![req(&p1, 8)],
                "tp_dflash_after",
            );
            // Mixed guided + unguided sampled batch matches 1-rank `BatchDFlash`.
            let mixed_sampled = || {
                let (mut m, _) = ranked_guided_reqs(stop1, &p0, &p1);
                m[2] = req(&p0, 12);
                m[2].sampling = m[1].sampling;
                m
            };
            let mut te1 = open_target(&tg, &weights(&tg, &mut Noise(197)), 48, &settings);
            let mut dr1 = open_drafter(&dg, &weights(&dg, &mut Noise(199)), 48, 4, 0, &settings);
            let mut solo_b = BatchDFlash::new(&mut te1, &mut dr1)
                .unwrap()
                .with_prefill_chunk(6);
            let want_rxs = submit_rx(mixed_sampled(), |r, s| solo_b.submit(r, s));
            while solo_b.step().unwrap() {}
            let got_rxs = submit_rx(mixed_sampled(), |r, s| batch.submit(r, s));
            while batch.step().unwrap() {}
            for (i, (wrx, grx)) in want_rxs.into_iter().zip(got_rxs).enumerate() {
                let w: Vec<_> = wrx.try_iter().collect();
                let g: Vec<_> = grx.try_iter().collect();
                check_solo_parity(&w, &g, &format!("tp_dflash_mixed_sampled req {i}"));
            }
        },
    );

    // Solo 2-rank TP `Speculate` matches guided baseline.
    run_tp(
        open,
        |te, dr| {
            Speculate::new(te, dr)
                .unwrap()
                .with_prefill_chunk(4)
                .follow()
                .unwrap();
        },
        |te, dr| {
            let mut sp = Speculate::new(te, dr).unwrap().with_prefill_chunk(4);
            check_solo_guided(&mut baseline, "solo_dflash", true, stop1, &p0, &p1, |ask| {
                super::spec_events(|e| sp.generate(ask, e)).0
            });
        },
    );
}

fn check_solo_guided(
    baseline: &mut tessera_engine::Engine,
    prefix: &str,
    include_imm: bool,
    stop1: u32,
    p0: &[u32],
    p1: &[u32],
    mut run: impl FnMut(tessera_engine::Request) -> Vec<tessera_engine::Event>,
) {
    let (mut mixed, mut scripts) = ranked_guided_reqs(stop1, p0, p1);
    let (mut mixed_w, mut scripts_w) = ranked_guided_reqs(stop1, p0, p1);
    let mut cases = vec![
        (format!("{prefix}_pen"), mixed.remove(1), mixed_w.remove(1)),
        (
            format!("{prefix}_span"),
            scripts.remove(0),
            scripts_w.remove(0),
        ),
    ];
    if include_imm {
        cases.push((
            format!("{prefix}_imm"),
            scripts.remove(0),
            scripts_w.remove(0),
        ));
    }
    for (tag, ask, want_req) in cases {
        let want = gen_events(baseline, want_req);
        let got = run(ask);
        check_solo_parity(&want, &got, &tag);
    }
}

/// 2-rank TP `BatchMtp` and solo `MtpSpeculate` match guided baseline.
pub fn ranked_guided_mtp() {
    let mut cfg = mla_cfg(false, 16);
    (cfg.stack.max_seqs, cfg.stack.max_context, cfg.stack.steps) = (3, 48, Steps::Masked);
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, false));
    let settings = host_settings();
    let mut baseline = open_target(&tg, &weights(&tg, &mut Noise(227)), 48, &settings);
    let (p0, p1) = ([2u32, 5, 1, 4, 3], [4u32, 1, 6, 2, 7]);
    let stop1 = gen_ids(&mut baseline, req(&p1, 8))[0];
    let open = |links| open_tp_mtp((&tg, 227), (&mg, 229), 48, false, &settings, links);

    run_tp(
        open,
        |te, dr| {
            BatchMtp::new(te, dr, 2)
                .unwrap()
                .with_prefill_chunk(6)
                .follow()
                .unwrap();
        },
        |te, dr| {
            let mut batch = BatchMtp::new(te, dr, 2).unwrap().with_prefill_chunk(6);
            for (tag, mk) in [("tp_mtp_mixed", true), ("tp_mtp_scripts", false)] {
                let build = || {
                    let (m, s) = ranked_guided_reqs(stop1, &p0, &p1);
                    if mk { m } else { s }
                };
                let wants: Vec<_> = build()
                    .into_iter()
                    .map(|r| gen_events(&mut baseline, r))
                    .collect();
                let rxs = submit_rx(build(), |r, s| batch.submit(r, s));
                while batch.step().unwrap() {}
                for (i, (rx, want)) in rxs.into_iter().zip(wants).enumerate() {
                    let got: Vec<_> = rx.try_iter().collect();
                    check_solo_parity(&want, &got, &format!("{tag} req {i}"));
                }
            }
        },
    );

    // Solo 2-rank TP `MtpSpeculate` matches guided baseline.
    run_tp(
        open,
        |te, dr| {
            MtpSpeculate::new(te, dr, 2)
                .unwrap()
                .with_prefill_chunk(4)
                .follow()
                .unwrap();
        },
        |te, dr| {
            let mut sp = MtpSpeculate::new(te, dr, 2).unwrap().with_prefill_chunk(4);
            check_solo_guided(&mut baseline, "solo_mtp", false, stop1, &p0, &p1, |ask| {
                super::spec_events(|e| sp.generate(ask, e)).0
            });
        },
    );
}

/// Solo bounded-KV DFlash matches plain bounded decoding across compactions.
pub fn bounded_dflash_parity() {
    use tessera_engine::{BoundedKvConfig, BoundedKvMode};
    let mut cfg = qwen4_exp::Config::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 512);
    let spec = target_spec(
        cfg.stack.vocab,
        cfg.stack.hidden,
        cfg.stack.layers,
        cfg.tied,
    );
    let d_cfg = dflash::Config::toy(&spec, 4, 0, 1, 512);
    cfg.stack.taps = d_cfg.tap_layers();
    let (t_graph, d_graph) = (
        qwen4_exp::stepper::<Moe>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw, settings) = (
        weights(&t_graph, &mut Noise(311)),
        weights(&d_graph, &mut Noise(317)),
        host_settings(),
    );
    let bcfg = BoundedKvConfig {
        mode: BoundedKvMode::Merge,
        sinks: 64,
        merged: 64,
        window: 64,
        slack: 64,
        ..BoundedKvConfig::default()
    };
    let recipe = Recipe::default();
    let stored: Vec<_> = tw
        .iter()
        .cloned()
        .map(tessera_engine::Weight::Floats)
        .collect();
    let mut baseline =
        Engine::open_bounded(t_graph.clone(), 512, &recipe, &settings, bcfg).unwrap();
    baseline.load(&stored).unwrap();
    let mut te = Engine::open_bounded(t_graph, 512, &recipe, &settings, bcfg).unwrap();
    te.load(&stored).unwrap();
    let mut dr = open_drafter(&d_graph, &dw, 512, 4, 0, &settings);

    let p1: Vec<u32> = (0..280u32).map(|i| (i % 13) + 1).collect();
    let want1 = gen_ids(&mut baseline, req(&p1, 90));
    let mut sp = Speculate::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(64);
    let (evs1, stats1) = super::spec_events(|e| sp.generate(req(&p1, 90), e));
    assert_eq!(collect_ids(&evs1), want1, "bounded dflash req 1 parity");
    assert!(stats1.drafted > 0, "bounded dflash should speculate");

    // Second request verifies bounded slot reset across turns.
    let p2: Vec<u32> = (0..200u32).map(|i| ((i * 3) % 13) + 1).collect();
    let want2 = gen_ids(&mut baseline, req(&p2, 80));
    let (evs2, stats2) = super::spec_events(|e| sp.generate(req(&p2, 80), e));
    assert_eq!(collect_ids(&evs2), want2, "bounded dflash req 2 parity");
    assert!(stats2.drafted > 0, "bounded dflash req 2 should speculate");
    drop(sp);
    let st = te.bounded_stats(0).expect("bounded stats");
    assert!(st.compactions >= 1, "expected compaction, got {st:?}");

    // Multi-slot paged `BatchDFlash` over bounded KV matches plain bounded decoding.
    let mut b_cfg = qwen4_exp::Config::tiny();
    b_cfg.ple = None;
    (b_cfg.stack.max_seqs, b_cfg.stack.max_context) = (2, 512);
    let b_spec = target_spec(
        b_cfg.stack.vocab,
        b_cfg.stack.hidden,
        b_cfg.stack.layers,
        b_cfg.tied,
    );
    let bd_cfg = dflash::Config::toy(&b_spec, 4, 0, 2, 512);
    b_cfg.stack.taps = bd_cfg.tap_layers();
    let (bt_g, bd_g) = (
        qwen4_exp::stepper::<Moe>(&b_cfg),
        dflash::stepper::<Norm>(&bd_cfg),
    );
    let (btw, bdw) = (
        weights(&bt_g, &mut Noise(331)),
        weights(&bd_g, &mut Noise(337)),
    );
    let b_stored: Vec<_> = btw
        .iter()
        .cloned()
        .map(tessera_engine::Weight::Floats)
        .collect();
    let paged = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    let mut b_base = Engine::open_bounded(bt_g.clone(), 512, &paged, &settings, bcfg).unwrap();
    b_base.load(&b_stored).unwrap();
    let mut b_te = Engine::open_bounded(bt_g, 512, &paged, &settings, bcfg).unwrap();
    b_te.load(&b_stored).unwrap();
    let mut b_dr = open_drafter(&bd_g, &bdw, 512, 4, 0, &settings);
    let mut batch = BatchDFlash::new(&mut b_te, &mut b_dr)
        .unwrap()
        .with_prefill_chunk(64);
    let q0: Vec<u32> = (0..275u32).map(|i| (i % 13) + 1).collect();
    let q1: Vec<u32> = (0..215u32).map(|i| ((i * 5) % 13) + 1).collect();
    let q2: Vec<u32> = (0..265u32).map(|i| ((i * 7) % 13) + 1).collect();
    let reqs = || vec![req(&q0, 80), req(&q1, 90), req(&q2, 70)];
    let wants: Vec<_> = reqs()
        .into_iter()
        .map(|r| gen_ids(&mut b_base, r))
        .collect();
    let rxs = submit_rx(reqs(), |r, s| batch.submit(r, s));
    while batch.step().unwrap() {}
    for (i, (rx, want)) in rxs.into_iter().zip(wants).enumerate() {
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(collect_ids(&evs), want, "batch bounded dflash req {i}");
    }
    drop(batch);
    let s0 = b_te.bounded_stats(0).expect("slot 0 stats");
    let s1 = b_te.bounded_stats(1).expect("slot 1 stats");
    assert!(
        s0.compactions >= 1 && s1.compactions >= 1,
        "both slots compact: {s0:?} {s1:?}"
    );
}
