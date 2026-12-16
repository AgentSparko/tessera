//! Integration tests for DFlash skip-drafting, tap alignment, and TP lockstep.

use tessera_engine::Prefix;
use tessera_engine::testing::{
    collect_ids, gen_ids, host_settings, loopback_links, open_target, req,
};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, Speculate};
use tessera_speculate_cases::testing::d2d::fast_skip_policy;
use tessera_speculate_cases::testing::{
    asks, dflash2_cfg, ids_of, open_dflash as open_dr, open_tp_pair, run_all, spec_events,
    target_spec,
};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;
#[test]
fn dflash_skip_resume() {
    let settings = host_settings();
    let mut t_cfg = Config::toy(1, 48);
    t_cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&t_cfg);
    let t_w = weights(&t_graph, &mut Noise(101));
    let s = &t_cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, t_cfg.tied);
    let mut win_cfg = dflash2_cfg(&spec, 48);
    win_cfg.sliding_window = Some(8);
    let long_p = [3u32, 9, 4, 11, 2, 7, 1, 5, 6, 8, 10, 3];
    let plain_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 48));
    let (plain_w, win_g) = (
        weights(&plain_g, &mut Noise(103)),
        dflash::stepper::<Norm>(&win_cfg),
    );
    let win_w = weights(&win_g, &mut Noise(107));
    for (dg, dw, prompt, exact_rows) in [
        (&plain_g, &plain_w, &[3u32, 9, 4, 11][..], true),
        (&win_g, &win_w, &long_p[..], false),
    ] {
        let mut ref_t = open_target(&t_graph, &t_w, 48, &settings);
        let want = gen_ids(&mut ref_t, req(prompt, 24));
        let mut target = open_target(&t_graph, &t_w, 48, &settings);
        let mut dr = open_dr(dg, dw, 48, &settings);
        let sl = fast_skip_policy(3, true);
        let win = tessera_engine::SpecStats::metrics_window();
        let (got, _) = spec_events(|e| {
            Speculate::new(&mut target, &mut dr)
                .unwrap()
                .with_spec_len(sl)
                .generate(req(prompt, 24), e)
        });
        let m = win.finish();
        assert_eq!(collect_ids(&got), want);
        assert!(
            m["tessera:spec_skip_steps_total"] > 0
                && m["tessera:spec_draft_us_total"] > 0
                && m["tessera:spec_verify_us_total"] > 0,
            "{m:?}"
        );
        assert!((2..=11).contains(&dr.launches()), "{}", dr.launches());
        if exact_rows {
            let (tap_rows, max_end) = dr.tap_stats();
            assert!(tap_rows == max_end as u64 && max_end > prompt.len() + 4);
        }
    }
    let guided = || {
        let mut r = req(&[3u32, 9, 4, 11], 20);
        r.guide = Some(Box::new(Prefix(vec![1; 10])));
        r
    };
    let want_g = gen_ids(&mut open_target(&t_graph, &t_w, 48, &settings), guided());
    let (mut target, mut dr) = (
        open_target(&t_graph, &t_w, 48, &settings),
        open_dr(&plain_g, &plain_w, 48, &settings),
    );
    let sl = fast_skip_policy(3, true);
    let (got_g, _) = spec_events(|e| {
        Speculate::new(&mut target, &mut dr)
            .unwrap()
            .with_spec_len(sl)
            .generate(guided(), e)
    });
    assert_eq!(collect_ids(&got_g), want_g);
}

#[test]
fn dflash_batch_skip() {
    let settings = host_settings();
    let mut cfg = Config::toy(2, 48);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec2 = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, 48));
    let (t_w, d_w) = (
        weights(&t_graph, &mut Noise(109)),
        weights(&d_graph, &mut Noise(113)),
    );
    let prompts: [(&[u32], usize); 2] = [(&[2, 6, 1, 4], 20), (&[7, 3, 5], 20)];
    let mut base = open_target(&t_graph, &t_w, 48, &settings);
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .map(|&(p, m)| gen_ids(&mut base, req(p, m)))
        .collect();
    let run_checked = |batch: &mut BatchDFlash<'_>, ps: &[(&[u32], usize)], ws: &[Vec<u32>]| {
        assert_eq!(ids_of(&run_all(batch, asks(ps))), ws);
    };
    let mut base_c2 = 0u64;
    for (count, d_ctx) in [(1usize, 48usize), (2, 48), (1, 16)] {
        let d_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec2, 4, 0, 2, d_ctx as u64));
        let d_w_cur = if d_ctx == 48 {
            d_w.clone()
        } else {
            weights(&d_g, &mut Noise(113))
        };
        let run_one = |allow_zero: bool| {
            let mut te = open_target(&t_graph, &t_w, 48, &settings);
            let mut dr = open_dr(&d_g, &d_w_cur, d_ctx, &settings);
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, allow_zero))
                .with_prefill_chunk(3);
            let win = tessera_engine::SpecStats::metrics_window();
            run_checked(&mut batch, &prompts[..count], &wants[..count]);
            let m = win.finish();
            assert!(
                m["tessera:spec_draft_us_total"] > 0 && m["tessera:spec_verify_us_total"] > 0,
                "{m:?}"
            );
            if allow_zero {
                assert!(m["tessera:spec_skip_steps_total"] > 0, "{m:?}");
            }
            dr.launches()
        };
        let (skip_n, base_n) = (run_one(true), run_one(false));
        if count == 2 {
            base_c2 = base_n;
        }
        let margin = if count == 1 { 4 } else { 2 };
        assert!(
            skip_n + margin <= base_n,
            "C={count} ctx={d_ctx}: {skip_n} vs {base_n}"
        );
    }
    let tp_run = |batched: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, s_f) = (t_graph.clone(), d_graph.clone(), settings.clone());
        let h = std::thread::spawn(move || {
            let (mut te, mut dr) =
                open_tp_pair((&tg_f, 109), (&dg_f, 113), &s_f, (Box::new(s1), c1));
            if batched {
                BatchDFlash::new(&mut te, &mut dr)
                    .unwrap()
                    .with_spec_len(fast_skip_policy(3, true))
                    .follow()
                    .unwrap();
            } else {
                Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
            }
        });
        let (mut te, mut dr) = open_tp_pair(
            (&t_graph, 109),
            (&d_graph, 113),
            &settings,
            (Box::new(s0), c0),
        );
        if batched {
            let mut batch = BatchDFlash::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            run_checked(&mut batch, &prompts, &wants);
            assert!(
                dr.launches() + 2 <= base_c2,
                "TP: {} vs {base_c2}",
                dr.launches()
            );
        } else {
            let mut spec = Speculate::new(&mut te, &mut dr)
                .unwrap()
                .with_spec_len(fast_skip_policy(3, true));
            for ((p, m), want) in prompts.iter().zip(&wants) {
                let (got, _) = spec_events(|e| spec.generate(req(p, *m), e));
                assert_eq!(&collect_ids(&got), want);
            }
        }
        te.dismiss().unwrap();
        h.join().unwrap();
    };
    tp_run(true);
    tp_run(false);
}

#[test]
fn dflash_gumbel_coupled() {
    tessera_speculate_cases::testing::run_gumbel_checks();
}

#[test]
fn dflash_staged_d2d_parity() {
    tessera_speculate_cases::testing::d2d::dflash_staged_d2d_parity();
}

#[test]
fn dflash_online_ttt() {
    tessera_speculate_cases::testing::run_ttt_checks();
}

#[test]
fn dflash_adaptive_no_drift() {
    tessera_speculate_cases::testing::drift::kimi_prose_calibration();
    tessera_speculate_cases::testing::drift::kimi_concave_no_drift();
}

#[test]
fn sampling_think_phase() {
    tessera_speculate_cases::testing::sampling::run_sampling_checks();
}

#[test]
fn dflash_beam_tree() {
    tessera_speculate_cases::testing::run_beam_checks();
}

#[test]
fn spec_len_dual() {
    tessera_speculate_cases::testing::run_spec_len_checks();
}

/// Speculative commits count emitted tokens on rank 0 only.
#[test]
fn dflash_commit_metrics() {
    use tessera_engine_hooks::sample::commit_tokens;
    use tessera_engine_hooks::{Reason, Request, Sink};
    use tessera_engine_settings::metrics::MADE;
    let r = Request {
        tokens: vec![1, 2],
        max_tokens: 10,
        stop: vec![99],
        ..Request::default()
    };
    let before = MADE.get();
    let (mut emitted, mut cancelled) = (0, false);
    let mut follower: Option<Sink> = None;
    let _ = commit_tokens(
        &r,
        &mut emitted,
        &mut cancelled,
        &mut follower,
        &[10, 11],
        &[None, None],
        (4, 16),
    );
    assert_eq!(MADE.get(), before);

    let (mut emitted, mut cancelled) = (0, false);
    let mut lead: Option<Sink> = Some(Box::new(|_| true));
    let (done, sent) = commit_tokens(
        &r,
        &mut emitted,
        &mut cancelled,
        &mut lead,
        &[10, 11, 99, 12],
        &[None, None, None, None],
        (6, 16),
    );
    assert_eq!((done, sent), (Some(Reason::Stop), 2));
    assert_eq!(MADE.get(), before + 2);
}

/// `BatchDFlash` updates request token and slot metrics.
#[test]
fn dflash_request_metrics() {
    use tessera_engine_settings::metrics::{MADE, PROMPT, RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(307));
    let s = &cfg.stack;
    let spec = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_cfg = dflash2_cfg(&spec, 32);
    let d_graph = dflash::stepper::<Norm>(&d_cfg);
    let d_w = weights(&d_graph, &mut Noise(311));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
    let (prompt_before, made_before) = (PROMPT.get(), MADE.get());
    let (p0, p1) = ([1u32, 2, 3, 4], [5u32, 6, 7]);
    let (tx0, rx0) = std::sync::mpsc::channel();
    let (tx1, rx1) = std::sync::mpsc::channel();
    batch.submit(req(&p0, 6), Box::new(move |e| tx0.send(e).is_ok()));
    batch.submit(req(&p1, 4), Box::new(move |e| tx1.send(e).is_ok()));
    assert!(batch.step().unwrap());
    assert_eq!((RUNNING.get(), WAITING.get()), (1, 1));
    while batch.step().unwrap() {}
    let got0 = collect_ids(&rx0.try_iter().collect::<Vec<_>>());
    let got1 = collect_ids(&rx1.try_iter().collect::<Vec<_>>());
    assert_eq!((got0.len(), got1.len()), (6, 4));
    assert_eq!(PROMPT.get() - prompt_before, (p0.len() + p1.len()) as u64);
    assert_eq!(MADE.get() - made_before, (got0.len() + got1.len()) as u64);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

/// Single-slot `Speculate` counts accepted prompts and running gauge.
#[test]
fn dflash_single_metrics() {
    use tessera_engine::Event;
    use tessera_engine_settings::metrics::{MADE, PROMPT, RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(331));
    let s = &cfg.stack;
    let spec_t = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_graph = dflash::stepper::<Norm>(&dflash2_cfg(&spec_t, 32));
    let d_w = weights(&d_graph, &mut Noise(337));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut spec = Speculate::new(&mut te, &mut dr).unwrap();
    let (p0, m0) = (PROMPT.get(), MADE.get());
    let mut seen_gauges = Vec::new();
    let mut emit = |ev| {
        if matches!(ev, Event::Token(_)) {
            seen_gauges.push((RUNNING.get(), WAITING.get()));
        }
        true
    };
    let stats = spec.generate(req(&[1, 2, 3, 4], 6), &mut emit).unwrap();
    assert_eq!(stats.emitted, 6);
    assert_eq!(seen_gauges, vec![(1, 0); 6]);
    assert_eq!((PROMPT.get() - p0, MADE.get() - m0), (4, 6));
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));

    // Rejected requests leave request metrics untouched.
    let (p1, m1) = (PROMPT.get(), MADE.get());
    let _ = spec.generate(req(&[], 4), &mut |_| true).unwrap();
    let _ = spec.generate(req(&[1, 2], 0), &mut |_| true).unwrap();
    assert_eq!((PROMPT.get(), MADE.get(), RUNNING.get()), (p1, m1, 0));
}

/// Plain `Batch` preemption keeps paused requests counted in `WAITING`.
#[test]
fn dflash_preempt_metrics() {
    use tessera_engine::testing::open_engine;
    use tessera_engine::{Batch, Event, Fair, Recipe, Settings};
    use tessera_engine_settings::metrics::{RUNNING, WAITING};
    use tessera_lower::kept;
    use tessera_models::mla;
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 32;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let recipe = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let ws = weights(&g, &mut Noise(11));
    let mut eng = open_engine(&g, &ws, 32, &recipe, &Settings::default());
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    let prompts: [&[u32]; 4] = [
        &[1, 4, 7, 2, 5, 8, 3, 6, 9, 10],
        &[11, 2, 6, 10, 3, 7, 1, 5, 9, 4],
        &[8, 12, 3, 5, 1, 9, 4, 6, 2, 7],
        &[6, 3, 13, 4, 8, 2, 10, 1, 7, 5],
    ];
    let done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for p in prompts {
        let d = done.clone();
        batch.submit(
            req(p, 8),
            Box::new(move |ev| {
                if matches!(ev, Event::Done(_)) {
                    d.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                true
            }),
        );
    }
    let mut saw_preempt_wait = false;
    while batch.step().unwrap() {
        let unfinished = prompts.len() - done.load(std::sync::atomic::Ordering::Relaxed);
        let (r, w) = (RUNNING.get() as usize, WAITING.get() as usize);
        assert_eq!(r + w, unfinished, "lost or double-counted request");
        if r > 0 && w > 0 {
            saw_preempt_wait = true;
        }
    }
    assert!(saw_preempt_wait, "expected preemption into waiting gauge");
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

/// Concurrent plain `Batch` and single-slot `Speculate` isolate request gauges.
#[test]
fn dflash_overlap_metrics() {
    use tessera_engine::{Batch, Event, Fair};
    use tessera_engine_settings::metrics::{RUNNING, WAITING};
    let settings = host_settings();
    let mut cfg = Config::toy(1, 32);
    cfg.stack.taps = vec![1, 2];
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let t_w = weights(&t_graph, &mut Noise(307));
    let s = &cfg.stack;
    let spec_t = target_spec(s.vocab, s.hidden, s.layers, cfg.tied);
    let d_graph = dflash::stepper::<Norm>(&dflash2_cfg(&spec_t, 32));
    let d_w = weights(&d_graph, &mut Noise(311));
    let mut te = open_target(&t_graph, &t_w, 32, &settings);
    let mut dr = open_dr(&d_graph, &d_w, 32, &settings);
    let mut spec = Speculate::new(&mut te, &mut dr).unwrap();
    let mut other = open_target(&t_graph, &weights(&t_graph, &mut Noise(317)), 32, &settings);
    let mut batch = Batch::new(&mut other, Box::new(Fair));
    let mut samples = Vec::new();
    let mut emit = |ev| {
        if matches!(ev, Event::Token(_)) {
            if samples.is_empty() {
                assert!(!batch.step().unwrap());
            }
            samples.push((RUNNING.get(), WAITING.get()));
        }
        true
    };
    let stats = spec.generate(req(&[1, 2, 3, 4], 6), &mut emit).unwrap();
    assert_eq!(stats.emitted, 6);
    assert_eq!(samples, vec![(1, 0); 6]);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));

    // Parking keeps queued requests counted until the parked batch drops.
    batch.submit(req(&[1, 2], 4), Box::new(|_| true));
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 1));
    let parked = batch.park().unwrap();
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 1));
    drop(parked);
    assert_eq!((RUNNING.get(), WAITING.get()), (0, 0));
}

#[test]
fn host_embed_tp_dual() {
    tessera_speculate_cases::testing::ple::host_embed_tp_dual();
}

#[test]
fn host_embed_gpu_variants() {
    tessera_speculate_cases::testing::ple::host_embed_gpu_variants();
}

#[test]
fn dflash_suffix_stitch() {
    tessera_speculate_cases::testing::run_suffix_checks();
}

#[test]
fn mla_kfly_tree_parity() {
    tessera_speculate_cases::testing::run_tree_checks();
}

#[test]
fn glm53f_tree_verify() {
    tessera_speculate_cases::testing::run_glm53f_tree();
}

#[test]
fn bailing_tree_verify() {
    tessera_speculate_cases::testing::run_bailing_tree();
}

/// Target hooks shim starting a paged pool below `max_pages`.
struct DynamicKvHooks<'a> {
    inner: &'a mut tessera_engine::Engine,
    view: tessera_engine_hooks::Lanes,
    min_pages: usize,
    max_pages: usize,
    resizes: Vec<usize>,
}

impl<'a> DynamicKvHooks<'a> {
    fn new(inner: &'a mut tessera_engine::Engine, min_pages: usize) -> Self {
        use tessera_engine_hooks::Hooks;
        let l = inner.lanes().expect("paged target");
        let max_pages = l.pages();
        let view = tessera_engine_hooks::Lanes::new(l.page, max_pages, inner.slots(), min_pages);
        Self {
            inner,
            view,
            min_pages,
            max_pages,
            resizes: Vec::new(),
        }
    }
}

macro_rules! pass_hooks {
    () => {};
    (fn $name:ident(&self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $name(&self $(, $a: $t)*) -> $r {
            tessera_engine_hooks::Hooks::$name(self.inner $(, $a)*)
        }
        pass_hooks!($($rest)*);
    };
    (fn $name:ident(&mut self $(, $a:ident: $t:ty)*) -> $r:ty; $($rest:tt)*) => {
        fn $name(&mut self $(, $a: $t)*) -> $r {
            tessera_engine_hooks::Hooks::$name(self.inner $(, $a)*)
        }
        pass_hooks!($($rest)*);
    };
}

impl tessera_engine_hooks::Hooks for DynamicKvHooks<'_> {
    pass_hooks! {
        fn context(&self) -> usize;
        fn slots(&self) -> usize;
        fn words(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool;
        fn stateful(&self) -> bool;
        fn tap_width(&self) -> Option<usize>;
        fn draft_taps(&self) -> Result<usize, tessera_engine_hooks::Error>;
        fn draft_vocab_cap(&self) -> Option<usize>;
        fn rank(&self) -> Option<u32>;
        fn lanes_mut(&mut self) -> Option<&mut tessera_engine_hooks::Lanes>;
        fn runner(&self) -> &dyn tessera_run::Run;
        fn copy_from(&mut self, dst: tessera_lower::Slot, off: usize, src: u64, n: usize) -> Result<(), tessera_engine_hooks::Error>;
        fn edited(&self, a: &[&tessera_engine_hooks::Allowed], e: &[&[tessera_engine_hooks::Edit]]) -> Result<tessera_engine_hooks::Head, tessera_engine_hooks::Error>;
        fn settle(&mut self) -> Result<(), tessera_engine_hooks::Error>;
        fn told(&mut self, m: &[u8]) -> Result<Option<Vec<u8>>, tessera_engine_hooks::Error>;
        fn set_slot_visual(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>) -> ();
        fn set_slot_visual_local(&mut self, s: u32, v: Option<tessera_engine_hooks::VisualPrompt>) -> ();
        fn take_slot_visual_local(&mut self, s: u32) -> Option<tessera_engine_hooks::VisualPrompt>;
        fn clear_slot_visual_local(&mut self, s: u32) -> ();
        fn has_slot_visual(&self, s: u32) -> bool;
        fn slot_visual_cut(&self, s: u32, len: usize) -> usize;
        fn take_held(&mut self) -> Option<tessera_run::Profile>;
        fn sync(&mut self, stop: bool, h: u32) -> Result<bool, tessera_engine_hooks::Error>;
        fn commit(&mut self, rows: usize) -> Result<(), tessera_engine_hooks::Error>;
        fn commit_rows(&mut self, keep: &[bool]) -> Result<(), tessera_engine_hooks::Error>;
        fn grow_kept(&mut self, k: &mut tessera_engine_hooks::Kept, rows: &[tessera_engine_hooks::Row]) -> Result<(), tessera_engine_hooks::Error>;
        fn copy_kept_pages(&mut self, page: usize, copies: &[tessera_kv::PageCopy], sparse: Option<bool>) -> Result<(), tessera_engine_hooks::Error>;
        fn restore_kv(&mut self, k: Option<&mut tessera_engine_hooks::Kept>, s: u32, t: &[u32], sk: usize, lead: bool) -> Result<usize, tessera_engine_hooks::Error>;
        fn spill_kv(&mut self, k: Option<&tessera_engine_hooks::Kept>, s: u32, h: &[u32], lead: bool) -> ();
        fn sync_min(&mut self, v: usize) -> Result<usize, tessera_engine_hooks::Error>;
        fn kv_prefix_local(&self, t: &[u32], sk: usize) -> Option<(usize, usize)>;
        fn fill_local(&mut self, rows: &[tessera_engine_hooks::Row]) -> Result<(), tessera_engine_hooks::Error>;
        fn step_taps_only(&mut self, rows: &[tessera_engine_hooks::Row]) -> Result<tessera_engine_hooks::TapsBuf, tessera_engine_hooks::Error>;
        fn step_verify_rows(&mut self, rows: &[tessera_engine_hooks::Row], p: &[tessera_engine_hooks::Pick]) -> Result<(tessera_engine_hooks::VerifyOut, tessera_engine_hooks::TapsBuf), tessera_engine_hooks::Error>;
        fn prefill_pick(&mut self, rows: &[tessera_engine_hooks::Row], sm: &mut tessera_engine_hooks::sample::Sampler) -> Result<(u32, tessera_engine_hooks::TapsBuf), tessera_engine_hooks::Error>;
        fn logits_local(&mut self, rows: &[tessera_engine_hooks::Row], p: &[u32], t: bool, pk: bool) -> Result<(Vec<f32>, usize, Option<tessera_engine_hooks::TapsBuf>), tessera_engine_hooks::Error>;
        fn launch_local(&mut self, rows: &[tessera_engine_hooks::Row], p: &[u32], hd: tessera_engine_hooks::Head, t: bool, pk: bool) -> Result<(Vec<u32>, Option<tessera_engine_hooks::TapsBuf>), tessera_engine_hooks::Error>;
        fn pick_last(&mut self, rows: &[tessera_engine_hooks::Row], r: &tessera_engine_hooks::Rules, t: bool) -> Result<(u32, Option<tessera_engine_hooks::TapsBuf>), tessera_engine_hooks::Error>;
    }
    fn lanes(&self) -> Option<&tessera_engine_hooks::Lanes> {
        Some(&self.view)
    }
    fn min_pool_pages(&self) -> usize {
        self.min_pages
    }
    fn max_pool_pages(&self) -> usize {
        self.max_pages
    }
    fn resize_kv_pool(
        &mut self,
        target_pages: usize,
    ) -> Result<usize, tessera_engine_hooks::Error> {
        let got = target_pages.clamp(self.min_pages, self.max_pages);
        self.view = tessera_engine_hooks::Lanes::new(
            self.view.page,
            self.max_pages,
            self.inner.slots(),
            got,
        );
        self.resizes.push(got);
        Ok(got)
    }
}

/// `BatchDFlash` grows paged KV mid-decode and on follower admit.
#[test]
fn dflash_grows_kv_pool() {
    use tessera_engine::testing::open_engine;
    use tessera_engine::{Recipe, Sampling, Settings};
    use tessera_speculate::SlotDraft;
    use tessera_speculate_cases::testing::{open_drafter, run_each};

    let mut cfg = Config::toy(2, 64);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let t_graph = stepper::<Norm, Swiglu>(&cfg);
    let d_graph = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let (tw, dw) = (
        weights(&t_graph, &mut Noise(197)),
        weights(&d_graph, &mut Noise(199)),
    );
    let settings = Settings::default();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let mut base = open_engine(&t_graph, &tw, 64, &Recipe::default(), &settings);
    let want_edge = gen_ids(&mut base, req(&p_edge, 10));
    let want_long = gen_ids(&mut base, req(&p_long, 8));

    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    let mut te = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let knob = te.knob_reader();
    let mut hooks = DynamicKvHooks::new(&mut te, 1);
    {
        let mut batch = BatchDFlash::new(&mut hooks, &mut dr)
            .unwrap()
            .with_knobs(knob);
        let mut sampled_edge = req(&p_edge, 10);
        sampled_edge.sampling = Sampling {
            temperature: 0.9,
            top_k: 1,
            seed: Some(7),
            ..Default::default()
        };
        let got = ids_of(&run_each(
            &mut batch,
            vec![req(&p_edge, 10), sampled_edge, req(&p_long, 8)],
        ));
        assert_eq!(got, vec![want_edge.clone(), want_edge, want_long]);
    }
    // Grows past 1 page on decode, shrinks when idle.
    assert!(hooks.resizes.iter().any(|&p| p >= 2), "{:?}", hooks.resizes);
    assert_eq!(
        hooks.resizes.last().copied(),
        Some(1),
        "{:?}",
        hooks.resizes
    );

    // Follower rank grows when admitting prompts past initial pool.
    let mut te_l = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_l = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut te_f = open_engine(&t_graph, &tw, 64, &recipe, &settings);
    let mut dr_f = open_drafter(&d_graph, &dw, 64, 4, 0, &settings);
    let mut hooks_l = DynamicKvHooks::new(&mut te_l, 1);
    let mut hooks_f = DynamicKvHooks::new(&mut te_f, 1);
    {
        let mut lead = BatchDFlash::new(&mut hooks_l, &mut dr_l).unwrap();
        let mut follower = BatchDFlash::new(&mut hooks_f, &mut dr_f).unwrap();
        lead.submit(req(&p_long, 4), Box::new(|_| true));
        let admitted = SlotDraft::admit_local(&mut lead, false);
        assert_eq!(admitted.len(), 1);
        SlotDraft::admit(&mut follower, admitted, true).unwrap();
    }
    assert!(
        hooks_l.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_l.resizes
    );
    assert!(
        hooks_f.resizes.iter().any(|&p| p >= 2),
        "{:?}",
        hooks_f.resizes
    );
}

/// 2-rank paged `BatchDFlash` and `BatchMtp` sync grow and shrink.
#[test]
fn tp_spec_kv_resize() {
    use tessera_engine::testing::{float_weights, open_engine, two_place};
    use tessera_engine::{Engine, Recipe, Settings};
    use tessera_models::{mla, mtp};
    use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};
    use tessera_speculate_cases::testing::run_each;

    let mut recipe = Recipe {
        kept: &tessera_lower::kept::PAGED16,
        ..Recipe::default()
    };
    recipe.shape.parse("kv:keep_percent=100").unwrap();
    let p_edge: Vec<u32> = (0..14).map(|i| (i % 7) + 1).collect();
    let p_long: Vec<u32> = (0..22).map(|i| ((i * 3) % 7) + 1).collect();
    let settings = host_settings();

    // Ranked paged BatchDFlash: grow, idle shrink, and cap rejection.
    let mut cfg = Config::toy(2, 64);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let tg = stepper::<Norm, Swiglu>(&cfg);
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 2, 64));
    let tw = weights(&tg, &mut Noise(197));
    let mut base = open_engine(&tg, &tw, 64, &Recipe::default(), &Settings::default());
    let want_df = vec![
        gen_ids(&mut base, req(&p_edge, 8)),
        gen_ids(&mut base, req(&p_long, 6)),
    ];
    let run_df = |f_cap: Option<(usize, &[u32])>| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, r_f, s_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
        let cap_f = f_cap.map(|(c, _)| c);
        let f = std::thread::spawn(move || {
            let (tw_f, dw_f) = (float_weights(&tg_f, 197), float_weights(&dg_f, 199));
            let [ts, ds] = Drafter::share_transport(Box::new(s1));
            let mut te =
                Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                    .unwrap();
            te.load(&tw_f).unwrap();
            let mut dr = Drafter::open_ranked(
                dg_f,
                64,
                4,
                0,
                (&Recipe::default(), &s_f),
                two_place(false),
                ds,
                None,
            )
            .unwrap();
            dr.load(&dw_f).unwrap();
            let mut h = DynamicKvHooks::new(&mut te, 1);
            if let Some(cap) = cap_f {
                h.max_pages = cap;
            }
            let res = BatchDFlash::new(&mut h, &mut dr).unwrap().follow();
            (res, h.resizes)
        });
        let [ts, ds] = Drafter::share_transport(Box::new(s0));
        let mut te = Engine::open_ranked(
            tg.clone(),
            64,
            (&recipe, &settings),
            two_place(false),
            ts,
            Box::new(c0),
        )
        .unwrap();
        te.load(&float_weights(&tg, 197)).unwrap();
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
        let mut h = DynamicKvHooks::new(&mut te, 1);
        let lead_out = {
            let mut b = BatchDFlash::new(&mut h, &mut dr).unwrap().with_knobs(knob);
            if let Some((_, p)) = f_cap {
                b.submit(req(p, 8), Box::new(|_| true));
                let mut res = Ok(Vec::new());
                while let Ok(true) = b.step().map_err(|e| res = Err(e)) {}
                res
            } else {
                Ok(ids_of(&run_each(
                    &mut b,
                    vec![req(&p_edge, 8), req(&p_long, 6)],
                )))
            }
        };
        let l_rs = h.resizes;
        let _ = te.dismiss();
        let (f_res, f_rs) = f.join().unwrap();
        (lead_out, l_rs, f_res, f_rs)
    };
    let (got, l_rs, f_res, f_rs) = run_df(None);
    assert!(f_res.is_ok() && got.unwrap() == want_df);
    assert!(
        l_rs.iter().any(|&p| p >= 2) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
    assert!(
        f_rs.iter().any(|&p| p >= 2) && f_rs.last() == Some(&1),
        "{f_rs:?}"
    );
    for p in [&p_long[..], &p_edge[..]] {
        let (err_l, l_rs, err_f, f_rs) = run_df(Some((1, p)));
        assert!(err_l.is_err() && err_f.is_err());
        assert!(l_rs.last().is_none_or(|&n| n == 1) && f_rs.last().is_none_or(|&n| n == 1));
    }

    // Ranked paged BatchMtp: grow, idle shrink, and cap rejection.
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (2, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let mtg = mla::stepper::<mla::Moe>(&mc);
    let mdg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let mtw = weights(&mtg, &mut Noise(211));
    let mut mbase = open_engine(&mtg, &mtw, 64, &Recipe::default(), &Settings::default());
    let want_mtp = vec![
        gen_ids(&mut mbase, req(&p_long, 6)),
        gen_ids(&mut mbase, req(&p_edge, 6)),
    ];
    let run_mtp = |f_cap: Option<(usize, &[u32])>| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (tg_f, dg_f, r_f, s_f) = (mtg.clone(), mdg.clone(), recipe.clone(), settings.clone());
        let cap_f = f_cap.map(|(c, _)| c);
        let f = std::thread::spawn(move || {
            let (tw_f, dw_f) = (float_weights(&tg_f, 211), float_weights(&dg_f, 223));
            let [ts, ds] = Drafter::share_transport(Box::new(s1));
            let mut te =
                Engine::open_ranked(tg_f, 64, (&r_f, &s_f), two_place(false), ts, Box::new(c1))
                    .unwrap();
            te.load(&tw_f).unwrap();
            let mut dr =
                MtpDrafter::open_ranked(dg_f, 64, (&r_f, &s_f), two_place(false), ds).unwrap();
            dr.load(&dw_f).unwrap();
            dr.lanes_mut().unwrap().set_pool(1);
            let mut h = DynamicKvHooks::new(&mut te, 1);
            if let Some(cap) = cap_f {
                h.max_pages = cap;
            }
            let res = BatchMtp::new(&mut h, &mut dr, 2).unwrap().follow();
            (res, h.resizes)
        });
        let [ts, ds] = Drafter::share_transport(Box::new(s0));
        let mut te = Engine::open_ranked(
            mtg.clone(),
            64,
            (&recipe, &settings),
            two_place(false),
            ts,
            Box::new(c0),
        )
        .unwrap();
        te.load(&float_weights(&mtg, 211)).unwrap();
        let mut dr =
            MtpDrafter::open_ranked(mdg.clone(), 64, (&recipe, &settings), two_place(false), ds)
                .unwrap();
        dr.load(&float_weights(&mdg, 223)).unwrap();
        dr.lanes_mut().unwrap().set_pool(1);
        let knob = te.knob_reader();
        let mut h = DynamicKvHooks::new(&mut te, 1);
        let lead_out = {
            let mut b = BatchMtp::new(&mut h, &mut dr, 2).unwrap().with_knobs(knob);
            if let Some((_, p)) = f_cap {
                b.submit(req(p, 8), Box::new(|_| true));
                let mut res = Ok(Vec::new());
                while let Ok(true) = b.step().map_err(|e| res = Err(e)) {}
                res
            } else {
                Ok(ids_of(&run_each(
                    &mut b,
                    vec![req(&p_long, 6), req(&p_edge, 6)],
                )))
            }
        };
        let l_rs = h.resizes;
        let _ = te.dismiss();
        let (f_res, f_rs) = f.join().unwrap();
        (lead_out, l_rs, f_res, f_rs)
    };
    let (got, l_rs, f_res, f_rs) = run_mtp(None);
    assert!(f_res.is_ok() && got.unwrap() == want_mtp);
    assert!(
        l_rs.iter().any(|&p| p >= 2) && l_rs.last() == Some(&1),
        "{l_rs:?}"
    );
    assert!(
        f_rs.iter().any(|&p| p >= 2) && f_rs.last() == Some(&1),
        "{f_rs:?}"
    );
    for p in [&p_long[..], &p_edge[..]] {
        let (err_l, l_rs, err_f, f_rs) = run_mtp(Some((1, p)));
        assert!(err_l.is_err() && err_f.is_err());
        assert!(l_rs.last().is_none_or(|&n| n == 1) && f_rs.last().is_none_or(|&n| n == 1));
    }
}

#[test]
fn bailing_tree_entries() {
    use tessera_engine::bailing::{Config, Mixing, Moe, RotatedMoe, stepper};
    use tessera_graph::{Entry, EntryKind, Role, verify};
    let role = |e: &Entry, r: Role| e.inputs.iter().any(|p| p.role == r);
    let out = |e: &Entry, r: Role| e.outputs.iter().any(|o| o.role == r);
    let mut c = Config::small();
    c.base.stack.taps = vec![1, 2];
    let plain = stepper::<Moe>(&c);
    verify(&plain).unwrap();
    assert!(!plain.entries.iter().any(|e| role(e, Role::TreeMeta)));
    assert!(!plain.entries.iter().any(|e| role(e, Role::CompactSrc)));
    c.base.tree_verify = true;
    for g in [stepper::<Moe>(&c), stepper::<RotatedMoe>(&c), {
        let mut n = Config::small();
        (n.base.stack.taps, n.base.tree_verify) = (vec![], true);
        stepper::<Moe>(&n)
    }] {
        verify(&g).unwrap();
        let tree = g
            .entries
            .iter()
            .find(|e| role(e, Role::TreeMeta))
            .expect("tree entry");
        for r in [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::RopePositions,
            Role::TreeMeta,
            Role::TreeParents,
        ] {
            assert!(role(tree, r), "{r:?}");
        }
        assert!(out(tree, Role::Tokens) && out(tree, Role::Logits));
        let comp = g
            .entries
            .iter()
            .find(|e| role(e, Role::CompactSrc))
            .expect("compact entry");
        assert!(role(comp, Role::Slots) && role(comp, Role::CompactDst));
        let n_mla = c.layers.iter().filter(|&&k| k == Mixing::Mla).count();
        let compact_outs = comp
            .outputs
            .iter()
            .filter(|o| o.role == Role::CompactDst)
            .count();
        assert_eq!(compact_outs, n_mla);
    }
    let t = {
        let mut n = Config::small();
        (n.base.stack.taps, n.base.tree_verify) = (vec![1, 2], true);
        stepper::<Moe>(&n)
    };
    assert!(t.entries.iter().any(|e| e.kind == EntryKind::Forward));
    assert!(out(
        t.entries.iter().find(|e| role(e, Role::TreeMeta)).unwrap(),
        Role::Taps
    ));
}
