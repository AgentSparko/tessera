//! Request metric tests. Counters are process-wide. Tests hold `LOCK`.

use std::sync::{Mutex, MutexGuard, PoisonError};
use tessera_engine::testing::{collect_ids, host_settings, open_target, req};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_speculate::{BatchDFlash, Speculate};
use tessera_speculate_cases::testing::{dflash2_cfg, open_dflash as open_dr, target_spec};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

static LOCK: Mutex<()> = Mutex::new(());

/// Serializes these tests, also after a test panics.
fn metrics_lock() -> MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Speculative commits count emitted tokens on rank 0 only.
#[test]
fn dflash_commit_metrics() {
    let _lock = metrics_lock();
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
    let _lock = metrics_lock();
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
    let _lock = metrics_lock();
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
    let _lock = metrics_lock();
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
    let _lock = metrics_lock();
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
