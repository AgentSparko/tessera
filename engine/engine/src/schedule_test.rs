use crate::schedule::Hold;
use crate::testing::{
    float_weights, host_settings, image, loopback_links, open_target, req, row, two_place,
};
use crate::{
    Allowed, Batch, Engine, Event, Fair, Fault, Guide, Read, Recipe, Request, Settings, Sink,
    Steps, VisualPrompt, Weight,
};
use std::sync::{Arc, Mutex};
use tessera_lower::{Knobs, Plan, kept as layout};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_run::run::Base;
use tessera_run::{Error as RunError, Run};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn submit_tokens(batch: &mut Batch<'_>, tokens: Vec<u32>, max: usize) -> Arc<Mutex<Vec<u32>>> {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let out = buf.clone();
    batch.submit(
        req(&tokens, max),
        Box::new(move |e| {
            if let Event::Token(id) = e {
                out.lock().unwrap().push(id);
            }
            true
        }),
    );
    buf
}

fn drain(batch: &mut Batch<'_>) -> usize {
    std::iter::from_fn(|| batch.step().unwrap().then_some(())).count()
}

fn paged_recipe(rows: usize, flags: &[&str]) -> Recipe {
    Recipe {
        kept: &layout::PAGED16,
        kept_rows: Some(rows),
        shape: knobbed(flags),
        ..Recipe::default()
    }
}

fn open_toy(slots: u64, ctx: usize, seed: u64, scored: bool, recipe: &Recipe) -> Engine {
    let mut cfg = Config::toy(slots, ctx as u64);
    if scored {
        cfg.stack.steps = Steps::Scored;
    }
    let g = stepper::<Norm, Swiglu>(&cfg);
    let w = float_weights(&g, seed);
    let mut eng = Engine::open(g, ctx, recipe, &Settings::default()).unwrap();
    eng.load(&w).unwrap();
    eng
}

fn check_ranked_pool(want: &[Vec<u32>], run_all: impl Fn(&mut Engine) -> (Vec<Vec<u32>>, usize)) {
    let open_r = |slots, max, links: [tessera_engine_comm::Sockets; 2]| {
        let (g, raw) = crate::testing::toy_decoder(slots, 64, 19);
        let ws: Vec<_> = raw.into_iter().map(Weight::Floats).collect();
        let (r, s, [sm, ct]) = (paged_recipe(256, &[]), host_settings(), links);
        let mut e =
            Engine::open_ranked(g, 64, (&r, &s), two_place(false), sm, Box::new(ct)).unwrap();
        e.load(&ws).unwrap();
        (e.min_pool_pages, e.max_pool_pages) = (2, max);
        assert_eq!(e.resize_kv_pool(2).unwrap(), 2);
        e
    };
    let pair = |slots, max| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let f = std::thread::spawn(move || {
            let mut e = open_r(slots, max, [s1, c1]);
            e.follow()?;
            Ok::<_, crate::Error>(e.lanes.as_ref().unwrap().pages())
        });
        (open_r(slots, 16, [s0, c0]), f)
    };
    let pages = |e: &Engine| e.lanes.as_ref().unwrap().pages();
    let (mut lead, f) = pair(4, 16);
    assert_eq!(run_all(&mut lead), (want.to_vec(), 256));
    lead.stateful = true;
    assert_eq!(run_all(&mut lead), (want.to_vec(), 32));
    assert_eq!(pages(&lead), 2);
    assert!(lead.dismiss().is_ok());
    assert_eq!(f.join().unwrap().unwrap(), 2);
    let (mut lead, f) = pair(4, 2);
    assert_eq!((lead.sync_kv_pool(8).unwrap(), pages(&lead)), (2, 2));
    assert!(lead.dismiss().is_ok());
    assert_eq!(f.join().unwrap().unwrap(), 2);
    let (mut lead, f) = pair(1, 2);
    assert!(lead.step(&[row(0, 1, 32)]).is_err() && f.join().unwrap().is_err());
    let (mut lead, f) = pair(1, 4);
    let mut solo = open_toy(1, 64, 19, false, &paged_recipe(256, &[]));
    let (got, exp) = (
        lead.step(&[row(0, 1, 32)]).unwrap(),
        solo.step(&[row(0, 1, 32)]).unwrap(),
    );
    assert_eq!((got, pages(&lead)), (exp, 4));
    assert!(lead.dismiss().is_ok());
    assert_eq!(f.join().unwrap().unwrap(), 4);
}

#[test]
fn pool_grows_shrinks() {
    let prompts: [&[u32]; 4] = [
        &[3, 9, 4, 11, 2, 7, 5, 1, 8, 6, 10, 12, 1, 3, 5, 7, 9, 2],
        &[5, 2, 8, 1, 9, 3, 4, 6, 7, 10, 11, 2, 4, 6, 8, 12, 1, 5],
        &[12, 1, 6, 7, 10, 2, 3, 8, 5, 4, 9, 11, 2, 3, 6, 8, 10, 4],
        &[2, 14, 1, 5, 9, 4, 7, 3, 6, 8, 12, 10, 3, 5, 7, 9, 11, 1],
    ];
    let run_all = |engine: &mut Engine| -> (Vec<Vec<u32>>, usize) {
        let mut b = Batch::new(engine, Box::new(Fair));
        let outs: Vec<_> = prompts
            .iter()
            .map(|p| submit_tokens(&mut b, p.to_vec(), 18))
            .collect();
        drain(&mut b);
        let got = outs
            .into_iter()
            .map(|x| x.lock().unwrap().clone())
            .collect();
        (got, b.totals().map_or(0, |t| t.pool.size))
    };
    let recipe = paged_recipe(256, &[]);
    let (mut reference, mut dynamic) = (
        open_toy(4, 64, 19, false, &recipe),
        open_toy(4, 64, 19, false, &recipe),
    );
    let (want, _) = run_all(&mut reference);
    (dynamic.min_pool_pages, dynamic.max_pool_pages) = (2, 16);
    assert_eq!(dynamic.resize_kv_pool(2).unwrap(), 2);
    assert!(dynamic.bytes() < reference.bytes());
    assert_eq!(run_all(&mut dynamic), (want.clone(), 256));
    let peak_bytes = dynamic.bytes();
    // Idle stateful engines shrink back to minimum pages.
    dynamic.stateful = true;
    assert_eq!(run_all(&mut dynamic), (want.clone(), 32));
    assert!(dynamic.bytes() < peak_bytes);
    check_ranked_pool(&want, run_all);
}

#[test]
fn reuse_shrink_copy() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 1024));
    let w = float_weights(&g, 23);
    let recipe = paged_recipe(1024, &[]);
    let long: Vec<u32> = (0..520).map(|i| (i % 15) as u32 + 1).collect();
    let mut follow = long.clone();
    follow.extend_from_slice(&[7, 8, 9, 10]);
    let seq = [(&long[..], 2), (&[1u32, 2, 3, 4][..], 1), (&follow[..], 4)];
    for settings in runs() {
        let run_seq = |reuse: bool| -> Vec<Vec<u32>> {
            let mut eng = Engine::open(g.clone(), 1024, &recipe, &settings).unwrap();
            eng.load(&w).unwrap();
            let mut batch = Batch::new(&mut eng, Box::new(Fair));
            if reuse {
                batch.reuse();
            }
            let one = |&(t, m): &(&[u32], usize)| {
                let b = submit_tokens(&mut batch, t.to_vec(), m);
                drain(&mut batch);
                b.lock().unwrap().clone()
            };
            seq.iter().map(one).collect()
        };
        assert_eq!(run_seq(true), run_seq(false));
    }
}

/// Visual rows never pollute the token-keyed KV prefix cache.
#[test]
fn visual_kv_isolated() {
    let mut cfg = tessera_models::hy4::Config::hy4_small();
    (cfg.mrope_section, cfg.multimodal) = ([1, 1, 0], true);
    let hidden = cfg.stack.hidden as usize;
    let step = tessera_models::hy4::stepper::<tessera_models::hy4::PlainLatent>(&cfg);
    let w = weights(&step, &mut Noise(97));
    let prompt = vec![1u32, 2, 9, 9, 3, 4];
    let vis = |val: f32| image(2, [1, 2], vec![val; 2 * hidden]);
    let ask = |visual: Option<VisualPrompt>| Request {
        visual,
        ..req(&prompt, 2)
    };
    let run = |batch: &mut Batch<'_>, r: Request| -> (usize, Vec<u32>) {
        let out = Arc::new(Mutex::new((0usize, Vec::new())));
        let seen = out.clone();
        batch.submit(
            r,
            Box::new(move |ev| {
                let mut g = seen.lock().unwrap();
                match ev {
                    Event::Kept(n) => g.0 = n,
                    Event::Token(t) => g.1.push(t),
                    _ => {}
                }
                true
            }),
        );
        drain(batch);
        out.lock().unwrap().clone()
    };
    let fresh = |v: Option<VisualPrompt>| {
        let mut e = open_target(&step, &w, 16, &host_settings());
        run(&mut Batch::new(&mut e, Box::new(Fair)), ask(v)).1
    };
    let (want_b, want_txt) = (fresh(Some(vis(-3.0))), fresh(None));
    let mut eng = open_target(&step, &w, 16, &host_settings());
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    let (ka, ga) = run(&mut batch, ask(Some(vis(3.0))));
    let (ka2, ga2) = run(&mut batch, ask(Some(vis(3.0))));
    let (kb, gb) = run(&mut batch, ask(Some(vis(-3.0))));
    let (kt, gt) = run(&mut batch, ask(None));
    assert_eq!((ka, &ga2, &gb, &gt), (0, &ga, &want_b, &want_txt));
    assert!(ka2 > 2 && kb <= 2 && ga != gb && kt <= 2);
}

fn knobbed(flags: &[&str]) -> Knobs {
    let mut k = Knobs::default();
    flags.iter().for_each(|f| k.parse(f).unwrap());
    k
}

fn toy_knobs(slots: u64, flags: &[&str]) -> Engine {
    let r = Recipe {
        shape: knobbed(flags),
        ..Recipe::default()
    };
    open_toy(slots, 64, 19, true, &r)
}

#[test]
fn runtime_knob_scopes() {
    let f = [
        "batch:rows=48",
        "batch:rows=16,rows=1..2",
        "batch:rows=8,chip=sm_121",
    ];
    let mut eng = toy_knobs(2, &f);
    // The host chip misses `sm_121`. Rows count decoding answers.
    let got = [
        eng.chunk(None),
        eng.chunk_at(None, 2),
        eng.chunk_at(None, 3),
        eng.chunk(Some(32)),
    ];
    assert_eq!(got, [48, 16, 48, 32]);
    eng.device.platform.arch = "sm_121".into();
    assert_eq!(
        (eng.chunk(None), eng.knob("batch", "prefill_rows", 1)),
        (8, None)
    );
}

#[test]
fn fine_rows_one_rank() {
    let mut eng = toy_knobs(2, &[]);
    eng.device.platform.arch = "sm_121".into();
    let b = eng.row_bucket_ctx();
    assert_eq!([257, 769, 2049].map(|n| b.fill(n, 1)), [384, 896, 3072]);
    eng.device = eng.device.clone().ranked(vec![0; 2]);
    assert_eq!((b.fill(769, 769), eng.row_bucket_ctx().fine), (1024, false));
}

/// Steps until a prompt ends that joins one decoding answer.
fn joined(flags: &[&str]) -> (usize, Vec<u32>) {
    let mut engine = toy_knobs(2, flags);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let (kept, counted) = counter();
    batch.submit(req(&[3, 9, 4], 30), counted);
    batch.step().unwrap();
    let made = submit_tokens(&mut batch, (0..24).map(|i| (i * 5 + 1) % 31).collect(), 2);
    let mut steps = 0;
    while made.lock().unwrap().len() < 2 {
        assert!(batch.step().unwrap());
        steps += 1;
    }
    // The decoding answer takes a token every step.
    assert_eq!(*kept.lock().unwrap(), steps + 1);
    (steps, made.lock().unwrap().clone())
}

#[test]
fn prefill_rows_cap() {
    let (steps, want) = joined(&[]);
    assert_eq!(steps, 2);
    // A scope of 2 to 8 decoding answers misses one.
    assert_eq!(
        joined(&["batch:prefill_rows=4,rows=2..8"]),
        (2, want.clone())
    );
    // Four prompt rows a step: 24 rows take 6 steps.
    assert_eq!(joined(&["batch:prefill_rows=4"]), (7, want.clone()));
    let f = ["batch:prefill_rows=4", "batch:decode_steps=2,rows=1"];
    assert_eq!(joined(&f), (17, want));
    assert!(guided(&["batch:rows=5", "batch:decode_steps=2"]) < guided(&["batch:rows=5"]));
    assert_eq!(drained(true), drained(false));
    assert_eq!(held(), [true, true, false, false, true, false]);
    // Short prompts first, and long ones served all the same.
    let off = ordered(&["batch:rows=8", "batch:order=0"]);
    assert_eq!((ordered(&["batch:rows=8"]), off), (1, 6));
    assert!(starved(&["batch:rows=8"]) < 20);
    // A parked prompt beats a shorter, younger one.
    let mut engine = toy_knobs(2, &["batch:rows=4"]);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let old = submit_tokens(&mut batch, toks(12), 1);
    assert!(batch.step().unwrap());
    let parked = batch.park().unwrap();
    let mut batch = Batch::resumed(&mut engine, Box::new(Fair), parked);
    let new = submit_tokens(&mut batch, toks(10), 1);
    // Keys 8 and 10: the parked prompt goes first.
    while old.lock().unwrap().is_empty() && new.lock().unwrap().is_empty() {
        assert!(batch.step().unwrap());
    }
    assert!(!old.lock().unwrap().is_empty());
}

/// Whether `Hold` offers answers alone after each launch.
fn held() -> Vec<bool> {
    let mut hold = Hold::new(Box::new(Fair), Box::new(|d| d + 1));
    let xs = [
        (1, 1, true),
        (0, 2, true),
        (0, 2, true),
        (1, 1, false),
        (1, 1, true),
        (1, 0, true),
    ];
    xs.into_iter()
        .map(|(b, a, f)| {
            hold.launched(b, a, 1);
            hold.release(f);
            hold.holds(true, true)
        })
        .collect()
}

/// The first `n` toy prompt tokens.
fn toks(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7 + 3) % 31).collect()
}

/// First-token step of a short prompt behind a long one.
fn ordered(flags: &[&str]) -> usize {
    let mut engine = toy_knobs(2, flags);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    submit_tokens(&mut batch, toks(40), 1);
    let made = submit_tokens(&mut batch, toks(4), 1);
    let mut steps = 0;
    while made.lock().unwrap().is_empty() {
        assert!(batch.step().unwrap() && steps < 20);
        steps += 1;
    }
    steps
}

/// First-token step of a long prompt under endless short ones.
fn starved(flags: &[&str]) -> usize {
    let mut engine = toy_knobs(8, flags);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let made = submit_tokens(&mut batch, toks(40), 1);
    let mut steps = 0;
    while made.lock().unwrap().is_empty() {
        // Twelve short prompt rows arrive for each eight-row step.
        for _ in 0..3 {
            submit_tokens(&mut batch, toks(4), 1);
        }
        assert!(batch.step().unwrap() && steps < 60);
        steps += 1;
    }
    steps
}

/// Token events into a shared count.
fn counter() -> (Arc<Mutex<usize>>, Sink) {
    let kept = Arc::new(Mutex::new(0));
    let count = kept.clone();
    let counted = move |e| {
        if let Event::Token(_) = e {
            *count.lock().unwrap() += 1;
        }
        true
    };
    (kept, Box::new(counted))
}

/// Forces two tokens at admission and after each pick.
struct Pairs;

impl Guide for Pairs {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }
    fn forced(&mut self) -> Vec<u32> {
        vec![7, 8]
    }
    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }
}

/// Steps until a guided answer ends behind a long prompt.
fn guided(flags: &[&str]) -> usize {
    let mut engine = toy_knobs(3, flags);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let p: Vec<u32> = (0..40).map(|i| (i * 7 + 2) % 31).collect();
    batch.submit(req(&p, 2), Box::new(|_| true));
    let ((made, sink), (kept, counted)) = (counter(), counter());
    batch.submit(
        Request {
            guide: Some(Box::new(Pairs)),
            ..req(&[5], 12)
        },
        sink,
    );
    batch.submit(req(&[3], 30), counted);
    let mut steps = 0;
    while *made.lock().unwrap() < 12 {
        assert!(batch.step().unwrap());
        steps += 1;
    }
    // The decoding answer takes a token every step.
    assert_eq!(*kept.lock().unwrap(), steps);
    steps
}

/// Steps to a prompt's first token once its decoder ends.
fn drained(held: bool) -> usize {
    let flags = ["batch:prefill_rows=4", "batch:decode_steps=2"];
    let mut engine = toy_knobs(3, &flags[..1 + usize::from(held)]);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    batch.submit(req(&[4], 1), Box::new(|_| true));
    let (made, sink) = counter();
    batch.submit(req(&(0..20).collect::<Vec<u32>>(), 1), sink);
    let mut steps = 0;
    while *made.lock().unwrap() == 0 {
        // A fresh one-row answer arrives before every step.
        batch.submit(req(&[6], 1), Box::new(|_| true));
        assert!(batch.step().unwrap() && steps < 20);
        steps += 1;
    }
    steps
}

/// Peak and last pool rows, and four answers' tokens.
fn pooled(flags: &[&str]) -> ((usize, usize), Vec<Vec<u32>>) {
    let mut engine = open_toy(4, 64, 19, true, &paged_recipe(256, flags));
    (engine.min_pool_pages, engine.max_pool_pages) = (2, 16);
    engine.resize_kv_pool(2).unwrap();
    // Idle stateful engines shrink their pools.
    engine.stateful = true;
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let outs: Vec<_> = (0..4)
        .map(|i| {
            let toks = (0..18).map(|j| (i * 7 + j * 3) % 31 + 1).collect();
            submit_tokens(&mut batch, toks, 18)
        })
        .collect();
    let rows = |b: &Batch| b.totals().map_or(0, |t| t.pool.size);
    let mut peak = 0;
    while batch.step().unwrap() {
        peak = peak.max(rows(&batch));
    }
    let tokens = outs.iter().map(|b| b.lock().unwrap().clone()).collect();
    ((peak, rows(&batch)), tokens)
}

#[test]
fn kv_pool_knobs() {
    let (rows, want) = pooled(&[]);
    assert_eq!(rows, (256, 32));
    // Growth by half reaches 9 then 13 pages, not 16.
    assert_eq!(pooled(&["kv:grow_percent=150"]), ((208, 32), want.clone()));
    // Ten times the least 2 pages keeps all 16.
    assert_eq!(pooled(&["kv:keep_percent=1000"]), ((256, 256), want));
}

#[test]
fn caps_spare_decodes() {
    let mut engine = toy_knobs(3, &["batch:rows=1,rows=2", "batch:prefill_rows=1"]);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let made = Arc::new(Mutex::new((0, 0)));
    let sink = || {
        let out = made.clone();
        Box::new(move |e| {
            let mut out = out.lock().unwrap();
            match e {
                Event::Token(_) => out.0 += 1,
                Event::Scores(_) => out.1 += 1,
                _ => {}
            }
            true
        })
    };
    for tokens in [vec![3, 9], vec![5, 7]] {
        batch.submit(req(&tokens, 4), sink());
    }
    assert!(batch.step().unwrap() && batch.step().unwrap());
    // Two decodes pass a one-row budget.
    assert_eq!(*made.lock().unwrap(), (4, 0));
    let req = Request {
        reads: vec![Read {
            row: 23,
            ids: vec![1],
        }],
        ..req(&[1; 24], 0)
    };
    batch.submit(req, sink());
    assert!(batch.step().unwrap());
    // A read runs whole before decode, past `batch:prefill_rows`.
    assert_eq!(*made.lock().unwrap(), (6, 1));
}

#[test]
fn prefill_tail_fold() {
    let run = |flags: &[&str], len: usize, ring: usize, reuse: bool| {
        let mut engine = toy_knobs(2, flags);
        (engine.ring_chunk, engine.stateful) = (ring, reuse);
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.budget(16);
        if reuse {
            batch.reuse();
        }
        let toks = (0..len).map(|i| (i * 5 + 1) as u32 % 31 + 1).collect();
        let out = submit_tokens(&mut batch, toks, 3);
        (drain(&mut batch), out.lock().unwrap().clone())
    };
    // Fold 20 rows into one step at budget 16.
    let off = &["batch:tail_fold=0"];
    let (folded, want) = run(&[], 20, 0, false);
    assert_eq!((folded, run(off, 20, 0, false)), (3, (4, want.clone())));
    // Exact reuse folds up to its split target.
    let (rf, rwant) = run(&[], 21, 0, true);
    assert_eq!((rf, run(off, 21, 0, true)), (4, (5, rwant)));
    assert_eq!(run(&[], 20, 16, false), (4, want));
    // Queued sibling prefills share the tail launch instead.
    let mut e2 = toy_knobs(2, &["batch:tail_fold=0,rows=1"]);
    let mut b2 = Batch::new(&mut e2, Box::new(Fair));
    b2.budget(16);
    let (o1, o2) = (
        submit_tokens(&mut b2, vec![1; 20], 1),
        submit_tokens(&mut b2, vec![2; 12], 1),
    );
    assert!(b2.step().unwrap() && o1.lock().unwrap().is_empty() && drain(&mut b2) == 1);
    assert_eq!((o1.lock().unwrap().len(), o2.lock().unwrap().len()), (1, 1));
    // Scoped `tail_fold=0,rows=1` blocks folding beside a decoder.
    submit_tokens(&mut b2, vec![3], 4);
    assert!(b2.step().unwrap() && b2.fold_take(16, 0, 20).is_none());
    // Pad guard skips tiny tails across wide buckets.
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 2048));
    let mut eng = Engine::open(g, 2048, &Recipe::default(), &Settings::default()).unwrap();
    let b = Batch::new(&mut eng, Box::new(Fair));
    assert_eq!(b.fold_take(1024, 0, 1056), None);
    assert_eq!(b.fold_take(1024, 0, 1088), Some(1088));
    assert_eq!(b.fold_take(1024, 0, 1280), Some(1280));
    assert_eq!(b.fold_take(1024, 0, 1281), None);
    assert_eq!(b.fold_take(2048, 0, 2200), None);
    eng.device.knobs = knobbed(&["batch:tail_fold_pad=0"]);
    let b = Batch::new(&mut eng, Box::new(Fair));
    assert_eq!(b.fold_take(1024, 0, 1056), Some(1056));
}

#[test]
fn launch_clamps_prefill_picks() {
    let rows: Vec<_> = (0..64).map(|i| row(i / 16, 1, i % 16)).collect();
    let ctx = crate::ranks::Buckets::PLAIN;
    let p = |r: &[crate::Row], n: usize, slots: usize| {
        let picks: Vec<u32> = (0..n as u32).map(|i| i * 4).collect();
        crate::launch_of(r, &picks, slots, 2048, ctx).1[1]
    };
    assert_eq!(p(&rows, 1, 4), 1);
    assert_eq!(p(&rows, 2, 4), 4);
    assert_eq!(p(&rows, 3, 4), 4);
    assert_eq!(p(&rows, 5, 8), 8);
    for slots in [2, 3] {
        assert_eq!(p(&rows, 2, slots), slots);
    }
    for slots in 5..=7 {
        assert_eq!(p(&rows, 5, slots), slots);
    }
    assert_eq!(p(&rows, 9, 10), 10);
    assert_eq!(p(&rows[..10], 10, 10), 10);
    assert_eq!(p(&rows[..10], 10, 1), 12);
    assert_eq!(p(&rows[..2], 2, 4), 2);
}

struct BudgetSpy(Box<dyn Run>);

impl Run for BudgetSpy {
    fn base(&self) -> &Base {
        self.0.base()
    }
    fn base_mut(&mut self) -> &mut Base {
        self.0.base_mut()
    }
    fn validate_plan(&self, _: &Plan) -> Result<(), RunError> {
        Err(RunError::OverBudget {
            planned: 1,
            budget: 0,
        })
    }
    fn replan(&mut self, p: &Plan) -> Result<(), RunError> {
        self.0.replan(p)
    }
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError> {
        self.0.submit(s)
    }
    fn repeat(&mut self, s: usize, n: usize) -> Result<f64, RunError> {
        self.0.repeat(s, n)
    }
    fn device(&self) -> String {
        self.0.device()
    }
    fn platform(&self) -> tessera_gpukit::Platform {
        self.0.platform()
    }
    fn precision(&self) -> tessera_lower::Precision {
        self.0.precision()
    }
}

#[test]
fn prompt_budget_delegates() {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 64));
    let w = float_weights(&g, 19);
    let s = Settings {
        memory: tessera_engine_settings::Memory::Bytes(1 << 30),
        ..Settings::default()
    };
    let run = |p| Ok(Box::new(BudgetSpy(tessera_run::open(p, &s)?)) as Box<dyn Run>);
    let mut e = Engine::placed_with(g, 64, &Recipe::default(), &s, None, None, run).unwrap();
    e.load(&w).unwrap();
    let err = e.check_prompt_budget(4, 4, true).unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Run(RunError::OverBudget {
            planned: 1,
            budget: 0
        })
    ));
}
