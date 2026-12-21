//! The engine's decode loop against the interpreter.

use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use tessera_engine::testing::{
    answer, collect_ids as ids, gen_events as events, open_engine, open_target, req, row,
    step_feeds as feeds,
};
use tessera_engine::{
    Allowed, Asks, Backend, Batch, Compute, DType, DimExpr, DraftProbe, Engine, Event, Fair, Fault,
    Filed, Guide, Knobs, Launch, Model, Pick, Read, Reads, Reason, Request, Row, Shape, Site,
    Steps, Weight,
};
use tessera_graph::{Dim, DimName as D, Graph, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Pins, Platform, Recipe, Settings, Step, kept, lower, rules};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_models::{bailing, mla};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::DimName::Picks;
use tessera_trace::{EntryKind, Model as Tm, Norm, Port};

/// The interpreter's likeliest id per row of one launch.
fn step(g: &Graph, weights: &[Tensor], store: &mut Store, rows: &[Row]) -> Vec<u32> {
    let got = run_kept(g, weights, store, 0, &feeds(rows)).unwrap();
    got[0]
        .indices()
        .unwrap()
        .iter()
        .map(|&i| i as u32)
        .collect()
}

/// Greedy decoding through the interpreter in slot 0.
fn reference(g: &Graph, weights: &[Tensor], prompt: &[u32], n: usize) -> Vec<u32> {
    let (mut store, mut out, mut next) = (Store::default(), Vec::new(), prompt.to_vec());
    for _ in 0..n {
        let past = out.len() + prompt.len() - next.len();
        let rows: Vec<Row> = next
            .iter()
            .enumerate()
            .map(|(i, &t)| row(0, t, (past + i) as u32))
            .collect();
        next = vec![*step(g, weights, &mut store, &rows).last().unwrap()];
        out.push(next[0]);
    }
    out
}

/// A toy engine with `slots` lanes, its graph and weights.
fn open(seed: u64, slots: u64, settings: &Settings) -> (Graph, Vec<Tensor>, Engine) {
    open_sized(seed, [slots, 16], Steps::Plain, Recipe::default(), settings)
}

/// The graph stays plain. The engine's takes `steps`.
fn open_sized(
    seed: u64,
    [slots, ctx]: [u64; 2],
    steps: Steps,
    recipe: Recipe,
    settings: &Settings,
) -> (Graph, Vec<Tensor>, Engine) {
    let mut c = Config::toy(slots, ctx);
    let g = stepper::<Norm, Swiglu>(&c);
    let weights = weights(&g, &mut Noise(seed));
    c.stack.steps = steps;
    let e = open_engine(
        &stepper::<Norm, Swiglu>(&c),
        &weights,
        ctx as usize,
        &recipe,
        settings,
    );
    (g, weights, e)
}

/// One answer, then a stopped and an overlong one.
#[test]
fn engine_matches_interpreter() {
    for settings in runs() {
        let (g, weights, mut engine) = open(11, 1, &settings);
        let prompt = [3u32, 9, 4];
        let want = reference(&g, &weights, &prompt, 6);
        let request = |max_tokens, stop| Request {
            stop,
            ..req(&prompt, max_tokens)
        };
        let got = events(&mut engine, request(6, Vec::new()));
        assert_eq!(
            (ids(&got), got.last()),
            (want.clone(), Some(&Event::Done(Reason::Length)))
        );
        // A stop id ends the answer, left out.
        let got = events(&mut engine, request(6, vec![want[2]]));
        assert_eq!(
            (ids(&got).len(), got.last()),
            (2, Some(&Event::Done(Reason::Stop)))
        );
        // The context fills before a long answer ends.
        assert_eq!(
            events(&mut engine, request(100, Vec::new())).last(),
            Some(&Event::Done(Reason::Context))
        );
    }
}

/// Parking mid-request preserves and flushes profile samples across eviction.
#[test]
fn profile_survives_park() {
    let ask_req = || req(&[3, 9, 4], 4);
    let noop = || -> tessera_engine::Sink { Box::new(|_| true) };
    let fresh = || open(17, 1, &Settings::default()).2;
    let step_park = |mut b: Batch<'_>| {
        b.submit(ask_req(), noop());
        assert!(b.step().unwrap());
        b.park().unwrap()
    };
    let mut eng1 = fresh();
    let (asks, (send, got), (wake_tx, wake_rx)) = (Asks::default(), channel(), channel());
    eng1.profile_into(asks.clone(), Box::new(move |r| send.send(r).unwrap()));
    asks.on_empty(move || _ = wake_tx.send(()));
    let mut b1 = Batch::new(&mut eng1, Box::new(Fair));
    let (ask, (done_tx, done_rx)) = (asks.hold(), channel());
    let on_done: tessera_engine::Sink = Box::new(move |ev| {
        if matches!(ev, Event::Done(_)) {
            let _ = done_tx.send(());
        }
        true
    });
    b1.submit(ask_req(), on_done);
    assert!(b1.step().unwrap() && b1.busy() && got.try_recv().is_err());
    let parked = b1.park().unwrap();
    drop(eng1);
    assert!(got.try_recv().is_err());
    let mut eng2 = fresh();
    let mut b2 = Batch::resumed(&mut eng2, Box::new(Fair), parked);
    while b2.step().unwrap() {}
    done_rx.try_recv().unwrap();
    assert!(got.try_recv().is_err());
    drop(ask);
    wake_rx.try_recv().unwrap();
    assert!(!b2.step().unwrap());
    let ranks = got.try_recv().unwrap();
    let prof = ranks.profiles[0].as_ref().unwrap();
    assert_eq!((ranks.launches, prof.spent["engine: launch"].count), (4, 4));
    assert!(
        prof.spent
            .keys()
            .any(|k| k.contains('[') && k.contains('|'))
    );
    // Ask dropped while parked still flushes on resume.
    let (ask2, parked2) = (asks.hold(), step_park(b2));
    drop((eng2, ask2));
    assert!(got.try_recv().is_err());
    let mut eng3 = fresh();
    let mut b3 = Batch::resumed(&mut eng3, Box::new(Fair), parked2);
    assert!(b3.step().unwrap());
    assert_eq!(got.try_recv().unwrap().launches, 1);
    while b3.step().unwrap() {}
    // Dropping parked state without resuming flushes preserved samples.
    let (ask3, parked3) = (asks.hold(), step_park(b3));
    drop(eng3);
    assert!(got.try_recv().is_err());
    drop((parked3, ask3));
    assert_eq!(got.try_recv().unwrap().launches, 1);
    // Parking after ask already dropped flushes immediately.
    let (mut eng4, (tx4, rx4), asks4) = (fresh(), channel(), Asks::default());
    eng4.profile_into(asks4.clone(), Box::new(move |r| tx4.send(r).unwrap()));
    let mut b4 = Batch::new(&mut eng4, Box::new(Fair));
    let ask4 = asks4.hold();
    b4.submit(ask_req(), noop());
    assert!(b4.step().unwrap());
    drop(ask4);
    let _ = b4.park().unwrap();
    assert_eq!(rx4.try_recv().unwrap().launches, 1);
}

#[test]
fn rows_mix_slots() {
    // The interpreter keeps rows densely. Layouts and rules must agree.
    let recipes: Vec<_> = [kept::DENSE, kept::INTERLEAVED]
        .into_iter()
        .map(|kept| Recipe {
            kept,
            ..Recipe::default()
        })
        .chain(rules().iter().map(|r| Recipe {
            favor: Some(r.name.into()),
            ..Recipe::default()
        }))
        .collect();
    let runs = runs();
    let pairs = runs
        .iter()
        .enumerate()
        .flat_map(|s| recipes.iter().map(move |r| (s, r)));
    let mut seen = std::collections::BTreeSet::new();
    for ((at, settings), recipe) in pairs {
        let (g, weights, mut engine) =
            open_sized(13, [4, 16], Steps::Plain, recipe.clone(), settings);
        // Favors that leave the plan unchanged add nothing.
        if !seen.insert((at, recipe.kept.name(), engine.kernels())) {
            continue;
        }
        // Two prompts at once, decodes side by side, then alone.
        let launches = [
            vec![row(2, 5, 0), row(2, 7, 1), row(0, 9, 0)],
            vec![row(0, 4, 1), row(2, 3, 2)],
            vec![row(2, 6, 3)],
            vec![row(0, 8, 2), row(2, 1, 4)],
        ];
        let mut store = Store::default();
        for rows in launches {
            let want = step(&g, &weights, &mut store, &rows);
            assert_eq!(engine.step(&rows).unwrap(), want, "{rows:?} on {recipe:?}");
        }
        // Slots and positions past the graph's bounds are refused.
        assert!(engine.step(&[row(4, 1, 0)]).is_err());
        assert!(engine.step(&[row(0, 1, 16)]).is_err());
    }
}

/// Several answers through one batch, each against its own reference.
fn batched(seed: u64, slots: u64, budget: usize, cancel_after: Option<usize>, s: &Settings) {
    let (g, weights, mut engine) = open(seed, slots, s);
    let prompts: [&[u32]; 5] = [
        &[3, 9, 4],
        &[1, 2, 3, 4, 5, 6],
        &[7],
        &[8, 8],
        &[2, 4, 6, 8],
    ];
    let wants: Vec<Vec<u32>> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| reference(&g, &weights, p, 3 + i))
        .collect();
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    batch.budget(budget);
    let mut taken = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let (events, receiver) = channel();
        let mut sent = 0;
        batch.submit(
            req(prompt, 3 + i),
            Box::new(move |e| {
                sent += 1;
                events.send(e).is_ok() && cancel_after.is_none_or(|n| sent < n)
            }),
        );
        taken.push(receiver);
    }
    while batch.step().unwrap() {}
    for (i, receiver) in taken.into_iter().enumerate() {
        let got: Vec<Event> = receiver.try_iter().collect();
        let (want, end) = match cancel_after {
            None => (wants[i].clone(), Reason::Length),
            Some(n) => (wants[i][..n].to_vec(), Reason::Stop),
        };
        let done = Some(&Event::Done(end));
        assert_eq!((ids(&got), got.last()), (want, done), "answer {i}");
    }
}

#[test]
fn batch_matches_single() {
    for s in runs() {
        // More answers than slots, with whole prompts in one step.
        batched(17, 3, 64, None, &s);
        // Prompts in chunks of two rows, shared across answers.
        batched(19, 2, 2, None, &s);
        // Cancelled answers free their slots for the rest.
        batched(23, 2, 64, Some(2), &s);
    }
}

fn solo_wants(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings, ps: &[&[u32]]) -> Vec<Vec<u32>> {
    let mut solo = open_target(g, w, ctx, s);
    ps.iter()
        .map(|p| {
            asked(&mut Batch::new(&mut solo, Box::new(Fair)), &[p])
                .0
                .pop()
                .unwrap()
        })
        .collect()
}

/// Low-rank attention computes its keys at each launch.
#[test]
fn mla_matches_interpreter() {
    let graphs = [
        mla::stepper::<mla::Moe>(&mla::Config::deepseek_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
    ];
    let launches = [
        vec![row(1, 5, 0), row(1, 7, 1), row(0, 9, 0)],
        vec![row(0, 4, 1), row(1, 3, 2)],
        vec![row(1, 8, 3), row(0, 2, 2), row(0, 6, 3), row(0, 1, 4)],
    ];
    for settings in runs() {
        for g in &graphs {
            let w = weights(g, &mut Noise(3));
            let mut engine = open_target(g, &w, 16, &settings);
            let mut store = Store::default();
            for rows in &launches {
                assert_eq!(engine.step(rows).unwrap(), step(g, &w, &mut store, rows));
            }
        }
    }
}

/// Large `INDEX_KEEP` MLA uses `radix_top_k` and matches interpreter.
#[test]
fn mla_radix_index() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 128);
    cfg.index.as_mut().unwrap().keep = 64;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let w = weights(&g, &mut Noise(13));
    let prefill: Vec<Row> = (0..72u32).map(|p| row(0, (p * 7 + 3) % 64, p)).collect();
    let decode = [row(0, 11, 72)];
    for settings in runs() {
        let mut engine = open_target(&g, &w, 128, &settings);
        let mut store = Store::default();
        for rows in [&prefill[..], &decode[..]] {
            assert_eq!(engine.step(rows).unwrap(), step(&g, &w, &mut store, rows));
        }
    }
}

/// Three ids after each prompt, and the steps they took.
fn asked(batch: &mut Batch, prompts: &[&[u32]]) -> (Vec<Vec<u32>>, usize) {
    let mut taken = Vec::new();
    for prompt in prompts {
        let (events, receiver) = channel();
        batch.submit(req(prompt, 3), Box::new(move |e| events.send(e).is_ok()));
        taken.push(receiver);
    }
    let mut steps = 0;
    while batch.step().unwrap() {
        steps += 1;
    }
    let got = |r: &Receiver<Event>| ids(&r.try_iter().collect::<Vec<_>>());
    (taken.iter().map(got).collect(), steps)
}

#[test]
fn kept_rows_resume() {
    for s in runs() {
        let (g, weights, mut engine) = open(31, 2, &s);
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.reuse();
        batch.budget(1);
        let first = reference(&g, &weights, &[3, 9, 4], 3);
        let longer = [&[3, 9, 4], &first[..]].concat();
        // Each prompt, and the step count for its new rows.
        let cases: [(&[u32], usize); 3] = [(&[3, 9, 4], 5), (&longer, 3), (&[3, 9, 7, 1], 4)];
        for (prompt, steps) in cases {
            let want = reference(&g, &weights, prompt, 3);
            assert_eq!(asked(&mut batch, &[prompt]), (vec![want], steps));
        }
        // The engine tells the sink the rows it kept.
        let (events, taken) = channel();
        let request = req(&longer, 1);
        batch.submit(request, Box::new(move |e| events.send(e).is_ok()));
        batch.step().unwrap();
        assert_eq!(taken.try_iter().next(), Some(Event::Kept(2)));
        let totals = batch.totals().unwrap();
        assert_eq!((totals.hits, totals.misses), (3, 1));
        assert_eq!((totals.pool.size, totals.pool.active), (32, 16));
    }
}

#[test]
fn paged_slots_share() {
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    for s in runs() {
        let (g, weights, mut engine) = open_sized(37, [2, 64], Steps::Plain, recipe.clone(), &s);
        let mut batch = Batch::new(&mut engine, Box::new(Fair));
        batch.reuse();
        batch.budget(1);
        let base: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % 32).collect();
        let (a, b) = (
            [&base[..18], &[1, 2]].concat(),
            [&base[..17], &[5]].concat(),
        );
        let rounds: [(&[&[u32]], usize); 2] = [(&[&base], 22), (&[&a, &b], 3)];
        for (prompts, steps) in rounds {
            let want = prompts.iter().map(|p| reference(&g, &weights, p, 3));
            assert_eq!(asked(&mut batch, prompts), (want.collect(), steps));
        }
        let (g1, w1, mut e1) = open_sized(39, [1, 32], Steps::Plain, recipe.clone(), &s);
        let mut b1 = Batch::new(&mut e1, Box::new(Fair));
        b1.reuse();
        b1.budget(1);
        let (short, ext) = (&base[..10], [&base[..9], &[4, 7]].concat());
        for (p, steps) in [(short, 12), (&ext[..], 4)] {
            assert_eq!(
                asked(&mut b1, &[p]),
                (vec![reference(&g1, &w1, p, 3)], steps)
            );
        }
    }
}

/// Allows one fixed set, and keeps each accepted id.
struct Fixed(Allowed, Arc<Mutex<Vec<u32>>>);

impl Guide for Fixed {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(self.0.clone())
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.1.lock().map_err(|_| "poisoned")?.push(id);
        Ok(())
    }
}

#[test]
fn heads_agree() {
    let mut c = Config::toy(1, 16);
    c.stack.steps = Steps::Masked;
    let trimmed = tessera_graph::trim(&stepper::<Norm, Swiglu>(&c), 0).unwrap();
    assert_eq!(trimmed.entries[0].inputs[3].ty.shape.0[0], Picks.into());
    let set = [2u32, 11, 17, 30];
    for s in runs() {
        let (g, weights, mut engine) =
            open_sized(29, [1, 16], Steps::Masked, Recipe::default(), &s);
        let rows = [row(0, 3, 0), row(0, 9, 1)];
        let got = run_kept(&g, &weights, &mut Store::default(), 0, &feeds(&rows)).unwrap();
        let logits = got[1].floats().unwrap();
        let score = |id: &&u32| logits[32 + **id as usize];
        let best = *set
            .iter()
            .max_by(|a, b| score(a).total_cmp(&score(b)))
            .unwrap();
        // The sparse head, and the full head without the rest.
        let except = Allowed::Except((0..32).filter(|i| !set.contains(i)).collect());
        for allowed in [Allowed::Few(set.to_vec()), except] {
            assert_eq!(engine.last_guided(&rows, &[allowed]).unwrap(), [best]);
        }
        // The host makes single choices. Lists pick among their ids.
        let seen = Arc::default();
        let request = |allowed| Request {
            guide: Some(Box::new(Fixed(allowed, Arc::clone(&seen)))),
            ..req(&[3, 9], 3)
        };
        assert_eq!(ids(&events(&mut engine, request(Allowed::One(5)))), [5; 3]);
        let got = ids(&events(&mut engine, request(Allowed::Few(set.to_vec()))));
        assert!(got[0] == best && got.iter().all(|i| set.contains(i)));
        assert_eq!(seen.lock().unwrap().len(), 6);
    }
}

/// Fails on its first pick.
struct Broken;

impl Guide for Broken {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Err("broken".into())
    }
}

#[test]
fn failures_stay_local() {
    let (_, _, mut engine) = open(37, 2, &runs()[0]);
    let mut batch = Batch::new(&mut engine, Box::new(Fair));
    let mut taken = Vec::new();
    for guide in [Some(Box::new(Broken) as Box<dyn Guide>), None] {
        let (events, receiver) = channel();
        batch.submit(
            Request {
                guide,
                ..req(&[3, 9], 3)
            },
            Box::new(move |e| events.send(e).is_ok()),
        );
        taken.push(receiver);
    }
    while batch.step().unwrap() {}
    let ends: Vec<_> = taken.iter().map(|r| r.try_iter().last()).collect();
    let want = [Reason::Guide, Reason::Length].map(|r| Some(Event::Done(r)));
    assert_eq!(ends, want);
}

/// Pinned bf16 activations and bf16/fp8 KV match f32 logits.
#[test]
fn pinned_decoder_matches() {
    use tessera_testkit::cosine_f32;
    let prompt = [3u32, 11, 5, 2];
    let mk = |w, k| {
        Pins::all(w)
            .activations(BF16_FORM)
            .kept(k)
            .site(Site::Norm, F32_FORM)
            .site(Site::Logits, F32_FORM)
    };
    let configs = [
        (mk(BF16_FORM, BF16_FORM), Compute::Bf16, 0.999f32),
        (mk(F32_FORM, FP8_FORM), Compute::Exact, 0.98f32),
    ];
    for (pins, compute, min_cos) in configs {
        let recipe = Recipe {
            pins: pins.clone(),
            compute,
            ..Recipe::default()
        };
        for settings in runs() {
            let (g, weights, mut engine) =
                open_sized(41, [1, 16], Steps::Scored, recipe.clone(), &settings);
            let prefill: Vec<Row> = prompt
                .iter()
                .enumerate()
                .map(|(i, &t)| row(0, t, i as u32))
                .collect();
            let want = run_kept(&g, &weights, &mut Store::default(), 0, &feeds(&prefill)).unwrap();
            let vocab: Vec<u32> = (0..32).collect();
            let reads = (0..prompt.len() as u32)
                .map(|row| Read {
                    row,
                    ids: vocab.clone(),
                })
                .collect();
            let got = events(
                &mut engine,
                Request {
                    reads,
                    ..req(&prompt, 0)
                },
            );
            let Event::Scores(scores) = &got[0] else {
                panic!("{got:?}");
            };
            let flat: Vec<f32> = scores.iter().flatten().copied().collect();
            let cos = cosine_f32(&flat, want[1].floats().unwrap());
            assert!(
                cos > min_cos,
                "{} on {:?}: {cos}",
                pins.kept.name(),
                settings.backend
            );
            let decoded = ids(&events(&mut engine, req(&prompt, 4)));
            assert_eq!(decoded.len(), 4, "{decoded:?}");
            let want_ids = reference(&g, &weights, &prompt, 4);
            if pins.kept == BF16_FORM {
                assert_eq!(decoded, want_ids, "bf16 decode on {:?}", settings.backend);
            }
        }
    }
}

const PREEMPT_PROMPTS: [&[u32]; 4] = [
    &[3, 9, 4, 11, 2, 7, 5, 1, 8, 6],
    &[5, 2, 8, 1, 9, 3, 4, 6, 7, 10],
    &[12, 1, 6, 7, 10, 2, 3, 8, 5, 4],
    &[2, 14, 1, 5, 9, 4, 7, 3, 6, 8],
];

fn paged_mla(seed: u64, s: &Settings) -> (Graph, Vec<Tensor>, Vec<Vec<u32>>, Engine) {
    let mut cfg = mla::Config::glm53_small();
    cfg.stack.max_context = 32;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let w = weights(&g, &mut Noise(seed));
    let want = solo_wants(&g, &w, 32, s, &PREEMPT_PROMPTS);
    let recipe = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let shared = open_engine(&g, &w, 32, &recipe, s);
    (g, w, want, shared)
}

#[test]
fn shared_pool_preempts() {
    let (_, _, want, mut shared) = paged_mla(11, &Settings::default());
    let mut batch = Batch::new(&mut shared, Box::new(Fair));
    assert_eq!(asked(&mut batch, &PREEMPT_PROMPTS).0, want);
    assert_eq!(batch.totals().unwrap().pool.size, 32);
}

#[test]
fn prompt_logprobs_survives_preempt() {
    use tessera_engine_hooks::sample::top_logprobs;
    let s = Settings::default();
    let (g, w, want, mut shared) = paged_mla(17, &s);
    let mut ref_eng = open_engine(&g, &w, 32, &Recipe::default(), &s);
    let mut batch = Batch::new(&mut shared, Box::new(Fair));
    batch.reuse();
    batch.budget(4);
    let mut rxs = Vec::new();
    for (i, &p) in PREEMPT_PROMPTS.iter().enumerate() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut q = req(p, if i == 0 { 0 } else { 3 });
        q.prompt_logprobs = (i == 0 || i == 3).then_some(1);
        batch.submit(q, Box::new(move |e| tx.send(e).is_ok()));
        rxs.push((i, p, rx));
    }
    while batch.step().unwrap() {}
    for (i, p, rx) in rxs {
        let evs: Vec<_> = rx.try_iter().collect();
        assert_eq!(ids(&evs), if i == 0 { &[][..] } else { &want[i][..] });
        if i == 0 || i == 3 {
            let rows: Vec<_> = (0..p.len()).map(|j| row(0, p[j], j as u32)).collect();
            let picks: Vec<u32> = (0..p.len() as u32).collect();
            let (l, v) = ref_eng.logits_for(&rows, &picks).unwrap();
            let mut got = Vec::new();
            for e in evs {
                if let Event::PromptLogprobs(xs) = e {
                    got.extend(xs);
                }
            }
            assert_eq!(got.len(), p.len() - 1);
            for (j, g) in got.iter().enumerate() {
                let w = top_logprobs(&l[j * v..(j + 1) * v], p[j + 1], 1).0;
                assert!((g.logprob - w).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn model_honors_reads() {
    use tessera_graph::{EntryKind, Port, TensorType};

    struct Spy(Vec<u8>, Arc<Mutex<Vec<Reads>>>);
    impl Filed for Spy {
        fn bytes(&self) -> usize {
            self.0.len()
        }
        fn read(&self, into: &mut [u8], reads: Reads) -> std::io::Result<()> {
            self.1.lock().unwrap().push(reads);
            into.copy_from_slice(&self.0);
            Ok(())
        }
    }
    let m = tessera_trace::Model::new(Vec::new());
    let ty = TensorType::new(Shape(vec![DimExpr::Const(2); 3]), DType::F32);
    let p = [Port {
        role: Role::Tokens,
        ty: ty.clone(),
    }];
    let [x] = m.entry(EntryKind::Forward, p);
    let w = m.weight(&[], ty);
    let g = m.finish([(Role::Logits, &x.add(&w).cast(DType::F32))]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let bytes: Vec<u8> = (1..=8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let spy = Weight::Filed(F32_FORM, Arc::new(Spy(bytes, seen.clone())));
    let settings = Settings {
        reads: Reads::Direct,
        ..Default::default()
    };
    let mut model = Model::open(g, &Recipe::default(), &settings).unwrap();
    assert!(model.interpreted());
    model.load(&[spy]).unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![Reads::Direct]);
    let inp = Tensor::f32(vec![2, 2, 2], vec![0.0; 8]);
    let want = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let out = model.run(std::slice::from_ref(&inp)).unwrap();
    assert_eq!(
        (&out[0].shape, out[0].floats().unwrap()),
        (&vec![2, 2, 2], &want[..])
    );
    assert_eq!(model.run_refs(&[&inp]).unwrap()[0].floats().unwrap(), &want);
    assert!(!model.supports_overlap());
    model.launch_overlap(&[&inp]).unwrap();
    let ov = model.finish_overlap().unwrap().unwrap();
    assert_eq!(ov[0].floats().unwrap(), &want);
    assert!(model.finish_overlap().unwrap().is_none());
}

#[test]
fn codecs_registered() {
    for k in "ds41 glm53 hy4 inkling2 nemotron_parse qwen35".split_whitespace() {
        assert!(tessera_engine::codec::find(k).is_some(), "{k}");
    }
    for codec in tessera_engine::codec::CODECS.iter() {
        assert_eq!(codec.keys[0], codec.kind());
    }
    for kind in ["nemotron_transcribe", "qwen3_asr"] {
        assert!(tessera_engine::codec::audio::find(kind).is_some(), "{kind}");
    }
    for codec in tessera_engine::codec::audio::AUDIO_CODECS.iter() {
        assert_eq!(codec.keys[0], codec.kind());
    }
}

#[test]
fn host_tier_ratio() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.layers, cfg.dense_layers) = (8, 1);
    (cfg.stack.max_seqs, cfg.stack.max_context) = (4, 4096);
    cfg.index.as_mut().unwrap().every = 4;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let (kv_w, idx_w) = tessera_engine::kept_row_widths(&g);
    let want_kv = 8 * (cfg.latent + cfg.rope) as usize;
    let want_idx = (g.kept.len() - 8) * cfg.index.as_ref().unwrap().dim as usize;
    assert_eq!((kv_w, idx_w), (want_kv, want_idx));
    let _session = tessera_engine::check::start("sm_120").unwrap();
    let cuda = Settings {
        backend: Pick::Gpu(Backend::Cuda),
        ..Default::default()
    };
    let split = |g: &Graph, r: &mut Recipe, ram: u64| {
        tessera_engine::host_tier_split(&cuda, g, r, (32, 262_144, 262_144, Some(2048)), Some(ram));
    };
    let mut recipe = Recipe::default();
    tessera_engine::host_tier_split(&cuda, &g, &mut recipe, (4, 262_144, 262_144, None), None);
    let (kv_vram, cap) = recipe.index_rows.expect("host tier split set");
    assert_eq!(cap, 1_048_576);
    assert_eq!(kv_vram, (262_144 * (kv_w + idx_w) - cap * idx_w) / kv_w);
    assert!(kv_vram >= 131_072);
    let fp8 = tessera_engine::form::named("fp8").unwrap();
    let mut r_big = Recipe::default();
    r_big.pins = r_big.pins.kept(fp8);
    split(&g, &mut r_big, 500 << 30);
    let (kv_b, cap_b) = r_big.index_rows.expect("explicit ram split");
    assert_eq!(cap_b, (262_144 * (kv_w + idx_w) - 16_384 * kv_w) / idx_w);
    assert_eq!(kv_b, 16_384);
    let small_mb = (500_000 * kv_w).div_ceil(1 << 20) as u64;
    let mut r_small = Recipe::default();
    r_small.pins = r_small.pins.kept(fp8);
    split(&g, &mut r_small, small_mb << 20);
    let (kv_s, cap_s) = r_small.index_rows.expect("small ram split");
    assert!(cap_s < cap_b && cap_s >= 262_144 && kv_s > kv_b);
    let mut hcfg = tessera_models::hy4::Config::hy4_small_sparse();
    (hcfg.stack.max_seqs, hcfg.stack.max_context) = (4, 4096);
    let hg = tessera_models::hy4::stepper::<tessera_models::hy4::PlainLatent>(&hcfg);
    let mut r_hy4 = Recipe::default();
    split(&hg, &mut r_hy4, small_mb << 20);
    assert!(tessera_engine::graph_stateful(&hg) && r_hy4.index_rows.is_none());
}

#[test]
fn draft_knob_helpers() {
    let (mut a, mut b) = (Knobs::default(), Knobs::default());
    a.set("spec:suffix_max", 8).unwrap();
    b.set("spec:suffix_max", 8).unwrap();
    let pairs: Vec<(String, u64)> = tessera_engine::layer_knobs(&a, &b).into();
    assert_eq!(
        Knobs::try_from(pairs).unwrap().get("spec", "suffix_max"),
        Some(8)
    );
    let f = tessera_engine::parse_spec_defaults;
    let ok = f(&["spec:skip_min=8".into(), "spec:suffix_max=8".into()]).unwrap();
    assert_eq!(
        (ok.get("spec", "skip_min"), ok.get("spec", "suffix_max")),
        (Some(8), Some(8))
    );
    for bad in [
        "attn_res:warps=4",
        "spec:tree_budget=16",
        "spec:skip_min=8,chip=sm_120",
        "spec:skip_min=8,rows=1..4",
        "spec:no_such_knob=1",
    ] {
        assert!(f(&[bad.into()]).is_err(), "{bad}");
    }
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let s = Settings {
        backend: Pick::Cpu,
        ..Default::default()
    };
    let e = Engine::open(g.clone(), 16, &Recipe::default(), &s).unwrap();
    let wants = tessera_lower::Wants::role(&g, 0, Role::Tokens);
    let dp = tessera_engine::Probe::for_draft(DraftProbe {
        graph: &g,
        wants,
        slots: 1,
        context: 16,
        block: 4,
        cost: &e.probe().cost,
        name: e.device(),
    });
    let dec = dp.explain(&Recipe::default(), Launch::Decode(1)).unwrap();
    let pre = dp.explain(&Recipe::default(), Launch::Prefill(8)).unwrap();
    assert_eq!(
        (dec.report.label.as_str(), pre.report.label.as_str()),
        ("rows=4", "prefill rows=8")
    );
}

#[test]
fn cancel_prefill() {
    let r = Recipe {
        kept: &kept::PAGED16,
        kept_rows: Some(64),
        ..Recipe::default()
    };
    let (_, _, mut eng) = open_sized(19, [1, 64], Steps::Plain, r, &Settings::default());
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    batch.budget(4);
    let prompt: Vec<u32> = (1..=20).map(|i| i % 15 + 1).collect();
    let cs: [tessera_engine::Cancel; 2] = Default::default();
    for (c, tok) in [(&cs[0], &prompt[..]), (&cs[1], &[1, 2, 3, 4][..])] {
        let mut r = req(tok, 4);
        r.cancel = Some(c.clone());
        batch.submit(r, Box::new(|_| panic!("cancelled")));
    }
    assert!(batch.step().unwrap() && batch.busy());
    cs.iter().for_each(tessera_engine::Cancel::set);
    assert!(!batch.step().unwrap() && !batch.busy());
    assert_eq!(ids(&answer(&mut batch, req(&prompt[..8], 2))).len(), 2);
}

#[test]
fn over_budget_recovers() {
    let peer = tessera_engine::Error::Run(tessera_run::Error::OverBudget {
        planned: 0,
        budget: 0,
    });
    let peer_msg = tessera_engine::over_budget_msg(&peer).unwrap();
    assert!(peer_msg.contains("peer") && !peer_msg.contains("0 bytes"));
    let open = |s: &Settings| open_sized(19, [2, 64], Steps::Plain, Recipe::default(), s).2;
    let measure = |prompt: &[u32], chunk: Option<usize>| {
        let mut eng = open(&Settings::default());
        let mut b = Batch::new(&mut eng, Box::new(Fair));
        if let Some(c) = chunk {
            b.budget(c);
        }
        b.submit(req(prompt, 1), Box::new(|_| true));
        while b.step().unwrap() {}
        eng.bytes()
    };
    let short = [1u32, 2, 3];
    let mut long = short.to_vec();
    long.extend((4..=48).map(|i| (i % 15 + 1) as u32));
    let (small_b, big_b) = (measure(&short, None), measure(&long, Some(8)));
    assert!(big_b > small_b, "{big_b} <= {small_b}");
    let cfg = Settings {
        memory: tessera_engine::Memory::Bytes(small_b),
        ..Settings::default()
    };
    let mut eng = open(&cfg);
    let mut batch = Batch::new(&mut eng, Box::new(Fair));
    batch.reuse();
    batch.budget(8);
    let collect = |b: &mut Batch<'_>, prompt: &[u32]| answer(b, req(prompt, 2));
    // Seed cached prefix, reject multi-chunk over-budget prompt, confirm prefix kept.
    let first = collect(&mut batch, &short);
    assert_eq!(ids(&first).len(), 2);
    let errs = collect(&mut batch, &long);
    assert!(
        matches!(
            errs.as_slice(),
            [Event::Error {
                message: m,
                retryable: false,
            }] if m.contains(&small_b.to_string())
        ),
        "{errs:?}"
    );
    let second = collect(&mut batch, &short);
    assert_eq!(ids(&second), ids(&first));
    assert!(
        second
            .iter()
            .any(|e| matches!(e, Event::Kept(k) if *k >= 2))
    );
    // Runtime contention fails the heavier request while survivor matches greedy.
    let mid: Vec<u32> = (1..=16).map(|i| i % 15 + 1).collect();
    let mid_b = measure(&mid, None);
    let mut eng2 = open(&Settings {
        memory: tessera_engine::Memory::Bytes(mid_b),
        ..Settings::default()
    });
    let mut b2 = Batch::new(&mut eng2, Box::new(Fair));
    let ((ts, rs), (tm, rm)) = (channel(), channel());
    b2.submit(req(&short, 2), Box::new(move |e| ts.send(e).is_ok()));
    b2.submit(req(&mid, 2), Box::new(move |e| tm.send(e).is_ok()));
    while b2.step().unwrap() {}
    assert_eq!(ids(&rs.try_iter().collect::<Vec<_>>()), ids(&first));
    let m_evs: Vec<Event> = rm.try_iter().collect();
    assert!(
        matches!(
            m_evs.as_slice(),
            [Event::Error {
                retryable: true,
                ..
            }]
        ),
        "{m_evs:?}"
    );
}

#[test]
fn lazy_open_bounds() {
    use tessera_engine::progress::Progress;
    use tessera_graph::{Dim, DimName::*, EntryKind, Port, TensorType};
    use tessera_trace::{Linear, PathSeg, Weights};
    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, 4096), Dim::fixed(Hidden, 256)]);
    let w = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("w".into())],
        &[Hidden.into(), Hidden.into()],
    );
    let ty = TensorType::new(
        tessera_graph::Shape(vec![Rows.into(), Hidden.into()]),
        DType::F32,
    );
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty,
        }],
    );
    let y = x.matmul(&w).act(tessera_trace::Act::Gelu);
    let g = m.finish([(Role::Logits, &y)]);
    let ws = vec![Weight::Floats(Tensor::zeros(vec![256, 256], DType::F32))];
    let (s, r, p) = (Settings::default(), Recipe::default(), Progress::default());
    let eager = {
        let guard = tessera_engine::sizer::sizing();
        let _m = Model::open_loaded(g.clone(), &r, &s, &ws, &p).unwrap();
        guard.sized().scratch
    };
    let guard = tessera_engine::sizer::sizing();
    let mut lazy = Model::open_loaded_lazy(g, &r, &s, &ws, &p).unwrap();
    let before = guard.sized().scratch;
    lazy.plan_for(&[Tensor::zeros(vec![64, 256], DType::F32)])
        .unwrap();
    let planned = guard.sized().scratch;
    assert!(
        before < planned && planned < eager,
        "{before} {planned} {eager}"
    );
}

#[test]
fn noaux_side_lane() {
    let dev = Device::guess(&Settings::default()).on(Platform::preset("cuda", "sm_121").unwrap());
    let g = bailing::stepper::<bailing::Moe>(&bailing::Config::small());
    let plan = lower(&g, 0, &[(D::Rows, 1), (D::Seqs, 1), (D::Context, 16)], &dev).unwrap();
    let st = &plan.steps;
    let is_rt = |s: &Step| s.kernel.name() == "cuda_noaux_group_route";
    let (rt, w) = st.iter().enumerate().find(|(_, s)| is_rt(s)).unwrap();
    let pr = (0..rt).rfind(|&i| st[i].write == w.reads[0]).unwrap();
    let mut outs = vec![(w.write.buffer, w.write.offset)];
    outs.extend(w.also.iter().map(|s| (s.buffer, s.offset)));
    let hit = |s: &Step| s.reads.iter().any(|r| outs.contains(&(r.buffer, r.offset)));
    let join = rt + 1 + st[rt + 1..].iter().position(hit).unwrap();
    assert!(w.kernel.side_route() && (st[pr].lane, w.lane) == (3, 3));
    assert!(st[rt + 1..join].iter().any(|s| s.lane == 0));
    let (r, h, e, k) = (D::Rows, D::Hidden, D::Experts, D::TopK);
    let (g0, g1, g2) = (D::named("G"), D::named("GS"), D::named("KG"));
    let fx = [(h, 64), (e, 8), (k, 2), (g0, 4), (g1, 2), (g2, 2)].map(|(d, n)| Dim::fixed(d, n));
    let m = Tm::new([&[Dim::bounded(r, 128)][..], &fx].concat());
    let pt = |s| Port {
        role: Role::Tokens,
        ty: TensorType::new(s, DType::F32),
    };
    let ps = [[r, h], [e, h], [e, h], [h, k], [h, k]].map(pt);
    let [x, w1, w2, wa, wb] = m.entry(EntryKind::Step, ps);
    let route = |sc: tessera_trace::Tensor| {
        let grp = sc.reshape(vec![r.into(), g0.into(), g1.into()]);
        let scg = grp.take(&grp.top_k(2u64)).mean(2).scale(2.0);
        let kept = scg.take(&scg.top_k(g2)).scale(-1.0);
        let gap = scg.add(&kept.take(&kept.top_k(1u64)).expand(1, g0));
        let dr = gap.scale(1.267_650_6e30).max(-1.0).min(0.0).scale(1e30);
        let r2 = dr.reshape(vec![r.into(), g0.into(), 1u64.into()]);
        let r2 = r2.expand(2, g1).reshape(vec![r.into(), e.into()]);
        sc.take(&sc.add(&r2).top_k(k)).unit_sum().scale(2.5)
    };
    let [oa, ob] = [(w1, wa), (w2, wb)].map(|(wr, wo)| route(x.matmul_rows(&wr)).matmul_rows(&wo));
    let g2 = m.finish([(Role::Logits, &oa), (Role::Logits, &ob)]);
    let st2 = &lower(&g2, 0, &[(r, 1)], &dev).unwrap().steps;
    let rts = st2.iter().filter(|s| is_rt(s) && s.kernel.side_route());
    assert!(rts.count() == 2 && st2.iter().map(|s| s.lane).eq([3, 3, 0, 0, 0, 0]));
}
