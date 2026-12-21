//! DFlash speculative decoding and tapped step tests.

mod common;
mod dflash_batch;

use common::{
    asks, collect_ids, dflash2_cfg, gen_ids, host_settings, ids_of, kept_count, loopback_links,
    open_drafter, open_engine, open_tp_dflash, req, run_all, run_each, sink, spec_events,
    target_spec,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tessera_engine::Engine;
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::{Event, Reason, Recipe, Request, ThinkLimit};
use tessera_engine_hooks::open_rank;
use tessera_graph::DimName::{Context, Embedding, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Parts, PathSeg, Role};
use tessera_interp::{Tensor, run_ranks};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Cluster, Device, Pins, Settings, Wants, Weight};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchDFlash, Drafter, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

struct Counting(Sockets, Arc<AtomicUsize>);

impl Transport for Counting {
    fn rank(&self) -> u32 {
        self.0.rank()
    }

    fn ranks(&self) -> u32 {
        self.0.ranks()
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.exchange(mine)
    }
}

/// Untied toy target and DFlash graphs with `seqs` slots.
fn toy_pair(seqs: u64, ctx: u64, window: Option<u64>) -> (Graph, Graph) {
    let mut cfg = Config::toy(seqs, ctx);
    cfg.tied = false;
    cfg.stack.taps = vec![1, 2];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    d_cfg.sliding_window = window;
    (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

/// Target and drafter graphs with weight seeds.
#[derive(Clone)]
struct Toy {
    graphs: (Graph, Graph),
    seeds: (u64, u64),
    ctx: usize,
    s: Settings,
}

impl Toy {
    fn new(graphs: (Graph, Graph), ctx: usize, seeds: (u64, u64)) -> Self {
        let s = host_settings();
        Toy {
            graphs,
            seeds,
            ctx,
            s,
        }
    }

    fn engine(&self, recipe: &Recipe) -> Engine {
        let tw = weights(&self.graphs.0, &mut Noise(self.seeds.0));
        open_engine(&self.graphs.0, &tw, self.ctx, recipe, &self.s)
    }

    fn target(&self) -> Engine {
        self.engine(&Recipe::default())
    }

    fn drafter(&self) -> Drafter {
        let dw = weights(&self.graphs.1, &mut Noise(self.seeds.1));
        open_drafter(&self.graphs.1, &dw, self.ctx, 4, 0, &self.s)
    }

    /// One rank of a 2-rank TP pair on `links`.
    fn tp<C: Transport + 'static>(&self, links: (Box<dyn Transport>, C)) -> (Engine, Drafter) {
        let (g, (ts, ds)) = (&self.graphs, self.seeds);
        open_tp_dflash((&g.0, ts), (&g.1, ds), self.ctx, false, &self.s, links)
    }

    /// Answers from one solo `Speculate` with prefill chunk 3.
    fn solo(&self, prompts: &[(&[u32], usize)]) -> Vec<Vec<u32>> {
        let (mut te, mut dr) = (self.target(), self.drafter());
        let mut solo = Speculate::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(3);
        let mut one = |p, max| collect_ids(&spec_events(|e| solo.generate(req(p, max), e)).0);
        prompts.iter().map(|&(p, max)| one(p, max)).collect()
    }

    /// Runs `f` on a new batch. Gives the drafter back.
    fn with_batch<R>(
        &self,
        mut te: Engine,
        chunk: Option<usize>,
        f: impl FnOnce(&mut BatchDFlash<'_>) -> R,
    ) -> (R, Drafter) {
        let mut dr = self.drafter();
        let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
        if let Some(c) = chunk {
            batch = batch.with_prefill_chunk(c);
        }
        (f(&mut batch), dr)
    }

    /// Runs `reqs` on a new `BatchDFlash` over `te`.
    fn run(&self, te: Engine, chunk: Option<usize>, reqs: Vec<Request>) -> Vec<Vec<u32>> {
        self.with_batch(te, chunk, |b| ids_of(&run_all(b, reqs))).0
    }
}

#[test]
fn tp_early_stop() {
    let toy = Toy::new(toy_pair(1, 24, None), 24, (61, 67));
    let [[s0, s1], [c0, c1]] = loopback_links();
    let exchanges = Arc::new(AtomicUsize::new(0));
    let toy_f = toy.clone();
    let follower = std::thread::spawn(move || {
        let (mut te, mut dr) = toy_f.tp((Box::new(s1), c1));
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let links = (Box::new(s0) as _, Counting(c0, exchanges.clone()));
    let (mut target, mut drafter) = toy.tp(links);
    let mut spec = Speculate::new(&mut target, &mut drafter).unwrap();
    // Normal multi-step request uses only request-start and end sync.
    let (full, stats) = spec_events(|e| spec.generate(req(&[2, 6, 1], 7), e));
    assert!(stats.steps >= 2);
    assert_eq!(exchanges.load(Ordering::Relaxed), 2);
    // Early emit stop avoids hangs and allows later requests.
    let mut cut = Vec::new();
    let cut_stats = spec
        .generate(req(&[2, 6, 1], 7), &mut |e| {
            cut.push(e);
            collect_ids(&cut).len() < 2
        })
        .unwrap();
    assert_eq!(cut_stats.emitted, 2);
    assert_eq!(collect_ids(&cut), collect_ids(&full)[..2]);
    assert_eq!(cut.last(), Some(&Event::Done(Reason::Stop)));
    let (after, _) = spec_events(|e| spec.generate(req(&[4, 1, 5], 5), e));
    assert_eq!(collect_ids(&after).len(), 5);
    target.dismiss().unwrap();
    follower.join().unwrap();
}

fn toy_feeds(tap_w: usize) -> Vec<Tensor> {
    vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![5; 4]),
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ]
}

#[test]
fn bf16_store_tp2() {
    let spec = target_spec(1024, 16, 2, false);
    let g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    let sh = tessera_models::dflash_shard::shard(&g, &Parts::even(2), &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let tap_w = g.dims.iter().find(|d| d.name == Embedding).unwrap();
    let tap_w = tap_w.size.max() as usize;
    let mk_w = |g: &Graph, pos: usize, neg: usize| {
        let mut w = weights(g, &mut Noise(83));
        let at = g
            .weights
            .iter()
            .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == "head"))
            .unwrap();
        let cols = w[at].shape[1];
        let mut d = vec![0.0f32; w[at].shape[0] * cols];
        d[pos * cols..(pos + 1) * cols].fill(100.0);
        d[neg * cols..(neg + 1) * cols].fill(-100.0);
        w[at] = Tensor::f32(w[at].shape.clone(), d);
        w
    };
    for (pos, neg) in [(333usize, 335usize), (777, 779)] {
        let want = run_ranks(&sh, &mk_w(&g, pos, neg), 0, &toy_feeds(tap_w), 2).unwrap()[0]
            .indices()
            .unwrap()
            .to_vec();
        let run_one = move |g: Graph, sh: Graph, rank: u32, sums: Sockets| {
            let s = host_settings();
            let dev = Device::guess(&s)
                .pinned(Pins::default().activations(BF16_FORM))
                .zoned(Cluster::two("a", "b"))
                .ranked(vec![0, 1])
                .uneven(Parts::even(2).0)
                .as_rank(rank);
            let dims = [
                (Seqs, 1),
                (Rows, 2),
                (Context, 6),
                (Segments, 1),
                (Picks, 1),
            ];
            let plan = Cache::default()
                .wanting(&sh, 0, Wants::role(&sh, 0, Role::Tokens), &dims, &[], &dev)
                .unwrap()
                .0
                .clone();
            let mut r = open_rank(plan, &s, sums, None).unwrap();
            for (i, t) in mk_w(&g, pos, neg).iter().enumerate() {
                r.load_weight(i as u32, &Weight::Floats(t.clone())).unwrap();
            }
            let f = toy_feeds(tap_w);
            let v: Vec<_> = f.iter().map(Tensor::view).collect();
            r.run(&v).unwrap()[0].indices().unwrap().to_vec()
        };
        let [[s0, s1], _] = loopback_links();
        let (g1, sh1) = (g.clone(), sh.clone());
        let h1 = std::thread::spawn(move || run_one(g1, sh1, 1, s1));
        let got0 = run_one(g.clone(), sh.clone(), 0, s0);
        assert_eq!(got0, h1.join().unwrap());
        assert_eq!(got0, want);
        assert!(got0.iter().all(|&id| id == pos || id == neg));
    }
}

#[test]
fn noncausal_window_bounds() {
    use tessera_engine_hooks::TapsIn;
    use tessera_speculate_draft::TapJob;

    let spec = target_spec(16, 16, 2, false);
    let mut g_cfg = dflash::Config::toy(&spec, 16, 0, 2, 65_536);
    (g_cfg.sliding_window, g_cfg.sample_from_anchor) = (Some(2048), true);
    let g65k = dflash::stepper::<Norm>(&g_cfg);
    assert!(tessera_lower::sliding_ring(&g65k, 0).is_some());
    assert!(
        tessera_models::dflash_shard::shard(&g65k, &Parts::even(2), &|_, _, _, _| true).is_ok()
    );

    let mut cfg = dflash::Config::toy(&spec, 16, 0, 2, 2080);
    (cfg.sliding_window, cfg.sample_from_anchor) = (Some(2048), true);
    let g = dflash::stepper::<Norm>(&cfg);
    let w = weights(&g, &mut Noise(101));
    let s = host_settings();
    let tw = g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let wants = Wants::role(&g, 0, Role::Logits);
    let make_taps = |n: usize, seed: f32| -> Vec<f32> {
        (0..n * tw)
            .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.5)
            .collect()
    };
    let mut dr = open_drafter(&g, &w, 2080, 16, 0, &s);
    let mut check_vis = |start: usize, key: usize, want_rows: [bool; 16]| {
        let base = make_taps(start, 0.2);
        let mut pert = base.clone();
        for x in &mut pert[key * tw..(key + 1) * tw] {
            *x += 50.0;
        }
        let o0 = dr
            .run_taps(0, 3, start, 0, TapsIn::Host(&base), wants)
            .unwrap();
        let l0 = dr.read_draft_logits(&o0).unwrap().unwrap().1;
        let o1 = dr
            .run_taps(1, 3, start, 0, TapsIn::Host(&pert), wants)
            .unwrap();
        let l1 = dr.read_draft_logits(&o1).unwrap().unwrap().1;
        let got: [bool; 16] = std::array::from_fn(|r| {
            l0[r * 16..(r + 1) * 16]
                .iter()
                .zip(&l1[r * 16..(r + 1) * 16])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        });
        assert_eq!(got, want_rows, "start={start} key={key}");
    };
    let mut r0_only = [false; 16];
    r0_only[0] = true;
    let mut r0_14 = [true; 16];
    r0_14[15] = false;
    check_vis(2047, 0, r0_only);
    check_vis(2047, 14, r0_14);
    check_vis(2047, 15, [true; 16]);
    check_vis(2048, 0, [false; 16]);
    check_vis(2048, 1, r0_only);
    check_vis(2048, 15, r0_14);
    check_vis(2048, 16, [true; 16]);
    check_vis(4, 0, [true; 16]);

    // Interleaved batch starts and partial-tail follow-up match solo.
    let (t0, t1) = (make_taps(2047, 0.5), make_taps(5, 1.1));
    let (f0, f1) = (make_taps(3, 1.7), make_taps(3, 2.3));
    let mut solo = open_drafter(&g, &w, 2080, 16, 0, &s);
    let s0 = solo
        .run_taps(0, 3, 2047, 0, TapsIn::Host(&t0), wants)
        .unwrap();
    let s0_toks = solo.read_draft_logits(&s0).unwrap().unwrap().1;
    let s0b = solo
        .run_taps(0, 5, 2050, 2047, TapsIn::Host(&f0), wants)
        .unwrap();
    let s0b_toks = solo.read_draft_logits(&s0b).unwrap().unwrap().1;
    let s1 = solo.run_taps(1, 4, 5, 0, TapsIn::Host(&t1), wants).unwrap();
    let s1_toks = solo.read_draft_logits(&s1).unwrap().unwrap().1;
    let s1b = solo.run_taps(1, 6, 8, 5, TapsIn::Host(&f1), wants).unwrap();
    let s1b_toks = solo.read_draft_logits(&s1b).unwrap().unwrap().1;

    let mut batch = open_drafter(&g, &w, 2080, 16, 0, &s);
    let jobs1 = [
        TapJob {
            slot: 0,
            anchor: 3,
            start: 2047,
            ctx_pos: 0,
            taps: TapsIn::Host(&t0),
            gumbel: None,
        },
        TapJob {
            slot: 1,
            anchor: 4,
            start: 5,
            ctx_pos: 0,
            taps: TapsIn::Host(&t1),
            gumbel: None,
        },
    ];
    let bw = batch.draft_wants();
    let b1 = batch.run_taps_batch(&jobs1, bw).unwrap();
    let b1_out = batch.read_draft_coupled(&b1, &[None, None]).unwrap();
    let jobs2 = [
        TapJob {
            slot: 0,
            anchor: 5,
            start: 2050,
            ctx_pos: 2047,
            taps: TapsIn::Host(&f0),
            gumbel: None,
        },
        TapJob {
            slot: 1,
            anchor: 6,
            start: 8,
            ctx_pos: 5,
            taps: TapsIn::Host(&f1),
            gumbel: None,
        },
    ];
    let b2 = batch.run_taps_batch(&jobs2, bw).unwrap();
    let b2_out = batch.read_draft_coupled(&b2, &[None, None]).unwrap();
    let argmax = |logits: &[f32]| -> Vec<u32> {
        logits
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32
            })
            .collect()
    };
    assert_eq!(b1_out[0].0, argmax(&s0_toks));
    assert_eq!(b1_out[1].0, argmax(&s1_toks));
    assert_eq!(b2_out[0].0, argmax(&s0b_toks));
    assert_eq!(b2_out[1].0, argmax(&s1b_toks));
}

#[test]
fn window_trim_threshold() {
    let mut t_cfg = Config::toy(2, 64);
    (t_cfg.tied, t_cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, 2, 20);
    d_cfg.sliding_window = Some(6);
    let (tg, dg) = (
        stepper::<Norm, Swiglu>(&t_cfg),
        dflash::stepper::<Norm>(&d_cfg),
    );
    let (tw, dw) = (weights(&tg, &mut Noise(107)), weights(&dg, &mut Noise(109)));
    let s = host_settings();

    let p_over: Vec<u32> = (0..26).map(|i| (i * 3 + 1) % 16).collect();
    let p_cross: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % 16).collect();
    let want_over = gen_ids(
        &mut open_engine(&tg, &tw, 64, &Recipe::default(), &s),
        req(&p_over, 8),
    );
    let want_cross = gen_ids(
        &mut open_engine(&tg, &tw, 64, &Recipe::default(), &s),
        req(&p_cross, 18),
    );
    // Solo handles prompts past draft_ctx and generation crossing draft_ctx.
    let over = (&p_over, 8, &want_over, None);
    let cross = (&p_cross, 18, &want_cross, None);
    for (p, max, want, chunk) in [over, cross, (&p_cross, 18, &want_cross, Some(5))] {
        let mut te = open_engine(&tg, &tw, 64, &Recipe::default(), &s);
        let mut dr = open_drafter(&dg, &dw, 20, 4, 0, &s);
        let (ev, st) = spec_events(|e| {
            let solo = Speculate::new(&mut te, &mut dr).unwrap();
            match chunk {
                Some(rows) => solo.with_prefill_chunk(rows),
                None => solo,
            }
            .generate(req(p, max), e)
        });
        assert!(st.dflash_steps > 0);
        assert_eq!(&collect_ids(&ev), want);
    }
    let mut te = open_engine(&tg, &tw, 64, &Recipe::default(), &s);
    let mut dr = open_drafter(&dg, &dw, 20, 4, 0, &s);
    let mut batch = BatchDFlash::new(&mut te, &mut dr)
        .unwrap()
        .with_prefill_chunk(5);
    let got = ids_of(&run_all(&mut batch, asks(&[(&p_over, 8), (&p_cross, 18)])));
    assert_eq!(got, vec![want_over, want_cross]);
}
