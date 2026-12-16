//! Helpers for tests that open engines on small graphs.

use crate::comm::{Sockets, Transport};
use crate::{Batch, Engine, Event, Fair, Place, PleConfig, Recipe, Request, Row};
use std::time::Duration;
use tessera_graph::{Graph, Parts};
use tessera_interp::Tensor;
use tessera_lower::{Cluster, Pick, Settings, Weight};
use tessera_testkit::{Noise, tcp_pair, tcp_timeouts, weights};

pub fn row(slot: u32, token: u32, position: u32) -> Row {
    Row {
        slot,
        token,
        position,
    }
}

pub fn step_feeds(rows: &[Row]) -> Vec<Tensor> {
    let col = |of: fn(&Row) -> u32| Tensor::u32(vec![rows.len()], rows.iter().map(of).collect());
    vec![col(|r| r.token), col(|r| r.position), col(|r| r.slot)]
}

pub fn host_settings() -> Settings {
    Settings {
        backend: Pick::Host,
        ..Settings::default()
    }
}

pub fn req(tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        ..Request::default()
    }
}

pub fn collect_ids(events: &[Event]) -> Vec<u32> {
    let mut out = Vec::new();
    for e in events {
        if let Event::Token(id) = e {
            out.push(*id);
        }
    }
    out
}

pub fn gen_events(engine: &mut Engine, request: Request) -> Vec<Event> {
    let mut out = Vec::new();
    engine.generate(request, &mut |e| out.push(e)).unwrap();
    out
}

pub fn gen_ids(engine: &mut Engine, request: Request) -> Vec<u32> {
    collect_ids(&gen_events(engine, request))
}

pub fn float_weights(g: &Graph, seed: u64) -> Vec<Weight> {
    weights(g, &mut Noise(seed))
        .into_iter()
        .map(Weight::Floats)
        .collect()
}

pub fn zero_last(w: &mut [Tensor]) {
    let last = w.last_mut().unwrap();
    *last = Tensor::f32(last.shape.clone(), vec![0.0; last.len()]);
}

pub fn open_engine(g: &Graph, w: &[Tensor], ctx: usize, recipe: &Recipe, s: &Settings) -> Engine {
    let mut engine = Engine::open(g.clone(), ctx, recipe, s).unwrap();
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    engine.load(&stored).unwrap();
    engine
}

pub fn open_target(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> Engine {
    open_engine(g, w, ctx, &Recipe::default(), s)
}

pub fn two_place(moe_tp: bool) -> Place {
    Place::new(Cluster::two("a", "b"), Parts::even(2)).with_moe_tp(moe_tp)
}

pub fn loopback_links() -> [[Sockets; 2]; 2] {
    let wait = Duration::from_secs(20);
    std::array::from_fn(|_| {
        let (a, b) = tcp_pair().unwrap();
        tcp_timeouts(&a, wait).unwrap();
        tcp_timeouts(&b, wait).unwrap();
        [
            Sockets::over(0, vec![None, Some(a)]).unwrap(),
            Sockets::over(1, vec![Some(b), None]).unwrap(),
        ]
    })
}

pub fn open_ranked_target<C: Transport + 'static>(
    g: Graph,
    ctx: usize,
    settings: &Settings,
    place: Place,
    (sums, control): (Box<dyn Transport>, C),
    w: &[Weight],
) -> Engine {
    let mut engine = Engine::open_ranked(
        g,
        ctx,
        (&Recipe::default(), settings),
        place,
        sums,
        Box::new(control),
    )
    .unwrap();
    engine.load(w).unwrap();
    engine
}

/// Builds a toy decoder stepper graph and deterministic float weights.
pub fn toy_decoder(seqs: u64, ctx: u64, seed: u64) -> (Graph, Vec<Tensor>) {
    let graph = tessera_models::decoder::stepper::<
        tessera_trace::Norm,
        tessera_models::shared::Swiglu,
    >(&tessera_models::decoder::Config::toy(seqs, ctx));
    let w = weights(&graph, &mut Noise(seed));
    (graph, w)
}

/// Runs one request with prefix reuse.
pub fn run_reuse(
    engine: &mut Engine,
    prompt: &[u32],
    max_tokens: usize,
) -> (Vec<u32>, Option<usize>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.submit(
        req(prompt, max_tokens),
        Box::new(move |ev| {
            let _ = tx.send(ev);
            true
        }),
    );
    while batch.step().unwrap() {}
    drop(batch);
    let (mut toks, mut kept) = (Vec::new(), None);
    for ev in rx {
        match ev {
            Event::Token(id) => toks.push(id),
            Event::Kept(n) if kept.is_none() => kept = Some(n),
            _ => {}
        }
    }
    (toks, kept)
}

/// Submits `tokens` to `batch` and collects all events.
pub fn batch_events(batch: &mut Batch, tokens: &[u32], max_tokens: usize) -> Vec<Event> {
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(
        req(tokens, max_tokens),
        Box::new(move |e| tx.send(e).is_ok()),
    );
    while batch.step().unwrap() {}
    rx.try_iter().collect()
}

/// First kept prefix count reported in `events`.
pub fn kept_k(events: &[Event]) -> Option<usize> {
    events.iter().find_map(|e| match *e {
        Event::Kept(k) => Some(k),
        _ => None,
    })
}

/// Greedy argmax id per row of `[rows, vocab]` logits.
pub fn argmax_rows(logits: &[f32], vocab: usize) -> Vec<u32> {
    logits
        .chunks_exact(vocab)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        })
        .collect()
}

pub use tessera_engine_hooks::ple::engram_tables;

/// A small single-table PLE file and its config.
pub fn ple_table() -> (std::path::PathBuf, PleConfig) {
    let dir = tessera_testkit::scratch(&format!("{}-ple-test", std::process::id()));
    tessera_engine_hooks::ple::ple_table_in(&dir)
}

/// Control tag for host-tier KV page moves.
pub const KV_MOVES_TAG: u32 = crate::ranks::KV_MOVES;

/// Replaces `engine`'s runner using `wrap`.
pub fn wrap_runner(
    engine: &mut Engine,
    wrap: impl FnOnce(Box<dyn tessera_run::Run>) -> Box<dyn tessera_run::Run>,
) {
    let stub = tessera_run::open(engine.runner.plan().clone(), &host_settings()).unwrap();
    let inner = std::mem::replace(&mut engine.runner, stub);
    engine.runner = wrap(inner);
}

/// Grows paged slots on `engine` using the batch broadcast path.
pub fn grow_kept(
    engine: &mut Engine,
    kept: &mut crate::kept::Kept,
    rows: &[Row],
) -> Result<(), crate::Error> {
    engine.grow_kept(kept, rows)
}

/// Encodes a `KV_MOVES` control frame.
pub fn encode_kv_moves(kind: tessera_kv::Move, pairs: &[(u32, u32)]) -> Vec<u8> {
    crate::kv_pool::encode_kv_moves(kind, pairs)
}

/// Decodes a `KV_MOVES` payload past its tag.
pub fn decode_kv_moves(bytes: &[u8]) -> Option<(tessera_kv::Move, Vec<(u32, u32)>)> {
    crate::kv_pool::decode_kv_moves(bytes)
}

/// Whether `engine` has no queued COW page copies.
pub fn copies_empty(engine: &Engine) -> bool {
    engine.pending_copies.is_empty()
}
