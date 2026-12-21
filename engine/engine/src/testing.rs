//! Helpers for tests that open engines on small graphs.

use crate::comm::{Sockets, Transport};
use crate::{
    Batch, Engine, Event, Fair, Place, PleConfig, Recipe, Request, Row, VisualPrompt, VisualSpan,
};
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

pub fn push_rows(out: &mut Vec<Row>, slot: u32, seq: &[u32], range: std::ops::Range<usize>) {
    for (t, &token) in seq[range.clone()].iter().enumerate() {
        out.push(row(slot, token, (range.start + t) as u32));
    }
}

pub fn check_chunked(engine: &mut Engine, [seq0, seq1]: [&[u32]; 2], logits: &[f32], vocab: usize) {
    let ctx = seq0.len();
    let want = argmax_rows(logits, vocab);
    let mut chunk1 = Vec::new();
    push_rows(&mut chunk1, 0, seq0, 0..5);
    push_rows(&mut chunk1, 1, seq1, 0..3);
    let want1 = [&want[..5], &want[ctx..ctx + 3]].concat();
    assert_eq!(engine.step(&chunk1).unwrap(), want1, "chunk1");
    let mut chunk2 = Vec::new();
    push_rows(&mut chunk2, 0, seq0, 5..9);
    push_rows(&mut chunk2, 1, seq1, 3..ctx);
    let want2 = [&want[5..9], &want[ctx + 3..]].concat();
    assert_eq!(engine.step(&chunk2).unwrap(), want2, "chunk2");
    for (t, &token) in seq0.iter().enumerate().skip(9) {
        let got = engine.step(&[row(0, token, t as u32)]).unwrap();
        assert_eq!(got[0], want[t], "slot 0 decode pos {t}");
    }
    let mut reset_rows = Vec::new();
    push_rows(&mut reset_rows, 0, seq0, 0..ctx);
    let got_reset = engine.last(&reset_rows).unwrap();
    assert_eq!(got_reset[0], want[ctx - 1], "slot 0 reset parity");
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

/// A float-weight engine, a rank over `links` if any.
pub fn open_on(
    g: Graph,
    links: Option<[Sockets; 2]>,
    (ctx, recipe, settings): (usize, &Recipe, &Settings),
    (seed, moe_tp): (u64, bool),
) -> Engine {
    let stored = float_weights(&g, seed);
    let mut eng = match links {
        Some([sums, ctrl]) => Engine::open_ranked(
            g,
            ctx,
            (recipe, settings),
            two_place(moe_tp),
            sums,
            Box::new(ctrl) as Box<dyn Transport>,
        ),
        None => Engine::open(g, ctx, recipe, settings),
    }
    .unwrap();
    eng.load(&stored).unwrap();
    eng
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
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    let events = batch_events(&mut batch, prompt, max_tokens);
    (collect_ids(&events), kept_k(&events))
}

/// Submits `request` to `batch` and collects all events.
pub fn answer(batch: &mut Batch, request: Request) -> Vec<Event> {
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
    while batch.step().unwrap() {}
    rx.try_iter().collect()
}

/// Submits `tokens` to `batch` and collects all events.
pub fn batch_events(batch: &mut Batch, tokens: &[u32], max_tokens: usize) -> Vec<Event> {
    answer(batch, req(tokens, max_tokens))
}

/// A one-span image at `pos` over a `[h, w]` grid.
pub fn image(pos: u32, [grid_h, grid_w]: [u32; 2], embeddings: Vec<f32>) -> VisualPrompt {
    let len = grid_h * grid_w;
    VisualPrompt {
        hidden: embeddings.len() / len as usize,
        embeddings,
        spans: vec![VisualSpan {
            pos,
            len,
            embed_off: 0,
            grid_h,
            grid_w,
            row_stride: grid_w,
        }],
    }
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
        .map(|row| tessera_testkit::argmax(row) as u32)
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

pub use tessera_engine_hooks::rank_wire::{decode_kv_moves, encode_kv_moves};

/// Whether `engine` has no queued COW page copies.
pub fn copies_empty(engine: &Engine) -> bool {
    engine.pending_copies.is_empty()
}

/// Merge-mode bounded KV with 64-row bands.
pub fn small_band() -> crate::BoundedKvConfig {
    crate::BoundedKvConfig {
        merged: 64,
        window: 64,
        slack: 64,
        ..crate::BoundedKvConfig::default()
    }
}

/// Lowers `engine`'s memory budget after open for OOM tests.
pub fn set_budget(engine: &mut Engine, bytes: u64) {
    engine.runner.base_mut().budget = Some(bytes);
}
