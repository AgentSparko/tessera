//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{host_settings, loopback_links, row, two_place};
use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, Recipe, Row, Weight};
use tessera_models::decoder::{self, Scales};
use tessera_models::gemma4;
use tessera_models::mla;
use tessera_models::shared::{Stack, Swiglu};
use tessera_parity::{bounded_bias_gate, bounded_compact_batch, bounded_reuse_prefix, frame};
use tessera_testkit::{Noise, max_abs_diff, weights};

type Setup = (tessera_graph::Graph, Vec<Weight>);

/// A small decoder with `seqs` slots and its noise weights.
fn model(seqs: u64, head_dim: u64) -> Setup {
    let mut stack = Stack::small(4 * head_dim, head_dim, 4 * head_dim);
    (stack.vocab, stack.max_seqs, stack.max_context) = (128, seqs, 2048);
    (stack.layers, stack.heads) = (2, 4);
    let cfg = decoder::Config {
        stack,
        kv_heads: 2,
        rope_theta: 10_000.0,
        rope_scale: None,
        eps: 1e-6,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: false,
    };
    let g = decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&cfg);
    let ws = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    (g, ws)
}

#[test]
fn compact_batch() {
    bounded_compact_batch(model(1, 64));
}

#[test]
fn reuse_prefix() {
    bounded_reuse_prefix(model(2, 16));
}

/// A rank over `links`, or the engine alone.
fn opened(links: Option<[Sockets; 2]>, cfg: BoundedKvConfig) -> Engine {
    let (g, stored) = model(1, 16);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let place = two_place(false);
            let at = (&recipe, &settings);
            Engine::open_ranked_bounded(g, 2048, at, place, sums, control, cfg).unwrap()
        }
        None => Engine::open_bounded(g, 2048, &recipe, &settings, cfg).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Ranks compact their own heads in step with the lead.
#[test]
fn bounded_ranks() {
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let zero = BoundedKvConfig {
        bias_scale: 0.0,
        ..frame(BoundedKvMode::Merge)
    };
    for cfg in [
        frame(BoundedKvMode::Streaming),
        zero,
        frame(BoundedKvMode::Merge),
    ] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let follower = std::thread::spawn(move || {
            opened(Some([s1, c1]), cfg).follow().unwrap();
        });
        let mut lead = opened(Some([s0, c0]), cfg);
        let mut alone = opened(None, cfg);
        // The second pass starts from a reset slot.
        for _ in 0..2 {
            let (got, _) = lead.last_logits(&rows).unwrap();
            let (want, _) = alone.last_logits(&rows).unwrap();
            let top = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(max_abs_diff(&got, &want) / top < 1e-2);
            let cursors = |e: &Engine| {
                let s = e.bounded_stats(0).unwrap();
                (s.t_true, s.t_frame, s.compactions)
            };
            assert_eq!(cursors(&lead), cursors(&alone));
            assert!(cursors(&lead).2 >= 5);
            lead.reset_slot(0);
            alone.reset_slot(0);
        }
        assert!(lead.global_kv_bytes() < alone.global_kv_bytes());
        lead.dismiss().unwrap();
        follower.join().unwrap();
    }
}

#[test]
fn bias_fast_attend() {
    let mut ds = Stack::small(256, 128, 256);
    (ds.max_seqs, ds.max_context, ds.layers, ds.heads) = (1, 2560, 1, 8);
    let dcfg = decoder::Config {
        stack: ds,
        kv_heads: 2,
        ..decoder::Config::qwen2_small()
    };
    let mut gcfg = gemma4::small();
    (gcfg.stack.max_seqs, gcfg.stack.max_context, gcfg.per_layer) = (1, 2560, 0);
    (gcfg.stack.layers, gcfg.first_shared) = (2, 2);
    (gcfg.full_head_dim, gcfg.full_turned) = (512, 64);
    let mut mcfg = mla::Config::deepseek_small();
    mcfg.stack = Stack::sized([64, 128, 1, 16, 128, 128], 1, 2560);
    (mcfg.dense_layers, mcfg.q_latent) = (1, 128);
    (mcfg.nope, mcfg.rope, mcfg.latent) = (128, 64, 512);
    bounded_bias_gate([
        ("gqa128", decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg)),
        ("gemma4", gemma4::stepper::<tessera_trace::Linear>(&gcfg)),
        ("mla", mla::stepper::<mla::Moe>(&mcfg)),
    ]);
}
