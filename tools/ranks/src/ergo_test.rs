//! Verifies six-rank Ergo crossing-op ordering and ragged parity.

use super::device;
use tessera_graph::{DType, DimName, Parts};
use tessera_graph_passes::{own_rows, shard_mode};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, FP8_FORM, named};
use tessera_lower::{
    Backend, Cluster, Device, Limits, LowerPlatform, Pick, Pins, Plan, Recipe, Settings, ZoneKind,
    lower,
};
use tessera_models::ergo::{Config, stepper, stepper_rotated_host_embed};
use tessera_run::{Loopback, open};

fn crossing_sig(plan: &Plan) -> Vec<(&'static str, Vec<u32>)> {
    plan.steps
        .iter()
        .filter(|s| s.kernel.crosses())
        .map(|s| (s.kernel.name(), s.covers.iter().map(|c| c.0).collect()))
        .collect()
}

#[test]
fn ergo_six_order() {
    // Ragged 6-rank shared_ffn=8192 across two layers.
    let mut cfg = Config::ergo(2, 256);
    (cfg.stack.layers, cfg.dense_layers) = (2, 1);
    cfg.full_layers = vec![false, false];
    let graph = stepper_rotated_host_embed(&cfg);
    let k2 = named("trellis_k2_mul1").expect("k2 trellis form");
    let k4 = named("trellis_k4_mul1_rot").expect("k4 rot trellis form");
    let pins = Pins::all(BF16_FORM)
        .kept(FP8_FORM)
        .pin("moe.*.up", k2)
        .pin("moe.*.down", k2)
        .pin("moe.*.shared_up", k4)
        .pin("moe.*.shared_down", k4);
    let mut plat = LowerPlatform {
        backend: Backend::Cuda.name().into(),
        arch: "sm_121".into(),
        ..LowerPlatform::assumed(Limits::assumed())
    };
    if let Some(row) = plat.row.as_mut() {
        row.fp16_tile = Some([16, 8, 16]);
        row.bf16_tile = Some([16, 8, 16]);
        row.mxfp8_tile = Some([16, 8, 32]);
    }
    let recipe = Recipe {
        pins: pins.clone(),
        ..Recipe::default()
    };
    let base = Device::default()
        .on(plat)
        .with(&recipe)
        .zoned(Cluster::mesh(6, ZoneKind::Gpu))
        .ranked((0..6).collect());
    for moe_tp in [false, true] {
        let sharded = shard_mode(&graph, &Parts::even(6), &pins.shares(&graph), moe_tp)
            .expect("shard ergo")
            .graph
            .wired(DType::F32);
        let owned = own_rows(&sharded).expect("own_rows ergo");
        for (tag, g, rows_set) in [
            ("base", &sharded, &[1u64, 2, 12, 16][..]),
            ("owned", &owned, &[12u64][..]),
        ] {
            for &rows in rows_set {
                let sizes = [
                    (DimName::Seqs, 2),
                    (DimName::Rows, rows),
                    (DimName::Context, 256),
                ];
                let plans: Vec<Plan> = (0..6u32)
                    .map(|r| lower(g, 0, &sizes, &base.clone().as_rank(r)).expect("lower"))
                    .collect();
                let want = crossing_sig(&plans[0]);
                assert!(!want.is_empty(), "empty comm sig {moe_tp}/{tag}");
                for (r, p) in plans.iter().enumerate().skip(1) {
                    assert_eq!(crossing_sig(p), want, "rank {r} {moe_tp}/{tag}/{rows}");
                }
            }
        }
    }
}

#[test]
fn ergo_six_parity() {
    // Ragged shared_ffn across six ranks.
    let mut cfg = Config::ergo_small();
    (cfg.stack.layers, cfg.dense_layers) = (2, 1);
    (cfg.full_layers, cfg.stack.heads, cfg.kv_heads) = (vec![false, false], 6, 6);
    (cfg.shared_ffn, cfg.stack.ffn, cfg.experts, cfg.top_k) = (80, 96, 12, 2);
    let graph = stepper(&cfg);
    let set = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let weights = tessera_testkit::weights(&graph, &mut tessera_testkit::Noise(42));
    let sizes = [
        (DimName::Seqs, 4u64),
        (DimName::Rows, 2u64),
        (DimName::Context, 16),
    ];
    let feeds = [
        Tensor::u32(vec![2], vec![3, 7]),
        Tensor::u32(vec![2], vec![0, 1]),
        Tensor::u32(vec![2], vec![0, 0]),
    ];
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
    let mut solo = open(
        lower(&graph, 0, &sizes, &Device::guess(&set)).unwrap(),
        &set,
    )
    .unwrap();
    for (i, w) in weights.iter().enumerate() {
        solo.load(i as u32, w.view()).unwrap();
    }
    let want = solo.run(&views).unwrap();
    let base = device(&set, Pins::default(), 6, true);
    for moe_tp in [false, true] {
        let sh = shard_mode(
            &graph,
            &Parts::even(6),
            &Pins::default().shares(&graph),
            moe_tp,
        )
        .unwrap()
        .graph
        .wired(DType::F32);
        let plans: Vec<_> = (0..6u32)
            .map(|r| lower(&sh, 0, &sizes, &base.clone().as_rank(r)).unwrap())
            .collect();
        let mut lb = Loopback::open(&plans, &set).unwrap();
        for (i, w) in weights.iter().enumerate() {
            lb.load(i as u32, w.view()).unwrap();
        }
        let got = lb.run(&views).unwrap();
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            if let Ok(gf) = g.floats() {
                assert!(tessera_testkit::max_abs_diff(gf, w.floats().unwrap()) < 1e-4);
            } else {
                assert_eq!(g, w);
            }
        }
    }
}
