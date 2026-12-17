//! Checks the named mix of `ergo` against its rule.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, MoeShard, Parts, own_rows, shard_mode};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Cluster, Compute, Device, Pins, Platform, Recipe, Settings, ZoneKind, explain, lower,
};
use tessera_models::ergo::{Config, RMS_GATHER_MIX, program, stepper, stepper_rotated};
use tessera_parity::fused;

fn fused_ep(
    g: &Graph,
    sizes: &[(tessera_graph::DimName, u64)],
    ranks: usize,
) -> (usize, Vec<String>) {
    let platform = Platform::preset("cuda", "sm_121").expect("a GB10 preset");
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        favor: Some(RMS_GATHER_MIX.into()),
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(platform)
        .with(&recipe)
        .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
        .ranked((0..ranks as u32).collect())
        .as_rank(0);
    let plan = lower(g, 0, sizes, &dev).unwrap();
    let report = explain(g, 0, sizes, &dev).unwrap();
    let steps = plan
        .steps
        .iter()
        .filter(|s| s.rule == RMS_GATHER_MIX)
        .count();
    (steps, report.declined)
}

/// Each MoE mix fuses, unsharded and sharded.
#[test]
fn mix_lowers() {
    let (sizes, small, parts) = (
        [(Seqs, 1), (Rows, 8), (Context, 64)],
        Config::ergo_small(),
        Parts::even(4),
    );
    let allow = |_: u32, _: &[usize], _: usize, _: usize| true;
    for base in [stepper(&small), program(&small)] {
        assert_eq!(fused(&base, &sizes, RMS_GATHER_MIX), (3, vec![]));
        for mode in [MoeShard::Ep, MoeShard::EpBal(2), MoeShard::Tp] {
            let s = shard_mode(&base, &parts, &allow, mode).unwrap().graph;
            assert_eq!(fused(&s, &sizes, RMS_GATHER_MIX), (3, vec![]), "{mode:?}");
            let o = own_rows(&s).unwrap();
            assert_eq!(
                fused(&o, &sizes, RMS_GATHER_MIX),
                (3, vec![]),
                "{mode:?} own"
            );
        }
    }
    let mut rot = small.clone();
    (
        rot.stack.hidden,
        rot.stack.ffn,
        rot.dense_ffn,
        rot.shared_ffn,
    ) = (128, 128, 128, 128);
    let bf_sizes = [(Seqs, 2), (Rows, 8), (Context, 64)];
    for g in [stepper(&small), program(&small), stepper_rotated(&rot)] {
        for mode in [MoeShard::Ep, MoeShard::EpBal(2)] {
            let sh = shard_mode(&g, &Parts::even(2), &allow, mode)
                .unwrap()
                .graph
                .wired(DType::F32);
            assert_eq!(fused_ep(&sh, &bf_sizes, 2), (3, vec![]));
            let owned = own_rows(&sh).unwrap().wired(DType::F32);
            assert_eq!(fused_ep(&owned, &bf_sizes, 2), (3, vec![]));
        }
    }
}
