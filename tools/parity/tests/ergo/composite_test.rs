//! Checks the named mix of `ergo` against its rule.
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, NodeId, Op, Order, Parts, Stage, verify};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, own_rows, shard_mode};
use tessera_interp::{Tensor, run_ranks};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Cluster, Compute, Device, Pins, Platform, Recipe, Settings, ZoneKind, explain, lower,
};
use tessera_models::ergo::{Config, RMS_GATHER_MIX, program, stepper, stepper_rotated};
use tessera_parity::fused;
use tessera_testkit::{Noise, fill, weights};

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

fn live_sums(g: &Graph) -> usize {
    let mut seen = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g
        .entries
        .iter()
        .flat_map(|e| e.outputs.iter().map(|o| o.node))
        .collect();
    while let Some(id) = stack.pop() {
        let i = id.0 as usize;
        if !std::mem::replace(&mut seen[i], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    seen.iter()
        .enumerate()
        .filter(|&(i, &live)| {
            live && matches!(&g.nodes[i].op, Op::Row(r) if r.0.contains(&Stage::AllReduce))
        })
        .count()
}

fn per_config(mut g: Graph) -> Graph {
    for n in &mut g.nodes {
        if matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)) {
            n.numerics.get_or_insert_default().order = Order::PerConfig;
        }
    }
    g
}

#[test]
fn coalesce_modes_and_parity() {
    let allow = |_: u32, _: &[usize], _: usize, _: usize| true;
    let bf_sizes = [(Seqs, 2), (Rows, 8), (Context, 64)];
    let run_sizes = [(Seqs, 1), (Context, 8)];
    let bits =
        |t: &Tensor| -> Vec<u32> { t.floats().unwrap().iter().map(|v| v.to_bits()).collect() };
    for ranks in [2, 4] {
        let mut cfg = Config::ergo_small();
        // Keeps per-rank expert FFN >= 256 for real Tp sharding.
        cfg.stack.ffn = 256 * ranks as u64;
        let base = program(&cfg);
        let mut noise = Noise(7);
        let ws = weights(&base, &mut noise);
        let inputs: Vec<_> = base.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&base, &p.ty, &run_sizes, &mut noise).unwrap())
            .collect();
        let mut ep_raw = None;
        for mode in [MoeShard::Ep, MoeShard::EpBal(2), MoeShard::Tp] {
            let raw = shard_mode(&base, &Parts::even(ranks), &allow, mode)
                .unwrap()
                .graph;
            if mode == MoeShard::Ep {
                ep_raw = Some(raw.clone());
            } else if mode == MoeShard::Tp {
                assert_ne!(Some(&raw), ep_raw.as_ref(), "Tp fell back to Ep ({ranks})");
            }
            let fixed = raw.clone().wired(DType::F32);
            verify(&fixed).unwrap();
            let fixed_coal = coalesce_moe_sums(&fixed, ranks);
            verify(&fixed_coal).unwrap();
            let (sh, coal) = if mode == MoeShard::Tp && ranks > 2 {
                assert_eq!(
                    live_sums(&fixed),
                    live_sums(&fixed_coal),
                    "{mode:?} {ranks}"
                );
                let per = per_config(raw.clone()).wired(DType::F32);
                let per_coal = coalesce_moe_sums(&per, ranks);
                verify(&per_coal).unwrap();
                (per, per_coal)
            } else {
                (fixed, fixed_coal)
            };
            assert_eq!(live_sums(&sh) - live_sums(&coal), 3, "{mode:?} {ranks}");
            assert_eq!(
                fused_ep(&coal, &bf_sizes, ranks),
                (3, vec![]),
                "{mode:?} {ranks}"
            );
            let u = run_ranks(&sh, &ws, 0, &inputs, ranks).unwrap();
            let o = run_ranks(&coal, &ws, 0, &inputs, ranks).unwrap();
            assert_eq!(u.len(), o.len());
            for (a, b) in u.iter().zip(&o) {
                assert_eq!(bits(a), bits(b), "{mode:?} {ranks}");
            }
            for wire in [DType::Bf16, DType::F16] {
                let w = raw.clone().wired(wire);
                verify(&w).unwrap();
                let c = coalesce_moe_sums(&w, ranks);
                verify(&c).unwrap();
                assert_eq!(live_sums(&w), live_sums(&c), "{mode:?} {wire:?} {ranks}");
            }
        }
    }
}
