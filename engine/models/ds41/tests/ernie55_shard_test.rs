//! ERNIE 5.5 HCA attention splits by heads under TP=2.

use tessera_graph::{Graph, Op, Output, Parts, PathSeg, Placement, Role, Select, verify};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Tensor, run, run_parts};
use tessera_models_ds41::ernie55::{Config, Moe, RotatedMoe, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn place(g: &Graph, name: &str) -> Placement {
    let w = (g.weights.iter()).find(|w| PathSeg::dotted(&w.path) == name);
    w.unwrap_or_else(|| panic!("missing {name}")).ty.placement
}

#[test]
fn hca_splits_heads_tp2() {
    let g = stepper::<RotatedMoe>(&Config::ernie55_small());
    let sharded = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp).unwrap();
    verify(&sharded.graph).expect("sharded ernie55 verifies");
    let hca = |name: &str| place(&sharded.graph, &format!("layers.0.hca.{name}"));
    for name in ["q_up", "gate", "o_group", "sinks", "vha_v"] {
        assert_eq!(
            hca(name),
            Placement::split(0),
            "{name}: {:?}",
            sharded.whole
        );
    }
    for name in ["o", "vha_u"] {
        assert_eq!(hca(name), Placement::split(1), "{name}");
    }
    for name in ["kv_proj", "comp_kv", "comp_gate", "comp_ape"] {
        assert_eq!(hca(name), Placement::Replicated, "{name}");
    }
    assert_eq!(place(&sharded.graph, "hca_cos"), Placement::Replicated);
}

/// TP=2 output `out` matches one rank within float noise.
fn tp2_matches(g: &Graph, seed: u64, feeds: &[Tensor], out: usize) {
    let w = weights(g, &mut Noise(seed));
    let want = run(g, &w, 0, feeds).unwrap();
    let parts = Parts::even(2);
    let sh = shard_mode(g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    assert_eq!(place(&sh.graph, "layers.0.hca.q_up"), Placement::split(0));
    let got = run_parts(&sh.graph, &w, 0, feeds, &parts).unwrap();
    let (got, want) = (got[out].floats().unwrap(), want[out].floats().unwrap());
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = max_abs_diff(got, want);
    assert!(diff < 1e-5 * peak, "diff={diff:.3e} peak={peak:.3}");
}

#[test]
fn hca_tp2_parity() {
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    tp2_matches(
        &program::<Moe>(&Config::ernie55_small()),
        5555,
        &[toks, pos],
        0,
    );
}

#[test]
fn hca_tp2_step_parity() {
    let mut g = stepper::<Moe>(&Config::ernie55_small());
    // Tap the logits that feed the greedy pick.
    let mut at = g.entries[0].outputs[0].node;
    while !matches!(g.node(at).op, Op::Select(Select::TopK { .. })) {
        at = g.node(at).args[0];
    }
    let node = g.node(at).args[0];
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
    let feeds = [
        Tensor::u32(vec![6], vec![1, 4, 2, 7, 5, 3]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ];
    tp2_matches(&g, 5556, &feeds, 1);
}
