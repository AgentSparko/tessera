//! The GLM step graph over ranks matches one rank.

use tessera_graph::{EpPart, Outer, Parts, PathSeg, Placement};
use tessera_graph_passes::MoeShard;
use tessera_models::mla::{RotatedMoe, stepper};
use tessera_parity::{step_ranks, step_ranks_moe};

/// Two heads split over two ranks, not four.
#[test]
fn step_over_ranks() {
    let g = stepper::<RotatedMoe>(&tessera_models::mla::Config::glm53_small());
    for (ranks, heads) in [(2, true), (4, false)] {
        let sharded = step_ranks(&g, &Parts::even(ranks));
        let weights = &sharded.graph.weights;
        let mut whole = Vec::new();
        for w in &sharded.whole {
            let Some(PathSeg::Field(name)) = weights[w.weight as usize].path.last() else {
                panic!("a whole weight without a name");
            };
            whole.push(name.as_str());
        }
        whole.sort();
        whole.dedup();
        let want: &[&str] = if heads { &[] } else { &["kv_b", "o", "q_b"] };
        assert_eq!(whole, want);
        for w in weights {
            let Some(PathSeg::Field(name)) = w.path.last() else {
                continue;
            };
            let want = match name.as_str() {
                "head" | "q_b" | "kv_b" if heads || name == "head" => Placement::split(0),
                "o" if heads => Placement::split(1),
                "q_b" | "kv_b" | "o" | "kv_a" | "weights" | "wk" | "wq" => Placement::Replicated,
                _ => continue,
            };
            assert_eq!(w.ty.placement, want, "{name}");
        }
        let sets = weights.iter().filter(|w| w.ty.rank() == 3);
        let split = Placement::split(0);
        assert_eq!(sets.filter(|w| w.ty.placement == split).count(), 6);
        let kept = &sharded.graph.kept;
        assert!(kept.iter().all(|k| k.placement == Placement::Replicated));
    }
}

/// 2D TP=2 x EP=2 over four ranks matches one rank.
#[test]
fn grid_over_ranks() {
    let mut c = tessera_models::mla::Config::glm53_small();
    c.stack.heads = 4;
    c.stack.ffn = 512;
    let g = stepper::<RotatedMoe>(&c);
    let sharded = step_ranks_moe(&g, &Parts::even(4), MoeShard::Grid(2));
    for w in &sharded.graph.weights {
        let Some(PathSeg::Field(name)) = w.path.last() else {
            continue;
        };
        let routed = w.path.iter().any(|s| *s == PathSeg::Field("moe".into()))
            && !w.path.iter().any(|s| *s == PathSeg::Field("shared".into()));
        if !routed {
            continue;
        }
        let g_split = |axis| Placement::Group {
            axis,
            tp: 2,
            outer: Outer::Split,
            groups: 0,
        };
        let want = match name.as_str() {
            "gate" | "up" | "gate_sv" | "up_sv" | "down_su" => g_split(1),
            "down" => g_split(2),
            "gate_su" | "up_su" | "down_sv" => Placement::GroupEp {
                tp: 2,
                kind: EpPart::Split,
            },
            _ => Placement::Replicated,
        };
        assert_eq!(w.ty.placement, want, "{:?}", w.path);
    }
}
