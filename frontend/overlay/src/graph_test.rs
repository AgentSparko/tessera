use crate::{GraphOverlay, apply_overlays};
use tessera_engine::graph::DimName::Rows;
use tessera_engine::graph::{Composite, Dim, NodeId, Op, Parts, PathSeg, Region, verify};
use tessera_engine::graph_passes::shard;

#[test]
fn applies_and_shards_overlays() {
    let mut g = tessera_testkit::graphs::chain(&[Dim::bounded(Rows, 64)], 8, 32, 1);
    let first = g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap();
    let (start, end) = (NodeId(first as u32), NodeId(g.nodes.len() as u32));
    g.regions.push(Region {
        kind: Composite::Mlp,
        start,
        end,
        inputs: g.reads(start, end),
        outputs: vec![NodeId(end.0 - 1)],
        named: None,
    });
    verify(&g).unwrap();
    let low = |weight, scale| GraphOverlay::LowRank {
        weight,
        rank: 2,
        scale,
    };
    let spectral = |weight, alpha, right| GraphOverlay::Spectral {
        weight,
        rank: 2,
        alpha,
        right,
    };
    let overlays = [
        low(0, 0.5),
        spectral(0, 1.5, false),
        low(1, 0.25),
        spectral(1, 3.0, false),
        spectral(1, 2.0, true),
    ];
    let over = apply_overlays(&g, &overlays).unwrap();
    let base = g.weights.len();
    assert_eq!(over.weights.len(), base + 10);
    let back = PathSeg::dotted(&g.weights[1].path);
    let path = |i: usize| PathSeg::dotted(&over.weights[base + i].path);
    assert_eq!(path(6), format!("{back}.overlay.1.qt"));
    assert_eq!(path(7), format!("{back}.overlay.1.q"));
    verify(&over).unwrap();
    let sharded = shard(&over, &Parts::even(2)).unwrap();
    verify(&sharded.graph).unwrap();
    assert!(sharded.whole.is_empty(), "unsharded: {:?}", sharded.whole);
}
