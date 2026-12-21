use tessera_graph::{
    EntryKind, Graph, NodeId, Op, Parts, PathSeg, Placement, Role, Row, Stage, View, trim, verify,
};
use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_mode};
use tessera_models_moe::mla::{Config, Moe, RotatedMoe, stepper, stepper_host_embed};
use tessera_models_moe::mtp::{config, headless_host_embed, headless_stepper, shard, tap_layer};

fn has_field(g: &Graph, name: &str) -> bool {
    g.weights
        .iter()
        .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == name))
}

#[test]
fn tapped_mla_unembed() {
    let mut c = Config::glm53_small();
    c.stack.taps = vec![tap_layer(&c)];
    for (g, host) in [
        (stepper::<RotatedMoe>(&c), false),
        (stepper_host_embed::<RotatedMoe>(&c), true),
        (stepper::<Moe>(&c), false),
        (stepper_host_embed::<Moe>(&c), true),
    ] {
        verify(&g).unwrap();
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        assert_eq!(
            g.entries[0].inputs.iter().any(|p| p.role == Role::Ple),
            host
        );
        assert_eq!(has_field(&g, "embed"), !host);
        let u = g
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Forward)
            .unwrap();
        assert_eq!(u.inputs.len(), 1);
        assert_eq!(u.inputs[0].role, Role::Taps);
        assert!(u.outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(u.outputs.iter().any(|o| o.role == Role::Logits));
    }
}

#[test]
fn tapped_mla_shards_head() {
    let mut c = Config::glm53_small();
    c.stack.taps = vec![tap_layer(&c)];
    let parts = Parts::even(2);
    for g in [
        stepper::<RotatedMoe>(&c),
        stepper_host_embed::<RotatedMoe>(&c),
    ] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
        verify(&sh.graph).unwrap();
        let head = sh
            .graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == "head")
            .unwrap();
        assert_eq!(head.ty.placement, Placement::split(0));
        let gather = Op::Row(Row(vec![Stage::AllGather]));
        for entry in &sh.graph.entries {
            let logits = entry
                .outputs
                .iter()
                .find(|o| o.role == Role::Logits)
                .unwrap();
            assert_eq!(sh.graph.node(logits.node).op, gather);
        }
    }
}

#[test]
fn headless_mtp_shards() {
    let cfg = config(&Config::glm53_small(), true);
    let parts = Parts::even(2);
    for (g, host) in [
        (headless_stepper::<RotatedMoe>(&cfg), false),
        (headless_host_embed::<RotatedMoe>(&cfg), true),
    ] {
        verify(&g).unwrap();
        assert!(!g.entries[0].outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        assert!(!has_field(&g, "head") && has_field(&g, "embed") == !host);
        assert_eq!(g.entries[0].inputs.len(), if host { 6 } else { 5 });
        if host {
            assert_eq!(g.entries[0].inputs[5].role, Role::Ple);
        }
        let sh = shard(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
        verify(&sh.graph).unwrap();
    }
}

#[test]
fn tapped_mla_own_rows() {
    let (parts, rs) = (Parts::even(2), Op::Row(Row(vec![Stage::ReduceScatter])));
    let (gr, mtp) = (
        Op::Row(Row(vec![Stage::GatherRows])),
        tap_layer(&Config::glm53_small()),
    );
    for taps in [vec![], vec![1, 2], vec![mtp]] {
        let mut c = Config::glm53_small();
        c.stack.taps = taps;
        let tr = trim(&stepper::<RotatedMoe>(&c), 0).unwrap();
        let sh = shard_mode(&tr, &parts, &|_, _, _, _| true, MoeShard::Ep).unwrap();
        for g in [own_rows(&sh.graph), own_rows_attn(&sh.graph)].map(Result::unwrap) {
            verify(&g).unwrap();
            assert!(g.nodes.iter().any(|n| n.op == rs));
            if let Some(o) = g.entries[0].outputs.iter().find(|o| o.role == Role::Taps) {
                let (tap, n) = (o.node, g.node(o.node));
                let src = n.args[0];
                assert_eq!((&n.op, n.ty.placement), (&gr, Placement::Replicated));
                assert!(c.stack.taps.len() < 2 || g.node(src).op == Op::View(View::Concat));
                let in_reg = |id| g.regions.iter().any(|r| r.start <= id && id < r.end);
                let dup = |i| {
                    let id = NodeId(i as u32);
                    id != tap && g.node(id).op == gr && g.node(id).args == [src] && in_reg(id)
                };
                assert!(!in_reg(tap) && (c.stack.taps != [mtp] || (0..g.nodes.len()).any(dup)));
            }
        }
    }
}
