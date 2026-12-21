//! Checks the named composite of `qwen4_exp` against linked rules.
use tessera_composites::Want;
use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_graph::{Act, DimExpr, DimName, Graph, Op, Row, Stage, body_hash, trim};
use tessera_models::Stack;
use tessera_models::qwen4_exp::{self, HC_DOWN_INJECT, Ple, RotatedMoe};
use tessera_models::qwen35::Recurrent;
use tessera_parity::{fused, fused_mxfp8, swapped};

/// A two-layer step graph wide enough for the fused kernels.
fn traced() -> Graph {
    let tiny = qwen4_exp::Config::tiny();
    let c = qwen4_exp::Config {
        stack: Stack::sized([256, 128, 2, 2, 64, 128], 2, 64),
        rotary: 16,
        hc_rank: 32,
        shared_ffn: 128,
        linear: Recurrent {
            key_dim: 32,
            value_dim: 32,
            ..tiny.linear
        },
        ple: tiny.ple.map(|p| Ple { dim: 128, ..p }),
        ..tiny
    };
    qwen4_exp::stepper::<RotatedMoe>(&c)
}

/// Every linked rule reads what the model declares.
#[test]
fn wants_declared() {
    let g = traced();
    let real = Want::all().find(|w| w.name == HC_DOWN_INJECT);
    let real = *real.expect("a linked want");
    let (gate, count): (&[&str], &[&str]) = (&["x", "gate"], &["down_scale"]);
    let broken = [
        (
            Want {
                inputs: gate,
                ..real
            },
            "input `gate`",
        ),
        (
            Want {
                values: &[],
                counts: count,
                ..real
            },
            "as a count, found Float",
        ),
        (
            Want {
                taps: &["gone"],
                ..real
            },
            "tap `gone`",
        ),
        (
            Want {
                name: "hc_gone",
                ..real
            },
            "composite `hc_gone`",
        ),
    ];
    for (want, why) in broken {
        let lost = want.unmet(&[&g]).expect(why);
        assert!(lost.contains(why), "{lost}");
    }
}

const RULE: &str = "cuda_hc_down_inject";
const SIZES: [(DimName, u64); 3] = [(Seqs, 1), (Rows, 32), (Context, 64)];

/// Each pre-mix with its activation swapped to Relu.
fn relu(stamp: bool) -> Graph {
    let act = |a| Op::Row(Row(vec![Stage::Act(a)]));
    swapped(
        traced(),
        HC_DOWN_INJECT,
        [&act(Act::Silu), &act(Act::Relu)],
        stamp,
    )
}

/// A pre-mix fuses. A stale body lowers by nodes, reported.
#[test]
fn composite_lowers() {
    assert_eq!(fused(&traced(), &SIZES, RULE), (4, vec![]));
    assert_eq!(fused(&traced(), &SIZES, "cuda_hc_up_mix"), (5, vec![]));
    let mx8 = fused_mxfp8(&traced(), &SIZES, "cuda_hc_up_mix_mxfp8");
    assert_eq!(mx8, (5, vec![]));
    let (steps, lines) = fused(&relu(false), &SIZES, RULE);
    assert_eq!((steps, lines.len()), (0, 4));
    let changed = |line: &String| line.contains("body changed after trace: stored");
    assert!(lines.iter().all(changed), "{lines:?}");
}

/// An unlisted body lowers by nodes and is reported.
#[test]
fn changed_body_declines() {
    let g = relu(true);
    let mut named = g.regions.iter().filter_map(|r| r.named.as_ref());
    let named = named.find(|n| n.name == HC_DOWN_INJECT);
    let hash = format!("body {:#018x} is unverified", named.unwrap().body);
    let rules: Vec<_> = Want::all()
        .filter(|w| w.name == HC_DOWN_INJECT && w.rule.starts_with("cuda_"))
        .map(|w| format!("rule `{}` declined `{HC_DOWN_INJECT}` at node", w.rule))
        .collect();
    let main_rule = format!("rule `{RULE}` declined `{HC_DOWN_INJECT}` at node");
    assert!(rules.contains(&main_rule), "{rules:?}");
    let (steps, lines) = fused(&g, &SIZES, RULE);
    assert_eq!((steps, lines.len()), (0, 4 * rules.len()));
    for rule in &rules {
        let count = lines
            .iter()
            .filter(|l| l.starts_with(rule) && l.ends_with(&hash))
            .count();
        assert_eq!(count, 4, "{lines:?}");
    }
}

/// Trim keeps a pre-mix whose nodes share one row set.
#[test]
fn trim_keeps_whole() {
    let g = trim(&traced(), 0).unwrap();
    let mut picked = Vec::new();
    for r in g.regions.iter().filter(|r| r.named.is_some()) {
        assert_eq!(body_hash(&g, r), r.named.as_ref().unwrap().body);
        let rows = &g.node(r.outputs[0]).ty.shape.0[0];
        picked.push((r.start, *rows == DimExpr::Dim(Picks)));
    }
    picked.sort();
    let picked: Vec<bool> = picked.iter().map(|p| p.1).collect();
    assert_eq!(
        picked,
        [false, false, false, false, false, false, true, true, true]
    );
}
