//! Shared dense Metal test graphs and plan lookups.
#![allow(dead_code)]

use tessera_graph::DimName::{self, Ffn, Hidden, Rows};
use tessera_graph::{Act, Composite};
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, Plan, Recipe, Scoped};
#[allow(unused_imports)]
pub use tessera_rule_cases::testing::{
    any_gpu, asked, assert_cos, gpu_runs, grid, logits, m4_pro, m5_max, mock_platform, names,
    rounded, run_floats, run_on, tuned,
};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Weights};

/// The rule of each step.
pub fn rules(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

/// The entry of each fixed kernel.
pub fn entries(plan: &Plan) -> Vec<&'static str> {
    tessera_rule_cases::testing::trellis::entries(plan, |_| true)
}

#[derive(Weights)]
pub struct Layer {
    #[shape(Hidden, Ffn)]
    pub w: Linear,
}

/// A `k` to `n` matmul, then post-op `post`.
pub fn dense(k: u64, n: u64, post: u32) -> Graph {
    tessera_testkit::graphs::dense(4096, k, n, post)
}

/// Matmul inside `layer.0` followed by a sigmoid outside it.
pub fn layer_then_sigmoid(max_rows: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w: Layer = tessera_trace::declare(&m);
    let [x] = m.entry(
        EntryKind::Forward,
        [logits(TensorType::new([Rows, Hidden], DType::F32))],
    );
    let [mm] = m.composite(Composite::Layer, || [x.matmul(&w.w)]);
    m.finish([(Role::Logits, &mm.act(Act::Sigmoid))])
}

/// Two sides joined along K, maybe normed, into a matmul.
pub fn concat_k(
    max_rows: u64,
    [ka, kb, n]: [u64; 3],
    slots: u64,
    rms: Option<f32>,
    act: Option<Act>,
) -> Graph {
    let (left, right) = (DimName::named("Left"), DimName::named("Right"));
    let slot = DimName::named("Slots");
    let mut dims = vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(left, ka),
        Dim::fixed(right, kb),
        Dim::fixed(Hidden, ka + kb),
        Dim::fixed(Ffn, n),
    ];
    if slots > 1 {
        dims.push(Dim::fixed(slot, slots));
    }
    let m = Model::new(dims);
    let w: Layer = tessera_trace::declare(&m);
    let [a, b] = if slots > 1 {
        let ty = |d| logits(TensorType::new([Rows, slot, d], DType::F32));
        let [sa, sb] = m.entry(EntryKind::Forward, [ty(left), ty(right)]);
        [
            sa.slice(1, 0u64, 1u64).reshape([Rows, left]),
            sb.slice(1, 1u64, 1u64).reshape([Rows, right]),
        ]
    } else {
        let ty = |d| logits(TensorType::new([Rows, d], DType::F32));
        m.entry(EntryKind::Forward, [ty(left), ty(right)])
    };
    let joined = match rms {
        Some(eps) => a.rms(eps).concat(&b.rms(eps)),
        None => a.concat(&b),
    };
    let mm = joined.reshape([Rows, Hidden]).matmul(&w.w);
    let out = match act {
        Some(kind) => mm.act(kind),
        None => mm,
    };
    m.finish([(Role::Logits, &out)])
}

/// A bf16 recipe favoring `rule`, with `layer.0` on `inner`.
pub fn layered(rule: &str, compute: Compute, inner: Compute) -> Recipe {
    Recipe {
        pins: Pins::all(BF16_FORM),
        compute,
        favor: Some(rule.into()),
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(inner),
            ..Scoped::default()
        }],
        ..Recipe::default()
    }
}
