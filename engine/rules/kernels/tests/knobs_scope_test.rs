//! Scoped `rows=` and `chip=` knob tests for `tessera-kernels`.

use tessera_kernels as _;

use tessera_graph::DimName::{HeadDim, Heads, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimName, Graph, Shape as GraphShape, TensorType};
use tessera_lower::{Device, Plan, Shape, lower};
use tessera_rule_cases::testing::{cuda_gpu, rule_step};
use tessera_testkit::graphs::{self, floats};
use tessera_trace::{EntryKind, Model, Port, Role};

const SIZES: [(DimName, u64); 2] = [(Seqs, 2), (Rows, 3)];

fn dims() -> Vec<Dim> {
    vec![Dim::bounded(Seqs, 4), Dim::bounded(Rows, 8)]
}

fn gpu_dev(rule: Option<&str>, spec: Option<&str>) -> Device {
    let mut dev = Device::default().on(cuda_gpu("sm_120"));
    if let Some(r) = rule {
        dev = dev.favoring(r);
    }
    if let Some(s) = spec {
        dev.knobs.parse(s).unwrap();
    }
    dev
}

fn rule_threads(plan: &Plan, rule: &str, kernel: Option<&str>) -> Option<usize> {
    match rule_step(plan, rule, kernel).launches()[0].shape {
        Shape::Grid { threads, .. } => Some(threads),
        Shape::Line(_) | Shape::Runtime(_) => None,
    }
}

fn step_entry(plan: &Plan, rule: &str) -> String {
    let src = rule_step(plan, rule, None).kernel.source();
    src.entry().to_string()
}

/// Checks unset, plan-row hit, local-row miss, and chip miss.
fn check_scope<T: PartialEq + std::fmt::Debug>(
    g: &Graph,
    rule: Option<&str>,
    knob: &str,
    want_base: T,
    want_hit: T,
    extract: impl Fn(&Plan) -> T,
) {
    let run_one = |spec: Option<String>| {
        let dev = gpu_dev(rule, spec.as_deref());
        extract(&lower(g, 0, &SIZES, &dev).unwrap())
    };
    assert_eq!(run_one(None), want_base, "{knob} base");
    assert_eq!(
        run_one(Some(format!("{knob},rows=3..3,chip=sm_120"))),
        want_hit,
        "{knob} plan-row hit"
    );
    assert_eq!(
        run_one(Some(format!("{knob},rows=6..6,chip=sm_120"))),
        want_base,
        "{knob} local-row miss"
    );
    assert_eq!(
        run_one(Some(format!("{knob},rows=3..3,chip=sm_90"))),
        want_base,
        "{knob} chip miss"
    );
}

#[test]
fn norm_knobs_scoped() {
    let d = dims();
    for (g, rule, knob) in [
        (graphs::rows(&d, 600), "lane_norm", "lane_norm:warps=4"),
        (
            graphs::residual_norm(&d, 600),
            "add_rms_norm",
            "add_rms_norm:warps=4",
        ),
        (
            graphs::pair_rms(&d, 600),
            "pair_rms_concat",
            "pair_rms_concat:warps=4",
        ),
        (
            graphs::layer_norm(&d, 600),
            "layer_norm",
            "layer_norm:warps=4",
        ),
    ] {
        check_scope(&g, Some(rule), knob, Some(256), Some(128), |p| {
            rule_threads(p, rule, None)
        });
    }
}

#[test]
fn stage_knobs_scoped() {
    let d = dims();
    // Argmax and softmax scoped by plan Rows=3 (local rows=6).
    let rows_g = graphs::rows(&d, 600);
    check_scope(
        &rows_g,
        Some("argmax"),
        "argmax:argmax_threads=128",
        Some(256),
        Some(128),
        |p| rule_threads(p, "argmax", Some("argmax")),
    );
    check_scope(
        &rows_g,
        Some("softmax"),
        "softmax:threads=64",
        None,
        Some(64),
        |p| rule_threads(p, "softmax", None),
    );
    // Standard RoPE and M-RoPE scoped by plan Rows=3 (positions=6).
    let mrope_g = {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 8),
            Dim::fixed(Heads, 2),
            Dim::fixed(HeadDim, 16),
        ]);
        let cport = Port {
            role: Role::Positions,
            ty: TensorType::new(
                GraphShape(vec![Seqs.into(), Rows.into(), 2u64.into()]),
                DType::U32,
            ),
        };
        let [x, coords] = m.entry(
            EntryKind::Forward,
            [floats([Seqs, Rows, Heads, HeadDim]), cport],
        );
        m.finish([(Role::Logits, &x.mrope(&coords, 1e4, [4, 4, 0], false))])
    };
    for g in [graphs::partial_rope(&d, 32), mrope_g] {
        check_scope(&g, None, "rope:threads=64", None, Some(64), |p| {
            rule_threads(p, "rope", Some("rope"))
        });
    }
    // Lane-sum ahead scoped by plan Rows=3.
    let sum_g = {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 8),
            Dim::fixed(Hidden, 64),
        ]);
        let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, Hidden])]);
        m.finish([(Role::Logits, &x.center())])
    };
    let plan = lower(&sum_g, 0, &SIZES, &gpu_dev(Some("lane_sum"), None)).unwrap();
    let step = rule_step(&plan, "lane_sum", None);
    let key = |p: &Plan| rule_step(p, "lane_sum", None).kernel.load_key().unwrap();
    let base = key(&plan);
    let ahead = "lane_sum:ahead=2";
    check_scope(&sum_g, Some("lane_sum"), ahead, false, true, |p| {
        key(p) != base
    });
    // A 64-wide row is one partial trip.
    assert_eq!(step.kernel.load(32).unwrap().trips, 1.0);
}

#[test]
fn plan_rows_scoped() {
    let d = dims();
    // Gather, l2_clip, and view use plan Rows=3 (local rows=6).
    check_scope(
        &graphs::table(&d, 32, 16),
        None,
        "gather:vector=2",
        "plan_gather_x4".to_string(),
        "plan_gather_x2".to_string(),
        |p| step_entry(p, "gather"),
    );
    let clip_g = {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 8),
            Dim::fixed(HeadDim, 8),
        ]);
        let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, HeadDim])]);
        m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))])
    };
    check_scope(
        &clip_g,
        Some("lane_l2_clip"),
        "l2_clip:lane_min=8",
        "l2_clip",
        "lane_l2_clip",
        |p| p.steps[0].rule,
    );
    let view_g = {
        let m = Model::new(vec![
            Dim::bounded(Seqs, 4),
            Dim::bounded(Rows, 8),
            Dim::fixed(Hidden, 320),
        ]);
        let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, Hidden])]);
        m.finish([(Role::Logits, &x.slice(2, 1, 128))])
    };
    check_scope(
        &view_g,
        None,
        "view:contiguous_tile=256",
        "plan_strided_t4".to_string(),
        "plan_strided_t8".to_string(),
        |p| step_entry(p, "view"),
    );
}
