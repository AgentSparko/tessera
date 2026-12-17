//! Parity tests for fused depth attention residual kernels on Metal.

use tessera_kernels as _;
use tessera_metal_kernels as _;
use tessera_rule_cases::testing::m4_pro;

use tessera_graph::DimName::{Heads, Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, DimName, EntryKind, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::module;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Port, Weights};

const JOINED: DimName = DimName::named("Joined");
const QUERIES: DimName = DimName::named("Queries");

#[derive(Weights)]
struct Query {
    #[shape(Hidden, QUERIES)]
    q: Linear,
}

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn attn_res_graph(
    prev: u64,
    width: u64,
    queries: u64,
    rms_last: bool,
    transpose: bool,
) -> tessera_trace::Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(JOINED, prev * width),
        Dim::fixed(Heads, prev),
        Dim::fixed(Hidden, width),
        Dim::fixed(QUERIES, queries),
    ]);
    let w: Query = tessera_trace::declare(&m);
    let [joined, partial] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new([Rows, JOINED], DType::F32),
            },
            Port {
                role: Role::Logits,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            },
        ],
    );
    let depth = DimExpr::Const(prev + 1);
    let last = if rms_last { partial.rms(1e-6) } else { partial };
    let u_prev = joined.reshape(vec![Rows.into(), Heads.into(), Hidden.into()]);
    let s_prev = u_prev
        .matmul(&w.q)
        .reshape(vec![Rows.into(), DimExpr::Const(prev * queries)]);
    let s_last = last.matmul(&w.q);
    let scores =
        s_prev
            .concat(&s_last)
            .reshape(vec![Rows.into(), depth.clone(), DimExpr::Const(queries)]);
    let scale = (width as f32).sqrt().recip();
    let ordered = if transpose {
        scores.permute(&[0, 2, 1])
    } else {
        scores.reshape(vec![Rows.into(), DimExpr::Const(queries), depth.clone()])
    };
    let weights = ordered.scale(scale).softmax();
    let out = if queries > 1 {
        joined
            .concat(&last)
            .reshape(vec![Rows.into(), DimExpr::Const(1), depth, Hidden.into()])
            .expand(1, DimExpr::Const(queries))
            .mix(2, &weights)
    } else {
        let u = joined
            .concat(&last)
            .reshape(vec![Rows.into(), depth.clone(), Hidden.into()]);
        let one = weights
            .slice(1, 0u64, 1u64)
            .reshape(vec![Rows.into(), depth]);
        u.mix(1, &one)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn attn_res_matches() {
    let mut noise = Noise(211);
    let file = module("kernels/attn_res", tessera_lower::Backend::Metal).unwrap();
    let tunes = file.sweep();
    for &(rows, prev, width, queries, rms_last, q_bf16) in &[
        (7usize, 3usize, 128usize, 1usize, true, false),
        (5, 4, 256, 1, false, true),
        (6, 3, 128, 3, true, false),
        (4, 2, 2304, 3, true, true),
    ] {
        let g = attn_res_graph(prev as u64, width as u64, queries as u64, rms_last, true);
        let form = if q_bf16 { BF16_FORM } else { F32_FORM };
        let plan_dev = Device::guess(&host())
            .on(m4_pro(true))
            .pinned(Pins::all(form));
        let p = lower(&g, 0, &[(Rows, rows as u64)], &plan_dev).unwrap();
        let names: Vec<&str> = p.steps.iter().map(|s| s.kernel.name()).collect();
        let want_name = if queries == 3 {
            "attn_res_metal_n3"
        } else {
            "attn_res_metal"
        };
        assert_eq!(names, [want_name], "q={queries} bf16={q_bf16}: {names:?}");

        let inputs = vec![
            draw(vec![rows, prev * width], &mut noise),
            draw(vec![rows, width], &mut noise),
        ];
        let q_raw = draw(vec![queries, width], &mut noise);
        let qv = if q_bf16 {
            Tensor::f32(
                q_raw.shape.clone(),
                BF16_FORM.roundtrip(q_raw.floats().unwrap()),
            )
        } else {
            q_raw
        };
        let want = run(&g, std::slice::from_ref(&qv), 0, &inputs).unwrap();
        let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
            continue;
        };
        for tune in &tunes {
            let mut dev = Device::guess(&settings).pinned(Pins::all(form));
            for knob in tune {
                dev.knobs.parse(knob).unwrap();
            }
            if !can_run_attn_res(&dev) {
                continue;
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.backend == "metal" {
                let gpu_names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(
                    gpu_names,
                    [want_name],
                    "metal plan {tune:?} q={queries} bf16={q_bf16}: {gpu_names:?}"
                );
            }
            let case = format!("{tune:?} r={rows} p={prev} w={width} q={queries} rms={rms_last}");
            let want = want[0].floats().unwrap();
            check_run(plan, &settings, &qv, &inputs, want, q_bf16, &case);
        }
    }
}

fn check_run(
    plan: tessera_lower::Plan,
    settings: &tessera_lower::Settings,
    qv: &Tensor,
    inputs: &[Tensor],
    want: &[f32],
    q_bf16: bool,
    case: &str,
) {
    let mut runner = open(plan, settings).unwrap();
    runner.load(0, qv.view()).unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let got_vals = got.floats().unwrap();
    assert!(
        got_vals.iter().all(|v| v.is_finite()),
        "nonfinite output {case}"
    );
    let diff = max_abs_diff(got_vals, want);
    let tol = if q_bf16 { 5e-2 } else { 1e-4 };
    assert!(diff < tol, "{case}: {diff:e}");
}

fn can_run_attn_res(dev: &Device) -> bool {
    dev.platform.backend != "metal" || dev.platform.limits.msl_bfloat
}

fn has_attn_res(g: &tessera_trace::Graph, dev: &Device) -> bool {
    let Ok(p) = lower(g, 0, &[(Rows, 4)], dev) else {
        return false;
    };
    p.steps
        .iter()
        .any(|s| s.kernel.name().starts_with("attn_res_metal"))
}

#[test]
fn rejects_untransposed() {
    let dev = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(F32_FORM));
    assert!(
        has_attn_res(&attn_res_graph(2, 128, 3, true, true), &dev),
        "canonical transposed graph must match"
    );
    assert!(
        !has_attn_res(&attn_res_graph(2, 128, 3, true, false), &dev),
        "untransposed reshape must not match"
    );
}

#[test]
fn requires_bfloat() {
    let g = attn_res_graph(3, 128, 3, true, true);
    let mut plat = m4_pro(true);
    plat.limits.msl_bfloat = false;
    let dev = Device::guess(&host()).on(plat).pinned(Pins::all(F32_FORM));
    assert!(
        !can_run_attn_res(&dev),
        "metal without msl_bfloat must skip fused parity"
    );
    assert!(
        !has_attn_res(&g, &dev),
        "missing msl_bfloat must not select bfloat shader"
    );
    let capable = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(F32_FORM));
    assert!(
        can_run_attn_res(&capable),
        "metal with msl_bfloat must run fused parity"
    );
    assert!(has_attn_res(&g, &capable));
}
