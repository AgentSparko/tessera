//! Native Metal coalesced picked MoE matmul against the CPU interpreter.

mod common;

use common::*;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, Seqs, TopK};
use tessera_graph::{DType, Dim, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, fill, graphs, max_abs_diff, weights};
use tessera_trace::{Linears, Model, Weights};

const FORMS: [&str; 12] = [
    "f32",
    "bf16",
    "f16",
    "fp8",
    "mxfp8",
    "mxfp4",
    "q8_0",
    "int4_g32",
    "q4_0",
    "rocmfp4",
    "rocmfp4_fast",
    "rocmfp2",
];

#[derive(Weights)]
struct Bank {
    #[shape(Experts, Hidden, Ffn)]
    w: Linears,
}

/// Bare picked matmul with optional slice and ReLU^2 post-op.
fn bare_picked_post(
    experts: u64,
    k: u64,
    stride: u64,
    slice: Option<(u64, u64)>,
    top_k: u64,
    post: Option<f32>,
) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 4096),
        Dim::fixed(Experts, experts),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, stride),
    ];
    if top_k > 1 {
        dims.push(Dim::fixed(TopK, top_k));
    }
    let m = Model::new(dims);
    let bank: Bank = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = if top_k > 1 {
        TensorType::new([Rows, TopK], DType::U32)
    } else {
        TensorType::new([Rows], DType::U32)
    };
    let [x, ids] = m.entry(EntryKind::Forward, [logits(x_ty), logits(id_ty)]);
    let picked = match slice {
        Some((off, len)) => m.pick(&bank.w.rows(off, len), &ids),
        None => m.pick(&bank.w, &ids),
    };
    let mut out = x.matmul_rows(&picked);
    if let Some(cap) = post {
        if cap > 0.0 {
            out = out
                .scale(cap.recip())
                .act(tessera_graph::Act::Tanh)
                .scale(cap);
        }
        let r = out.act(tessera_graph::Act::Relu);
        out = r.mul(&r);
    }
    m.finish([(Role::Logits, &out)])
}

fn bare_picked(experts: u64, k: u64, stride: u64, slice: Option<(u64, u64)>, top_k: u64) -> Graph {
    bare_picked_post(experts, k, stride, slice, top_k, None)
}

/// Metal runs only.
fn metal_runs() -> Vec<Settings> {
    let metal = |s: &Settings| Device::guess(s).platform.backend == "metal";
    runs().into_iter().filter(metal).collect()
}

/// `g`'s weights drawn and rounded through `form`.
fn kept(g: &Graph, form: &dyn Load, rng: &mut Noise) -> Vec<Tensor> {
    weights(g, rng).iter().map(|t| rounded(form, t)).collect()
}

/// Noise rows for `g`, then `top_k` ids per row.
fn picked_inputs(g: &Graph, rows: u64, top_k: u64, ids: Vec<u32>, rng: &mut Noise) -> [Tensor; 2] {
    let x = fill(g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], rng).unwrap();
    let mut shape = vec![rows as usize];
    if top_k > 1 {
        shape.push(top_k as usize);
    }
    [x, Tensor::u32(shape, ids)]
}

/// The outputs of `plan` and of the CPU.
fn outputs(
    settings: &Settings,
    plan: tessera_lower::Plan,
    g: &Graph,
    kept: &[Tensor],
    ins: &[Tensor],
) -> (Vec<f32>, Vec<f32>) {
    let want = run(g, kept, 0, ins).unwrap().remove(0);
    let got = run_floats(plan, settings, kept, ins);
    (
        got.floats().unwrap().to_vec(),
        want.floats().unwrap().to_vec(),
    )
}

/// The largest diff over the reference peak, at least 1.
fn scaled_off(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
    max_abs_diff(got, want) / scale
}

#[test]
fn routed_matches_cpu() {
    let sizes = [(Seqs, 2), (Rows, 7)];
    let bounded = vec![Dim::bounded(Seqs, 4), Dim::bounded(Rows, 16)];
    let g = graphs::routed(&bounded, [4, 64, 96]);
    let mut rng = Noise(41);
    let drawn = weights(&g, &mut rng);
    let input = [fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut rng).unwrap()];
    for settings in metal_runs() {
        for name in FORMS {
            let form = named(name).unwrap();
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let kept: Vec<Tensor> = drawn.iter().map(|t| rounded(form, t)).collect();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let moe = names(&plan)
                .iter()
                .filter(|n| n.starts_with("moe_metal"))
                .count();
            assert_eq!(moe, 2, "{name}: expected 2 moe_metal steps");
            let (got, want) = outputs(&settings, plan, &g, &kept, &input);
            let (off, cos) = (scaled_off(&got, &want), cosine_f32(&got, &want));
            assert!(off < 1e-3 && cos > 0.9999, "{name}: off {off:e} cos {cos}");
        }
    }
}

#[test]
fn edges_match_cpu() {
    let mut rng = Noise(73);
    // Odd `k`, sliced columns, repeat, and out-of-range ids.
    let cases = [
        ("f32", 37u64, 50u64, Some((7u64, 19u64)), 3u64),
        ("bf16", 65, 48, Some((5, 31)), 2),
        ("f16", 3, 20, None, 1),
        ("fp8", 131, 35, Some((3, 17)), 2),
        ("mxfp8", 64, 48, Some((8, 25)), 2),
        ("mxfp4", 64, 48, Some((8, 25)), 2),
        ("q8_0", 96, 48, Some((4, 33)), 3),
        ("int4_g32", 64, 40, Some((6, 19)), 2),
        ("rocmfp4", 64, 40, Some((6, 19)), 2),
        ("rocmfp4_fast", 64, 40, Some((6, 19)), 2),
        ("rocmfp2", 64, 40, Some((6, 19)), 2),
        ("q4_0", 128, 36, None, 2),
    ];
    for settings in metal_runs() {
        for (name, k, stride, slice, top_k) in cases {
            let (experts, rows) = (4u64, 5u64);
            let g = bare_picked(experts, k, stride, slice, top_k);
            let form = named(name).unwrap();
            let kept = kept(&g, form, &mut rng);
            let id_vals = (0..rows * top_k).map(|i| match i % 5 {
                4 => (experts + 2) as u32,
                v => v as u32,
            });
            let ins = picked_inputs(&g, rows, top_k, id_vals.collect(), &mut rng);
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let moe = names(&plan).iter().any(|n| n.starts_with("moe_metal"));
            assert!(moe, "{name}: expected moe_metal");
            let (got, want) = outputs(&settings, plan, &g, &kept, &ins);
            let off = max_abs_diff(&got, &want);
            assert!(off < 1e-3, "{name} k={k}: off {off:e}");
        }
    }
}

#[test]
fn moe_tx_matches_cpu() {
    let mut rng = Noise(91);
    let cases = [
        (32u64, 128u64, 512u64, 512u64, None, 4u64, true),
        (8, 32, 136, 180, Some((12u64, 140u64)), 4, false),
        (4, 80, 128, 256, Some((64, 192)), 1, false),
    ];
    for settings in metal_runs() {
        let device = Device::guess(&settings);
        if !device.platform.limits.tensor_ops {
            continue;
        }
        let form = named("bf16").unwrap();
        let base_dev = device.pinned(Pins::all(form)).with_compute(Compute::Bf16);
        for (experts, rows, k, stride, slice, top_k, unbarred) in cases {
            let g = bare_picked(experts, k, stride, slice, top_k);
            let kept = kept(&g, form, &mut rng);
            let id_vals = (0..(rows * top_k) as usize).map(|i| match i % 17 {
                16 => (experts + 1) as u32,
                _ => ((i * 7 + 3) % experts as usize) as u32,
            });
            let ins = picked_inputs(&g, rows, top_k, id_vals.collect(), &mut rng);
            let dev = match unbarred {
                true => base_dev.clone(),
                false => base_dev.clone().without("moe_metal_bf16"),
            };
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let names = names(&plan);
            let tx = names.contains(&"moe_metal_tx_bf16");
            assert!(tx, "experts={experts} rows={rows} k={k}: got {names:?}");
            let (got, want) = outputs(&settings, plan, &g, &kept, &ins);
            let (off, cos) = (scaled_off(&got, &want), cosine_f32(&got, &want));
            assert!(off < 2e-2 && cos > 0.9999, "k={k}: off {off:e} cos {cos}");
        }
    }
}

#[test]
fn moe_mxfp4_select() {
    let form = named("mxfp4").unwrap();
    let g_nano = bare_picked_post(512, 3072, 1024, None, 10, Some(7.0));
    let mut m5 = m5_max();
    m5.limits.msl_bfloat = true;
    let d_m5 = Device::guess(&Settings::default())
        .on(m5)
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16);
    assert_eq!(
        names(&lower(&g_nano, 0, &[(Rows, 1)], &d_m5).unwrap()),
        ["moe_metal_mxfp4"]
    );
    let p_pf = lower(&g_nano, 0, &[(Rows, 256)], &d_m5).unwrap();
    assert_eq!(names(&p_pf), ["picked_metal_group", "moe_metal_tx_mxfp4"]);
    assert_eq!(p_pf.steps[1].kernel.source().entry(), "pm_mxfp4_tx8");
    let p_pf16 = lower(&g_nano, 0, &[(Rows, 512)], &d_m5).unwrap();
    assert_eq!(p_pf16.steps[1].kernel.source().entry(), "pm_mxfp4_tx16");
    let d_m4 = Device::guess(&Settings::default())
        .on(m4_pro(false))
        .pinned(Pins::all(form));
    let p_m4 = lower(&g_nano, 0, &[(Rows, 256)], &d_m4).unwrap();
    assert_eq!(names(&p_m4), ["picked_metal_group", "moe_metal_pf_mxfp4"]);
    assert_eq!(p_m4.steps[1].kernel.source().entry(), "pm_mxfp4_pf8");
}

#[test]
fn moe_mxfp4_relu2() {
    let form = named("mxfp4").unwrap();
    let mut rng = Noise(109);
    let cases = [
        (4u64, 1u64, 96u64, 64u64, None, 1u64, Some(7.0f32)),
        (4, 4, 128, 80, Some((7, 53)), 2, Some(7.0)),
        (8, 8, 64, 72, None, 1, Some(0.0)),
        (8, 16, 128, 128, Some((5, 99)), 2, Some(7.0)),
        (8, 64, 128, 128, None, 2, Some(7.0)),
        (16, 512, 64, 160, Some((12, 140)), 1, Some(7.0)),
    ];
    for settings in metal_runs() {
        let base = Device::guess(&settings).pinned(Pins::all(form));
        for &(experts, rows, k, stride, slice, top_k, post) in &cases {
            let g = bare_picked_post(experts, k, stride, slice, top_k, post);
            let w = kept(&g, form, &mut rng);
            let ids = (0..(rows * top_k) as usize)
                .map(|i| match i % 19 {
                    18 => (experts + 1) as u32,
                    _ => ((i * 5 + 1) % experts as usize) as u32,
                })
                .collect();
            let ins = picked_inputs(&g, rows, top_k, ids, &mut rng);
            let modes = if rows >= 16 && base.platform.limits.tensor_ops {
                vec![Compute::Exact, Compute::Bf16]
            } else {
                vec![Compute::Exact]
            };
            for compute in modes {
                let dev = base.clone().with_compute(compute);
                let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                assert!(
                    plan.steps.iter().all(|s| s.rule != "map"),
                    "rows={rows} unfused {:?}",
                    names(&plan)
                );
                let (got, want) = outputs(&settings, plan, &g, &w, &ins);
                let (off, cos) = (scaled_off(&got, &want), cosine_f32(&got, &want));
                let tol = if compute == Compute::Bf16 { 5e-2 } else { 2e-3 };
                assert!(
                    off < tol && cos > 0.999,
                    "rows={rows} {compute:?}: off {off:e} cos {cos}"
                );
            }
        }
    }
}

#[test]
fn moe_rocmfpx_selects_metal() {
    let g = bare_picked(8, 256, 256, None, 2);
    let m4 = asked("metal", "apple9");
    for fname in ["rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let dev = Device::guess(&Settings::default())
            .on(m4.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(names(&plan), [format!("moe_metal_{fname}")]);
    }
}
