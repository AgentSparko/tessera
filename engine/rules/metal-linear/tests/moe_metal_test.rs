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

const FORMS: [&str; 11] = [
    "f32",
    "bf16",
    "f16",
    "fp8",
    "mxfp8",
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

/// Bare picked matmul, optionally slicing `offset..offset + slice_n`.
fn bare_picked(experts: u64, k: u64, stride: u64, slice: Option<(u64, u64)>, top_k: u64) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 512),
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
    let out = x.matmul_rows(&picked);
    m.finish([(Role::Logits, &out)])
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
