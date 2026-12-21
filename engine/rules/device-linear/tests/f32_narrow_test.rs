//! Selection and parity tests for narrow F32 and BF16 GEMV/MM.
mod common;
use common::{cases, cuda_platform, floats_weight, parity, same, with_rms_x};
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::cuda_plat;
use tessera_testkit::Noise;
use tessera_testkit::graphs::linear;
type Cases<'a> = &'a [(usize, usize, usize, &'a str)];
/// `linear`, all F32 if `f32`, then optional RMS of x.
fn mm_graph(f32: bool, n: u64, k: u64, rms: Option<f32>) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    if f32 {
        for node in &mut g.nodes {
            node.ty.dtype = DType::F32;
        }
        g.weights[0].ty.dtype = DType::F32;
        g.entries[0].inputs[0].ty.dtype = DType::F32;
    }
    match rms {
        Some(eps) => with_rms_x(g, eps),
        None => g,
    }
}
fn form(f32: bool) -> &'static dyn tessera_lower::form::Load {
    if f32 { F32_FORM } else { BF16_FORM }
}
#[test]
fn narrow_selection() {
    let (gemv, mm) = ("fast_gemv_f32", "fast_mm_f32");
    let f32_rows = [(1, gemv), (64, mm), (2048, mm)];
    let (gemv, mm) = ("fast_gemv_bf16", "fast_mm_bf16");
    let bf16_rows = [(1, gemv), (2, mm), (6, mm), (16, mm), (32, mm)];
    for (f32, n, k, rmss, rows_want) in [
        (true, 8, 12288, &[None, Some(1e-5)][..], &f32_rows[..]),
        (false, 24, 16384, &[Some(1e-6)], &bf16_rows),
    ] {
        let dev = Device::default()
            .on(cuda_plat("sm_120", 188, 1792e9, 0))
            .pinned(Pins::all(form(f32)));
        let steps = |rms, rows| {
            let g = mm_graph(f32, n, k, rms);
            lower(&g, 0, &[(Rows, rows)], &dev).unwrap().steps
        };
        for &rms in rmss {
            for &(rows, want) in rows_want {
                let st = steps(rms, rows);
                let names: Vec<_> = st.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(names, [want], "rows={rows} rms={rms:?}");
            }
        }
        for eps in [f32::NAN, f32::INFINITY] {
            assert_eq!(steps(Some(eps), 1).len(), 2, "f32={f32} eps {eps} fused");
        }
        // Prefill rows stay on Tensor-Core path (unfused RMS + BF16 MM).
        assert!(f32 || steps(rmss[0], 128).len() >= 2);
    }
    // BF16 k%128 GEMV picks on sm_121, skips sm_75.
    let g_k128 = mm_graph(false, 2560, 640, None);
    let first = |plat, pins| {
        let dev = Device::default().on(plat).pinned(pins);
        let steps = lower(&g_k128, 0, &[(Rows, 1)], &dev).unwrap().steps;
        steps[0].kernel.name()
    };
    let (gb10, bf) = (cuda_plat("sm_121", 48, 273e9, 0), Pins::all(BF16_FORM));
    let want = "fast_gemv_bf16";
    assert_eq!(first(gb10, bf.clone().activations(BF16_FORM)), want);
    let mut sm75 = cuda_plat("sm_75", 40, 320e9, 0);
    sm75.row.as_mut().unwrap().bf16_tile = None;
    assert_ne!(first(sm75, bf), want);
}
fn run_cuda_cases(f32: bool, rms: Option<f32>, seed: u64, tol: f32, cases: Cases) {
    let Some((cfg, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(seed);
    for &(rows, n, k, want) in cases {
        let g = mm_graph(f32, n as u64, k as u64, rms);
        let dev = Device::guess(&cfg)
            .on(plat.clone())
            .pinned(Pins::all(form(f32)));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(f32 || plan.steps.len() == 1, "{want} unfused");
        assert_eq!(plan.steps[0].kernel.name(), want);
        let w = floats_weight(form(f32), vec![n, k], 0.1, &mut rng);
        let scale = if rms.is_some() { 0.2 } else { 0.1 };
        let x = same(vec![rows, k], scale, &mut rng);
        let (ws, xs) = ([w], [x]);
        let (_, diff) = parity(&cfg, plan, &g, &ws, &xs, false);
        assert!(diff < tol, "{want} rms={rms:?} {rows}x{n}x{k}: {diff:.3e}");
        if rms.is_none() {
            let mut pins_bf = Pins::all(form(f32));
            pins_bf.activations = BF16_FORM;
            let dev_bf = Device::guess(&cfg).on(plat.clone()).pinned(pins_bf);
            let plan_bf = lower(&g, 0, &[(Rows, rows as u64)], &dev_bf).unwrap();
            assert!(plan_bf.steps.iter().any(|s| s.kernel.name() == want));
            if !f32 {
                let (_, d_bf) = parity(&cfg, plan_bf, &g, &ws, &xs, true);
                assert!(d_bf < tol, "{want} bf16 {rows}x{n}x{k}: diff={d_bf:.3e}");
            }
        }
    }
}
#[test]
fn narrow_cuda_parity() {
    let (gemv, mm) = ("fast_gemv_f32", "fast_mm_f32");
    let plain = cases![
        (1, 8, 12288, gemv); (64, 8, 12288, mm); (16, 12, 1024, mm); (64, 12, 1024, mm);
        (64, 16, 1024, mm)
    ];
    run_cuda_cases(true, None, 2026, 1e-4, &plain);
    run_cuda_cases(true, Some(1e-5), 3031, 1e-4, &plain);
    let (gemv, mm) = ("fast_gemv_bf16", "fast_mm_bf16");
    let bf16 = [(1, 24, 16384, gemv), (6, 24, 16384, mm), (16, 24, 1024, mm)];
    run_cuda_cases(false, Some(1e-6), 4049, 2e-2, &bf16);
    run_cuda_cases(false, None, 5051, 2e-2, &[(1, 2560, 640, gemv)]);
}
