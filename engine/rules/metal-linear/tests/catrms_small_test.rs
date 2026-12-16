mod common;

use common::*;
use tessera_graph::Act;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Plan, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Graph;

const KERNEL: &str = "tiled_metal_cat_rms_bf16";

/// Cat-rms graph. `post`: 0 plain, 1 tanh, 2 sigmoid.
fn cat_rms_graph(ka: u64, kb: u64, n: u64, slots: u64, eps: f32, post: u32) -> Graph {
    let act = [None, Some(Act::Tanh), Some(Act::Sigmoid)][post as usize];
    concat_k(64, [ka, kb, n], slots, Some(eps), act)
}

/// The plan for `g`: one small cat-rms step.
fn small_plan(g: &Graph, rows: u64, dev: &Device) -> Plan {
    let plan = lower(g, 0, &[(Rows, rows)], dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{rows} rows");
    assert_eq!(plan.steps[0].kernel.name(), KERNEL);
    plan
}

/// A bf16 GPU device with bfloat Metal, if any.
fn bf16_metal() -> Option<(tessera_lower::Settings, Device)> {
    let settings = any_gpu()?;
    let dev = Device::guess(&settings)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    let bfloat = dev.platform.backend == "metal" && dev.platform.limits.msl_bfloat;
    bfloat.then_some((settings, dev))
}

#[test]
fn small_catrms_parity() {
    let Some((settings, dev)) = bf16_metal() else {
        return;
    };
    let mut draws = Noise(509);
    for (m_rows, n_cols, slots_n, post, expect_entry) in [
        (1u64, 64u64, 1u64, 0u32, "tiled_metal_catrms_small_128"),
        (2, 64, 24, 1, "tiled_metal_catrms_small_128"),
        (4, 64, 1, 2, "tiled_metal_catrms_small_64"),
        (4, 64, 24, 0, "tiled_metal_catrms_small_64"),
        (8, 64, 24, 1, "tiled_metal_catrms_small_64"),
        (16, 64, 24, 0, "tiled_metal_catrms_small_64"),
        (4, 128, 1, 0, "tiled_metal_catrms_small_64"),
    ] {
        let (ka, kb) = (256u64, 192u64);
        let g = cat_rms_graph(ka, kb, n_cols, slots_n, 1e-6, post);
        let plan = small_plan(&g, m_rows, &dev);
        assert_eq!(plan.steps[0].kernel.source().entry(), expect_entry);
        let w = draws.tensor(vec![n_cols as usize, (ka + kb) as usize]);
        let wt = [rounded(BF16_FORM, &w)];
        let mut inps = Vec::new();
        for k in [ka as usize, kb as usize] {
            let mut shape = vec![m_rows as usize, k];
            if slots_n > 1 {
                shape.insert(1, slots_n as usize);
            }
            inps.push(draws.tensor(shape));
        }
        let want = run(&g, &wt, 0, &inps).unwrap();
        let got = run_floats(plan, &settings, &wt, &inps);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-2, "m={m_rows} n={n_cols} post={post} off={off:e}");
    }
}

#[test]
fn small_catrms_extreme() {
    let Some((settings, dev)) = bf16_metal() else {
        return;
    };
    let mut draws = Noise(733);
    // Scale-invariance across f32 sq overflow (1e25) and underflow (1e-25).
    let g = cat_rms_graph(128, 128, 64, 1, 0.0, 0);
    let plan = small_plan(&g, 4, &dev);
    let wt = [rounded(BF16_FORM, &draws.tensor(vec![64, 256]))];
    let raw = [draws.tensor(vec![4, 128]), draws.tensor(vec![4, 128])];
    let want = run(&g, &wt, 0, &raw).unwrap();
    for scale in [1e25f32, 1e-25f32] {
        let inps = raw.clone().map(|t| {
            let scaled = t.floats().unwrap().iter().map(|v| v * scale).collect();
            Tensor::f32(vec![4, 128], scaled)
        });
        let got = run_floats(plan.clone(), &settings, &wt, &inps);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-2, "scale={scale:e} off={off:e}");
    }
    // Raw dot overflow with finite normalized result.
    let g2 = cat_rms_graph(64, 64, 64, 1, 1e-6, 0);
    let p2 = small_plan(&g2, 4, &dev);
    let av = Tensor::f32(vec![4, 64], vec![2.0f32.powi(32); 4 * 64]);
    let bv = Tensor::f32(vec![4, 64], vec![0.0f32; 4 * 64]);
    let wv = [Tensor::f32(vec![64, 128], vec![2.0f32.powi(92); 64 * 128])];
    let inps = [av, bv];
    let want2 = run(&g2, &wv, 0, &inps).unwrap();
    let got2 = run_floats(p2, &settings, &wv, &inps);
    for (&gv, &wv) in got2
        .floats()
        .unwrap()
        .iter()
        .zip(want2[0].floats().unwrap())
    {
        assert!(gv.is_finite(), "small cat_rms overflowed");
        let rel = (gv - wv).abs() / wv.abs().max(1.0);
        assert!(rel < 1e-2, "got={gv} want={wv} rel={rel}");
    }
    // Sparse subnormal-square row: non-zero and zero weights.
    let g3 = cat_rms_graph(256, 64, 64, 1, 0.0, 0);
    let p3 = small_plan(&g3, 4, &dev);
    let mut a3 = vec![0.0f32; 4 * 256];
    for r in 0..4 {
        a3[r * 256] = 2e-22f32;
    }
    let a3t = Tensor::f32(vec![4, 256], a3);
    let b3t = Tensor::f32(vec![4, 64], vec![1.0f32; 4 * 64]);
    let mut w3 = vec![0.0f32; 64 * 320];
    for c in 0..64 {
        if c % 2 == 0 {
            w3[c * 320] = 1.5f32;
        }
    }
    let w3t = [Tensor::f32(vec![64, 320], w3)];
    let got3 = run_floats(p3, &settings, &w3t, &[a3t, b3t]);
    for (idx, &gv) in got3.floats().unwrap().iter().enumerate() {
        let want3 = if (idx % 64) % 2 == 0 { 24.0f32 } else { 0.0f32 };
        assert!(gv.is_finite(), "sparse subnormal non-finite at {idx}");
        assert!((gv - want3).abs() < 1e-2, "idx={idx} got={gv} want={want3}");
    }
    // Dense subnormal-square row, tiny eps, zero row, and subnormal max.
    for (xval, eps, want4) in [
        (3e-23f32, 0.0f32, 64.0f32),
        (1e-40f32, 0.0f32, 64.0f32),
        (f32::from_bits(1), 0.0f32, 64.0f32),
        (1e-21f32, 1e-42f32, 64.0f32 / 2.0f32.sqrt()),
        (1e-22f32, 1e-42f32, 6.4f32 / 1.01f32.sqrt()),
        (0.0f32, 1e-42f32, 0.0f32),
    ] {
        let g4 = cat_rms_graph(64, 64, 64, 1, eps, 0);
        let p4 = small_plan(&g4, 4, &dev);
        let a4 = Tensor::f32(vec![4, 64], vec![xval; 4 * 64]);
        let b4 = Tensor::f32(vec![4, 64], vec![1.0f32; 4 * 64]);
        let mut w4 = vec![0.0f32; 64 * 128];
        for c in 0..64 {
            w4[c * 128..c * 128 + 64].fill(1.0f32);
        }
        let w4t = [Tensor::f32(vec![64, 128], w4)];
        let got4 = run_floats(p4, &settings, &w4t, &[a4, b4]);
        for (idx, &gv) in got4.floats().unwrap().iter().enumerate() {
            assert!(gv.is_finite(), "x={xval:e} eps={eps:e} non-finite");
            assert!(
                (gv - want4).abs() < 5e-2,
                "x={xval:e} eps={eps:e} idx={idx} got={gv} want={want4}"
            );
        }
    }
}

#[test]
fn small_catrms_bounds() {
    let dev = Device::guess(&host())
        .on(m4_pro(true))
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16);
    for (m_rows, n_cols) in [(17u64, 64u64), (4, 192)] {
        let g = cat_rms_graph(128, 128, n_cols, 1, 1e-6, 0);
        let plan = lower(&g, 0, &[(Rows, m_rows)], &dev).unwrap();
        assert!(
            !names(&plan).contains(&KERNEL),
            "unexpected {KERNEL} for m={m_rows} n={n_cols}"
        );
    }
    for (m_rows, expect_entry) in [
        (1u64, "tiled_metal_catrms_small_128"),
        (2, "tiled_metal_catrms_small_128"),
        (4, "tiled_metal_catrms_small_64"),
        (16, "tiled_metal_catrms_small_64"),
    ] {
        let g = cat_rms_graph(128, 128, 64, 24, 1e-6, 0);
        let plan = small_plan(&g, m_rows, &dev);
        assert_eq!(plan.steps[0].kernel.source().entry(), expect_entry);
    }
}
