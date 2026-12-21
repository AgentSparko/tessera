//! Narrow matmul on exact, extreme and rounding inputs.

use tessera_cuda_mhc as _;
use tessera_graph::Bf16;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Plan, Settings, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rule_cases::testing::{bits, names, run_floats, to_f32};
use tessera_testkit::graphs::{Narrow, NarrowEpi, narrow};
use tessera_testkit::max_abs_diff;

fn spec(epi: NarrowEpi) -> Narrow {
    Narrow {
        k: 64,
        n: 4,
        epi,
        prep: false,
        batch: 0,
        keep_product: false,
        max_rows: 4096,
    }
}

fn plan(g: &tessera_graph::Graph, rows: usize, pins: Pins, s: &Settings) -> Plan {
    let plan = lower(g, 0, &[(Rows, rows as u64)], &Device::guess(s).pinned(pins)).unwrap();
    assert!(names(&plan).contains(&"cuda_mm_bf16_narrow"));
    plan
}

fn gpu_out(plan: Plan, s: &Settings, w: &Tensor, ins: &[Tensor]) -> Vec<f32> {
    to_f32(&run_floats(plan, s, std::slice::from_ref(w), ins))
}

fn bf16(v: f32) -> f32 {
    f32::from(Bf16::from(v))
}

/// Fp32 range stays bit-exact. Huge inputs avoid NaN.
#[test]
fn exact_range() {
    let Some(s) = cuda_settings() else { return };
    let g = narrow(&spec(NarrowEpi::Plain));
    for rows in [4usize, 64] {
        let mut x = vec![0.0f32; rows * 64];
        for r in 0..rows {
            x[r * 64..r * 64 + 4].copy_from_slice(&[131072.0, 2.0f32.powi(-25), 1.0e38, -1.0]);
        }
        let mut w = vec![0.0f32; 4 * 64];
        [0, 1, 65, 128, 131, 194]
            .into_iter()
            .for_each(|i| w[i] = 1.0);
        let (x, w) = (Tensor::f32(vec![rows, 64], x), Tensor::f32(vec![4, 64], w));
        let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let got = gpu_out(plan(&g, rows, Pins::all(BF16_FORM), &s), &s, &w, &[x]);
        assert_eq!(bits(&got), bits(want[0].floats().unwrap()), "rows={rows}");
    }
    use NarrowEpi::{HcInject, Relu, Sigmoid, Silu, Tanh};
    for epi in [HcInject, Sigmoid, Silu, Tanh, Relu] {
        let g = narrow(&spec(epi));
        let (mut x, mut w) = (vec![0.0f32; 4 * 64], vec![0.0f32; 4 * 64]);
        for i in 0..4 {
            x[i * 64] = if i % 2 == 0 { 1.0e38 } else { -1.0e38 };
            w[i * 64] = 1.0;
        }
        let (ins, w) = ([Tensor::f32(vec![4, 64], x)], Tensor::f32(vec![4, 64], w));
        let got = gpu_out(plan(&g, 4, Pins::all(BF16_FORM), &s), &s, &w, &ins);
        assert!(got.iter().all(|v| !v.is_nan()), "{epi:?}");
    }
}

/// Bf16 activations round at each stage boundary.
#[test]
fn bf16_rounding() {
    let Some(s) = cuda_settings() else { return };
    let g = narrow(&spec(NarrowEpi::HcInject));
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    for rows in [4usize, 40] {
        let x: Vec<f32> = (0..rows * 64)
            .map(|i| (((i / 64) * 7 + (i % 64) * 3) as f32 * 0.017).sin())
            .collect();
        let w: Vec<f32> = (0..4 * 64)
            .map(|i| bf16((((i / 64) * 13 + (i % 64) * 5) as f32 * 0.031).cos() * 0.25))
            .collect();
        let mut want = vec![0.0f32; rows * 4];
        for r in 0..rows {
            for c in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..64 {
                    acc = w[c * 64 + k].mul_add(x[r * 64 + k], acc);
                }
                let t = bf16(0.25 * bf16(acc));
                want[r * 4 + c] = 2.0 * bf16(1.0 / (1.0 + (-t).exp()));
            }
        }
        let ins = [Tensor::f32(vec![rows, 64], x)];
        let w = Tensor::f32(vec![4, 64], w);
        let got = gpu_out(plan(&g, rows, pins.clone(), &s), &s, &w, &ins);
        let off = max_abs_diff(&got, &want);
        assert!(off <= 1e-6, "rows={rows} off={off:e}");
    }
}
