//! Intel Xe2 DPAS matmul lowering and parity tests.

use std::sync::Mutex;
use tessera_gpukit::testing;
use tessera_intel_linear::testutil as harness;

static BF16_V2_ENV: Mutex<()> = Mutex::new(());

fn lock_env() -> std::sync::MutexGuard<'static, ()> {
    BF16_V2_ENV.lock().unwrap_or_else(|e| e.into_inner())
}

struct EnvReset;

impl Drop for EnvReset {
    #[allow(clippy::disallowed_methods)]
    fn drop(&mut self) {
        unsafe {
            std::env::remove_var("TESSERA_DISABLE_MM_BF16_V2");
            std::env::remove_var("TESSERA_DISABLE_MM_SMALLK");
        }
    }
}

/// Every form reaches the XMX tile above its floor.
#[test]
fn xe2_selection() {
    harness::xe2_selection();
}

/// Knob scopes bind to their own rows.
#[test]
fn xe2_plan_rows_scope() {
    harness::xe2_plan_rows_scope();
}

/// DPAS tiles match the CPU reference.
#[test]
fn dpas_hardware_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::dpas_hardware_parity();
    }
}

/// GEMV tiles match the CPU reference.
#[test]
fn gemv_hardware_parity() {
    if testing::intel_requested() {
        testing::require_gpu();
        harness::gemv_hardware_parity();
    }
}

/// n=24 prefill picks the narrow XMX tiles.
#[test]
fn n24_picks_narrow_tiles() {
    let _env = lock_env();
    harness::n24_picks_narrow_tiles();
}

/// Narrow tiles match the CPU reference.
#[test]
fn n24_tile_parity() {
    if testing::intel_requested() {
        let _env = lock_env();
        testing::require_gpu();
        harness::n24_tile_parity();
    }
}

/// Static sb bounds hold for each tile.
#[test]
fn mm_smem_bounds_hold() {
    harness::mm_smem_bounds_hold();
}

/// The E8M0 fold keeps every staged bit.
#[test]
fn mxfp8_scale_fold_exact() {
    harness::mxfp8_scale_fold_exact();
}

/// Large-M MXFP8 rides the dense tile.
#[test]
fn mxfp8_prefill_dense_tile() {
    harness::mxfp8_prefill_dense_tile();
}

/// Each tile fits the 0xe223 budgets.
#[test]
fn narrow_tiles_compile_gate() {
    let _env = lock_env();
    harness::narrow_tiles_compile_gate();
}

/// The bf16 floor closes the gap between rules.
#[test]
fn bf16_floor_gap() {
    harness::bf16_floor_gap();
}

/// Narrow short-K Coop shapes stay on GEMV.
#[test]
fn gemv_narrow_coop_lowering() {
    harness::gemv_narrow_coop_lowering();
}

/// Shallow-K wide-N BF16 routes uniformly to Tile::R16.
#[test]
fn mm_smallk_routing() {
    let (_env, _reset) = (lock_env(), EnvReset);
    harness::mm_smallk_gate();
}

fn bf16_inputs(
    rng: &mut tessera_testkit::Noise,
    m: usize,
    n: usize,
    k: usize,
) -> (
    tessera_interp::Tensor,
    tessera_interp::Tensor,
    tessera_interp::Tensor,
) {
    use tessera_graph::{Bf16, DType};
    use tessera_interp::Tensor;

    let bf16 = harness::named("bf16").unwrap();
    let vals = bf16.roundtrip(&(0..m * k).map(|_| rng.draw()).collect::<Vec<_>>());
    let x_bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| Bf16::from(v).0.to_le_bytes())
        .collect();
    let x = Tensor::from_bytes(vec![m, k], DType::Bf16, &x_bytes);
    let x_ref = Tensor::f32(vec![m, k], vals);
    let w = Tensor::f32(
        vec![n, k],
        bf16.roundtrip(&(0..n * k).map(|_| rng.draw() * 0.5).collect::<Vec<_>>()),
    );
    (x, x_ref, w)
}

/// BF16 v2 lowering and kill switch checks.
#[test]
#[allow(clippy::disallowed_methods)]
fn mm_bf16_lower() {
    use tessera_gpukit::backend::Backend;
    use tessera_graph::{DType, Dim, DimName::Rows};
    use tessera_interp::run;
    use tessera_lower::{Compute, Source, lower};
    use tessera_testkit::Noise;
    use tessera_testkit::graphs::{linear, with_bf16_x};

    let (_env, _reset) = (lock_env(), EnvReset);
    let bf16 = harness::named("bf16").unwrap();
    let dev = harness::Device::default()
        .on(harness::b70_platform())
        .pinned(harness::Pins::all(bf16).activations(bf16))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0xb70f);
    let check = |m: u64, n: usize, k: usize, v2: bool, slm: usize, split: bool, rng: &mut Noise| {
        let base = linear(&[Dim::bounded(Rows, 1024)], k as u64, n as u64);
        let plan = lower(&with_bf16_x(base.clone()), 0, &[(Rows, m)], &dev).unwrap();
        let (x, x_ref, w) = bf16_inputs(rng, m as usize, n, k);
        assert_eq!(x.dtype(), plan.inputs[0].form.dtype());
        assert_eq!(plan.outputs[0].slot.form.dtype(), DType::F32);
        assert_eq!(plan.steps.len() > 1, split);
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_mm_bf16")
            .unwrap();
        assert_eq!(step.kernel.needs().group_bytes, slm);
        assert_eq!(step.kernel.entry().ends_with("_v1"), !v2);
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert!(text[Backend::Intel].contains(if v2 {
            "#define BF16_V2 1"
        } else {
            "#define BF16_V2 0"
        }));
        if v2 && m == 19 {
            let want = run(
                &base,
                std::slice::from_ref(&w),
                0,
                std::slice::from_ref(&x_ref),
            )
            .unwrap();
            assert_eq!(want[0].floats().unwrap().len(), m as usize * n);
        }
    };
    unsafe { std::env::remove_var("TESSERA_DISABLE_MM_BF16_V2") };
    check(512, 1024, 128, true, 32_768, false, &mut rng);
    check(64, 128, 128, true, 16_384, false, &mut rng);
    check(19, 73, 128, true, 12_288, false, &mut rng);
    check(32, 256, 1024, true, 12_288, true, &mut rng);
    unsafe { std::env::set_var("TESSERA_DISABLE_MM_BF16_V2", "1") };
    check(512, 1024, 128, false, 33_792, false, &mut rng);
    check(64, 128, 128, false, 16_896, false, &mut rng);
    check(32, 256, 1024, false, 12_800, true, &mut rng);
}

/// BF16 v2 matches CPU reference and v1 on silicon.
#[test]
#[allow(clippy::disallowed_methods)]
fn mm_bf16_gpu() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    use tessera_graph::{Dim, DimName::Rows};
    use tessera_interp::run;
    use tessera_lower::{Compute, lower};
    use tessera_run_device::open;
    use tessera_testkit::graphs::{linear, with_bf16_x};
    use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

    let (_env, _reset) = (lock_env(), EnvReset);
    let (settings, plat) = harness::intel_gpu();
    let bf16 = harness::named("bf16").unwrap();
    let dev = harness::Device::default()
        .on(plat)
        .pinned(harness::Pins::all(bf16).activations(bf16))
        .with_compute(Compute::Bf16);
    let mut rng = Noise(0xb70f);
    for (m, n, k, tag, split) in [
        (512usize, 1024, 128, "r128x128", false),
        (64, 128, 128, "r64", false),
        (19, 73, 128, "r32", false),
        (32, 256, 1024, "r32", true),
    ] {
        let base = linear(&[Dim::bounded(Rows, 1024)], k as u64, n as u64);
        let g = with_bf16_x(base.clone());
        unsafe { std::env::remove_var("TESSERA_DISABLE_MM_BF16_V2") };
        let p2 = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        assert_eq!(p2.steps.len() > 1, split, "{tag} split-K");
        assert!(
            p2.steps
                .iter()
                .any(|s| s.kernel.entry().contains(tag) && !s.kernel.entry().ends_with("_v1"))
        );
        unsafe { std::env::set_var("TESSERA_DISABLE_MM_BF16_V2", "1") };
        let p1 = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        unsafe { std::env::remove_var("TESSERA_DISABLE_MM_BF16_V2") };
        assert!(p1.steps.iter().any(|s| s.kernel.entry().ends_with("_v1")));
        let (x, x_ref, w) = bf16_inputs(&mut rng, m, n, k);
        assert_eq!(x.dtype(), p2.inputs[0].form.dtype());
        let want = run(
            &base,
            std::slice::from_ref(&w),
            0,
            std::slice::from_ref(&x_ref),
        )
        .unwrap();
        let run_p = |p| {
            let mut r = open(p, &settings).unwrap();
            r.load(0, w.view()).unwrap();
            r.run(&[x.view()]).unwrap().remove(0)
        };
        let (g2, g1) = (run_p(p2), run_p(p1));
        let (a2, a1, wr) = (
            g2.floats().unwrap(),
            g1.floats().unwrap(),
            want[0].floats().unwrap(),
        );
        assert!(cosine_f32(a2, wr) >= 0.9999, "{tag} vs cpu");
        assert!(cosine_f32(a2, a1) >= 0.99999, "{tag} vs v1 cos");
        assert!(max_abs_diff(a2, a1) <= 1e-2, "{tag} vs v1 diff");
    }
}
