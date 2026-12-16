//! Few-row Metal matmul: planning and GPU parity.

mod common;

use common::*;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Backend, Compute, Device, Pins, lower};
use tessera_metal_linear as _;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{Finish, linear_then};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

fn linear(k: u64, n: u64, finish: Finish) -> tessera_graph::Graph {
    linear_then(&[Dim::bounded(Rows, 64)], [k, n], finish)
}

fn apple() -> Device {
    let mut d = Device::guess(&host())
        .on(m4_pro(false))
        .pinned(Pins::all(BF16_FORM));
    d.compute = Compute::Exact;
    d
}

#[test]
fn fewrow_plans() {
    let plain: Finish = |_x, p| p;
    let kernels = |g: &tessera_graph::Graph, rows: u64, dev: &Device| -> Vec<&'static str> {
        names(&lower(g, 0, &[(Rows, rows)], dev).unwrap())
    };
    let (a, favored) = (apple(), apple().favoring("fewrow_metal"));
    let g0 = linear(2048, 4096, plain);
    for rows in [8u64, 9, 10, 12, 16, 24, 32] {
        assert_eq!(kernels(&g0, rows, &favored), ["fewrow_metal_bf16"]);
    }
    // Without favor the cost model picks plain and fused ops.
    let gt = linear(2048, 4096, |_x, p| p.act(Act::Tanh));
    let ga = linear(2048, 2048, |x, p| x.add(&p));
    for (g, rows) in [
        (&g0, 8),
        (&g0, 12),
        (&g0, 16),
        (&g0, 32),
        (&gt, 8),
        (&gt, 24),
        (&ga, 8),
    ] {
        assert_eq!(kernels(g, rows, &a), ["fewrow_metal_bf16"]);
    }
    // Seven rows and an unaligned depth stay elsewhere.
    for (g, rows) in [(&g0, 7), (&linear(2056, 4096, plain), 16)] {
        assert!(!kernels(g, rows, &favored).contains(&"fewrow_metal_bf16"));
    }
    // Higher `min_rows` still gates rows below it.
    let ten = tuned(&favored, &["fewrow_metal:min_rows=10"]);
    assert!(!kernels(&g0, 9, &ten).contains(&"fewrow_metal_bf16"));
    let mut bf16 = a;
    bf16.compute = Compute::Bf16;
    assert_eq!(kernels(&g0, 24, &bf16), ["fewrow_metal_bf16"]);
    // Plan Rows (24) wins over local rows (12).
    let g = tessera_testkit::freeze_local_rows(g0, 12);
    for (spec, want) in [
        ("fewrow_metal:min_rows=16,rows=24,chip=apple9", false),
        ("fewrow_metal:min_rows=16,rows=12,chip=apple9", true),
    ] {
        let d = tuned(&favored, &[spec]);
        assert_eq!(
            kernels(&g, 24, &d).contains(&"fewrow_metal_bf16"),
            want,
            "{spec}"
        );
    }
}

#[test]
fn fewrow_matches_interp() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    // AMD GPUs under Metal have no matrix unit.
    if Device::guess(&settings).platform.tile().is_none() {
        return;
    }
    let mut draws = Noise(173);
    let check =
        |g: &tessera_graph::Graph, w: &[Tensor], x: Tensor, dev: &Device, entry: &str, tol: f32| {
            let x = [x];
            let want = run(g, w, 0, &x).unwrap();
            let plan = lower(g, 0, &[(Rows, x[0].shape[0] as u64)], dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "fewrow_metal_bf16");
            assert_eq!(plan.steps[0].kernel.source().entry(), entry);
            let got = run_floats(plan, &settings, w, &x);
            let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
            let scale = wv.iter().fold(1f32, |a, v| a.max(v.abs()));
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(gv, wv) <= tol * scale);
        };
    let mut base = Device::guess(&settings)
        .favoring("fewrow_metal")
        .pinned(Pins::all(BF16_FORM));
    base.compute = Compute::Exact;
    for (k, n) in [(2048u64, 300u64), (256, 4096), (96, 301), (288, 5)] {
        let g = linear(k, n, |_x, p| p);
        let ws = [rounded(
            BF16_FORM,
            &draws.tensor(vec![n as usize, k as usize]),
        )];
        for rows in [8usize, 9, 12, 16, 17, 24, 32] {
            let x = draws.tensor(vec![rows, k as usize]);
            let tile = rows.next_multiple_of(8);
            for (spec, cols, splits) in [
                (&[][..], 16, 8),
                (&["cols=32"], 32, 8),
                (&["splits=4"], 16, 4),
                (&["cols=32", "splits=4"], 32, 4),
            ] {
                let knobs: Vec<_> = spec.iter().map(|k| format!("fewrow_metal:{k}")).collect();
                let dev = tuned(&base, &knobs);
                let e = format!("fewrow_metal_{tile}_{cols}_{splits}");
                check(&g, &ws, x.clone(), &dev, &e, 1e-5);
            }
        }
    }
    // Fused post-ops match CPU on Metal.
    let ws = [rounded(BF16_FORM, &draws.tensor(vec![256, 256]))];
    let fins: [Finish; 4] = [
        |_x, p| p.act(Act::Tanh),
        |_x, p| p.act(Act::Silu),
        |x, p| x.add(&p),
        |x, p| p.act(Act::Silu).mul(x),
    ];
    for fin in fins {
        let g = linear(256, 256, fin);
        for rows in [8usize, 16] {
            let x = draws.tensor(vec![rows, 256]);
            let e = format!("fewrow_metal_{rows}_16_8_p");
            check(&g, &ws, x, &base, &e, 1e-4);
        }
    }
}
