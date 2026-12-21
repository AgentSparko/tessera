//! Parity of one plan against the interpreter, for hand-written tests.

use super::trellis::{
    MoeFix, MoeSpec, assert_close, fill_f32, first_out, low, moe_dev, moe_graph, moe_pins,
    set_knobs,
};
use tessera_interp::Tensor;
use tessera_lower::form::{B128_F16_FORM, F16_FORM};
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Platform, Settings, Weight};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};

/// A CUDA platform at `arch` for cost-based lowering tests.
pub fn cuda_gpu(arch: &str) -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    }
}

/// The kernel name of each step.
pub fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// The largest output gap to `want`. Indices must match.
pub fn gap(
    plan: Plan,
    settings: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
    want: &[Tensor],
) -> f32 {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    assert_eq!(got.len(), want.len(), "output count");
    let mut worst = 0.0f32;
    for (g_out, w_out) in got.iter().zip(want) {
        let diff = match (g_out.indices(), w_out.indices()) {
            (Ok(a), Ok(b)) if a == b => 0.0,
            (Ok(_), Ok(_)) => f32::INFINITY,
            _ => max_abs_diff(g_out.floats().unwrap(), w_out.floats().unwrap()),
        };
        if diff.is_nan() || diff > worst {
            worst = diff;
        }
    }
    worst
}

/// Pins up/gate/down weights to `fname` and scales to compact forms.
pub fn compact_scale_pins(fname: &str, bf16: bool) -> Pins {
    moe_pins(fname, bf16)
        .pin("su", B128_F16_FORM)
        .pin("su.gate", B128_F16_FORM)
        .pin("sv.down", B128_F16_FORM)
        .pin("sv", F16_FORM)
        .pin("sv.gate", F16_FORM)
        .pin("su.down", F16_FORM)
}

/// Checks compact scale GPU parity against expanded F32 scales.
pub fn check_compact_parity(
    ctx: &(Settings, Platform),
    spec: MoeSpec,
    fname: &str,
    cases: &[(usize, &str, &[&str])],
) {
    let g = moe_graph(spec, None);
    let mut rng = Noise(0xB401);
    let base = MoeFix::make(spec, fname, 1, true, [1.0, 0.25, 1.0], &mut rng);
    let dup = |w: &Weight| match w {
        Weight::Floats(t) => Weight::Floats(t.clone()),
        Weight::Packed(f, b) => Weight::Packed(*f, b.clone()),
        Weight::Filed(f, p) => Weight::Filed(*f, p.clone()),
    };
    let (mut f32_w, mut cmp_w) = (Vec::new(), Vec::new());
    for (i, w) in base.loads.iter().enumerate() {
        let sf = [1, 4, 8]
            .contains(&i)
            .then_some(B128_F16_FORM)
            .or_else(|| [2, 5, 7].contains(&i).then_some(F16_FORM));
        if let Some(form) = sf {
            let b = form.pack(base.ref_w[i].floats().unwrap());
            f32_w.push(Weight::Floats(Tensor::f32(
                base.ref_w[i].shape.clone(),
                form.unpack_all(&b),
            )));
            cmp_w.push(Weight::Packed(form, b));
        } else {
            f32_w.push(dup(w));
            cmp_w.push(dup(w));
        }
    }
    for &(rows, rule, knobs) in cases {
        let mut d0 = moe_dev(&ctx.1, Compute::Bf16, fname, spec.bf16_io);
        let mut d1 = Device::default()
            .on(ctx.1.clone())
            .with_compute(Compute::Bf16)
            .pinned(compact_scale_pins(fname, spec.bf16_io));
        set_knobs(&mut d0, rule, knobs.iter().copied());
        set_knobs(&mut d1, rule, knobs.iter().copied());
        let (p0, p1) = (low(&g, rows as u64, &d0), low(&g, rows as u64, &d1));
        assert!(
            p1.steps.iter().any(|s| s.rule == rule)
                && p1.steps.iter().all(|s| s.kernel.name() != "widen")
        );
        let picks: Vec<u32> = (0..rows * spec.top_k)
            .map(|i| (i % spec.experts) as u32)
            .collect();
        let wts: Vec<f32> = (0..rows * spec.top_k)
            .map(|i| 0.2 + 0.1 * (i % 5) as f32)
            .collect();
        let inputs = [
            fill_f32(vec![rows, spec.hidden], 0.5, &mut rng),
            Tensor::u32(vec![rows, spec.top_k], picks),
            Tensor::f32(vec![rows, spec.top_k], wts),
        ];
        let go = |pl, ws: &[Weight]| {
            let mut r = open(pl, &ctx.0).unwrap();
            for (i, w) in (0u32..).zip(ws) {
                r.load_weight(i, w).unwrap();
            }
            first_out(&mut *r, &inputs)
        };
        assert_close(rule, &go(p1, &cmp_w), &go(p0, &f32_w), (1e-4, 0.99999));
    }
}
