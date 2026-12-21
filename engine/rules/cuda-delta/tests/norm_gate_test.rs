//! Norm gate and post-norm checks on crafted inputs.

use tessera_cuda_delta as _;
use tessera_fused as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Bf16};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rule_cases::testing::{run_floats, to_f32};
use tessera_testkit::graphs::{NormGate, norm_gate};
use tessera_testkit::{Noise, max_abs_diff};

const PROBES: [u32; 8] = [
    0x3f80_8000,
    0x3f81_8000,
    0xbf80_8000,
    0xbf81_8000,
    0x7f7f_0000,
    0x7f7f_c000,
    0xff7f_c000,
    0,
];

/// One row through a sigmoid norm gate of weight `w`.
fn go(s: &Settings, pins: Pins, eps: f32, ins: [Vec<f32>; 3]) -> Vec<f32> {
    let [w, x, z] = ins;
    let width = w.len();
    let g = norm_gate(&NormGate {
        heads: 1,
        width: width as u64,
        act: Act::Sigmoid,
        eps,
        bf16: false,
        expose_norm: false,
        max_rows: 2048,
    });
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(s).pinned(pins)).unwrap();
    assert_eq!(plan.steps.len(), 1);
    let row = |v| Tensor::f32(vec![1, 1, width], v);
    let got = run_floats(plan, s, &[Tensor::f32(vec![width], w)], &[row(x), row(z)]);
    to_f32(&got)
}

/// Bf16 outputs round half to even and saturate.
#[test]
fn bf16_rounding() {
    let Some(s) = cuda_settings() else { return };
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let pins = pins.pin("norm", F32_FORM);
    let w: Vec<f32> = (0..128).map(|i| f32::from_bits(PROBES[i % 8])).collect();
    let got = go(&s, pins, 0.0, [w.clone(), vec![1.0; 128], vec![100.0; 128]]);
    for (g, w) in got.iter().zip(&w) {
        assert_eq!(g.to_bits(), u32::from(Bf16::from(*w).0) << 16);
    }
}

/// Huge, tiny, NaN and inf rows follow the norm.
#[test]
fn extreme_rows() {
    let Some(s) = cuda_settings() else { return };
    let pins = Pins::default().pin("norm", F32_FORM);
    for wl in [128usize, 256] {
        let (z, one) = (vec![0.0; wl], vec![1.0; wl]);
        for (scale, eps) in [(1e20, 1e-6), (3e38, 1e-6), (1e-22, 0.0), (1e-20, 0.0)] {
            let got = go(
                &s,
                pins.clone(),
                eps,
                [one.clone(), vec![scale; wl], z.clone()],
            );
            assert!(got.iter().all(|v| v.is_finite() && (v - 0.5).abs() < 1e-5));
        }
        let got = go(
            &s,
            pins.clone(),
            1e-6,
            [vec![3e38; wl], vec![0.5; wl], z.clone()],
        );
        let near = |v: &f32| v.is_finite() && ((v - 1.5e38) / 1.5e38).abs() <= 1e-5;
        assert!(got.iter().all(near), "huge weight");
        let (mut nan, mut inf) = (vec![1.0; wl], vec![1.0; wl]);
        (nan[wl - 7], inf[17]) = (f32::NAN, f32::INFINITY);
        let got = go(&s, pins.clone(), 1e-6, [one.clone(), nan, z.clone()]);
        assert!(got.iter().all(|v| v.is_nan()));
        let got = go(&s, pins.clone(), 1e-6, [one.clone(), inf, z.clone()]);
        assert!(got[17].is_nan() && got.iter().enumerate().all(|(i, &v)| i == 17 || v == 0.0));
    }
}

/// Fused pre-scale, RMSNorm, residual add, and scalar multiply parity.
#[test]
fn norm_post_cuda_parity() {
    use tessera_graph::{Dim, DimName::Hidden, EntryKind, Role};
    use tessera_testkit::graphs::floats;
    use tessera_trace::{Model, Norm, Scalar, Weights, declare};
    #[derive(Weights)]
    struct Pw {
        #[shape(Hidden)]
        w: Norm,
        #[shape()]
        s: Scalar,
    }
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(9057);
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::guess(&s).pinned(pins);
    let d0 = dev.clone().without("norm_post_cuda");
    let fp = || floats([Rows, Hidden]);
    for (mode, rows, w, want_k) in [
        (0u8, 128, 512, "norm_add_scale_cuda"),
        (1, 16, 512, "norm_add_cuda"),
        (2, 130, 512, "scale_norm_cuda"),
        (0, 73, 2048, "norm_add_scale_cuda"),
    ] {
        let dims = vec![
            Dim::bounded(Rows, rows as u64),
            Dim::fixed(Hidden, w as u64),
        ];
        let m = Model::new(dims);
        let pw: Pw = declare(&m);
        let [y, res] = m.entry(EntryKind::Forward, [fp(), fp()]);
        let out = match mode {
            0 => res.add(&y.rms_norm(&pw.w, 1e-6)).mul_scalar(&pw.s),
            1 => res.add(&y.rms_norm(&pw.w, 1e-6)),
            _ => y.scale((w as f32).powf(-0.5)).rms_norm(&pw.w, 1e-6),
        };
        let g = m.finish([(Role::Logits, &out)]);
        let d = [(Rows, rows as u64)];
        let p1 = lower(&g, 0, &d, &dev).unwrap();
        let p0 = lower(&g, 0, &d, &d0).unwrap();
        assert!(p1.steps.iter().any(|st| st.kernel.name() == want_k));
        let ws = [rng.scaled(&[w], false, 1.0), rng.scaled(&[1], false, 0.5)];
        let x = rng.scaled(&[rows, w], false, 1.0);
        let xs = [x.clone(), x];
        let wn = &ws[..1 + usize::from(mode == 0)];
        let (a, b) = (
            to_f32(&run_floats(p1, &s, wn, &xs)),
            to_f32(&run_floats(p0, &s, wn, &xs)),
        );
        assert!(max_abs_diff(&a, &b) <= 2e-2);
    }
}
