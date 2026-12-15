//! Selection and live Metal parity tests for Mamba-2 SSM kernels.

use tessera_metal_kernels as _;

use tessera_graph::DimName::Rows;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, COMMIT, Device, PEEK, Pick, Pins, Source, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ssm_step;
use tessera_testkit::{Noise, max_abs_diff};

fn metal_settings() -> Option<tessera_lower::Settings> {
    runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
}

fn entry_name(plan: &tessera_lower::Plan) -> &str {
    match plan.steps[0].kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed Metal source"),
    }
}

fn sample_batch(dims: [usize; 4], sl: Vec<u32>, pos: Vec<u32>, noise: &mut Noise) -> [Tensor; 7] {
    let [h, g, dk, dv] = dims;
    let r = sl.len();
    let draw = |n: usize, lo: f32, hi: f32, rng: &mut Noise| -> Vec<f32> {
        (0..n)
            .map(|_| lo + (rng.draw() + 1.0) * 0.5 * (hi - lo))
            .collect()
    };
    [
        Tensor::f32(vec![r, h, dv], draw(r * h * dv, -0.3, 0.3, noise)),
        Tensor::f32(vec![r, g, dk], draw(r * g * dk, -0.2, 0.2, noise)),
        Tensor::f32(vec![r, g, dk], draw(r * g * dk, -0.2, 0.2, noise)),
        Tensor::f32(vec![r, h], draw(r * h, -0.5, -0.05, noise)),
        Tensor::f32(vec![r, h], draw(r * h, 0.05, 0.3, noise)),
        Tensor::u32(vec![r], sl),
        Tensor::u32(vec![r], pos),
    ]
}

#[test]
fn metal_ssm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let dev =
        Device::default().on(tessera_lower::Platform::preset("metal", "applegpu_g16g").unwrap());
    let g128 = ssm_step(4, 256, [64, 8, 128, 64]);
    for (rows, want) in [(1, "msm_one128_s3"), (4, "msm_dec128"), (20, "msm_scan128")] {
        let p = lower(&g128, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(p.steps[0].kernel.name(), "metal_ssm_rows");
        assert_eq!(entry_name(&p), want);
        let peek = lower(&g128, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(peek.steps[0].kernel.commit().is_some());
    }
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    assert_eq!(
        entry_name(&lower(&g64, 0, &[(Rows, 1)], &dev).unwrap()),
        "msm_scan64"
    );
    let mut sh2 = dev.clone();
    sh2.knobs.parse("metal_ssm_rows:one_shift=2").unwrap();
    assert_eq!(
        entry_name(&lower(&g128, 0, &[(Rows, 1)], &sh2).unwrap()),
        "msm_one128_s2"
    );
    let mut no_one = dev.clone();
    no_one.knobs.parse("metal_ssm_rows:one_row=0").unwrap();
    assert_eq!(
        entry_name(&lower(&g128, 0, &[(Rows, 1)], &no_one).unwrap()),
        "msm_dec128"
    );
    let mut low_dec = dev.clone();
    low_dec
        .knobs
        .parse("metal_ssm_rows:dec_max_rows=2")
        .unwrap();
    assert_eq!(
        entry_name(&lower(&g128, 0, &[(Rows, 4)], &low_dec).unwrap()),
        "msm_scan128"
    );
    let bf16 = dev
        .clone()
        .pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    assert!(lower(&g128, 0, &[(Rows, 1)], &bf16).is_err());
}

#[test]
fn metal_ssm_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut rng = Noise(73);
    let g = ssm_step(4, 256, [64, 8, 128, 64]);
    let dev = Device::guess(&settings).pinned(Pins::default().kept(F32_FORM));
    let p_scan = lower(&g, 0, &[(Rows, 20)], &dev).unwrap();
    let p_dec = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    let p_one = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(entry_name(&p_scan), "msm_scan128");
    assert_eq!(entry_name(&p_dec), "msm_dec128");
    assert_eq!(entry_name(&p_one), "msm_one128_s3");

    let mut store = Store::default();
    let mut runner: Box<dyn Run> = open(p_scan, &settings).unwrap();
    let batches = [
        (
            vec![0, 0, 1, 1, 2, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            vec![0, 1, 0, 1, 0, 2, 2, 2, 1, 0, 0, 3, 2, 1, 1, 4, 3, 2, 2, 5],
            None,
        ),
        (vec![0, 1, 2, 3], vec![3, 6, 4, 3], Some(&p_dec)),
        (vec![2], vec![5], Some(&p_one)),
        (vec![0], vec![0], None),
    ];
    for (idx, (sl, pos, next)) in batches.into_iter().enumerate() {
        if let Some(p) = next {
            runner.replan(p).unwrap();
        }
        let ins = sample_batch([64, 8, 128, 64], sl, pos, &mut rng);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        let views: Vec<View> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(off < 1e-4, "step {idx}: max_abs={off:e}");
    }

    // Check head_dim=48, PEEK non-mutation, COMMIT=0 no-op, and COMMIT=1.
    let g48 = ssm_step(2, 64, [8, 2, 128, 48]);
    let p48 = lower(&g48, 0, &[(Rows, 1)], &dev).unwrap();
    let p48_peek = lower(&g48, 0, &[(Rows, 1), (PEEK, 1)], &dev).unwrap();
    let a = sample_batch([8, 2, 128, 48], vec![1], vec![0], &mut rng);
    let b = sample_batch([8, 2, 128, 48], vec![1], vec![1], &mut rng);
    let c = sample_batch([8, 2, 128, 48], vec![1], vec![2], &mut rng);
    let mut st48 = Store::default();
    let wa = run_kept(&g48, &[], &mut st48, 0, &a).unwrap().remove(0);
    let wb = run_kept(&g48, &[], &mut st48, 0, &b).unwrap().remove(0);
    let wc = run_kept(&g48, &[], &mut st48, 0, &c).unwrap().remove(0);
    let mut r48 = open(p48, &settings).unwrap();
    let va: Vec<View> = a.iter().map(Tensor::view).collect();
    let vb: Vec<View> = b.iter().map(Tensor::view).collect();
    let vc: Vec<View> = c.iter().map(Tensor::view).collect();
    assert!(
        max_abs_diff(
            r48.run(&va).unwrap()[0].floats().unwrap(),
            wa.floats().unwrap()
        ) < 1e-4
    );
    r48.replan(&p48_peek).unwrap();
    let (fwd, cmt, slot) = (
        p48_peek.forward(),
        p48_peek.commit(),
        p48_peek.outputs[0].slot,
    );
    r48.feed(&vb).unwrap();
    r48.submit(fwd.clone()).unwrap();
    let gp1 = r48.read(slot).unwrap();
    r48.bind(COMMIT, 0);
    r48.submit(cmt.clone()).unwrap();
    r48.feed(&vb).unwrap();
    r48.submit(fwd.clone()).unwrap();
    let gp2 = r48.read(slot).unwrap();
    assert!(max_abs_diff(gp1.floats().unwrap(), wb.floats().unwrap()) < 1e-4);
    assert_eq!(gp1.floats().unwrap(), gp2.floats().unwrap());
    r48.bind(COMMIT, 1);
    r48.submit(cmt).unwrap();
    r48.feed(&vc).unwrap();
    r48.submit(fwd).unwrap();
    assert!(
        max_abs_diff(
            r48.read(slot).unwrap().floats().unwrap(),
            wc.floats().unwrap()
        ) < 1e-4
    );

    // Verify all one_shift variants match dec128.
    for sh in [1, 2, 3] {
        let mut d_sh = dev.clone();
        d_sh.knobs
            .parse(&format!("metal_ssm_rows:one_shift={sh}"))
            .unwrap();
        let p_sh = lower(&g, 0, &[(Rows, 1)], &d_sh).unwrap();
        let ins1 = sample_batch([64, 8, 128, 64], vec![1], vec![0], &mut rng);
        let w1 = run_kept(&g, &[], &mut Store::default(), 0, &ins1)
            .unwrap()
            .remove(0);
        let v1: Vec<View> = ins1.iter().map(Tensor::view).collect();
        let g1 = open(p_sh, &settings).unwrap().run(&v1).unwrap().remove(0);
        assert!(max_abs_diff(g1.floats().unwrap(), w1.floats().unwrap()) < 1e-4);
    }

    // State dim 64 parity.
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    let p64 = lower(&g64, 0, &[(Rows, 8)], &dev).unwrap();
    let ins64 = sample_batch(
        [8, 2, 64, 64],
        vec![0, 0, 1, 1, 0, 1, 0, 1],
        vec![0, 1, 0, 1, 2, 2, 2, 3],
        &mut rng,
    );
    let w64 = run_kept(&g64, &[], &mut Store::default(), 0, &ins64)
        .unwrap()
        .remove(0);
    let v64: Vec<View> = ins64.iter().map(Tensor::view).collect();
    let g64_out = open(p64, &settings).unwrap().run(&v64).unwrap().remove(0);
    assert!(max_abs_diff(g64_out.floats().unwrap(), w64.floats().unwrap()) < 1e-4);
}
