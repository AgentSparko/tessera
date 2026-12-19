//! Fused multi-stream wide-residual lowering and CUDA parity tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Arg, Backend, Device, Pins, Settings, Source, knob_faults, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_rule_cases::testing::{gpu_runs, tuned};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const STREAMS: DimName = DimName::named("Streams");
const CUDA_KS: [&str; 4] = [
    "cuda_wide_read",
    "cuda_wide_read_norm",
    "cuda_wide_write",
    "cuda_wide_write_read_norm",
];
const ROCM_KS: [&str; 4] = [
    "rocm_wide_read",
    "rocm_wide_read_norm",
    "rocm_wide_write",
    "rocm_wide_write_read_norm",
];

#[derive(Weights)]
struct WideW {
    #[shape(STREAMS)]
    read_logit: Vector,
    #[shape(STREAMS)]
    write_logit: Vector,
    #[shape(STREAMS)]
    retention_logit: Vector,
    #[shape(Hidden)]
    gain: Norm,
}

fn wide_read(streams: &TrTensor, logit: &Vector) -> TrTensor {
    let w = logit
        .stored()
        .act(Act::Sigmoid)
        .reshape(vec![1u64.into(), STREAMS.into()])
        .expand(0, Rows);
    streams.mix(1, &w)
}

fn wide_write(s: &TrTensor, u: &TrTensor, wl: &Vector, rl: &Vector, mf: f32) -> TrTensor {
    let b = |x: TrTensor| {
        x.reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
            .expand(0, Rows)
            .expand(2, Hidden)
    };
    let w = b(wl.stored().act(Act::Sigmoid).scale(2.0));
    let ret = b(rl
        .stored()
        .scale(-1.0)
        .act(Act::Sigmoid)
        .scale(-mf)
        .shift(1.0));
    let u = u
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, STREAMS);
    s.mul(&ret).add(&u.mul(&w))
}

#[derive(Clone, Copy)]
enum Mode {
    Read,
    ReadNorm,
    Write,
    FusedSingle,
    FusedMulti,
    FusedFanOut,
}

fn wide_graph(rows: u64, streams: u64, dim: u64, mode: Mode) -> Graph {
    let dims = [(Rows, rows), (STREAMS, streams), (Hidden, dim)]
        .map(|(n, v)| Dim::fixed(n, v))
        .into();
    let m = Model::new(dims);
    let w: WideW = tessera_trace::declare(&m);
    let port = |s: Shape| Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    };
    let (p_s, p_u) = (
        port([Rows, STREAMS, Hidden].into()),
        port([Rows, Hidden].into()),
    );
    let rn = |s: &TrTensor, l: &Vector| wide_read(s, l).rms_norm(&w.gain, 1e-5);
    let wr = |s: &TrTensor, u: &TrTensor| wide_write(s, u, &w.write_logit, &w.retention_logit, 0.1);
    if matches!(mode, Mode::Read | Mode::ReadNorm) {
        let [s] = m.entry(EntryKind::Forward, [p_s]);
        let y = match mode {
            Mode::Read => wide_read(&s.scale(1.0), &w.read_logit),
            _ => rn(&s.scale(1.0), &w.read_logit),
        };
        return m.finish([(Role::Logits, &y)]);
    }
    let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
    let pre = s.scale(1.0);
    let next = wr(&pre, &u.scale(1.0));
    match mode {
        Mode::Write => m.finish([(Role::Logits, &next)]),
        Mode::FusedSingle => m.finish([(Role::Logits, &rn(&next, &w.read_logit))]),
        Mode::FusedMulti => m.finish([
            (Role::Logits, &rn(&next, &w.read_logit)),
            (Role::Logits, &next.scale(1.0)),
        ]),
        Mode::FusedFanOut => m.finish([
            (Role::Logits, &rn(&pre, &w.retention_logit)),
            (Role::Logits, &rn(&next, &w.read_logit)),
            (Role::Logits, &next.scale(1.0)),
        ]),
        _ => unreachable!(),
    }
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn wide_weights(r: &mut Noise, streams: usize, dim: usize) -> Vec<Tensor> {
    vec![
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[dim], 0.5),
    ]
}

fn planned_kernels(g: &Graph, dev: &Device) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).expect("lower wide_residual");
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn check_plans(dev: &Device, ks: [&str; 4]) {
    for (mode, dim, want) in [
        (Mode::Read, 3072, ks[0]),
        (Mode::ReadNorm, 3072, ks[1]),
        (Mode::Write, 3072, ks[2]),
        (Mode::FusedSingle, 3072, ks[3]),
        (Mode::FusedMulti, 3072, ks[3]),
        (Mode::FusedMulti, 5632, ks[3]),
        (Mode::FusedMulti, 8192, ks[3]),
    ] {
        let got = planned_kernels(&wide_graph(4, 3, dim, mode), dev);
        assert!(got.contains(&want), "dim={dim} want={want} got={got:?}");
    }
}

#[test]
fn wide_residual_plans() {
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").expect("sm_121"))
        .pinned(Pins::all(BF16_FORM));
    check_plans(&dev, CUDA_KS);
}

fn eval_gpu(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    w: &[Tensor],
    xs: &[Tensor],
) -> (Vec<&'static str>, Vec<Tensor>) {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let names = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut sess = open(plan, s).expect("open");
    for (idx, wt) in w.iter().enumerate() {
        sess.load(idx as u32, wt.view()).expect("load weight");
    }
    let refs: Vec<_> = xs.iter().map(Tensor::view).collect();
    (names, sess.run(&refs).expect("run gpu"))
}

fn run_case(
    rng: &mut Noise,
    s: &Settings,
    dev: &Device,
    (mode, rows, dim, want): (Mode, usize, usize, &str),
    (max_diff, min_cos): (f32, f32),
) {
    let w = wide_weights(rng, 3, dim);
    let s_in = draw(rng, &[rows, 3, dim], 0.5);
    let xs = match mode {
        Mode::Read | Mode::ReadNorm => vec![s_in],
        _ => vec![s_in, draw(rng, &[rows, dim], 0.5)],
    };
    let g = wide_graph(rows as u64, 3, dim as u64, mode);
    let (ks, actual) = eval_gpu(&g, dev, s, &w, &xs);
    assert!(ks.contains(&want), "dim={dim} want={want} got={ks:?}");
    let expected = run(&g, &w, 0, &xs).expect("run interp");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        let (gv, wv) = (got.view().to_f32().unwrap(), want.floats().unwrap());
        let (diff, cos) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        assert!(
            gv.iter().all(|v| v.is_finite()) && diff <= max_diff && cos >= min_cos,
            "diff={diff} cos={cos}"
        );
    }
}

fn full_pins(f: &'static dyn Load) -> Pins {
    Pins::all(f).activations(f).outputs(f)
}

fn tune_wr(dev: &Device, w: u8, cs: u8) -> Device {
    let (a, b) = (
        format!("rocm_wide_residual:waves64={w}"),
        format!("rocm_wide_residual:cache_slots={cs}"),
    );
    tuned(dev, &[&a, &b])
}

#[test]
fn wide_residual_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0777);
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = Device::guess(&s).pinned(Pins::all(form));
        for case in [
            (Mode::Read, 1usize, 128usize, CUDA_KS[0]),
            (Mode::ReadNorm, 4, 3072, CUDA_KS[1]),
            (Mode::Write, 4, 3072, CUDA_KS[2]),
            (Mode::FusedSingle, 1, 3072, CUDA_KS[3]),
            (Mode::FusedMulti, 4, 3072, CUDA_KS[3]),
            (Mode::FusedMulti, 2, 5632, CUDA_KS[3]),
            (Mode::FusedMulti, 2, 8192, CUDA_KS[3]),
        ] {
            run_case(&mut rng, &s, &dev, case, tol);
        }
    }
}

#[test]
fn rocm_wide_residual_plans() {
    let cu = include_str!("../src/wide_residual.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let rocm = |arch| {
        Device::guess(&Settings::default())
            .on(Platform::preset("rocm", arch).expect(arch))
            .pinned(full_pins(BF16_FORM))
    };
    let dev = rocm("gfx1151");
    check_plans(&dev, ROCM_KS);
    let fan = planned_kernels(&wide_graph(2048, 3, 3072, Mode::FusedFanOut), &dev);
    assert!(fan.contains(&ROCM_KS[1]) && fan.contains(&ROCM_KS[3]) && !fan.contains(&ROCM_KS[2]));
    let g = wide_graph(1, 3, 3072, Mode::FusedMulti);
    let no_wr = |gr: &Graph, d: &Device| {
        planned_kernels(gr, d)
            .iter()
            .all(|k| !k.starts_with("rocm_wide"))
    };
    assert!(no_wr(&g, &rocm("gfx942")));
    assert!(no_wr(
        &wide_graph(1, 3, 3072, Mode::Read),
        &tune_wr(&dev, 16, 8)
    ));
    let d1 = tuned(&tune_wr(&dev, 8, 2), &["rocm_wide_residual:waves_per_eu=4"]);
    let [p0, p1] = [&dev, &d1].map(|d| lower(&g, 0, &[], d).expect("lower"));
    let [s0, s1] = [&p0, &p1].map(|p| {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == ROCM_KS[3])
            .unwrap()
    });
    assert!(matches!(
        s0.kernel.launches(s0)[0].args.last(),
        Some(Arg::Value(b)) if b.as_slice() == 255u32.to_ne_bytes()
    ));
    let Source::Fixed { text, .. } = s1.kernel.source() else {
        panic!("fixed source")
    };
    let src = text[Backend::Rocm];
    assert!(
        src.contains("#define WR_THREADS 512\n")
            && src.contains("#define WR_CACHE_SLOTS 2\n")
            && src.contains("#define ROCM_WR_WAVES 4\n")
            && s0.kernel.load_key() != s1.kernel.load_key()
    );
}

#[test]
fn rocm_wide_residual_parity() {
    let Some(s) = gpu_runs(Backend::Rocm) else {
        return;
    };
    let (mut rng, base) = (Noise(0x51A0_0777), Device::guess(&s));
    if base.platform.limits.lanes != 32 {
        return;
    }
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = base.clone().pinned(full_pins(form));
        let alt = tune_wr(&dev, 8, 2);
        for (mode, rows, dim, use_alt, want) in [
            (Mode::Read, 1usize, 128usize, false, ROCM_KS[0]),
            (Mode::ReadNorm, 4, 3072, false, ROCM_KS[1]),
            (Mode::ReadNorm, 2, 5632, false, ROCM_KS[1]),
            (Mode::Write, 4, 3072, false, ROCM_KS[2]),
            (Mode::FusedSingle, 1, 3072, false, ROCM_KS[3]),
            (Mode::FusedMulti, 132, 3072, false, ROCM_KS[3]),
            (Mode::FusedMulti, 2, 5632, false, ROCM_KS[3]),
            (Mode::FusedMulti, 2, 8192, false, ROCM_KS[3]),
            (Mode::FusedFanOut, 4, 3072, false, ROCM_KS[3]),
            (Mode::FusedMulti, 4, 3072, true, ROCM_KS[3]),
        ] {
            let d = if use_alt { &alt } else { &dev };
            run_case(&mut rng, &s, d, (mode, rows, dim, want), tol);
        }
    }
    let bf = base.pinned(full_pins(BF16_FORM));
    let (g, dim) = (wide_graph(1, 2, 3072, Mode::FusedMulti), 3072usize);
    let wt = [
        Tensor::f32(vec![2], vec![0.0; 2]),
        Tensor::f32(vec![2], vec![0.0; 2]),
        Tensor::f32(vec![2], vec![100.0; 2]),
        Tensor::f32(vec![dim], vec![1.0; dim]),
    ];
    let mut sv = vec![1.0f32; dim];
    sv.extend(vec![-1.0f32; dim]);
    let ins = [
        Tensor::f32(vec![1, 2, dim], sv),
        Tensor::f32(vec![1, dim], vec![1.0 / 256.0; dim]),
    ];
    let [(_, a), (_, b)] = [&bf, &tune_wr(&bf, 2, 1)].map(|d| eval_gpu(&g, d, &s, &wt, &ins));
    let f32v = |t: &Tensor| t.view().to_f32().unwrap();
    assert!((f32v(&a[0])[0] - 0.5254).abs() < 1e-2);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(max_abs_diff(&f32v(x), &f32v(y)), 0.0);
    }
}
