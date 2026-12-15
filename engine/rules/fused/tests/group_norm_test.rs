//! Parity and lowering tests for fused coalesced GroupNorm.

use tessera_fused as _;
use tessera_graph::DimName::Seqs;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Port, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Cache, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Role};

const EPS: f32 = 1e-6;

fn port(dims: Vec<DimExpr>) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    }
}

fn gn_graph(s: u64, p: u64, g: u64, per: u64, silu: bool, dyn_seq: bool) -> Graph {
    let w = g * per;
    let d = if dyn_seq {
        Dim::bounded(Seqs, s)
    } else {
        Dim::fixed(Seqs, s)
    };
    let m = Model::new(vec![d]);
    let [x, scale, bias] = m
        .entry(
            EntryKind::Forward,
            [
                port(vec![Seqs.into(), p.into(), w.into()]),
                port(vec![w.into()]),
                port(vec![w.into()]),
            ],
        )
        .map(|t| t.scale(1.0));
    let out = x
        .reshape(vec![Seqs.into(), p.into(), g.into(), per.into()])
        .permute(&[0, 2, 1, 3])
        .reshape(vec![Seqs.into(), g.into(), (p * per).into()])
        .center()
        .rms(EPS)
        .reshape(vec![Seqs.into(), g.into(), p.into(), per.into()])
        .permute(&[0, 2, 1, 3])
        .reshape(vec![Seqs.into(), p.into(), w.into()])
        .mul(&scale)
        .add(&bias);
    let out = if silu { out.act(Act::Silu) } else { out };
    m.finish([(Role::Logits, &out)])
}

fn fill(shape: Vec<usize>, bias: f32, form: &'static dyn Stored, rng: &mut Noise) -> Tensor {
    let raw: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.5 + bias)
        .collect();
    if form.name() == "f32" {
        Tensor::f32(shape, raw)
    } else {
        Tensor::f32(shape, form.unpack_all(&form.pack(&raw)))
    }
}

fn make_inputs(
    s: usize,
    p: usize,
    w: usize,
    bias: f32,
    form: &'static dyn Stored,
    rng: &mut Noise,
) -> [Tensor; 3] {
    [
        fill(vec![s, p, w], bias, form, rng),
        fill(vec![w], 1.0, form, rng),
        fill(vec![w], 0.0, form, rng),
    ]
}

fn check_plan(plan: &tessera_lower::Plan, want: &str) {
    let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    assert!(
        names.contains(&want) && !names.contains(&"strided"),
        "{names:?}"
    );
}

#[test]
fn group_norm_parity() {
    let mut rng = Noise(909);
    let cases = [
        (1, 256, 32, 4, true, 0.0, F32_FORM),
        (1, 1024, 32, 16, false, 0.0, F32_FORM),
        (2, 130, 8, 8, true, 0.0, F32_FORM),
        (1, 65, 4, 3, true, 0.0, F32_FORM),
        (1, 256, 32, 4, true, 0.0, BF16_FORM),
        (1, 1024, 32, 16, false, 0.0, BF16_FORM),
        (2, 130, 8, 8, true, 0.0, BF16_FORM),
        (1, 65, 4, 3, true, 0.0, BF16_FORM),
        (1, 512, 32, 8, false, 10.0, F32_FORM),
    ];
    for (seqs, pixels, groups, per, silu, bias, form) in cases {
        let w = groups * per;
        let g = gn_graph(
            seqs as u64,
            pixels as u64,
            groups as u64,
            per as u64,
            silu,
            false,
        );
        let inputs = make_inputs(seqs, pixels, w, bias, form, &mut rng);
        let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let pins = Pins::all(F32_FORM).activations(form);
        let want_name = if silu {
            "group_norm_silu"
        } else {
            "group_norm"
        };
        let tol = if form.name() == "f32" { 2e-4 } else { 3e-2 };
        for s in runs() {
            let plan = lower(&g, 0, &[], &Device::guess(&s).pinned(pins.clone())).unwrap();
            check_plan(&plan, want_name);
            let got = open(plan, &s).unwrap().run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(diff < tol, "{seqs}x{pixels}x{groups}x{per}: {diff}");
        }
    }
}

#[test]
fn group_norm_large_mean() {
    let (pixels, groups, per) = (512usize, 32usize, 8usize);
    let w = groups * per;
    let g = gn_graph(1, pixels as u64, groups as u64, per as u64, false, false);
    let inputs = make_inputs(1, pixels, w, 1000.0, F32_FORM, &mut Noise(2026));
    let [xf, wf, bf] = inputs.each_ref().map(|t| t.floats().unwrap());
    let mut want = vec![0.0f32; xf.len()];
    let n = (pixels * per) as f64;
    for grp in 0..groups {
        let off = grp * per;
        let mean = (0..pixels)
            .flat_map(|p| &xf[p * w + off..p * w + off + per])
            .map(|&v| v as f64)
            .sum::<f64>()
            / n;
        let var = (0..pixels)
            .flat_map(|p| &xf[p * w + off..p * w + off + per])
            .map(|&v| (v as f64 - mean).powi(2))
            .sum::<f64>();
        let inv = 1.0 / (var / n + EPS as f64).sqrt();
        for p in 0..pixels {
            for k in 0..per {
                let (c, idx) = (off + k, p * w + off + k);
                want[idx] = ((xf[idx] as f64 - mean) * inv * wf[c] as f64 + bf[c] as f64) as f32;
            }
        }
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    for s in runs() {
        let plan = lower(&g, 0, &[], &Device::guess(&s)).unwrap();
        let got = open(plan, &s).unwrap().run(&views).unwrap().remove(0);
        assert!(max_abs_diff(got.floats().unwrap(), &want) < 2e-3);
    }
}

#[test]
fn group_norm_dynamic_seqs() {
    let (max_s, live_s, pixels, groups, per) = (4usize, 2usize, 64usize, 8usize, 4usize);
    let w = groups * per;
    let g = gn_graph(
        max_s as u64,
        pixels as u64,
        groups as u64,
        per as u64,
        true,
        true,
    );
    let inputs = make_inputs(live_s, pixels, w, 0.0, F32_FORM, &mut Noise(1234));
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM).activations(BF16_FORM));
        let plan = Cache::default()
            .upto(&g, 0, &[(Seqs, max_s as u64)], &[Seqs], &dev)
            .unwrap()
            .0
            .clone();
        check_plan(&plan, "group_norm_silu");
        let cap_s = plan.inputs[0].len / (pixels * w);
        let mut x_pad = vec![0.0f32; cap_s * pixels * w];
        x_pad[..inputs[0].floats().unwrap().len()].copy_from_slice(inputs[0].floats().unwrap());
        let pad_t = Tensor::f32(vec![cap_s, pixels, w], x_pad);
        let mut runner = open(plan, &s).unwrap();
        runner.bind(Seqs, live_s as u32);
        let got = runner
            .run(&[pad_t.view(), inputs[1].view(), inputs[2].view()])
            .unwrap()
            .remove(0);
        let live = &got.floats().unwrap()[..live_s * pixels * w];
        assert!(max_abs_diff(live, want.floats().unwrap()) < 3e-2);
    }
}
