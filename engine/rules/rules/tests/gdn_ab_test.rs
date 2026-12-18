//! Multi-Householder projection selection and ROCm parity.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{DimName::Rows, Graph};
use tessera_lower::{
    Compute, Device, Pins,
    form::{BF16_FORM, F32_FORM},
    lower,
};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{
    Noise, cosine_f32, fill,
    graphs::{GdnAb, gdn_ab},
    max_abs_diff, weights_with,
};
use tessera_trace::{
    Act, DType, Dim, EntryKind, Linear, Model, PathSeg, Port, Role, TensorType, Vector, Weights,
};

fn graph(n: u64, r: u64) -> Graph {
    let k = 3072;
    if r == 1 {
        return gdn_ab(&GdnAb {
            k,
            n,
            max_rows: 128,
        });
    }
    let m = Model::new(vec![Dim::bounded(Rows, 128)]);
    let ty = TensorType::new(vec![Rows.into(), k.into()], DType::F32);
    let x = m.entry_many(
        EntryKind::Forward,
        &[Port {
            role: Role::Tokens,
            ty,
        }],
    )[0]
    .act(Act::Silu);
    let path = |name: &str| vec![PathSeg::Field(name.into())];
    let w = |name, width: u64| Linear::declare(&m, &mut path(name), &[k.into(), width.into()]);
    let v = |name| Vector::declare(&m, &mut path(name), &[n.into()]);
    let rate = x.matmul(&w("beta", n * r)).act(Act::Sigmoid).reshape(vec![
        Rows.into(),
        n.into(),
        r.into(),
    ]);
    let a = Vector::of(v("a_log").stored().act(Act::Exp).scale(-1.0));
    let decay = x
        .matmul(&w("decay", n))
        .add_vector(&v("bias"))
        .act(Act::Softplus)
        .mul_vector(&a);
    m.finish([
        (Role::Logits, &decay.add(&decay)),
        (Role::Logits, &rate.add(&rate)),
    ])
}

#[test]
fn gdn_selection() {
    let g = graph(24, 3);
    for (arch, compute, prefill) in [
        ("gfx1151", Compute::Exact, false),
        ("gfx1151", Compute::Bf16, true),
        ("gfx942", Compute::Bf16, false),
    ] {
        let dev = Device::default()
            .on(Platform::preset("rocm", arch).unwrap())
            .with_compute(compute)
            .pinned(Pins::all(BF16_FORM).activations(F32_FORM));
        for m in [1, 15, 16, 128] {
            let want = if m < 16 { arch == "gfx1151" } else { prefill };
            let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(
                p.steps.iter().any(|s| s.rule == "rocm_gdn_ab"),
                want,
                "{arch} {compute:?} {m} {:?}",
                p.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn gdn_parity() {
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)) else {
        return;
    };
    let dev = Device::guess(&s);
    if !dev.platform.arch.starts_with("gfx11") && !dev.platform.arch.starts_with("gfx12") {
        return;
    }
    let mut rng = Noise(17091);
    for (n, r) in [(24, 3), (40, 3), (24, 1), (25, 2)] {
        let g = graph(n, r);
        let ws = weights_with(&g, &mut rng, |_| (0.0, 0.045));
        let rows: &[u64] = if r == 2 { &[5, 17] } else { &[1, 16, 128] };
        for &m in rows {
            let dims = [(Rows, m)];
            let x = fill(&g, &g.entries[0].inputs[0].ty, &dims, &mut rng).unwrap();
            for form in [F32_FORM, BF16_FORM] {
                let d = dev
                    .clone()
                    .pinned(Pins::all(BF16_FORM).activations(form).outputs(form));
                let d = if r > 1 && m >= 16 && form.name() == F32_FORM.name() {
                    d.with_compute(Compute::Bf16)
                } else {
                    d
                };
                let eval = |device: &Device, fused| {
                    let p = lower(&g, 0, &dims, device).unwrap();
                    assert_eq!(
                        p.steps.iter().any(|s| s.rule == "rocm_gdn_ab"),
                        fused,
                        "{m} {n} {r} {}",
                        form.name()
                    );
                    let mut run = open(p, &s).unwrap();
                    for (i, w) in ws.iter().enumerate() {
                        run.load(i as u32, w.view()).unwrap();
                    }
                    run.run(&[x.view()]).unwrap()
                };
                let got = eval(&d, r > 1 || m <= 16);
                let base = eval(&d.without("rocm_gdn_ab"), false);
                let tol = match (r, form.name()) {
                    (_, "bf16") => 0.032,
                    (1, _) => 0.01,
                    _ => 1e-5,
                };
                assert_eq!(got.len(), 2);
                assert_eq!(base.len(), 2);
                for (a, b) in got.iter().zip(&base) {
                    let (a, b) = (a.floats().unwrap(), b.floats().unwrap());
                    let (diff, cos) = (max_abs_diff(a, b), cosine_f32(a, b));
                    eprintln!("{m} {n} {r} {} {diff} {cos}", form.name());
                    assert!(diff < tol && cos > 0.99998);
                }
            }
        }
    }
}
