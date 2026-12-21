//! Lowering and numerical parity tests for fused post-norm residual add.

use tessera_fused as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Role};

fn mk(sh: &[usize], bias: f32, rng: &mut Noise) -> Tensor {
    let n = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| bias + rng.draw()).collect())
}

fn norm(
    x: &tessera_trace::Tensor,
    w: &tessera_trace::Tensor,
    eps: f32,
    p1: bool,
) -> tessera_trace::Tensor {
    if p1 {
        let r = x.rms(eps);
        r.add(&r.mul(w))
    } else {
        x.rms_norm(&Norm::of(w.clone()), eps)
    }
}

/// Residual add with post-norm and optional next norm.
fn pna_graph(width: u64, p1: bool, has_next: bool, n1: bool, keep: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 32), Dim::fixed(Hidden, width)]);
    let [b, r] = m.entry(
        EntryKind::Forward,
        [floats([Rows, Hidden]), floats([Rows, Hidden])],
    );
    let ty = TensorType::new([Hidden], DType::F32);
    let pw = m.weight(&[PathSeg::Field("pw".into())], ty.clone());
    let sum = r.add(&norm(&b, &pw, 1e-6, p1));
    if !has_next {
        return m.finish([(Role::Logits, &sum)]);
    }
    let nw = m.weight(&[PathSeg::Field("nw".into())], ty);
    let next = norm(&sum, &nw, 1e-5, n1);
    if keep {
        // Expose both outputs so `sum` must be saved.
        m.finish([(Role::Logits, &next), (Role::Taps, &sum)])
    } else {
        m.finish([(Role::Logits, &next)])
    }
}

#[test]
fn post_norm_add_parity() {
    let cases = [
        (256u64, 4u64, true, true, true, true, "post_norm_add_norm"),
        (1536, 3, true, true, false, false, "post_norm_add_norm"),
        (6656, 2, true, true, true, true, "post_norm_add_norm"),
        (256, 5, false, true, false, true, "post_norm_add_norm"),
        (1536, 3, true, false, false, false, "post_norm_add"),
    ];
    let mut targets = runs();
    targets.push(Settings {
        host_lanes: 64,
        ..host()
    });
    for &(w, rows, p1, has_next, n1, keep, want_k) in &cases {
        let g = pna_graph(w, p1, has_next, n1, keep);
        let mut rng = Noise(w * 13 + rows);
        let b = mk(&[rows as usize, w as usize], 0.1, &mut rng);
        let r = mk(&[rows as usize, w as usize], -0.2, &mut rng);
        let pw = mk(&[w as usize], 0.3, &mut rng);
        let nw = mk(&[w as usize], 0.4, &mut rng);
        let ws = if has_next { vec![pw, nw] } else { vec![pw] };
        let want = run(&g, &ws, 0, &[b.clone(), r.clone()]).unwrap();
        for s in &targets {
            let pins = if p1 && has_next {
                Pins::all(BF16_FORM)
                    .pin("pw", BF16_FORM)
                    .pin("nw", BF16_FORM)
                    .activations(F32_FORM)
            } else {
                Pins::all(F32_FORM).activations(F32_FORM)
            };
            let dev = Device::guess(s).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(plan.steps.iter().any(|t| t.kernel.name() == want_k));
            let base_dev = dev.without("post_norm_add").without("post_norm_add_norm");
            let unfused = lower(&g, 0, &[(Rows, rows)], &base_dev).unwrap();
            assert!(unfused.steps.iter().all(|t| t.kernel.name() != want_k));
            let exec = |p| {
                let mut runner = open(p, s).unwrap();
                for (i, w) in ws.iter().enumerate() {
                    runner.load(i as u32, w.view()).unwrap();
                }
                runner.run(&[b.view(), r.view()]).unwrap()
            };
            let (got, base) = (exec(plan), exec(unfused));
            let tol = if p1 && has_next { 2e-2 } else { 1e-4 };
            assert_eq!(got.len(), want.len());
            for (g, (u, e)) in got.iter().zip(base.iter().zip(want.iter())) {
                let (gv, uv, ev) = (
                    g.floats().unwrap(),
                    u.floats().unwrap(),
                    e.floats().unwrap(),
                );
                assert!(
                    max_abs_diff(gv, ev) < tol,
                    "w={w} diff={}",
                    max_abs_diff(gv, ev)
                );
                assert!(
                    max_abs_diff(gv, uv) < 1e-4,
                    "w={w} diff={}",
                    max_abs_diff(gv, uv)
                );
            }
        }
    }
}

#[test]
fn post_norm_add_platforms() {
    let g = pna_graph(6656, true, true, true, true);
    let pins = Pins::all(BF16_FORM).activations(F32_FORM);
    for (kind, chip) in [
        ("cuda", "sm_121"),
        ("rocm", "gfx942"),
        ("metal", "applegpu_g15s"),
    ] {
        let dev = Device::default()
            .on(Platform::preset(kind, chip).unwrap())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "post_norm_add_norm"),
            "{kind}/{chip}"
        );
    }
}
