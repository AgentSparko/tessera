//! Lowering and live CUDA parity tests for `cuda_kda_ab` and `cuda_kda_decay`.

use tessera_graph::{DimName::Rows, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff, weights_with};
use tessera_trace::{
    Act, DType, Dim, DimExpr, EntryKind, Linear, Model, PathSeg, Port, Role, TensorType, Vector,
    Weights,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Normal,
    BadExpand,
    SplitRates,
}

fn kda_graph(k: u64, n_fa: u64, heads: u64, hd: u64, var: Variant) -> Graph {
    let (n, m) = (heads * hd, Model::new(vec![Dim::bounded(Rows, 64)]));
    let ty = TensorType::new(vec![Rows.into(), DimExpr::Const(k)], DType::F32);
    let port = Port {
        role: Role::Tokens,
        ty,
    };
    let x = m.entry_many(EntryKind::Forward, &[port])[0].clone();
    let h = x.act(Act::Silu);
    let p = |s: &str| vec![PathSeg::Field(s.into())];
    let lin = |s, a: u64, b: u64| Linear::declare(&m, &mut p(s), &[a.into(), b.into()]);
    let vec_w = |s, len: u64| Vector::declare(&m, &mut p(s), &[len.into()]);
    let (w_fa, w_fb, w_b) = (
        lin("w_fa", k, n_fa),
        lin("w_fb", n_fa, n),
        lin("w_b", k, heads),
    );
    let (dt_bias, a_log) = (vec_w("dt_bias", n), vec_w("a_log", heads));
    let (f_b, bias, a) = (w_fb.stored(), dt_bias.stored(), a_log.stored());
    let ports = [
        ("x", &h),
        ("f_a", w_fa.stored()),
        ("f_b", f_b),
        ("dt_bias", bias),
        ("a_log", a),
        ("b", w_b.stored()),
    ];
    let [decay, rate] = m.named("kda_ab", &ports, ["decay", "rate"], || {
        let fa = h.matmul(&w_fa);
        let ports = [("x", &fa), ("f_b", f_b), ("dt_bias", bias), ("a_log", a)];
        let [scaled] = m.tapped("kda_decay", &ports, ["decay"], || {
            let fb = fa.matmul(&w_fb).add_vector(&dt_bias);
            let (sh, ax) = if var == Variant::BadExpand {
                (vec![1u64.into(), heads.into()], 0)
            } else {
                (vec![heads.into(), 1u64.into()], 1)
            };
            let exp = a.act(Act::Exp);
            let a_exp = exp.reshape(sh).expand(ax, hd).reshape(vec![n.into()]);
            let scaled = fb.mul(&a_exp).act(Act::Sigmoid).scale(-5.0);
            (
                [scaled.clone()],
                vec![("scale", scaled)],
                vec![("exp", exp)],
            )
        });
        let decay = scaled.reshape(vec![Rows.into(), heads.into(), hd.into()]);
        ([decay, h.matmul(&w_b).act(Act::Sigmoid)], vec![])
    });
    let r3 = rate.reshape(vec![Rows.into(), heads.into(), 1u64.into()]);
    let out = decay.add(&r3.expand(2, hd));
    if var == Variant::SplitRates {
        let rate2 = h.matmul(&lin("w_b2", k, heads)).act(Act::Sigmoid);
        return m.finish([(Role::Logits, &out), (Role::Logits, &rate.add(&rate2))]);
    }
    m.finish([(Role::Logits, &out), (Role::Logits, &rate)])
}

fn check_parity(g: &Graph, pins: Pins, rows: u64, tol: f32, exact_tol: f32, want_bfa: bool) {
    let mut noise = Noise(0x4B44_0001 ^ rows);
    let ws = weights_with(g, &mut noise, |_| (0.0, 0.08));
    let x = fill(g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
    let want = run(g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    for settings in runs() {
        let eval = |plan| {
            let mut r = open(plan, &settings).unwrap();
            ws.iter()
                .enumerate()
                .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
            r.run(&[x.view()]).unwrap()
        };
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let is_cuda = dev.platform.backend == "cuda";
        if is_cuda {
            let has = |name| plan.steps.iter().any(|s| s.kernel.name() == name);
            assert!(has("cuda_kda_decay") && has("cuda_kda_bfa") == want_bfa);
        }
        let got = eval(plan);
        for (w, o) in want.iter().zip(&got) {
            assert!(max_abs_diff(o.floats().unwrap(), w.floats().unwrap()) < tol);
        }
        if is_cuda {
            let base_dev = dev.without("cuda_kda_ab").without("cuda_kda_decay");
            let base = eval(lower(g, 0, &[(Rows, rows)], &base_dev).unwrap());
            for (b, o) in base.iter().zip(&got) {
                assert!(max_abs_diff(o.floats().unwrap(), b.floats().unwrap()) < exact_tol);
            }
        }
    }
}

#[test]
fn kda_ab_parity() {
    let pin_mx = |n| {
        Pins::all(named(n).unwrap())
            .pin("*bias*", BF16_FORM)
            .pin("*a_log*", BF16_FORM)
    };
    let mx_pins = pin_mx("mxfp8");
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    // n_fa=160 covers both full and partial K tiles.
    let g_mx = kda_graph(256, 160, 5, 32, Variant::Normal);
    for (rows, bfa) in [(1, true), (4, true), (8, true), (12, true), (20, false)] {
        let mx_exact = if rows <= 4 { 1e-5 } else { 2e-3 };
        check_parity(&g_mx, mx_pins.clone(), rows, 8e-2, mx_exact, bfa);
        check_parity(&g_mx, bf_pins.clone(), rows, 8e-2, 2e-2, bfa);
    }
    let mixed = mx_pins
        .clone()
        .pin("*w_fb*", BF16_FORM)
        .activations(BF16_FORM);
    check_parity(&g_mx, mixed, 12, 8e-2, 2e-2, true);
    let mx_bf = mx_pins.clone().activations(BF16_FORM).outputs(F32_FORM);
    check_parity(&g_mx, mx_bf, 4, 8e-2, 2e-2, true);
    let (sm, bf_all) = (|v| kda_graph(128, 16, 3, 16, v), Pins::all(BF16_FORM));
    let g_small = sm(Variant::Normal);
    check_parity(&g_small, bf_all.clone(), 1, 5e-2, 1e-5, true);
    check_parity(&g_small, bf_all.clone(), 8, 5e-2, 2e-3, true);

    // Offline CUDA checks: expand, split rates, knobs, mxint8.
    let mut cuda = Platform::host(Limits::assumed());
    (cuda.backend, cuda.arch) = ("cuda".into(), "sm_121a".into());
    let mk = |p| Device::default().on(cuda.clone()).pinned(p);
    let dev = mk(bf_all);
    let pair = |g: &Graph, r: u64, d: &Device| {
        let s = lower(g, 0, &[(Rows, r)], d).unwrap().steps;
        let c = |k| s.iter().filter(|x| x.kernel.name() == k).count();
        (c("cuda_kda_bfa"), c("cuda_kda_decay"))
    };
    let fav = dev.clone().favoring("cuda_kda_ab");
    assert_eq!(pair(&sm(Variant::BadExpand), 1, &dev), (0, 0));
    assert_eq!(pair(&sm(Variant::SplitRates), 1, &fav), (1, 1));
    let (mut off_ab, mut bad_kb) = (dev.clone(), dev.clone());
    off_ab.knobs.parse("cuda_kda_ab:max_rows=0").unwrap();
    assert_eq!(pair(&g_small, 1, &off_ab), (0, 1));
    for s in ["cuda_kda_decay:warps=8", "cuda_kda_decay:min_blocks=16"] {
        bad_kb.knobs.parse(s).unwrap();
    }
    assert_eq!(pair(&g_small, 1, &bad_kb), (0, 0));
    let (i8p, d_fp8) = (pin_mx("mxint8"), mk(mx_pins));
    let d_i8 = mk(i8p.clone());
    let dk = |d, r| {
        let p = lower(&g_mx, 0, &[(Rows, r)], d).unwrap();
        let s = p
            .steps
            .iter()
            .find(|x| x.kernel.name() == "cuda_kda_decay")
            .unwrap();
        let w8 = matches!(s.kernel.source(), tessera_lower::Source::Fixed { text, .. } if text.0.iter().any(|t| t.contains("#define W_I8 1")));
        (w8, s.kernel.load_key())
    };
    for (r, want) in [(1, (1, 1)), (3, (1, 1)), (20, (0, 1))] {
        assert_eq!(pair(&g_mx, r, &d_i8), want);
        let ((ai, ki), (af, kf)) = (dk(&d_i8, r), dk(&d_fp8, r));
        assert!(ai && !af && ki != kf);
    }
    let mix = mk(i8p.pin("*w_fa*", named("mxfp8").unwrap()));
    assert_eq!(pair(&g_mx, 1, &mix), (0, 1));

    // Cancellation against dt_bias verifies F32 matmul accumulation.
    let g_c = kda_graph(128, 16, 1, 16, Variant::Normal);
    let (mut xv, mut w0, mut w1) = (vec![0.0; 128], vec![0.0; 16 * 128], vec![0.0; 16 * 16]);
    // silu(1.278) rounds to exact BF16 1.0.
    (xv[0], w0[0], w0[128]) = (1.278, 1.0, 1.0 / 512.0);
    for c in 0..16 {
        (w1[c * 16], w1[c * 16 + 1]) = (1.0, 1.0);
    }
    let f32t = Tensor::f32;
    let x = f32t(vec![1, 128], xv);
    let ws = [
        f32t(vec![16, 128], w0),
        f32t(vec![16, 16], w1),
        f32t(vec![1, 128], vec![0.0; 128]),
        f32t(vec![16], vec![-1.0; 16]),
        f32t(vec![1], vec![1096.0f32.ln()]),
    ];
    for settings in runs() {
        let d = Device::guess(&settings).pinned(bf_pins.clone());
        if d.platform.backend != "cuda" {
            continue;
        }
        let run1 = |dev: &Device, want_dec: bool| {
            let p = lower(&g_c, 0, &[(Rows, 1)], dev).unwrap();
            assert_eq!(
                p.steps.iter().any(|s| s.kernel.name() == "cuda_kda_decay"),
                want_dec
            );
            let mut r = open(p, &settings).unwrap();
            ws.iter()
                .enumerate()
                .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
            r.run(&[x.view()]).unwrap()[0].floats().unwrap()[0]
        };
        let base_d = d.clone().without("cuda_kda_ab").without("cuda_kda_decay");
        let (got, base) = (run1(&d, true), run1(&base_d, false));
        assert!((got - base).abs() < 0.05 && got < -3.5, "{got} vs {base}");
    }
}
