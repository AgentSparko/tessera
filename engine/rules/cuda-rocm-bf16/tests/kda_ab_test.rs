//! Lowering and live CUDA parity tests for `cuda_kda_ab` and `cuda_kda_decay`.

use tessera_cuda_rocm_bf16 as _;
use tessera_graph::{DimName::Rows, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Settings, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff, weights_with};
use tessera_trace::{Act, DType, Dim, DimExpr, EntryKind, Linear, Model, PathSeg, Port, Role};
use tessera_trace::{TensorType, Vector, Weights};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Var {
    Norm,
    BadExp,
    Split,
}

fn kda_graph(k: u64, n_fa: u64, heads: u64, hd: u64, var: Var) -> Graph {
    let (n, m) = (heads * hd, Model::new(vec![Dim::bounded(Rows, 128)]));
    let ty = TensorType::new(vec![Rows.into(), DimExpr::Const(k)], DType::F32);
    let port = Port {
        role: Role::Tokens,
        ty,
    };
    let h = m.entry_many(EntryKind::Forward, &[port])[0].act(Act::Silu);
    let p = |s: &str| vec![PathSeg::Field(s.into())];
    let lin = |s, a: u64, b: u64| Linear::declare(&m, &mut p(s), &[a.into(), b.into()]);
    let (w_fa, w_fb) = (lin("w_fa", k, n_fa), lin("w_fb", n_fa, n));
    let w_b = lin("w_b", k, heads);
    let dt_bias = Vector::declare(&m, &mut p("dt_bias"), &[n.into()]);
    let a_log = Vector::declare(&m, &mut p("a_log"), &[heads.into()]);
    let (f_b, bias, a) = (w_fb.stored(), dt_bias.stored(), a_log.stored());
    let (fa_s, b_s) = (w_fa.stored(), w_b.stored());
    let ps = [
        ("x", &h),
        ("f_a", fa_s),
        ("f_b", f_b),
        ("dt_bias", bias),
        ("a_log", a),
        ("b", b_s),
    ];
    let [decay, rate] = m.named("kda_ab", &ps, ["decay", "rate"], || {
        let fa = h.matmul(&w_fa);
        let ps = [("x", &fa), ("f_b", f_b), ("dt_bias", bias), ("a_log", a)];
        let [sc] = m.tapped("kda_decay", &ps, ["decay"], || {
            let fb = fa.matmul(&w_fb).add_vector(&dt_bias);
            let bad = var == Var::BadExp;
            let sh = if bad { [1, heads] } else { [heads, 1] };
            let exp = a.act(Act::Exp);
            let ae = exp
                .reshape(sh.map(Into::into).to_vec())
                .expand(u32::from(!bad), hd)
                .reshape(vec![n.into()]);
            let s = fb.mul(&ae).act(Act::Sigmoid).scale(-5.0);
            ([s.clone()], vec![("scale", s)], vec![("exp", exp)])
        });
        let d = sc.reshape(vec![Rows.into(), heads.into(), hd.into()]);
        ([d, h.matmul(&w_b).act(Act::Sigmoid)], vec![])
    });
    let r3 = rate.reshape(vec![Rows.into(), heads.into(), 1u64.into()]);
    let out = decay.add(&r3.expand(2, hd));
    if var == Var::Split {
        let r2 = h.matmul(&lin("w_b2", k, heads)).act(Act::Sigmoid);
        return m.finish([(Role::Logits, &out), (Role::Logits, &rate.add(&r2))]);
    }
    m.finish([(Role::Logits, &out), (Role::Logits, &rate)])
}

fn eval_plan(plan: Plan, ws: &[Tensor], x: &Tensor, s: &Settings) -> Vec<Tensor> {
    let mut r = open(plan, s).unwrap();
    for (i, w) in ws.iter().enumerate() {
        r.load(i as u32, w.view()).unwrap();
    }
    r.run(&[x.view()]).unwrap()
}

fn check_parity(g: &Graph, pins: Pins, rows: u64, tol: f32, exact_tol: f32, want_bfa: bool) {
    let mut noise = Noise(0x4B44_0001 ^ rows);
    let ws = weights_with(g, &mut noise, |_| (0.0, 0.08));
    let x = fill(g, &g.entries[0].inputs[0].ty, &[(Rows, rows)], &mut noise).unwrap();
    let want = run(g, &ws, 0, std::slice::from_ref(&x)).unwrap();
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(pins.clone());
        let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let is_cuda = dev.platform.backend == "cuda";
        if is_cuda {
            let has = |name| plan.steps.iter().any(|s| s.kernel.name() == name);
            let want_dec = rows <= 32 || dev.platform.arch.starts_with("sm_121");
            assert!((!want_dec || has("cuda_kda_decay")) && has("cuda_kda_bfa") == want_bfa);
        }
        let got = eval_plan(plan, &ws, &x, &settings);
        for (w, o) in want.iter().zip(&got) {
            assert!(max_abs_diff(o.floats().unwrap(), w.floats().unwrap()) < tol);
        }
        if is_cuda {
            let base_dev = dev.without("cuda_kda_ab").without("cuda_kda_decay");
            let bp = lower(g, 0, &[(Rows, rows)], &base_dev).unwrap();
            for (b, o) in eval_plan(bp, &ws, &x, &settings).iter().zip(&got) {
                assert!(max_abs_diff(o.floats().unwrap(), b.floats().unwrap()) < exact_tol);
            }
        }
    }
}

#[test]
fn kda_ab_parity() {
    let mx = |n| {
        Pins::all(named(n).unwrap())
            .pin("*bias*", BF16_FORM)
            .pin("*a_log*", BF16_FORM)
    };
    let mx_pins = mx("mxfp8");
    let bf_pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    let g_mx = kda_graph(256, 160, 5, 32, Var::Norm);
    for (rows, bfa) in [
        (1, true),
        (4, true),
        (8, true),
        (12, true),
        (20, false),
        (40, false),
        (72, false),
    ] {
        let et = if rows <= 4 { 1e-5 } else { 2e-3 };
        if rows <= 20 {
            check_parity(&g_mx, mx_pins.clone(), rows, 8e-2, et, bfa);
        }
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
    let g_small = sm(Var::Norm);
    for (r, et) in [(1, 1e-5), (8, 2e-3)] {
        check_parity(&g_small, bf_all.clone(), r, 5e-2, et, true);
    }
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
    assert_eq!(pair(&sm(Var::BadExp), 1, &dev), (0, 0));
    assert_eq!(pair(&sm(Var::Split), 1, &fav), (1, 1));
    let (mut off_ab, mut bad_kb) = (dev.clone(), dev.clone());
    off_ab.knobs.parse("cuda_kda_ab:max_rows=0").unwrap();
    bad_kb.knobs.parse("cuda_kda_decay:warps=8").unwrap();
    bad_kb.knobs.parse("cuda_kda_decay:min_blocks=16").unwrap();
    assert_eq!(pair(&g_small, 1, &off_ab), (0, 1));
    assert_eq!(pair(&g_small, 1, &bad_kb), (0, 0));
    let (i8p, d_fp8) = (mx("mxint8"), mk(mx_pins));
    let d_i8 = mk(i8p.clone());
    let dk = |d, r| {
        let p = lower(&g_mx, 0, &[(Rows, r)], d).unwrap();
        let s = p.steps.iter().find(|x| x.kernel.name() == "cuda_kda_decay");
        let k = &s.unwrap().kernel;
        let Source::Fixed { text, .. } = k.source() else {
            panic!()
        };
        (text.0.iter().any(|t| t.contains("W_I8 1")), k.load_key())
    };
    for (r, want) in [(1, (1, 1)), (3, (1, 1)), (20, (0, 1))] {
        let ((ai, ki), (af, kf)) = (dk(&d_i8, r), dk(&d_fp8, r));
        assert!(pair(&g_mx, r, &d_i8) == want && ai && !af && ki != kf);
    }
    let mxf = mk(i8p.pin("*w_fa*", named("mxfp8").unwrap()));
    assert_eq!(pair(&g_mx, 1, &mxf), (0, 1));
    // Verify BF16 TC entries and fast_exp on sm_121.
    let mut c121 = Platform::host(Limits::assumed());
    (c121.backend, c121.arch, c121.units, c121.bandwidth) =
        ("cuda".into(), "sm_121".into(), 48, 273e9);
    c121.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let d121 = Device::default()
        .on(c121)
        .pinned(bf_pins.clone())
        .with_compute(tessera_lower::Compute::Bf16);
    for (r, ent) in [
        (40, "cuda_kda_dec_bf16_tc32"),
        (72, "cuda_kda_dec_bf16_tc64"),
    ] {
        let p = lower(&g_mx, 0, &[(Rows, r)], &d121).unwrap();
        let s = p
            .steps
            .iter()
            .find(|x| x.kernel.name() == "cuda_kda_decay")
            .unwrap();
        let Source::Fixed { entry, text, .. } = s.kernel.source() else {
            panic!()
        };
        assert_eq!(entry, ent);
        assert!(text.0.iter().any(|t| t.contains("KDA_FAST_EXP 1")));
    }
    let g_c = kda_graph(128, 16, 1, 16, Var::Norm);
    let (mut xv, mut w0, mut w1) = (vec![0.0; 128], vec![0.0; 16 * 128], vec![0.0; 16 * 16]);
    (xv[0], w0[0], w0[128]) = (1.278, 1.0, 1.0 / 512.0);
    (0..16).for_each(|c| (w1[c * 16], w1[c * 16 + 1]) = (1.0, 1.0));
    let (x, f) = (Tensor::f32(vec![1, 128], xv), Tensor::f32);
    let ws = [
        f(vec![16, 128], w0),
        f(vec![16, 16], w1),
        f(vec![1, 128], vec![0.0; 128]),
        f(vec![16], vec![-1.0; 16]),
        f(vec![1], vec![1096.0f32.ln()]),
    ];
    for settings in runs() {
        let d = Device::guess(&settings).pinned(bf_pins.clone());
        if d.platform.backend != "cuda" {
            continue;
        }
        let p = lower(&g_c, 0, &[(Rows, 1)], &d).unwrap();
        assert!(p.steps.iter().any(|s| s.kernel.name() == "cuda_kda_decay"));
        let got = eval_plan(p, &ws, &x, &settings)[0].floats().unwrap()[0];
        let want = 0.5 - 5.0 / (1.0 + (-1096.0f32 / 512.0).exp());
        assert!((got - want).abs() < 0.05, "{got} vs {want}");
    }
}
