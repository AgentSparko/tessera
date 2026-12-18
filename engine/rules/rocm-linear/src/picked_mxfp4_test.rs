use crate::picked_mxfp4::rocm_mx4_source;
use crate::rocm_test::{
    GpuEnv, assert_bad_knobs, cases, dev_on, draw_vec, fixed_rocm, gpu_env, low, rdna3_platform,
    row_stage, step_names, tuned,
};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, Op, PathSeg, Placement, Port, Role, Select, Stage, TensorType,
    View,
};
use tessera_interp::{Tensor, run};
use tessera_kernel_registry::module::bare_bounds;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Weight};
use tessera_run::open;
use tessera_testkit::graphs::{push_node as pn, push_picked_entry};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn mx4_pins(bf16: bool) -> Pins {
    let pins = Pins::default().pin("w", named("mxfp4").unwrap());
    if bf16 {
        pins.activations(BF16_FORM).outputs(BF16_FORM)
    } else {
        pins.activations(F32_FORM).outputs(F32_FORM)
    }
}

fn mx4_graph(d: [u64; 6], f: (bool, bool, bool, f32, bool)) -> Graph {
    let ([ex, tk, n, k, stride, off], (rep, bf16, ep, clamp, mix)) = (d, f);
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let (r, t) = (DimExpr::from(Rows), DimExpr::Const(tk));
    let (nd, kd, exd) = (DimExpr::Const(n), DimExpr::Const(k), DimExpr::Const(ex));
    let ty = |s| TensorType::new(s, dt);
    let inp = |port| Op::Input { entry: 0, port };
    let port = |role, ty| Port { role, ty };
    let x_sh = if rep {
        vec![r.clone(), kd.clone()]
    } else {
        vec![r.clone(), t.clone(), kd.clone()]
    };
    let (x_ty, id_ty) = (
        ty(x_sh),
        TensorType::new(vec![r.clone(), t.clone()], DType::U32),
    );
    let x = pn(&mut g, inp(0), vec![], x_ty.clone());
    let ids = pn(&mut g, inp(1), vec![], id_ty.clone());
    let mut w_ty = ty(vec![exd.clone(), DimExpr::Const(stride), kd.clone()]);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let path = vec![PathSeg::Field("w".into())];
    g.weights.push(tessera_graph::Weight {
        path,
        ty: w_ty.clone(),
    });
    let mut w = pn(&mut g, Op::Weight(0), vec![], w_ty);
    if stride != n || off != 0 {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(off),
            len: nd.clone(),
        };
        w = pn(
            &mut g,
            Op::View(sl),
            vec![w],
            ty(vec![exd, nd.clone(), kd.clone()]),
        );
    }
    let pty = ty(vec![r.clone(), t.clone(), nd.clone(), kd]);
    let wp = pn(&mut g, Op::Select(Select::Gather), vec![w, ids], pty);
    let o_ty = ty(vec![r.clone(), t.clone(), nd.clone()]);
    let mut out = pn(&mut g, Op::Matmul, vec![x, wp], o_ty.clone());
    if clamp >= 0.0 {
        if clamp > 0.0 {
            let s1 = row_stage(&mut g, Stage::Scale(clamp.recip()), vec![out], o_ty.clone());
            let th = row_stage(&mut g, Stage::Act(Act::Tanh), vec![s1], o_ty.clone());
            out = row_stage(&mut g, Stage::Scale(clamp), vec![th], o_ty.clone());
        }
        let rl = row_stage(&mut g, Stage::Act(Act::Relu), vec![out], o_ty.clone());
        out = row_stage(&mut g, Stage::Mul, vec![rl, rl], o_ty);
    }
    let (xp, ip) = (port(Role::Logits, x_ty), port(Role::Tokens, id_ty));
    if mix {
        let g_ty = ty(vec![r.clone(), t]);
        let gw = pn(&mut g, inp(2), vec![], g_ty.clone());
        out = pn(&mut g, Op::Mix(1), vec![out, gw], ty(vec![r, nd]));
        push_picked_entry(&mut g, xp, ip, out);
        g.entries[0].inputs.push(port(Role::Logits, g_ty));
    } else {
        push_picked_entry(&mut g, xp, ip, out);
    }
    g
}

fn to_bf16(t: &Tensor) -> Tensor {
    let b = BF16_FORM.pack(&t.view().to_f32().unwrap());
    Tensor::from_bytes(t.shape.clone(), DType::Bf16, &b)
}

fn run_gpu(
    env: &GpuEnv,
    g: &Graph,
    dev: &tessera_lower::Device,
    bytes: Vec<u8>,
    ins: &[Tensor],
    bf16: bool,
    want_step: Option<&str>,
) -> Vec<f32> {
    let plan = low(g, ins[1].shape[0] as u64, dev);
    if let Some(w) = want_step {
        let st = step_names(&plan);
        assert!(st.contains(&w), "want {w} in {st:?}");
    }
    let mut rt = open(plan, &env.settings).unwrap();
    rt.load_weight(0, &Weight::Packed(named("mxfp4").unwrap(), bytes))
        .unwrap();
    let gs: Vec<_> = ins
        .iter()
        .enumerate()
        .map(|(i, t)| {
            if bf16 && i != 1 {
                to_bf16(t)
            } else {
                t.clone()
            }
        })
        .collect();
    let vs: Vec<_> = gs.iter().map(Tensor::view).collect();
    rt.run(&vs).unwrap().remove(0).view().to_f32().unwrap()
}

fn check_mx4_case(
    env: &GpuEnv,
    ci: usize,
    dims: [u64; 6],
    flags: (bool, bool, bool, f32, bool),
    toks: usize,
    ep: Option<(usize, usize)>,
    oob: u8,
) {
    let mx4 = named("mxfp4").unwrap();
    let ([ex, tk, _, k, stride, _], (rep, bf16, _, _, mix)) = (dims, flags);
    let (tk_u, k_u, st_u) = (tk as usize, k as usize, stride as usize);
    let (rows, x_rows) = (toks * tk_u, if rep { toks } else { toks * tk_u });
    let (first, loc) = ep.map_or((0, ex as usize), |(r, rk)| {
        (rk * ex as usize / r, ex as usize / r)
    });
    let mut rng = Noise(2000 + ci as u64 * 31);
    let bytes = mx4.pack(&draw_vec(loc * st_u * k_u, 0.35, 0.0, &mut rng));
    let w_u = mx4.unpack_all(&bytes);
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let x_v = act.roundtrip(&draw_vec(x_rows * k_u, 0.5, 0.0, &mut rng));
    let x_sh = if rep {
        vec![toks, k_u]
    } else {
        vec![toks, tk_u, k_u]
    };
    let ids: Vec<u32> = (0..rows)
        .map(|r| match oob {
            0 => (r * 3 % loc) as u32,
            1 if r % 3 == 0 => first.saturating_sub(1) as u32,
            1 if r % 5 == 0 => (first + loc + 1) as u32,
            1 => (first + r % loc) as u32,
            _ => (first + loc + r % 3) as u32,
        })
        .collect();
    let mut ins = vec![Tensor::f32(x_sh, x_v), Tensor::u32(vec![toks, tk_u], ids)];
    if mix {
        let gv = act.roundtrip(&draw_vec(rows, 0.4, 0.3, &mut rng));
        ins.push(Tensor::f32(vec![toks, tk_u], gv));
    }
    let mut dev = dev_on(&env.platform, mx4_pins(bf16));
    if let Some((ranks, rk)) = ep {
        dev = dev.ranked(vec![0; ranks]).as_rank(rk as u32);
    }
    let is_pf = rows >= 64 && rows * 10 >= loc * 10;
    let want_n = if is_pf {
        "rocm_picked_mxfp4_pf"
    } else if mix {
        "rocm_picked_mxfp4_mix"
    } else {
        "rocm_picked_mxfp4"
    };
    let got = run_gpu(
        env,
        &mx4_graph(dims, flags),
        &dev,
        bytes,
        &ins,
        bf16,
        Some(want_n),
    );
    if oob == 2 {
        assert!(got.iter().all(|&v| v == 0.0), "case {ci} OOB!=0");
        return;
    }
    let g_ref = mx4_graph(dims, (rep, false, false, flags.3, mix));
    let mut full_w = vec![0.0f32; ex as usize * st_u * k_u];
    full_w[first * st_u * k_u..][..w_u.len()].copy_from_slice(&w_u);
    let w_ref = Tensor::f32(vec![ex as usize, st_u, k_u], full_w);
    let want = run(&g_ref, &[w_ref], 0, &ins).unwrap()[0]
        .view()
        .to_f32()
        .unwrap();
    let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
    println!("mx4 case {ci}: cos={cos:.6} max_abs={diff:.3e}");
    let tol = if bf16 { 1.5 } else { 5e-2 };
    assert!(
        cos > 0.9999 && diff < tol,
        "case {ci}: cos={cos:.6} diff={diff:e}"
    );
}

fn check_mx4_edges(env: &GpuEnv, direct: bool) {
    let (k, mid_k, bf16) = if direct {
        (256, 256, true)
    } else {
        (128, 32, false)
    };
    let device = |bf16| {
        let dev = dev_on(&env.platform, mx4_pins(bf16));
        if direct {
            tuned(
                &dev,
                &[
                    "rocm_picked_mxfp4:tile_mode=3",
                    "rocm_picked_mxfp4:reg_steps=2",
                ],
            )
        } else {
            dev
        }
    };
    let mx4 = named("mxfp4").unwrap();
    let e2m1 = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut w_raw = vec![0.0f32; 2 * 8 * k];
    w_raw[..16].copy_from_slice(&e2m1);
    w_raw[k + 32..k + 40].fill(6.0 * 2.0f32.powi(-96));
    let mut bytes = mx4.pack(&w_raw);
    let blk = |eb: u8, nb: u8| {
        let mut b = [nb; 17];
        b[0] = eb;
        b
    };
    let rb = k / 32 * 17;
    bytes[2 * rb + 17..2 * rb + 34].copy_from_slice(&blk(0x00, 0x66));
    bytes[3 * rb + 34..3 * rb + 51].copy_from_slice(&blk(0xFF, 0x66));
    bytes[4 * rb + 34..4 * rb + 51].copy_from_slice(&blk(0xFF, 0x00));
    let mut b_mix = blk(0xFF, 0x66);
    b_mix[1] = 0x60;
    bytes[5 * rb + 34..5 * rb + 51].copy_from_slice(&b_mix);
    let mut x_v = vec![0.0f32; k];
    (0..16).for_each(|i| x_v[i] = (i + 1) as f32);
    x_v[32..40].fill(2.0f32.powi(125));
    x_v[64..96].fill(1.0);
    let g = mx4_graph([2, 2, 8, k as u64, 8, 0], (true, bf16, false, -1.0, false));
    let dev = device(bf16);
    let want0: f32 = e2m1
        .iter()
        .enumerate()
        .map(|(i, &v)| v * (i + 1) as f32)
        .sum();
    // BF16 mid-rounding sensitive clamped ReLU^2 check.
    let g_bf = mx4_graph(
        [2, 2, 4, mid_k as u64, 4, 0],
        (true, true, false, 16.0, false),
    );
    let (mut w_bf, mut x_bf) = (vec![0.0f32; 2 * 4 * mid_k], vec![0.0f32; mid_k]);
    w_bf[..32].fill(1.0);
    (x_bf[0], x_bf[1]) = (8.0, 0.03125);
    let bf_bytes = mx4.pack(&w_bf);
    let dev_bf = device(true);
    if direct {
        for graph in [&g, &g_bf] {
            let plan = low(graph, 1, &dev_bf);
            let (entry, text) = fixed_rocm(plan.steps[0].kernel.source());
            assert_eq!(entry, "rocm_mx4_r4");
            assert!(text.contains("#define MX4_REG_STEPS 2"));
        }
    }
    let mid = BF16_FORM.roundtrip(&[8.03125f32])[0];
    let r = (16.0 * (mid / 16.0).tanh()).max(0.0);
    let want_bf = BF16_FORM.roundtrip(&[r * r])[0];
    for (toks, want_k) in [(1usize, "rocm_picked_mxfp4"), (32, "rocm_picked_mxfp4_pf")] {
        if direct && toks != 1 {
            continue;
        }
        let ids = Tensor::u32(vec![toks, 2], vec![0; toks * 2]);
        let ins = [Tensor::f32(vec![toks, k], x_v.repeat(toks)), ids.clone()];
        let got = run_gpu(env, &g, &dev, bytes.clone(), &ins, bf16, Some(want_k));
        // gfx1151 BF16 WMMA rounds -144.0 by 1 FP32 ULP.
        assert!((got[0] - want0).abs() <= if toks == 1 { 0.0 } else { 2e-5 });
        assert_eq!((got[1], got[2]), (48.0 * 2.0f32.powi(29), 0.0));
        assert!(got[3].is_infinite() && got[3] > 0.0 && got[4].is_nan() && got[5].is_nan());
        let bf_ins = [Tensor::f32(vec![toks, mid_k], x_bf.repeat(toks)), ids];
        let got_bf = run_gpu(
            env,
            &g_bf,
            &dev_bf,
            bf_bytes.clone(),
            &bf_ins,
            true,
            Some(want_k),
        );
        assert_eq!(got_bf[0], want_bf);
    }
}

fn check_mx4_lowers() {
    assert_eq!(bare_bounds(rocm_mx4_source(), Backend::Rocm), 0);
    assert_bad_knobs(
        &Device::default(),
        &[
            "rocm_picked_mxfp4:waves_per_eu=0",
            "rocm_picked_mxfp4:tile_mode=4",
            "rocm_picked_mxfp4:reg_steps=5",
        ],
    );
    let rdna = rdna3_platform();
    let src = |p: &tessera_lower::Plan| fixed_rocm(p.steps[0].kernel.source());
    for bf16 in [false, true] {
        let dev = dev_on(&rdna, mx4_pins(bf16));
        let g_up = mx4_graph(
            [512, 10, 4096, 768, 4096, 0],
            (true, bf16, false, 16.0, false),
        );
        let p_up = low(&g_up, 1, &dev);
        let (e_up, t_up) = src(&p_up);
        assert!(step_names(&p_up) == ["rocm_picked_mxfp4"] && e_up == "rocm_mx4_r4");
        assert!(t_up.contains("#define MX4_NT 1") && t_up.contains("#define ROCM_MX4_WAVES 8"));
        let p_pf = low(&g_up, 64, &dev);
        assert_eq!(
            step_names(&p_pf),
            ["rocm_picked_group", "rocm_picked_mxfp4_pf"]
        );
        assert_eq!(fixed_rocm(p_pf.steps[1].kernel.source()).0, "rocm_mx4_pf");
        let g_dn = mx4_graph(
            [512, 10, 768, 4096, 768, 0],
            (false, bf16, false, -1.0, true),
        );
        let p_dn = low(&g_dn, 1, &dev);
        assert!(
            step_names(&p_dn) == ["rocm_picked_mxfp4_mix"] && src(&p_dn).0 == "rocm_mx4_mix_r1"
        );
        for (g, plan) in [(&g_up, &p_up), (&g_dn, &p_dn)] {
            assert!(src(plan).1.contains("#define MX4_REG_STEPS 4"));
            let steps = |value| {
                let device = tuned(&dev, &[format!("rocm_picked_mxfp4:reg_steps={value}")]);
                src(&low(g, 1, &device)).1
            };
            assert!(steps(2).contains("#define MX4_REG_STEPS 2"));
            assert!(!steps(0).contains("#define MX4_REG_STEPS"));
        }
        let g_nar = mx4_graph([32, 4, 64, 2048, 64, 0], (true, bf16, false, -1.0, false));
        assert_eq!(src(&low(&g_nar, 1, &dev)).0, "rocm_mx4_nar4");
        let sp = [
            "rocm_picked_mxfp4:tile_mode=2",
            "rocm_picked_mxfp4:waves_per_eu=6",
            "rocm_picked_mxfp4:nt=0",
        ];
        let (e2, t2) = src(&low(&g_up, 1, &tuned(&dev, &sp)));
        assert!(
            e2 == "rocm_mx4_r2"
                && t2.contains("#define ROCM_MX4_WAVES 6")
                && !t2.contains("#define MX4_NT")
        );
    }
    let mut cdna = rdna;
    (cdna.arch, cdna.limits.lanes) = ("gfx942".into(), 64);
    let g = mx4_graph([8, 2, 64, 128, 64, 0], (true, false, false, -1.0, false));
    assert!(
        !step_names(&low(&g, 1, &dev_on(&cdna, mx4_pins(false)))).contains(&"rocm_picked_mxfp4")
    );
}

#[test]
fn rocm_mx4_lowers() {
    check_mx4_lowers();
}

#[test]
fn rocm_mx4_parity() {
    let Some(env) = gpu_env(91) else { return };
    if !env.platform.arch.starts_with("gfx11") && !env.platform.arch.starts_with("gfx12") {
        let g = mx4_graph([8, 2, 64, 128, 64, 0], (true, false, false, -1.0, false));
        let dev = dev_on(&env.platform, mx4_pins(false));
        assert!(!step_names(&low(&g, 1, &dev)).contains(&"rocm_picked_mxfp4"));
        return;
    }
    let list = cases![
        ([8, 4, 67, 32, 80, 7], (true, false, false, -1.0, false), 2usize, None, 0u8);
        ([4, 2, 2052, 768, 2052, 0], (true, false, false, 16.0, false), 1, None, 0);
        ([8, 4, 131, 768, 131, 0], (true, true, false, 16.0, false), 4, None, 0);
        ([8, 4, 65, 992, 65, 0], (true, false, false, 0.0, false), 1, None, 0);
        ([8, 4, 65, 1056, 65, 0], (false, true, false, 0.0, false), 2, None, 0);
        ([16, 4, 64, 2080, 72, 4], (true, false, true, 16.0, false), 1, Some((4, 2)), 1);
        ([16, 10, 768, 4096, 768, 0], (false, false, false, -1.0, true), 1, None, 0);
        ([16, 4, 131, 1056, 140, 3], (false, true, true, -1.0, true), 2, Some((4, 1)), 1);
        ([8, 4, 67, 576, 67, 0], (true, false, false, -1.0, true), 1, None, 0);
        ([16, 4, 67, 576, 67, 0], (true, false, true, -1.0, true), 1, Some((4, 2)), 2);
        ([8, 4, 131, 768, 140, 3], (true, false, false, 16.0, false), 16, None, 0);
        ([16, 4, 195, 576, 195, 0], (true, true, true, 16.0, false), 32, Some((4, 2)), 1);
        ([16, 8, 768, 1056, 768, 0], (false, false, false, -1.0, true), 32, None, 0);
        ([16, 4, 67, 128, 67, 0], (true, false, true, -1.0, false), 16, Some((4, 2)), 2);
        ([4, 2, 2052, 768, 2052, 0], (true, true, false, 16.0, false), 1, None, 0);
        ([16, 10, 768, 4096, 768, 0], (false, true, false, -1.0, true), 1, None, 0);
    ];
    for (ci, &(d, f, t, ep, oob)) in list.iter().enumerate() {
        check_mx4_case(&env, ci, d, f, t, ep, oob);
    }
    check_mx4_edges(&env, false);
    check_mx4_edges(&env, true);
}
