use crate::rocm_test::{
    GpuEnv, add_weight, dev_on, draw_f32, draw_vec, gpu_env, load_all, low, mixed_bytes,
    picked_trellis_graph, rdna3_platform, rocm_gpu_setup, row_stage, run_close, step_names,
    trellis_bytes,
};
use crate::softcap_test::inkling_moe_graph;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, DimExpr, Graph, Op, Output, Port, Role, Stage, TensorType, View};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::graphs::push_node as push;
use tessera_testkit::{Noise, freeze_local_rows};

#[test]
fn rocm_picked_parity() {
    let Some(mut env) = gpu_env(42) else {
        return;
    };
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let mix = Some(&mix_w[..]);
    for (fname, widths, opts, m) in [
        ("trellis_k2_pmcgx", None, (true, true, 0u32, 1u32), 1u64),
        ("trellis_k3_pmcgx", None, (true, false, 1, 2), 4),
        ("trellis_k4_pmcgx", None, (true, true, 2, 1), 1),
        ("trellis_k3_pmcgx", None, (false, true, 0, 1), 4),
        ("trellis_k3_mul1", None, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 4),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 4),
        ("trellis_k3_pmcgx", None, (true, true, 0, 1), 16),
        ("trellis_k4_pmcgx", None, (true, false, 1, 2), 32),
        ("trellis_k2_pmcgx", None, (false, true, 0, 1), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 16),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 65),
        ("trellis_k2_pmul1x_f16", None, (true, true, 0, 1), 1),
        ("trellis_k3_pmul1x_f16", None, (true, false, 1, 2), 4),
        ("trellis_k4_pmul1x_f16", None, (true, true, 2, 1), 1),
        ("trellis_k4_pmul1x_f16", None, (false, true, 0, 1), 32),
        ("trellis_k4_pmul1x_f16", None, (true, true, 0, 1), 16),
        ("trellis_k4_pmul1x_f16", None, (true, false, 1, 2), 32),
        ("trellis_mix_pmul1x_f16", mix, (true, true, 0, 1), 16),
        ("trellis_mix_pmul1x_f16", mix, (true, true, 2, 1), 65),
    ] {
        check_picked_trellis(fname, widths, [8, 4, 256, 256], opts, m, &mut env);
    }
}

#[test]
fn rocm_k4p5_parity() {
    let Some(mut env) = gpu_env(43) else {
        return;
    };
    for (opts, m) in [
        ((true, true, 0u32, 1u32), 1u64),
        ((true, false, 1, 2), 4),
        ((true, true, 0, 1), 16),
        ((true, false, 1, 2), 32),
        ((true, true, 2, 1), 65),
    ] {
        check_picked_trellis(
            "trellis_k4p5_pmul1x_f16",
            None,
            [8, 4, 256, 256],
            opts,
            m,
            &mut env,
        );
    }
}

fn check_picked_trellis(
    fname: &str,
    widths: Option<&[u32]>,
    dims: [usize; 4],
    opts: (bool, bool, u32, u32),
    m: u64,
    env: &mut GpuEnv,
) {
    let [experts, top_k, inp, out] = dims;
    let (turned, repeat, post, side) = opts;
    let g = picked_trellis_graph(dims.map(|d| d as u64), turned, repeat, post);
    let form = named(fname).unwrap();
    let bytes = if let Some(ws) = widths {
        mixed_bytes([inp, out], side, ws, &mut env.draws)
    } else {
        let k2 = trellis::parse_form_half(fname).unwrap().0 as usize;
        trellis_bytes(k2, experts, [inp, out], side, false, &mut env.draws)
    };
    let mut weights = vec![Tensor::f32(
        vec![experts, out, inp],
        form.unpack_all(&bytes),
    )];
    let mut draw_vec = |n: usize| -> Vec<f32> { (0..n).map(|_| env.draws.draw() * 0.5).collect() };
    if turned {
        weights.push(Tensor::f32(vec![experts, inp], draw_vec(experts * inp)));
        weights.push(Tensor::f32(vec![experts, out], draw_vec(experts * out)));
    }
    if post == 1 {
        weights.push(Tensor::f32(vec![out], draw_vec(out)));
    }
    let ms = m as usize;
    let x_sh = if repeat {
        vec![ms, inp]
    } else {
        vec![ms, top_k, inp]
    };
    let x_len: usize = x_sh.iter().product();
    let mut inputs = vec![
        Tensor::f32(x_sh, draw_vec(x_len)),
        Tensor::u32(
            vec![ms, top_k],
            (0..ms * top_k).map(|i| (i % experts) as u32).collect(),
        ),
    ];
    if post == 2 {
        inputs.push(Tensor::f32(
            vec![ms, top_k, out],
            draw_vec(ms * top_k * out),
        ));
    }
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::default().pin("w", form));
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let want_prefix = if ms * top_k >= 64 && ms * top_k >= experts * 4 {
        "rocm_picked_pf"
    } else {
        "rocm_picked_trellis"
    };
    assert!(
        names.iter().any(|n| n.starts_with(want_prefix)),
        "{fname} m={m} picked {names:?}"
    );
    let mut runner = open(plan, &env.settings).unwrap();
    load_all(&mut *runner, &weights, &[Some(Weight::Packed(form, bytes))]);
    let tag = format!("{fname} p={post} s={side} m={m} {names:?}");
    let q8_pf = (env.platform.arch.starts_with("gfx12")
        || names.iter().any(|n| n.contains("_a8_")))
        && want_prefix == "rocm_picked_pf";
    let tol = [if q8_pf { 0.999 } else { 0.9999 }, f32::INFINITY];
    run_close(&mut *runner, &inputs, &want[0], tol, &tag);
}

/// `g` with `Rows` fixed at `rows` and removed from dims.
fn freeze_rows(g: Graph, rows: u64) -> Graph {
    let mut g = freeze_local_rows(g, rows);
    g.dims.retain(|d| d.name != Rows);
    g
}

#[test]
fn rocm_picked_ks_scoped() {
    let rdna = rdna3_platform();
    let form = named("trellis_k3_pmcgx").unwrap();
    let g_moe = picked_trellis_graph([8, 4, 256, 256], true, true, 0);
    let dev_moe = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", form));
    let g_glu = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let dev_glu = Device::default().on(rdna).pinned(
        Pins::default()
            .pin("gate_w", form)
            .pin("up_w", form)
            .pin("down_w", form),
    );
    let has_reduce = |g: &Graph,
                      sizes: &[(tessera_graph::DimName, u64)],
                      base: &Device,
                      prefix: &str,
                      spec: Option<&str>| {
        let mut d = base.clone();
        if let Some(s) = spec {
            d.knobs.parse(s).unwrap();
        }
        let plan = lower(g, 0, sizes, &d).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name().starts_with(prefix)),
            "expected {prefix} step in {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );
        plan.steps.iter().any(|s| s.kernel.name().contains("_sk_"))
    };
    let spec = |r, chip| format!("rocm_picked_trellis:split_goal=1,rows={r}..{r},chip={chip}");
    for (g, dev, prefix, kind) in [
        (&g_moe, &dev_moe, "rocm_picked_trellis", "moe"),
        (&g_glu, &dev_glu, "rocm_picked_glu", "glu"),
    ] {
        let fixed = freeze_rows(g.clone(), 1);
        for (g, sizes, hit_r, miss_r, how) in [
            (g, &[(Rows, 1)][..], 1, 4, "named"),
            (&fixed, &[][..], 4, 1, "fallback"),
        ] {
            let tag = format!("{kind}/{how}");
            let reduces = |s: Option<String>| has_reduce(g, sizes, dev, prefix, s.as_deref());
            assert!(reduces(None), "{tag} base splits K");
            let hit = Some(spec(hit_r, "gfx1151"));
            assert!(!reduces(hit), "{tag} scoped hit disables K split");
            let bad_rows = Some(spec(miss_r, "gfx1151"));
            assert!(reduces(bad_rows), "{tag} wrong rows misses");
            let bad_chip = Some(spec(hit_r, "gfx1100"));
            assert!(reduces(bad_chip), "{tag} wrong chip misses");
        }
    }
}

fn mix_graph(dims: [usize; 4], post: u32, shared_k: Option<usize>) -> Graph {
    let [_, top_k, _, out] = dims;
    let mut g = picked_trellis_graph(dims.map(|d| d as u64), true, false, post);
    let down = g.entries[0].outputs[0].node;
    let c = |d| DimExpr::Const(d as u64);
    let ty2 = |d| TensorType::new(vec![DimExpr::from(Rows), c(d)], DType::F32);
    let add_in = |g: &mut Graph, d| {
        let (port, ty) = (g.entries[0].inputs.len() as u32, ty2(d));
        g.entries[0].inputs.push(Port {
            role: Role::Tokens,
            ty: ty.clone(),
        });
        push(g, Op::Input { entry: 0, port }, Vec::new(), ty)
    };
    let (w_in, out_ty) = (add_in(&mut g, top_k), ty2(out));
    let mut node = push(&mut g, Op::Mix(1), vec![down, w_in], out_ty.clone());
    if let Some(k_sh) = shared_k {
        let (x_sh, gate) = (add_in(&mut g, k_sh), add_in(&mut g, 1));
        let w_sh = add_weight(&mut g, "w_sh", vec![c(out), c(k_sh)]);
        let mm = push(&mut g, Op::Matmul, vec![x_sh, w_sh], out_ty.clone());
        let sig = row_stage(&mut g, Stage::Act(Act::Sigmoid), vec![gate], ty2(1));
        let ex = push(
            &mut g,
            Op::View(View::Expand {
                axis: 1,
                to: c(out),
            }),
            vec![sig],
            out_ty.clone(),
        );
        let mul = row_stage(&mut g, Stage::Mul, vec![mm, ex], out_ty.clone());
        node = row_stage(&mut g, Stage::Add, vec![node, mul], out_ty);
    }
    g.entries[0].outputs = vec![Output {
        role: Role::Logits,
        node,
    }];
    g
}

#[test]
fn rocm_picked_mix_parity() {
    let (rdna, gpu, mut rng) = (rdna3_platform(), rocm_gpu_setup(), Noise(99));
    let mut cases = Vec::new();
    for fname in ["trellis_k4_pmcgx", "trellis_k4_pmul1x_f16"] {
        for (post, sh) in [(0u32, None), (1, None), (0, Some(512)), (1, Some(512))] {
            cases.push((fname, 8usize, [16usize, 8, 512, 2048], 1usize, post, sh));
        }
    }
    cases.extend([
        ("trellis_k4_pmcgx", 8, [8, 4, 256, 256], 65, 0, None),
        ("trellis_k4_pmul1x_f16", 8, [8, 4, 256, 256], 17, 1, None),
        ("trellis_k4p5_pmul1x_f16", 9, [8, 3, 256, 256], 25, 0, None),
    ]);
    for (fname, k2, [ex, top_k, inp, out], toks, post, shared_k) in cases {
        let form = named(fname).unwrap();
        let pins = Pins::default().pin("w", form).pin("w_sh", BF16_FORM);
        let dev = Device::default().on(rdna.clone()).pinned(pins.clone());
        let g = mix_graph([ex, top_k, inp, out], post, shared_k);
        let a8_def = toks > 1 && fname.contains("pmul1x_f16");
        let pfx = match (toks > 1, a8_def, shared_k.is_some()) {
            (true, true, _) => "rocm_picked_pf_mix_a8_t",
            (true, false, _) => "rocm_picked_pf_mix_t",
            (false, _, true) => "rocm_picked_mix_shared",
            (false, _, false) => "rocm_picked_trellis_mix_t",
        };
        let plan = lower(&g, 0, &[(Rows, toks as u64)], &dev).unwrap();
        assert_eq!(
            plan.steps.last().unwrap().kernel.name(),
            format!("{pfx}_{fname}")
        );
        if toks == 1 {
            assert_eq!(plan.steps.len(), 1);
        } else {
            let mut off = dev.clone();
            off.knobs
                .parse("rocm_picked_trellis:pf_atomic_mix=0")
                .unwrap();
            let p = lower(&g, 0, &[(Rows, toks as u64)], &off).unwrap();
            let uf = format!(
                "{}_{fname}",
                if a8_def {
                    "rocm_picked_pf_a8_t"
                } else {
                    "rocm_picked_pf_t"
                }
            );
            assert!(p.steps.iter().any(|s| s.kernel.name() == uf));
            if a8_def {
                let mut f16 = dev.clone();
                f16.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Fp16;
                let p = lower(&g, 0, &[(Rows, toks as u64)], &f16).unwrap();
                assert_eq!(
                    p.steps.last().unwrap().kernel.name(),
                    format!("rocm_picked_pf_mix_t_{fname}")
                );
            }
        }
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let side = 1 + u32::from(toks > 1);
        let bytes = trellis_bytes(k2, ex, [inp, out], side, false, &mut rng);
        let ids: Vec<u32> = (0..toks * top_k)
            .map(|i| if toks == 1 { i } else { rng.word() as usize + i } as u32 % ex as u32)
            .collect();
        let mut draw = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.draw() * 0.5).collect() };
        let mut ws = vec![
            Tensor::f32(vec![ex, out, inp], form.unpack_all(&bytes)),
            Tensor::f32(vec![ex, inp], draw(ex * inp)),
            Tensor::f32(vec![ex, out], draw(ex * out)),
        ];
        if post == 1 {
            ws.push(Tensor::f32(vec![out], draw(out)));
        }
        let mut packed = vec![Some(Weight::Packed(form, bytes))];
        packed.resize_with(ws.len(), || None);
        let mut ins = vec![
            Tensor::f32(vec![toks, top_k, inp], draw(toks * top_k * inp)),
            Tensor::u32(vec![toks, top_k], ids),
            Tensor::f32(vec![toks, top_k], draw(toks * top_k)),
        ];
        if let Some(k_sh) = shared_k {
            let raw: Vec<f32> = draw(out * k_sh)
                .into_iter()
                .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
                .collect();
            ws.push(Tensor::f32(vec![out, k_sh], raw.clone()));
            packed.push(Some(Weight::Packed(BF16_FORM, BF16_FORM.pack(&raw))));
            ins.push(Tensor::f32(vec![toks, k_sh], draw(toks * k_sh)));
            ins.push(Tensor::f32(vec![toks, 1], draw(toks)));
        }
        let want = run(&g, &ws, 0, &ins).unwrap();
        let live = Device::default().on(platform.clone()).pinned(pins);
        let live_plan = lower(&g, 0, &[(Rows, toks as u64)], &live).unwrap();
        let is_a8 = live_plan
            .steps
            .iter()
            .any(|s| s.kernel.name().contains("_a8_"));
        let mut runner = open(live_plan, settings).unwrap();
        load_all(&mut *runner, &ws, &packed);
        let tag = format!("{fname} m={toks} p={post} sh={}", shared_k.is_some());
        let tol = if is_a8 {
            [0.999, f32::INFINITY]
        } else {
            [0.9999, 1e-2]
        };
        run_close(&mut *runner, &ins, &want[0], tol, &tag);
    }
    let a8 = Device::default().on(rdna).pinned(
        Pins::default()
            .pin("gate_w", named("trellis_k4p5_pmul1x_f16").unwrap())
            .pin("up_w", named("trellis_k4p5_pmul1x_f16").unwrap())
            .pin("down_w", named("trellis_k4p5_pmul1x_f16").unwrap()),
    );
    let g = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let names: Vec<&str> = lower(&g, 0, &[(Rows, 65)], &a8)
        .unwrap()
        .steps
        .iter()
        .map(|s| s.kernel.name())
        .collect();
    assert!(names.contains(&"rocm_picked_prep_pair_a8"), "{names:?}");
    assert!(
        names.contains(&"rocm_picked_pf_a8_t_trellis_k4p5_pmul1x_f16"),
        "{names:?}"
    );
}

#[test]
fn rocm_picked_rocmfpx_parity() {
    let Some(mut env) = gpu_env(97) else { return };
    let [ex, tk, inp, out] = [8usize, 4, 1056, 259];
    for fname in ["rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let form = named(fname).unwrap();
        let bytes = form.pack(&draw_vec(ex * out * inp, 0.5, 0.0, &mut env.draws));
        let weights = vec![Tensor::f32(vec![ex, out, inp], form.unpack_all(&bytes))];
        let dev = dev_on(&env.platform, Pins::default().pin("w", form));
        for (rep, m) in [(true, 1u64), (false, 16u64)] {
            let g = picked_trellis_graph([ex, tk, inp, out].map(|d| d as u64), false, rep, 0);
            let ms = m as usize;
            let sh = if rep {
                vec![ms, inp]
            } else {
                vec![ms, tk, inp]
            };
            let ids = Tensor::u32(
                vec![ms, tk],
                (0..ms * tk).map(|i| (i % ex) as u32).collect(),
            );
            let inputs = vec![draw_f32(sh, 0.5, 0.0, &mut env.draws), ids];
            let want = run(&g, &weights, 0, &inputs).unwrap();
            let plan = low(&g, m, &dev);
            assert_eq!(step_names(&plan), [format!("rocm_picked_{fname}")]);
            let mut r = open(plan, &env.settings).unwrap();
            load_all(
                &mut *r,
                &weights,
                &[Some(Weight::Packed(form, bytes.clone()))],
            );
            let tag = format!("{fname} r={rep} m={m}");
            run_close(&mut *r, &inputs, &want[0], [0.99999, 1e-3], &tag);
        }
    }
}
