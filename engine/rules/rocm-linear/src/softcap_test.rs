//! Selection and parity tests for ROCm softcapped SwiGLU MoE fusion.

use crate::rocm_test::{
    add_weight, cases, dev_on, draw_vec, gpu_env, guess_on, load_all, low, mixed_bytes,
    rdna3_platform, rotated_matmul, row_stage, run_close, step_names, trellis_bytes,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role,
    Shape, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Pins, Weight};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

fn softcap(g: &mut Graph, x: NodeId, cap: f32, ty: &TensorType) -> NodeId {
    let s1 = row_stage(g, Stage::Scale(cap.recip()), vec![x], ty.clone());
    let th = row_stage(g, Stage::Act(Act::Tanh), vec![s1], ty.clone());
    row_stage(g, Stage::Scale(cap), vec![th], ty.clone())
}

pub(crate) fn moe_pins(form_name: &str) -> Pins {
    let f = named(form_name).unwrap();
    Pins::default()
        .pin("gate_w", f)
        .pin("up_w", f)
        .pin("down_w", f)
}

pub(crate) fn inkling_moe_graph(dims: [u64; 4], gcap: f32, ucap: f32) -> Graph {
    inkling_moe_graph_signed(dims, gcap, ucap, false)
}

fn inkling_moe_graph_signed(dims: [u64; 4], gcap: f32, ucap: f32, signs_in: bool) -> Graph {
    let [_, top_k, hidden, ffn] = dims;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let [row, tk, h_d, f_d] = [DimExpr::from(Rows), top_k.into(), hidden.into(), ffn.into()];
    let ty = |sh| TensorType::new(sh, DType::F32);
    let x_ty = ty(vec![row.clone(), h_d.clone()]);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let inp = |g: &mut Graph, port, t: &TensorType| {
        push_node(g, Op::Input { entry: 0, port }, vec![], t.clone())
    };
    let (x_in, ids_in) = (inp(&mut g, 0, &x_ty), inp(&mut g, 1, &ids_ty));
    let x_src = if signs_in {
        let s = add_weight(&mut g, "signs_in", vec![h_d.clone()]);
        row_stage(&mut g, Stage::Mul, vec![x_in, s], x_ty.clone())
    } else {
        x_in
    };
    let one = vec![row.clone(), 1u64.into(), h_d.clone()];
    let rsh_op = Op::View(View::Reshape(Shape(one.clone())));
    let rsh = push_node(&mut g, rsh_op, vec![x_src], ty(one));
    let slot_ty = ty(vec![row.clone(), tk.clone(), h_d.clone()]);
    let exp = Op::View(View::Expand {
        axis: 1,
        to: tk.clone(),
    });
    let slots = push_node(&mut g, exp, vec![rsh], slot_ty.clone());
    let gate = rotated_matmul(&mut g, slots, ids_in, "gate_", dims);
    let up = rotated_matmul(&mut g, slots, ids_in, "up_", dims);
    let f_ty = ty(vec![row, tk, f_d]);
    let st = |g: &mut Graph, s, a| row_stage(g, s, a, f_ty.clone());
    let up_cap = softcap(&mut g, up, ucap, &f_ty);
    let gate_cap = softcap(&mut g, gate, gcap, &f_ty);
    let half = st(&mut g, Stage::Scale(0.5), vec![gate_cap]);
    let g_half = st(&mut g, Stage::Scale(0.5), vec![gate]);
    let g_th = st(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
    let swung = st(&mut g, Stage::Mul, vec![half, g_th]);
    let lhs = st(&mut g, Stage::Add, vec![half, swung]);
    let inner = st(&mut g, Stage::Mul, vec![lhs, up_cap]);
    let down = rotated_matmul(
        &mut g,
        inner,
        ids_in,
        "down_",
        [dims[0], dims[1], ffn, hidden],
    );
    let s_out = add_weight(&mut g, "signs_out", vec![h_d]);
    let out = row_stage(&mut g, Stage::Mul, vec![down, s_out], slot_ty);
    let inputs = vec![
        Port {
            role: Role::Logits,
            ty: x_ty,
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty,
        },
    ];
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

#[test]
fn rocm_softcap_selection() {
    let dev = guess_on(rdna3_platform(), moe_pins("trellis_mix_pmcgx"));
    let g = inkling_moe_graph([128, 8, 2304, 1152], 4.0, 25.0);
    for (m, want_n, want_prep, want_red, want_glu, want_down) in cases![
        (1u64, 2usize, 0usize, 0usize, "glu_sk_t", "trellis_t");
        (2, 3, 0, 0, "glu_grp_t", "trellis_grp_t"); (8, 3, 0, 0, "glu_grp_t", "trellis_grp_t");
        (64, 3, 0, 0, "glu_grp_t", "trellis_grp_t"); (96, 5, 2, 0, "glu_pf_t", "pf_t");
        (256, 5, 2, 0, "glu_pf_t", "pf_t"); (600, 6, 2, 0, "pf_t", "pf_t");
        (900, 6, 2, 0, "pf_t", "pf_t")
    ] {
        let names = step_names(&low(&g, m, &dev));
        assert_eq!(names.len(), want_n, "m={m} got {names:?}");
        assert!(!names.contains(&"strided") && !names.iter().any(|nm| nm.starts_with("map")));
        let preps = names.iter().filter(|nm| nm.contains("_prep")).count();
        let reds = names.iter().filter(|nm| nm.ends_with("_reduce")).count();
        assert_eq!((preps, reds), (want_prep, want_red), "m={m} got {names:?}");
        for want in [want_glu, want_down] {
            let p = format!("rocm_picked_{want}");
            assert!(names.iter().any(|nm| nm.starts_with(&p)));
        }
    }
    let g_signed = inkling_moe_graph_signed([128, 8, 2304, 1152], 4.0, 25.0, true);
    for (m, want_n) in [(1, 2), (4, 3)] {
        let names = step_names(&low(&g_signed, m, &dev));
        assert!(names.len() == want_n && !names.iter().any(|nm| nm.starts_with("map")));
    }
    let dev_k9 = guess_on(rdna3_platform(), moe_pins("trellis_k4p5_pmul1x_f16"));
    for (m, want) in cases![
        (1u64, "rocm_pick_glu_p16k9"); (4, "rocm_pick_glu_gk9");
        (256, "rocm_glu_pf32_p16k9"); (900, "rocm_pick_pf128_p16k9_a8")
    ] {
        assert!(
            low(&g, m, &dev_k9)
                .steps
                .iter()
                .any(|s| &*s.kernel.entry() == want)
        );
    }
}

fn signs(n: usize, rng: &mut Noise) -> Vec<f32> {
    (0..n)
        .map(|_| if rng.word() & 1 == 0 { 1.0 } else { -1.0 })
        .collect()
}

#[test]
fn rocm_softcap_parity() {
    let Some(mut env) = gpu_env(0x50F7_CA99) else {
        return;
    };
    let (widths, [ex, tk, h, f]) = ([2u32, 3, 4, 3, 2, 4, 3, 4], [8usize, 4, 256, 256]);
    let dims = [ex as u64, tk as u64, h as u64, f as u64];
    let all = cases![
        (1u64, 4.0f32, 25.0f32, false); (4, 6.5, 15.0, true); (16, 4.0, 25.0, false);
        (32, 4.0, 25.0, false); (65, 5.0, 20.0, false); (9, 3.5, 18.0, false);
        (1, 4.0, 25.0, true); (100, 4.5, 22.0, false)
    ];
    let forms = [
        ("trellis_mix_pmcgx", 8),
        ("trellis_mix_pmul1x_f16", 5),
        ("trellis_k4p5_pmul1x_f16", 4),
    ];
    for (fname, n_cases) in forms {
        let mix_form = named(fname).unwrap();
        let dev = dev_on(&env.platform, moe_pins(fname));
        let rng = &mut env.draws;
        for &(m, gcap, ucap, signs_in) in &all[..n_cases] {
            let g = inkling_moe_graph_signed(dims, gcap, ucap, signs_in);
            let plan = low(&g, m, &dev);
            let names = step_names(&plan);
            assert!(!names.iter().any(|nm| nm.starts_with("map")));
            let (mut ws, mut packed) = (Vec::new(), Vec::new());
            for w in &g.weights {
                let name = match &w.path[0] {
                    PathSeg::Field(s) => s.as_str(),
                    _ => "",
                };
                if name.ends_with("_w") {
                    let (kd, nd) = if name.starts_with("down") {
                        (f, h)
                    } else {
                        (h, f)
                    };
                    let bytes = if fname.contains("_mix_") {
                        mixed_bytes([kd, nd], 2, &widths, rng)
                    } else {
                        trellis_bytes(9, ex, [kd, nd], 2, false, rng)
                    };
                    ws.push(Tensor::f32(vec![ex, nd, kd], mix_form.unpack_all(&bytes)));
                    packed.push(Some(Weight::Packed(mix_form, bytes)));
                } else {
                    let sh = if matches!(name, "signs_out" | "signs_in") {
                        vec![h]
                    } else {
                        vec![ex, h]
                    };
                    ws.push(Tensor::f32(sh.clone(), signs(sh.iter().product(), rng)));
                    packed.push(None);
                }
            }
            let ms = m as usize;
            let ids = (0..ms * tk)
                .map(|i| ((rng.word() as usize + i) % ex) as u32)
                .collect();
            let x = Tensor::f32(vec![ms, h], draw_vec(ms * h, 0.5, 0.0, rng));
            let inputs = [x, Tensor::u32(vec![ms, tk], ids)];
            let want = run(&g, &ws, 0, &inputs).unwrap();
            let mut runner = open(plan, &env.settings).unwrap();
            load_all(&mut *runner, &ws, &packed);
            let q8 = names.iter().any(|nm| nm.contains("_a8_"));
            let tol = [if q8 { 0.999 } else { 0.9999 }, f32::INFINITY];
            let tag = format!("{fname} m={m} gcap={gcap} ucap={ucap}");
            run_close(&mut *runner, &inputs, &want[0], tol, &tag);
        }
    }
}

#[cfg(feature = "rocm")]
fn launch_k<C: tessera_gpukit::launch::Launch>(
    ctx: &C,
    kern: &C::Kernel,
    [gx, gy]: [usize; 2],
    ptrs: &[u64],
    ints: &[u32],
    tail: Option<u64>,
) {
    let mut a = tessera_gpukit::launch::KernelArgs::new();
    for &p in ptrs {
        a.device_ptr(p);
    }
    for &v in ints {
        a.u32(v);
    }
    if let Some(p) = tail {
        a.f32(0.0).device_ptr(p).u32(0);
    }
    tessera_gpukit::launch::launch_grid(ctx, kern, gx, gy, 256, 0, &mut a).unwrap();
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_e4m3_pf_parity() {
    use tessera_gpukit::backend::{Backend, picked};
    use tessera_gpukit::device::Device as _;
    use tessera_gpukit::rocm::cached_context;
    use tessera_lower::Source;

    if picked() != Some(Backend::Rocm) {
        return;
    }
    let ctx = cached_context().unwrap();
    let g = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let dev = dev_on(&ctx.platform(), moe_pins("trellis_mix_pmcgx"));
    let plan = low(&g, 16, &dev);
    let text = plan
        .steps
        .iter()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { text, entry, .. } if entry.starts_with("rocm_pick_pf") => {
                Some(text[Backend::Rocm])
            }
            _ => None,
        })
        .expect("rocm_pick_pf step");
    let k_grp = ctx.compile(text, "rocm_pick_group").unwrap();
    let k_prep = ctx.compile(text, "rocm_pick_prep").unwrap();
    let ([ex, n, k], mut rng) = ([8usize, 256, 256], Noise(0xE433_CAFE));
    let widths = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let up = |b: &[u8]| {
        let p = ctx.alloc(b.len()).unwrap();
        ctx.upload(p, b).unwrap();
        p
    };
    let up_f32 = |v: &[f32]| up(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    let free = |ps: &[u64]| ps.iter().for_each(|&p| ctx.free(p));
    let uni = |k2, r: &mut Noise| trellis_bytes(k2, ex, [k, n], 2, false, r);

    for (bits, bytes) in cases![
        (0u32, mixed_bytes([k, n], 2, &widths, &mut rng)); (4, uni(4, &mut rng));
        (6, uni(6, &mut rng)); (8, uni(8, &mut rng))
    ] {
        let (dw, adj) = (up(&bytes), ctx.alloc(4096).unwrap());
        let dsu = up_f32(&signs(ex * k, &mut rng));
        let dsv = up_f32(&signs(ex * n, &mut rng));
        for (book, bm, pm_entry, gen_entry) in cases![
            (2u32, 64usize, "rocm_pick_pf64_pmcgx", "rocm_pick_pf64_gen");
            (2, 128, "rocm_pick_pf128_pmcgx", "rocm_pick_pf128_gen");
            (1, 64, "rocm_pick_pf64_mul1", "rocm_pick_pf64_gen");
            (1, 128, "rocm_pick_pf128_mul1", "rocm_pick_pf128_gen")
        ] {
            let rows = bm * ex - 7;
            let mt = rows.min(rows / bm + ex + 1);
            let ids: Vec<u8> = (0..rows)
                .flat_map(|r| ((rng.word() as usize + r) as u32 % ex as u32).to_le_bytes())
                .collect();
            let dx = up_f32(&draw_vec(rows * k, 0.5, 0.0, &mut rng));
            let dids = up(&ids);
            let dmeta = ctx.alloc((2 + 4 * mt + rows) * 4).unwrap();
            let dpre = ctx.alloc(rows.min(rows / 16 + ex) * 16 * k * 2).unwrap();
            let do_cache = ctx.alloc(rows * n * 4).unwrap();
            let do_ref = ctx.alloc(rows * n * 4).unwrap();
            let gi = [rows as u32, ex as u32, 0, bm as u32];
            launch_k(ctx, &k_grp, [1, 1], &[dids, dmeta], &gi, None);
            let pi = [rows as u32, k as u32, ex as u32, 1, bm as u32, 1];
            launch_k(
                ctx,
                &k_prep,
                [k / 128, mt],
                &[dx, dmeta, dsu, dpre],
                &pi,
                None,
            );
            let k_pm = ctx.compile(text, pm_entry).unwrap();
            let k_gen = ctx.compile(text, gen_entry).unwrap();
            let ints = [rows as u32, n as u32, k as u32, ex as u32, bits, book, 1, 0];
            let grid = [n / 128, mt];
            let call_pf = |kern: &_, out| {
                let ps = [dpre, dw, dmeta, dsv, dsv, out];
                launch_k(ctx, kern, grid, &ps, &ints, Some(dsv));
            };
            call_pf(&k_pm, do_cache);
            let graph = ctx
                .capture(|| -> Result<(), tessera_gpukit::Error> {
                    call_pf(&k_pm, do_cache);
                    Ok(())
                })
                .unwrap();
            ctx.zero(adj, 4096).unwrap();
            ctx.replay(&graph).unwrap();
            call_pf(&k_gen, do_ref);
            ctx.synchronize().unwrap();
            let (mut got, mut want) = (vec![0u8; rows * n * 4], vec![0u8; rows * n * 4]);
            ctx.download(do_cache, &mut got).unwrap();
            ctx.download(do_ref, &mut want).unwrap();
            assert_eq!(got, want, "book={book} bits={bits} bm={bm}: E4M3 mismatch");
            free(&[dx, dids, dmeta, dpre, do_cache, do_ref]);
        }
        free(&[adj, dw, dsu, dsv]);
    }
}
