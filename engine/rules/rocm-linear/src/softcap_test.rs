//! Selection and parity tests for ROCm softcapped SwiGLU MoE fusion.

use crate::rocm_test::{
    add_weight, cases, gpu_env, load_all, mixed_bytes, rdna3_platform, rotated_matmul, row_stage,
    run_close,
};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role,
    Shape, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Settings, Weight, lower};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;

fn softcap_node(g: &mut Graph, x: NodeId, cap: f32, ty: &TensorType) -> NodeId {
    let s1 = row_stage(g, Stage::Scale(cap.recip()), vec![x], ty.clone());
    let th = row_stage(g, Stage::Act(Act::Tanh), vec![s1], ty.clone());
    row_stage(g, Stage::Scale(cap), vec![th], ty.clone())
}

pub(crate) fn inkling_moe_graph(dims: [u64; 4], gcap: f32, ucap: f32) -> Graph {
    inkling_moe_graph_signed(dims, gcap, ucap, false)
}

fn inkling_moe_graph_signed(dims: [u64; 4], gcap: f32, ucap: f32, signs_in: bool) -> Graph {
    let [_, top_k, hidden, ffn] = dims;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let [row, tk, h_d, f_d] = [
        DimExpr::from(Rows),
        DimExpr::Const(top_k),
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
    ];
    let f32_ty = |sh| TensorType::new(sh, DType::F32);
    let x_ty = f32_ty(vec![row.clone(), h_d.clone()]);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let input = |g: &mut Graph, port, ty| push_node(g, Op::Input { entry: 0, port }, vec![], ty);
    let x_in = input(&mut g, 0, x_ty.clone());
    let ids_in = input(&mut g, 1, ids_ty.clone());
    let x_src = if signs_in {
        let s_in = add_weight(&mut g, "signs_in", vec![h_d.clone()]);
        row_stage(&mut g, Stage::Mul, vec![x_in, s_in], x_ty.clone())
    } else {
        x_in
    };
    let one = vec![row.clone(), DimExpr::Const(1), h_d.clone()];
    let rsh = push_node(
        &mut g,
        Op::View(View::Reshape(Shape(one.clone()))),
        vec![x_src],
        f32_ty(one),
    );
    let slots = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: tk.clone(),
        }),
        vec![rsh],
        f32_ty(vec![row.clone(), tk.clone(), h_d.clone()]),
    );
    let gate = rotated_matmul(&mut g, slots, ids_in, "gate_", dims);
    let up = rotated_matmul(&mut g, slots, ids_in, "up_", dims);
    let f_ty = f32_ty(vec![row.clone(), tk.clone(), f_d]);
    let up_cap = softcap_node(&mut g, up, ucap, &f_ty);
    let gate_cap = softcap_node(&mut g, gate, gcap, &f_ty);
    let half = row_stage(&mut g, Stage::Scale(0.5), vec![gate_cap], f_ty.clone());
    let g_half = row_stage(&mut g, Stage::Scale(0.5), vec![gate], f_ty.clone());
    let g_th = row_stage(&mut g, Stage::Act(Act::Tanh), vec![g_half], f_ty.clone());
    let swung = row_stage(&mut g, Stage::Mul, vec![half, g_th], f_ty.clone());
    let lhs = row_stage(&mut g, Stage::Add, vec![half, swung], f_ty.clone());
    let inner = row_stage(&mut g, Stage::Mul, vec![lhs, up_cap], f_ty);
    let down_dims = [dims[0], dims[1], ffn, hidden];
    let down = rotated_matmul(&mut g, inner, ids_in, "down_", down_dims);
    let s_out = add_weight(&mut g, "signs_out", vec![h_d.clone()]);
    let out_ty = f32_ty(vec![row, tk, h_d]);
    let out = row_stage(&mut g, Stage::Mul, vec![down, s_out], out_ty);
    let port = |role, ty| Port { role, ty };
    let inputs = vec![port(Role::Logits, x_ty), port(Role::Tokens, ids_ty)];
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

fn mix_pins() -> Pins {
    let f = named("trellis_mix_pmcgx").unwrap();
    Pins::default()
        .pin("gate_w", f)
        .pin("up_w", f)
        .pin("down_w", f)
}

#[test]
fn rocm_softcap_selection() {
    let dev = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(mix_pins());
    let g = inkling_moe_graph([128, 8, 2304, 1152], 4.0, 25.0);
    for (m, want_n, want_prep, want_red, want_glu, want_down) in cases![
        (1u64, 2usize, 0usize, 0usize, "glu_sk_t", "trellis_t");
        (2, 3, 0, 0, "glu_grp_t", "trellis_grp_t"); (4, 3, 0, 0, "glu_grp_t", "trellis_grp_t");
        (8, 3, 0, 0, "glu_grp_t", "trellis_grp_t"); (32, 3, 0, 0, "glu_grp_t", "trellis_grp_t");
        (64, 3, 0, 0, "glu_grp_t", "trellis_grp_t"); (96, 5, 2, 0, "glu_pf_t", "pf_t");
        (256, 5, 2, 0, "glu_pf_t", "pf_t"); (600, 6, 2, 0, "pf_t", "pf_t");
        (900, 6, 2, 0, "pf_t", "pf_t")
    ] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            names.len(),
            want_n,
            "m={m}: expected {want_n} steps, got {names:?}"
        );
        assert!(
            !names.contains(&"strided"),
            "m={m}: unpeeled strided Expand in {names:?}"
        );
        assert!(
            !names.iter().any(|nm| nm.starts_with("map")),
            "m={m}: unfused map launch in {names:?}"
        );
        let count = |want: &str| names.iter().filter(|nm| nm.ends_with(want)).count();
        let found = (
            names.iter().filter(|nm| nm.contains("_prep")).count(),
            count("_reduce"),
        );
        assert_eq!(
            found,
            (want_prep, want_red),
            "m={m}: expected (prep, reduce) counts, got {names:?}"
        );
        for want in [want_glu, want_down] {
            let pick = format!("rocm_picked_{want}");
            assert!(
                names.iter().any(|nm| nm.starts_with(&pick)),
                "m={m}: missing {pick} in {names:?}"
            );
        }
    }
    let g_signed = inkling_moe_graph_signed([128, 8, 2304, 1152], 4.0, 25.0, true);
    for (m, want_n) in [(1u64, 2usize), (4, 3)] {
        let plan = lower(&g_signed, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names.len(), want_n, "signed m={m}: got {names:?}");
        assert!(!names.iter().any(|nm| nm.starts_with("map")));
    }
    let k4p5 = named("trellis_k4p5_pmul1x_f16").unwrap();
    let p_k9 = Pins::default()
        .pin("gate_w", k4p5)
        .pin("up_w", k4p5)
        .pin("down_w", k4p5);
    let dev_k9 = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(p_k9);
    for (m, want) in [
        (1u64, "rocm_pick_glu_p16k9"),
        (4, "rocm_pick_glu_gk9"),
        (256, "rocm_glu_pf32_p16k9"),
        (900, "rocm_pick_pf128_p16k9_a8"),
    ] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev_k9).unwrap();
        let entries: Vec<_> = plan.steps.iter().map(|s| s.kernel.entry()).collect();
        assert!(
            entries.iter().any(|e| &**e == want),
            "k4p5 m={m}: {entries:?}"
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
    let widths = [2u32, 3, 4, 3, 2, 4, 3, 4];
    for fname in [
        "trellis_mix_pmcgx",
        "trellis_mix_pmul1x_f16",
        "trellis_k4p5_pmul1x_f16",
    ] {
        let mix_form = named(fname).unwrap();
        let pins = Pins::default()
            .pin("gate_w", mix_form)
            .pin("up_w", mix_form)
            .pin("down_w", mix_form);
        let dev = Device::default().on(env.platform.clone()).pinned(pins);
        let rng = &mut env.draws;

        const ALL: &[(u64, f32, f32, bool)] = &[
            (1, 4.0, 25.0, false),
            (4, 6.5, 15.0, true),
            (16, 4.0, 25.0, false),
            (32, 4.0, 25.0, false),
            (65, 5.0, 20.0, false),
            (4, 6.5, 15.0, false),
            (8, 4.0, 25.0, false),
            (9, 3.5, 18.0, false),
            (1, 4.0, 25.0, true),
            (100, 4.5, 22.0, false),
        ];
        let cases = match fname {
            "trellis_mix_pmcgx" => ALL,
            "trellis_mix_pmul1x_f16" => &ALL[..5],
            _ => &ALL[..4],
        };
        for &(m, gcap, ucap, signs_in) in cases {
            let [ex, tk, h, f] = [8usize, 4, 256, 256];
            let g = inkling_moe_graph_signed(
                [ex as u64, tk as u64, h as u64, f as u64],
                gcap,
                ucap,
                signs_in,
            );
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                !names.iter().any(|nm| nm.starts_with("map")),
                "{fname} m={m} signs_in={signs_in} got {names:?}"
            );

            let mut ws = Vec::new();
            let mut packed = Vec::new();
            for w in &g.weights {
                let name = match &w.path[0] {
                    PathSeg::Field(s) => s.as_str(),
                    _ => "",
                };
                if name.ends_with("_w") {
                    let (k_d, n_d) = if name.starts_with("down") {
                        (f, h)
                    } else {
                        (h, f)
                    };
                    let bytes = if fname.contains("_mix_") {
                        mixed_bytes([k_d, n_d], 2, &widths, rng)
                    } else {
                        crate::rocm_test::trellis_bytes(9, ex, [k_d, n_d], 2, false, rng)
                    };
                    ws.push(Tensor::f32(vec![ex, n_d, k_d], mix_form.unpack_all(&bytes)));
                    packed.push(Some(Weight::Packed(mix_form, bytes)));
                } else {
                    let is_sign = matches!(name, "signs_out" | "signs_in");
                    let sh = if is_sign { vec![h] } else { vec![ex, h] };
                    ws.push(Tensor::f32(sh.clone(), signs(sh.iter().product(), rng)));
                    packed.push(None);
                }
            }
            let ms = m as usize;
            let xv: Vec<f32> = (0..ms * h).map(|_| rng.draw() * 0.5).collect();
            let ids: Vec<u32> = (0..ms * tk)
                .map(|i| ((rng.word() as usize + i) % ex) as u32)
                .collect();
            let inputs = vec![Tensor::f32(vec![ms, h], xv), Tensor::u32(vec![ms, tk], ids)];
            let want = run(&g, &ws, 0, &inputs).unwrap();
            let mut runner = open(plan, &env.settings).unwrap();
            load_all(&mut *runner, &ws, &packed);
            let tag = format!("{fname} m={m} gcap={gcap} ucap={ucap}");
            let q8 = names.iter().any(|nm| nm.contains("_a8_"));
            let tol = [if q8 { 0.999 } else { 0.9999 }, f32::INFINITY];
            run_close(&mut *runner, &inputs, &want[0], tol, &tag);
        }
    }
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_e4m3_pf_parity() {
    use crate::rocm_test::trellis_bytes;
    use tessera_gpukit::backend::{Backend, picked};
    use tessera_gpukit::device::Device as _;
    use tessera_gpukit::launch::{KernelArgs, launch_grid};
    use tessera_gpukit::rocm::cached_context;
    use tessera_lower::Source;

    if picked() != Some(Backend::Rocm) {
        return;
    }
    let ctx = cached_context().unwrap();
    let g = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let plan = lower(
        &g,
        0,
        &[(Rows, 16)],
        &Device::default().on(ctx.platform()).pinned(mix_pins()),
    )
    .unwrap();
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
    let [ex, n, k] = [8usize, 256, 256];
    let mut rng = Noise(0xE433_CAFE);
    let widths = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let make_uni = |k2: usize, r: &mut Noise| trellis_bytes(k2, ex, [k, n], 2, false, r);

    for (bits, bytes) in cases![
        (0u32, mixed_bytes([k, n], 2, &widths, &mut rng)); (4, make_uni(4, &mut rng));
        (6, make_uni(6, &mut rng)); (8, make_uni(8, &mut rng))
    ] {
        let dw = ctx.alloc(bytes.len()).unwrap();
        let adj = ctx.alloc(4096).unwrap();
        ctx.upload(dw, &bytes).unwrap();
        let (su, sv) = (signs(ex * k, &mut rng), signs(ex * n, &mut rng));
        let dsu = ctx.alloc(su.len() * 4).unwrap();
        let dsv = ctx.alloc(sv.len() * 4).unwrap();
        ctx.upload(dsu, &f32_bytes(&su)).unwrap();
        ctx.upload(dsv, &f32_bytes(&sv)).unwrap();

        for (book, bm, pm_entry, gen_entry) in [
            (2u32, 64usize, "rocm_pick_pf64_pmcgx", "rocm_pick_pf64_gen"),
            (2, 128, "rocm_pick_pf128_pmcgx", "rocm_pick_pf128_gen"),
            (1, 64, "rocm_pick_pf64_mul1", "rocm_pick_pf64_gen"),
            (1, 128, "rocm_pick_pf128_mul1", "rocm_pick_pf128_gen"),
        ] {
            let rows = bm * ex - 7;
            let mt = rows.min(rows / bm + ex + 1);
            let mlen = 2 + 4 * mt + rows;
            let pre_len = rows.min(rows / 16 + ex) * 16 * k;
            let xv: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
            let ids: Vec<u32> = (0..rows)
                .map(|r| (rng.word() as usize + r) as u32 % ex as u32)
                .collect();
            let dx = ctx.alloc(xv.len() * 4).unwrap();
            let dids = ctx.alloc(rows * 4).unwrap();
            let dmeta = ctx.alloc(mlen * 4).unwrap();
            let dpre = ctx.alloc(pre_len * 2).unwrap();
            let do_cache = ctx.alloc(rows * n * 4).unwrap();
            let do_ref = ctx.alloc(rows * n * 4).unwrap();
            ctx.upload(dx, &f32_bytes(&xv)).unwrap();
            ctx.upload(dids, &u32_bytes(&ids)).unwrap();

            let mut ga = KernelArgs::new();
            ga.device_ptr(dids)
                .device_ptr(dmeta)
                .u32(rows as u32)
                .u32(ex as u32)
                .u32(0)
                .u32(bm as u32);
            launch_grid(ctx, &k_grp, 1, 1, 256, 0, &mut ga).unwrap();

            let mut pa = KernelArgs::new();
            pa.device_ptr(dx)
                .device_ptr(dmeta)
                .device_ptr(dsu)
                .device_ptr(dpre)
                .u32(rows as u32)
                .u32(k as u32)
                .u32(ex as u32)
                .u32(1)
                .u32(bm as u32)
                .u32(1);
            launch_grid(ctx, &k_prep, k / 128, mt, 256, 0, &mut pa).unwrap();

            let k_pm = ctx.compile(text, pm_entry).unwrap();
            let k_gen = ctx.compile(text, gen_entry).unwrap();
            let run_pf = |kern, out| {
                let mut a = KernelArgs::new();
                a.device_ptr(dpre)
                    .device_ptr(dw)
                    .device_ptr(dmeta)
                    .device_ptr(dsv)
                    .device_ptr(dsv)
                    .device_ptr(out)
                    .u32(rows as u32)
                    .u32(n as u32)
                    .u32(k as u32)
                    .u32(ex as u32)
                    .u32(bits)
                    .u32(book)
                    .u32(1)
                    .u32(0)
                    .f32(0.0)
                    .device_ptr(dsv)
                    .u32(0);
                launch_grid(ctx, kern, n / 128, mt, 256, 0, &mut a).unwrap();
            };
            run_pf(&k_pm, do_cache);
            let graph = ctx
                .capture(|| -> Result<(), tessera_gpukit::Error> {
                    run_pf(&k_pm, do_cache);
                    Ok(())
                })
                .unwrap();
            ctx.zero(adj, 4096).unwrap();
            ctx.replay(&graph).unwrap();
            run_pf(&k_gen, do_ref);
            ctx.synchronize().unwrap();

            let mut got = vec![0u8; rows * n * 4];
            let mut want = vec![0u8; rows * n * 4];
            ctx.download(do_cache, &mut got).unwrap();
            ctx.download(do_ref, &mut want).unwrap();
            assert_eq!(
                got, want,
                "book={book} bits={bits} bm={bm}: E4M3 cache mismatch"
            );

            for p in [dx, dids, dmeta, dpre, do_cache, do_ref] {
                ctx.free(p);
            }
        }
        for p in [adj, dw, dsu, dsv] {
            ctx.free(p);
        }
    }
}
