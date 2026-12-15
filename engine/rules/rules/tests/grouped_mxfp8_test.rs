//! CUDA parity tests for grouped MXFP8 MoE GEMM.
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Placement, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Knobs, Pins, Recipe, Source, Weight, lower};
use tessera_rule_cases::testing::cuda::cuda_runner;
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, PathSeg};
fn trace_grouped_moe(fused: bool, ep: bool, exps: u64, topk: u64, n: u64, k: u64) -> Graph {
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Experts, exps),
        Dim::fixed(TopK, topk),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ];
    let m = Model::new(dims);
    let mut w_ty = TensorType::new([Experts, Ffn, Hidden], DType::F32);
    if ep {
        w_ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let wg = m.weight(&[PathSeg::Field("w_gate".into())], w_ty.clone());
    let io = [
        (Role::Tokens, TensorType::new([Rows, Hidden], DType::F32)),
        (Role::Picks, TensorType::new([Rows, TopK], DType::U32)),
    ]
    .map(|(role, ty)| Port { role, ty });
    let ins = m.entry_many(EntryKind::Forward, &io);
    let x = ins[0].scale(1.0);
    let g = x.matmul_rows(&wg.gather(&ins[1]));
    let y = if fused {
        let wu = m.weight(&[PathSeg::Field("w_up".into())], w_ty);
        let u = x.matmul_rows(&wu.gather(&ins[1]));
        g.act(Act::Silu).mul(&u)
    } else {
        g
    };
    m.finish([(Role::Logits, &y)])
}
#[test]
fn grouped_mxfp8_cuda_parity() {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let (exps, topk, n, rows) = (8usize, 4usize, 128usize, 64usize);
    let mxfp8 = named("mxfp8").unwrap();
    let mut rng = Noise(0x910F_8A32);
    let id_vec: Vec<u32> = (0..rows * topk)
        .map(|i| ((i * 5 + i / 3) % exps) as u32)
        .collect();
    let ids = Tensor::u32(vec![rows, topk], id_vec);
    for &k in &[128usize, 288] {
        let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let x_bf16 = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)));
        let x_f32_t = Tensor::f32(vec![rows, k], x_f32);
        let mut pack_exp = || {
            let vals: Vec<f32> = (0..exps * n * k).map(|_| rng.draw() * 0.25).collect();
            let raw = mxfp8.pack(&vals);
            let t = Tensor::f32(vec![exps, n, k], mxfp8.unpack_all(&raw));
            (raw, t)
        };
        let (wg_raw, wg_ref) = pack_exp();
        let (wu_raw, wu_ref) = pack_exp();
        for fused in [false, true] {
            let g = trace_grouped_moe(fused, false, exps as u64, topk as u64, n as u64, k as u64);
            let ref_w = if fused {
                vec![wg_ref.clone(), wu_ref.clone()]
            } else {
                vec![wg_ref.clone()]
            };
            for (act, out, x_t) in [
                (BF16_FORM, BF16_FORM, &x_bf16),
                (F32_FORM, F32_FORM, &x_f32_t),
            ] {
                let ins = [x_t.clone(), ids.clone()];
                let views: Vec<_> = ins.iter().map(Tensor::view).collect();
                let exp = run(&g, &ref_w, 0, &ins).unwrap().remove(0);
                let ev = exp.floats().unwrap();
                let mut modes = vec![(Compute::Exact, "PBF16_W_MXFP8 1", 0.9999f32, 3e-2f32)];
                if plat.mxfp8_tile().is_some() {
                    modes.push((Compute::Bf16, "PBF16_MX8_TC 1", 0.998, 0.25));
                }
                for (compute, want_def, cos_min, tol) in modes {
                    for spec in ["picked_bf16:bm=64", "picked_bf16:bm=128"] {
                        let mut knobs = Knobs::default();
                        knobs.parse(spec).unwrap();
                        knobs.parse("picked_bf16:mx8_tc_min_rpe=0").unwrap();
                        let recipe = Recipe {
                            shape: knobs,
                            ..Recipe::default()
                        };
                        let pins = Pins::all(mxfp8).activations(act).outputs(out);
                        let dev = Device::default()
                            .on(plat.clone())
                            .with(&recipe)
                            .pinned(pins)
                            .with_compute(compute)
                            .favoring("picked_bf16");
                        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                        let gemm = plan
                            .steps
                            .iter()
                            .rev()
                            .find(|s| s.rule == "picked_bf16")
                            .expect("selects picked_bf16");
                        let Source::Fixed { text, .. } = gemm.kernel.source() else {
                            panic!("expected fixed source");
                        };
                        assert!(text[Backend::Cuda].contains(want_def));
                        let mut rt = open(plan, &settings).unwrap();
                        rt.load_weight(0, &Weight::Packed(mxfp8, wg_raw.clone()))
                            .unwrap();
                        if fused {
                            rt.load_weight(1, &Weight::Packed(mxfp8, wu_raw.clone()))
                                .unwrap();
                        }
                        let got = rt.run(&views).unwrap().remove(0);
                        let gv = got.floats().unwrap();
                        let (max_abs, cos) = (max_abs_diff(gv, ev), cosine_f32(gv, ev));
                        assert!(
                            max_abs < tol && cos > cos_min,
                            "w=mxfp8 k={k} fused={fused} act={} spec={spec} {want_def}: max_abs={max_abs} cos={cos}",
                            act.name()
                        );
                    }
                }
            }
        }
    }
    let g = trace_grouped_moe(true, true, exps as u64, topk as u64, n as u64, 128);
    let pins = Pins::all(mxfp8).activations(BF16_FORM).outputs(BF16_FORM);
    for rank in 0u32..2 {
        let dev = Device::default().on(plat.clone()).pinned(pins.clone());
        let dev = dev.ranked(vec![0, 0]).as_rank(rank);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "picked_bf16"));
    }
}

#[test]
fn picked_mx8_grp4_parity() {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let (exps, topk, n, rows) = (16usize, 4usize, 130usize, 16usize);
    let mxfp8 = named("mxfp8").unwrap();
    let mut rng = Noise(0x5A3C_71D9);
    let ids = Tensor::u32(
        vec![rows, topk],
        (0..rows * topk)
            .map(|i| ((i * 7 + i / 5) % exps) as u32)
            .collect(),
    );
    for &k in &[128usize, 288, 512] {
        let x_raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let act_cases = [
            (
                BF16_FORM,
                Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_raw))),
                2e-2f32,
            ),
            (F32_FORM, Tensor::f32(vec![rows, k], x_raw), 1e-4f32),
        ];
        let weights: Vec<(Vec<u8>, Tensor)> = (0..2)
            .map(|_| {
                let raw = mxfp8.pack(
                    &(0..exps * n * k)
                        .map(|_| rng.draw() * 0.25)
                        .collect::<Vec<_>>(),
                );
                let t = Tensor::f32(vec![exps, n, k], mxfp8.unpack_all(&raw));
                (raw, t)
            })
            .collect();
        for (fused, want, rns) in [
            (false, "cuda_picked_mxfp8_grp4", &[1usize, 4, 8][..]),
            (true, "cuda_picked_mxfp8_gu_grp4", &[1usize][..]),
        ] {
            let g = trace_grouped_moe(fused, false, exps as u64, topk as u64, n as u64, k as u64);
            let ref_w: Vec<Tensor> = weights
                .iter()
                .take(if fused { 2 } else { 1 })
                .map(|(_, t)| t.clone())
                .collect();
            for &rn in rns {
                let mut knobs = Knobs::default();
                knobs.parse("cuda_picked_bf16:grp_min_rows=16").unwrap();
                knobs.parse("cuda_picked_bf16:grp_max_rpe=8").unwrap();
                knobs
                    .parse(&format!("cuda_picked_bf16:grp_rn={rn}"))
                    .unwrap();
                let recipe = Recipe {
                    shape: knobs,
                    ..Recipe::default()
                };
                for (form, x_t, tol) in &act_cases {
                    let pins = Pins::all(mxfp8).activations(*form).outputs(*form);
                    let dev = Device::default()
                        .on(plat.clone())
                        .with(&recipe)
                        .pinned(pins);
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    assert!(plan.steps.iter().any(|s| s.kernel.name() == want));
                    let mut rt = open(plan, &settings).unwrap();
                    for (slot, (raw, _)) in weights.iter().take(ref_w.len()).enumerate() {
                        rt.load_weight(slot as u32, &Weight::Packed(mxfp8, raw.clone()))
                            .unwrap();
                    }
                    let ins = [x_t.clone(), ids.clone()];
                    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
                    let got = rt.run(&views).unwrap().remove(0);
                    let exp = run(&g, &ref_w, 0, &ins).unwrap().remove(0);
                    let (gv, ev) = (got.floats().unwrap(), exp.floats().unwrap());
                    let (max_abs, cos) = (max_abs_diff(gv, ev), cosine_f32(gv, ev));
                    assert!(
                        max_abs < *tol && cos > 0.99999,
                        "grp4 k={k} fused={fused} rn={rn} act={}: max_abs={max_abs} cos={cos}",
                        form.name()
                    );
                }
            }
        }
    }
}
