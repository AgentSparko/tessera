//! Lowering and CUDA parity tests for DeepSeek-V4.1 CUDA rules.

use tessera_cuda_ds41 as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

mod common;

use common::{MoeParity, check_moe_parity, clamped_ffn, moe_down_graph, pack_wt, with_bias_out};
use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    PoolKv, Port, Role, SparseIndex, TensorType, View, Weight as GWeight,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, NVFP4_FORM, Pins, named};
use tessera_lower::{Compute, Device, Limits, Plan, Weight, lower};
use tessera_rule_cases::testing::cuda::find_step;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{picked_ffn, push_node};
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn cuda_sm121(kept: &'static dyn Load) -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "GB10".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    });
    let mut pins = Pins::default().kept(kept);
    pins.activations = BF16_FORM;
    Device::default().on(p).pinned(pins)
}

fn push_in(g: &mut Graph, inputs: &mut Vec<Port>, ty: TensorType, role: Role) -> NodeId {
    let port = inputs.len() as u32;
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port },
        args: Vec::new(),
        ty: ty.clone(),
        numerics: None,
    });
    inputs.push(Port { role, ty });
    id
}

fn push_op(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

struct PipeCfg {
    seqs: u64,
    cap: u64,
    heads: u64,
    dim: u64,
    ih: u64,
    id: u64,
    window: u32,
    ratio: u32,
    topk: u32,
    ctopk: u32,
}

fn ds41_pipeline_graph(cfg: PipeCfg) -> Graph {
    #[rustfmt::skip]
    let PipeCfg { seqs, cap, heads, dim, ih, id, window, ratio, topk, ctopk } = cfg;
    let c = DimExpr::Const;
    let f32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::F32);
    let u32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::U32);
    let r = u64::from(ratio);
    let (rw, sq, cx) = (
        || DimExpr::from(Rows),
        || DimExpr::from(Seqs),
        || DimExpr::from(Context),
    );
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 4096),
        Dim::bounded(Context, cap),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, dim),
    ]);
    let mut ins = Vec::new();
    let mut pin = |ty, role| push_in(&mut g, &mut ins, ty, role);
    let q = pin(
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        Role::Tokens,
    );
    let kv = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let gate = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let norm = pin(TensorType::new([HeadDim], DType::F32), Role::Tokens);
    let idx_q = pin(f32t(vec![rw(), c(ih), c(id)]), Role::Tokens);
    let idx_w = pin(f32t(vec![rw(), c(ih)]), Role::Tokens);
    let idx_k = pin(f32t(vec![rw(), c(id)]), Role::Tokens);
    let sinks = pin(TensorType::new([Heads], DType::F32), Role::Tokens);
    let slots = pin(TensorType::new([Rows], DType::U32), Role::Slots);
    let pos = pin(TensorType::new([Rows], DType::U32), Role::FramePositions);
    drop(pin);

    // Kept slots: SWA, pool state, comp KV, comp idx_k.
    g.kept = vec![
        f32t(vec![sq(), cx(), c(1), c(dim)]),
        f32t(vec![sq(), c(r), c(2 * dim)]),
        f32t(vec![sq(), cx(), c(dim / r)]),
        f32t(vec![sq(), cx(), c(id / r)]),
    ];
    let (k0, k2, k3) = (g.kept[0].clone(), g.kept[2].clone(), g.kept[3].clone());
    let d4 = vec![rw(), c(1), c(dim)];
    let kv_4d = push_op(
        &mut g,
        Op::View(View::Reshape(d4.clone().into())),
        vec![kv],
        f32t(d4),
    );
    let swa = push_op(&mut g, Op::Append(0), vec![kv_4d, slots, pos], k0);
    let pool_op = Op::PoolKv(PoolKv {
        ratio,
        eps: 1e-6,
        state: Some(1),
    });
    let pooled = push_op(
        &mut g,
        pool_op,
        vec![kv, gate, norm, slots, pos],
        f32t(vec![rw(), c(dim)]),
    );
    let comp = push_op(
        &mut g,
        Op::CacheComp(CacheComp { kept: 2, ratio }),
        vec![pooled, slots, pos],
        k2,
    );
    let ck = push_op(
        &mut g,
        Op::CacheComp(CacheComp { kept: 3, ratio }),
        vec![idx_k, slots, pos],
        k3,
    );
    let si = |cand_topk, has_cand, cand_off| {
        Op::SparseIndex(SparseIndex {
            ratio,
            topk,
            cand_topk,
            has_cand,
            cand_off,
            block_size: 8,
            ragged: true,
        })
    };
    let idx = push_op(
        &mut g,
        si(ctopk, false, 0),
        vec![idx_q, idx_w, ck, slots, pos],
        u32t(vec![rw(), c(u64::from(topk + ctopk))]),
    );
    let idx2 = push_op(
        &mut g,
        si(0, true, topk),
        vec![idx_q, idx_w, ck, idx, slots, pos],
        u32t(vec![rw(), c(u64::from(topk))]),
    );
    let da = Op::DualAttend(DualAttend {
        scale: 1.0 / (dim as f32).sqrt(),
        window,
        ratio,
        topk,
        ragged: true,
    });
    let out = push_op(
        &mut g,
        da,
        vec![q, swa, comp, idx, sinks, slots, pos],
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
    );
    let mk_o = |role, node| Output { role, node };
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![
            mk_o(Role::Logits, out),
            mk_o(Role::Candidates, idx),
            mk_o(Role::Candidates, idx2),
        ],
    });
    g
}

fn fill_bf16(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let raw = (0..n).map(|_| rng.draw() * scale).collect();
    x_pair_of(shape, raw, true).0
}

fn max_diff(want: &Tensor, got: &Tensor) -> f32 {
    let (wf, gf) = (want.floats().unwrap(), got.floats().unwrap());
    wf.iter()
        .zip(gf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn idx_ov(want: &Tensor, got: &Tensor, off: usize, k: usize) -> f64 {
    let ws: BTreeSet<usize> = want.indices().unwrap()[off..off + k]
        .iter()
        .copied()
        .collect();
    let gs: BTreeSet<usize> = got.indices().unwrap()[off..off + k]
        .iter()
        .copied()
        .collect();
    ws.intersection(&gs).count() as f64 / ws.len().max(1) as f64
}

fn pipe_step(
    [h, d, ih, id]: [usize; 4],
    (norm, sinks): (&Tensor, &Tensor),
    (slots, pos): (Vec<u32>, Vec<u32>),
    rng: &mut Noise,
) -> Vec<Tensor> {
    let r = slots.len();
    vec![
        fill_bf16(vec![r, h, d], rng, 0.25),
        fill_bf16(vec![r, d], rng, 0.25),
        fill_bf16(vec![r, d], rng, 0.25),
        norm.clone(),
        fill_bf16(vec![r, ih, id], rng, 0.3),
        fill_bf16(vec![r, ih], rng, 0.4),
        fill_bf16(vec![r, id], rng, 0.3),
        sinks.clone(),
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], pos),
    ]
}

fn run_cuda_pipe(
    g: &Graph,
    sz: &[(DimName, u64)],
    f: impl FnOnce(Platform, Device, &dyn Fn(Plan) -> Box<dyn Run>),
) {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let plat = open(lower(g, 0, sz, &Device::guess(&s)).unwrap(), &s)
        .unwrap()
        .platform();
    f(plat.clone(), Device::guess(&s).on(plat), &|p| {
        open(p, &s).unwrap()
    });
}

#[test]
fn lowers_sm121() {
    let g = ds41_pipeline_graph(PipeCfg {
        seqs: 1,
        cap: 1_048_576,
        heads: 16,
        dim: 512,
        ih: 32,
        id: 128,
        window: 128,
        ratio: 2,
        topk: 512,
        ctopk: 2048,
    });
    for kept in [BF16_FORM, FP8_FORM, NVFP4_FORM] {
        for (rows, ctx) in [(1, 8192), (6, 8192), (1024, 1_048_576)] {
            let dev = cuda_sm121(kept);
            let plan = lower(&g, 0, &[(Rows, rows), (Seqs, 1), (Context, ctx)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            for step_name in [
                "fast_ds41_pool",
                "fast_ds41_cache_comp",
                "fast_ds41_index",
                "fast_ds41_dual_attend",
            ] {
                assert!(
                    names.contains(&step_name),
                    "kept={} rows={rows} ctx={ctx}: missing {step_name}; steps={names:?}",
                    kept.name()
                );
            }
            assert!(
                !names.iter().any(|n| n.contains("widen")),
                "kept={} rows={rows} ctx={ctx}: unexpected widen on kept cache; steps={names:?}",
                kept.name()
            );
            if rows >= 4 {
                let da = find_step(&plan, "fast_ds41_dual_attend");
                let want_e = match kept.name() {
                    "nvfp4" | "nvfp4_g16" => "tessera_ds41_da_mx8n",
                    "fp8" => "tessera_ds41_da_mx8f",
                    _ => "tessera_ds41_da_tc512",
                };
                assert_eq!(da.kernel.source().entry(), want_e);
            }
        }
    }
}

#[test]
fn ds41_cuda_parity() {
    let (seqs, ctx, heads, dim, ih, id) = (2u64, 128u64, 16u64, 512u64, 32u64, 128u64);
    let g = ds41_pipeline_graph(PipeCfg {
        seqs,
        cap: ctx,
        heads,
        dim,
        ih,
        id,
        window: 16,
        ratio: 2,
        topk: 16,
        ctopk: 4,
    });
    let sizes = |rows: usize| [(Rows, rows as u64), (Seqs, seqs), (Context, ctx)];
    run_cuda_pipe(&g, &sizes(1), |platform, base_dev, launch| {
        if platform.fp16_tile().is_none() {
            return;
        }
        let dims = [heads as usize, dim as usize, ih as usize, id as usize];
        for (kept, max_err, min_cos, min_cos_b48, min_overlap) in [
            (BF16_FORM, 2e-2f32, 0.9999f32, 0.9999f32, 0.95f64),
            (FP8_FORM, 1e-1f32, 0.997f32, 0.975f32, 0.85f64),
            (NVFP4_FORM, 3e-1f32, 0.985f32, 0.94f32, 0.70f64),
        ] {
            let mut pins = Pins::default().kept(kept);
            pins.activations = BF16_FORM;
            let dev = base_dev.clone().pinned(pins);
            let mut rng = Noise(4101);
            let norm = fill_bf16(vec![dim as usize], &mut rng, 0.5);
            let sinks = fill_bf16(vec![heads as usize], &mut rng, 0.25);
            // Case 1: 48-row prefill covering identity and diverse candidates.
            {
                let plan = lower(&g, 0, &sizes(48), &dev).unwrap();
                find_step(&plan, "fast_ds41_dual_attend");
                let (mut run, mut store) = (launch(plan), Store::default());
                for base in [0u32, 48u32] {
                    let inputs = pipe_step(
                        dims,
                        (&norm, &sinks),
                        (vec![0; 48], (base..base + 48).collect()),
                        &mut rng,
                    );
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = run.run(&views).unwrap();
                    let (err, cos) = (
                        max_diff(&want[0], &got[0]),
                        cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap()),
                    );
                    let cos_lim = if base == 0 { min_cos } else { min_cos_b48 };
                    assert!(
                        err <= max_err && cos >= cos_lim,
                        "{} tc48 base={base} err={err} cos={cos}",
                        kept.name()
                    );
                    assert!(idx_ov(&want[1], &got[1], 47 * 20, 16) >= min_overlap);
                    assert!(idx_ov(&want[2], &got[2], 47 * 16, 16) >= min_overlap);
                }
            }
            // Case 2: 20-step decode on split-K path.
            {
                let plan = lower(&g, 0, &sizes(1), &dev).unwrap();
                find_step(&plan, "fast_ds41_dual_attend");
                let (mut run, mut store) = (launch(plan), Store::default());
                for step_i in 0..20u32 {
                    let inputs =
                        pipe_step(dims, (&norm, &sinks), (vec![0], vec![step_i]), &mut rng);
                    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = run.run(&views).unwrap();
                    let (err, cos) = (
                        max_diff(&want[0], &got[0]),
                        cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap()),
                    );
                    assert!(
                        err <= max_err && cos >= min_cos,
                        "{} dec step={step_i} err={err} cos={cos}",
                        kept.name()
                    );
                }
            }
        }
    });
}

fn stacked_wo_graph(b: u64, n: u64, k: u64, dt: DType) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let ty = |d: DType, dims: Vec<DimExpr>| TensorType::new(dims, d);
    let w_ty = ty(DType::F32, vec![(b * n).into(), k.into()]);
    g.weights.push(GWeight {
        path: vec![],
        ty: w_ty.clone(),
    });
    let wl = push_node(&mut g, Op::Weight(0), vec![], w_ty);
    let in_ty = ty(dt, vec![Rows.into(), b.into(), k.into()]);
    let x0 = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        in_ty.clone(),
    );
    let xp = push_node(
        &mut g,
        Op::View(View::Permute(vec![1, 0, 2])),
        vec![x0],
        ty(dt, vec![b.into(), Rows.into(), k.into()]),
    );
    let wr = push_node(
        &mut g,
        Op::View(View::Reshape(vec![b.into(), n.into(), k.into()].into())),
        vec![wl],
        ty(DType::F32, vec![b.into(), n.into(), k.into()]),
    );
    let mm = push_node(
        &mut g,
        Op::Matmul,
        vec![xp, wr],
        ty(DType::F32, vec![b.into(), Rows.into(), n.into()]),
    );
    let out = push_node(
        &mut g,
        Op::View(View::Permute(vec![1, 0, 2])),
        vec![mm],
        ty(DType::F32, vec![Rows.into(), b.into(), n.into()]),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![Port {
            role: Role::Tokens,
            ty: in_ty,
        }],
        outputs: vec![Output {
            role: Role::Tokens,
            node: out,
        }],
    });
    g
}

fn mx_dev(arch: &str, form: &'static dyn Load, comp: Compute) -> Device {
    let mut d = cuda_sm121(BF16_FORM);
    d.platform.arch = arch.into();
    if arch == "sm_121" {
        d.platform.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    d.pinned(Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM))
        .with_compute(comp)
}

#[test]
fn ds41_mx4_lowering() {
    let mx4 = named("mxfp4").unwrap();
    let plain = picked_ffn(256, [8, 4, 576, 576], false, false);
    let clamped = clamped_ffn(256, [8, 4, 576, 576], 10.0);
    let g1 = mx_dev("sm_121", mx4, Compute::Bf16);
    for (g, rows, want) in [
        (&plain, 16u64, "ds41_mx4_gemm_bm64_bf16"),
        (&plain, 128, "ds41_mx4_gemm_bf16"),
        (&clamped, 16, "ds41_mx4_gu_bm64_bf16"),
        (&clamped, 128, "ds41_mx4_gu_bf16"),
    ] {
        let plan = lower(g, 0, &[(Rows, rows)], &g1).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "ds41_mx4_quant")
        );
        let last = plan.steps.last().unwrap();
        assert_eq!(last.rule, "cuda_grouped_mx4", "rows={rows}");
        assert_eq!(last.kernel.source().entry(), want, "rows={rows}");
    }
    let p_lo = lower(&clamped, 0, &[(Rows, 4)], &g1).unwrap();
    assert!(!p_lo.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    let p_ex = lower(
        &clamped,
        0,
        &[(Rows, 16)],
        &mx_dev("sm_121", mx4, Compute::Exact),
    )
    .unwrap();
    assert!(!p_ex.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
    let p_90 = lower(
        &clamped,
        0,
        &[(Rows, 16)],
        &mx_dev("sm_90", mx4, Compute::Bf16),
    )
    .unwrap();
    assert!(!p_90.steps.iter().any(|s| s.rule == "cuda_grouped_mx4"));
}

#[test]
fn ds41_stacked_mx8_lowering() {
    let mx8 = named("mxfp8").unwrap();
    let g = stacked_wo_graph(8, 256, 512, DType::Bf16);
    let bf16 = mx_dev("sm_121", mx8, Compute::Bf16);
    let exact = mx_dev("sm_121", mx8, Compute::Exact);
    for (d, rows, want) in [
        (&bf16, 1u64, "ds41_stacked_mx8_r1"),
        (&bf16, 4, "ds41_stacked_mx8_r4"),
        (&bf16, 5, "ds41_stacked_mx8_tc8"),
        (&bf16, 16, "ds41_stacked_mx8_tc16"),
        (&bf16, 64, "ds41_stacked_mx8_tc64"),
        (&bf16, 128, "ds41_stacked_mx8_tc128"),
        (&bf16, 2048, "ds41_stacked_mx8_tc128"),
        (&exact, 64, "ds41_stacked_mx8_r8"),
    ] {
        let plan = lower(&g, 0, &[(Rows, rows)], d).unwrap();
        assert_eq!(
            plan.steps.len(),
            1,
            "rows={rows} steps={}",
            plan.steps.len()
        );
        assert_eq!(plan.steps[0].rule, "cuda_stacked_mx8");
        assert_eq!(plan.steps[0].kernel.source().entry(), want);
    }
    let gk = stacked_wo_graph(2, 64, 4096, DType::Bf16);
    for (rows, ks, want, one_ch) in [
        (6u64, 4u32, "ds41_stacked_mx8_sk8", false),
        (6, 8, "ds41_stacked_mx8_sk8", true),
        (12, 4, "ds41_stacked_mx8_sk16", false),
    ] {
        let mut d = bf16.clone();
        d.knobs
            .parse(&format!("cuda_stacked_mx8:tc16_splits={ks}"))
            .unwrap();
        let plan = lower(&gk, 0, &[(Rows, rows)], &d).unwrap();
        assert_eq!(plan.steps[0].rule, "cuda_stacked_mx8");
        let tessera_lower::Source::Fixed { entry, text, .. } = plan.steps[0].kernel.source() else {
            panic!("fixed");
        };
        let src = text[tessera_device::Backend::Cuda];
        assert_eq!(entry, want);
        assert_eq!(src.contains("DS41_SMX8_ONE_CHUNK 1"), one_ch);
    }
}

#[test]
fn ds41_mx4_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = picked_ffn(80, [8, 4, 576, 576], false, false);
    let probe = lower(&g0, 0, &[(Rows, 16)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    if plat.mxfp8_tile().is_none() {
        return;
    }
    let mx4 = named("mxfp4").unwrap();
    let (rows, exps, topk, k, n) = (75usize, 8usize, 4usize, 576usize, 576usize);
    let mut rng = Noise(0x4141_4D58);
    let x_raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
    let x_bf = Tensor::f32(vec![rows, k], BF16_FORM.roundtrip(&x_raw));
    let counts = [0usize, 1, 63, 64, 65, 107, 0, 0];
    let raw_ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c))
        .collect();
    let mut mixed = vec![0u32; raw_ids.len()];
    for (i, &id) in raw_ids.iter().enumerate() {
        mixed[(i * 73) % raw_ids.len()] = id;
    }
    let ids = Tensor::u32(vec![rows, topk], mixed);
    let (wg_r, wg) = pack_wt(mx4, vec![exps, n, k], &mut rng);
    let (wu_r, wu) = pack_wt(mx4, vec![exps, n, k], &mut rng);
    for (g, fused) in [
        (picked_ffn(80, [8, 4, 576, 576], false, false), false),
        (picked_ffn(80, [8, 4, 576, 576], true, false), true),
        (clamped_ffn(80, [8, 4, 576, 576], 10.0), true),
    ] {
        let (ref_w, dev_w): (Vec<Tensor>, Vec<&Weight>) = if fused {
            (vec![wg_r.clone(), wu_r.clone()], vec![&wg, &wu])
        } else {
            (vec![wg_r.clone()], vec![&wg])
        };
        let want = run(&g, &ref_w, 0, &[x_bf.clone(), ids.clone()]).unwrap();
        for bm in [64u32, 128] {
            let mut dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM))
                .with_compute(Compute::Bf16);
            dev.knobs
                .parse(&format!("cuda_grouped_mx4:bm={bm}"))
                .unwrap();
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps.last().unwrap().rule, "cuda_grouped_mx4");
            let mut exe = open(plan, &settings).unwrap();
            for (i, w) in dev_w.iter().enumerate() {
                exe.load_weight(i as u32, w).unwrap();
            }
            let got = exe.run(&[x_bf.view(), ids.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.999, "mx4 fused={fused} bm={bm} cos={cos}");
        }
    }
}

#[test]
fn ds41_stacked_mx8_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = stacked_wo_graph(8, 128, 256, DType::F32);
    let probe = lower(&g0, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let mx8 = named("mxfp8").unwrap();
    let mut rng = Noise(0x8841_57AC);
    for (rows, k, bf16, comp) in [
        (1u64, 512u64, true, Compute::Bf16),
        (1, 96, false, Compute::Exact),
        (4, 512, true, Compute::Bf16),
        (7, 1024, true, Compute::Bf16),
        (12, 1024, true, Compute::Bf16),
        (29, 256, false, Compute::Bf16),
        (64, 512, true, Compute::Bf16),
        (64, 512, false, Compute::Bf16),
        (75, 256, true, Compute::Bf16),
        (140, 512, true, Compute::Bf16),
        (140, 256, false, Compute::Bf16),
    ] {
        let (b, n) = (8u64, 128u64);
        let g = stacked_wo_graph(b, n, k, DType::F32);
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(mx8).activations(io).outputs(io))
            .with_compute(comp);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert!(plan.steps.len() <= 2, "steps={}", plan.steps.len());
        assert_eq!(plan.steps.last().unwrap().rule, "cuda_stacked_mx8");
        let (wr, w) = pack_wt(mx8, vec![(b * n) as usize, k as usize], &mut rng);
        let x_raw: Vec<f32> = (0..(rows * b * k) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let x_t = Tensor::f32(
            vec![rows as usize, b as usize, k as usize],
            if bf16 {
                BF16_FORM.roundtrip(&x_raw)
            } else {
                x_raw
            },
        );
        let want = run(&g, &[wr], 0, std::slice::from_ref(&x_t)).unwrap();
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &w).unwrap();
        let got = exe.run(&[x_t.view()]).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let tol = if comp == Compute::Bf16 && rows >= 5 && plat.mxfp8_tile().is_some() {
            0.999
        } else {
            0.9999
        };
        assert!(cos > tol, "mx8 rows={rows} k={k} bf16={bf16}: cos={cos}");
    }
    if plat.mxfp8_tile().is_none() {
        return;
    }
    for (rows, k, ks, repeats) in [
        (6u64, 4096u64, 4u32, 2usize),
        (6, 4096, 8, 2),
        (12, 4096, 4, 1),
        (12, 4096, 8, 1),
        (6, 1536, 2, 1),
        (6, 1024, 4, 1),
    ] {
        let (b, n) = (2u64, 64u64);
        let g = stacked_wo_graph(b, n, k, DType::F32);
        let mut dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(mx8).activations(BF16_FORM).outputs(BF16_FORM))
            .with_compute(Compute::Bf16);
        dev.knobs
            .parse(&format!("cuda_stacked_mx8:tc16_splits={ks}"))
            .unwrap();
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.last().unwrap().rule, "cuda_stacked_mx8");
        let (wr, w) = pack_wt(mx8, vec![(b * n) as usize, k as usize], &mut rng);
        let x_raw: Vec<f32> = (0..(rows * b * k) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let x_t = Tensor::f32(
            vec![rows as usize, b as usize, k as usize],
            BF16_FORM.roundtrip(&x_raw),
        );
        let want = run(&g, &[wr], 0, std::slice::from_ref(&x_t)).unwrap();
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &w).unwrap();
        for _ in 0..repeats {
            let got = exe.run(&[x_t.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.999, "mx8 sk r={rows} k={k} ks={ks}: {cos}");
        }
    }
}

#[test]
fn ds41_pmx4_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g_lo = moe_down_graph(640, [32, 6, 512, 576], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16);
    let has = |r, k| {
        lower(&g_lo, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == k)
    };
    assert!(has(1, "ds41_pmx4_gu") && has(1, "ds41_pmx4_dmix"));
    assert!(has(5, "ds41_pmx4_grp") && has(5, "ds41_pmx4_dgrp"));
    let has_e =
        |p: &tessera_lower::Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let p64 = lower(&g_lo, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(
        p64.steps
            .iter()
            .filter(|s| s.kernel.name() == "ds41_mx4_quant")
            .count(),
        1
    );
    assert!(has_e(&p64, "ds41_mx4_gu_q_bm64") && has_e(&p64, "ds41_mx4_dmres_sq_bf16"));
    let p640 = lower(&g_lo, 0, &[(Rows, 640)], &dev).unwrap();
    assert!(has_e(&p640, "ds41_mx4_guq_bn96") && has_e(&p640, "ds41_mx4_dmres_sq_bf16"));
    let p_add = lower(&with_bias_out(g_lo.clone(), 512), 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(p_add.steps.last().unwrap().kernel.name(), "ds41_mx4_dmix");
    assert_eq!(p_add.steps.len(), p64.steps.len());
    let g_real = moe_down_graph(384, [384, 6, 5120, 576], 10.0);
    let has_r = |r, k| {
        lower(&g_real, 0, &[(Rows, r)], &dev)
            .unwrap()
            .steps
            .iter()
            .any(|s| s.kernel.name() == k)
    };
    assert!(
        has_r(1, "ds41_pmx4_dmix")
            && has_r(5, "ds41_pmx4_dgrp")
            && has_r(96, "ds41_pmx4_dgrp_tc")
            && has_r(384, "ds41_mx4_dmix")
    );
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let p0 = lower(
        &moe_down_graph(16, [8, 4, 128, 128], 10.0),
        0,
        &[(Rows, 2)],
        &Device::guess(&s),
    )
    .unwrap();
    let plat = open(p0, &s).unwrap().platform();
    let mut rng = Noise(0x504D_5834);
    #[rustfmt::skip]
    let cases = [(1usize, 16u64, 6u64, 512u64, 576u64, 10.0f32, true), (1, 16, 6, 1024, 576, 10.0, false),
        (5, 16, 6, 512, 576, 10.0, true), (5, 8, 6, 1024, 576, 0.0, false),
        (1, 16, 6, 1024, 576, 10.0, true), (5, 8, 6, 1024, 576, 10.0, true),
        (64, 16, 6, 512, 576, 10.0, true), (64, 16, 6, 512, 576, 10.0, false),
        (192, 16, 6, 512, 576, 10.0, true), (192, 16, 6, 512, 576, 10.0, false)];
    for (rows, ex, tk, hid, ffn, lim, bf16) in cases {
        let add_b = rows >= 64;
        let g = {
            let base = moe_down_graph(256, [ex, tk, hid, ffn], lim);
            if add_b {
                with_bias_out(base, hid)
            } else {
                base
            }
        };
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut d = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(mx4).activations(io).outputs(io));
        if rows >= 64 {
            if plat.mxfp8_tile().is_none() {
                continue;
            }
            d = d.with_compute(Compute::Bf16);
        }
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        let want_rule = if rows >= 64 {
            "cuda_grouped_mx4"
        } else {
            "cuda_ds41_pmx4"
        };
        assert!(plan.steps.iter().any(|st| st.rule == want_rule));
        let min_cos = if rows >= 64 || bf16 { 0.998 } else { 0.99999 };
        let cfg = MoeParity {
            dims: [rows, ex as usize, tk as usize, hid as usize, ffn as usize],
            bf16,
            add_b,
            hot: false,
            min_cos,
        };
        check_moe_parity(
            &g,
            open(plan, &s).unwrap(),
            mx4,
            &mut rng,
            cfg,
            &format!("rows={rows} bf16={bf16}"),
        );
    }
}

#[test]
fn da_hg64_parity() {
    let mk = |heads| PipeCfg {
        seqs: 1,
        cap: 256,
        heads,
        dim: 512,
        ih: 32,
        id: 128,
        window: 32,
        ratio: 2,
        topk: 64,
        ctopk: 8,
    };
    let (g16, g64) = (ds41_pipeline_graph(mk(16)), ds41_pipeline_graph(mk(64)));
    let sz = |r: u64| [(Rows, r), (Seqs, 1), (Context, 256)];
    let mut d = cuda_sm121(NVFP4_FORM);
    d.knobs.parse("fast_ds41_dual_attend:hg64=1").unwrap();
    let p16 = lower(&g16, 0, &sz(128), &d).unwrap();
    let s16 = find_step(&p16, "fast_ds41_dual_attend");
    assert_eq!(s16.kernel.source().entry(), "tessera_ds41_da_mx8n");
    let p64 = lower(&g64, 0, &sz(128), &d).unwrap();
    let s64 = find_step(&p64, "fast_ds41_dual_attend");
    assert_eq!(s64.kernel.needs().dynamic_shared, 71 * 1024);
    assert_eq!(s64.kernel.needs().group_threads, 512);
    assert_eq!(s64.kernel.source().entry(), "tessera_ds41_da_mx8n64");
    run_cuda_pipe(&g64, &sz(1), |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 71 * 1024 {
            return;
        }
        let mut pins = Pins::default().kept(NVFP4_FORM);
        pins.activations = BF16_FORM;
        let mut rng = Noise(0xF006_4242);
        let norm = fill_bf16(vec![512], &mut rng, 0.5);
        let sinks = fill_bf16(vec![64], &mut rng, 0.25);
        let ins: Vec<_> = [0u32, 96]
            .into_iter()
            .map(|b| {
                pipe_step(
                    [64, 512, 32, 128],
                    (&norm, &sinks),
                    (vec![0; 96], (b..b + 96).collect()),
                    &mut rng,
                )
            })
            .collect();
        let eval = |sp: u32, hg64: u32| {
            let mut dev = base_dev.clone().pinned(pins.clone());
            dev.knobs
                .parse(&format!("fast_ds41_dual_attend:splits={sp}"))
                .unwrap();
            dev.knobs
                .parse(&format!("fast_ds41_dual_attend:hg64={hg64}"))
                .unwrap();
            let mut exe = launch(lower(&g64, 0, &sz(96), &dev).unwrap());
            ins.iter()
                .map(|x| {
                    exe.run(&x.iter().map(Tensor::view).collect::<Vec<_>>())
                        .unwrap()
                        .remove(0)
                })
                .collect::<Vec<_>>()
        };
        for sp in [1u32, 2] {
            for (i, (w, got)) in eval(sp, 0).iter().zip(eval(sp, 1)).enumerate() {
                let diff = max_diff(w, &got);
                assert_eq!(diff, 0.0, "sp={sp} step={i} diff={diff}");
            }
        }
    });
}
