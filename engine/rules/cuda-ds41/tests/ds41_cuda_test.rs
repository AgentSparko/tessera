//! Lowering and CUDA parity tests for DeepSeek-V4.1 CUDA rules.

use tessera_cuda_ds41 as _;
use tessera_cuda_linear as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, NodeId, Op, Output,
    PoolKv, Port, Role, Row, SparseIndex, Stage, TensorType, View, Weight as GWeight,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, NVFP4_FORM, Pins, named};
use tessera_lower::{Compute, Device, Plan, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev, mx_dev, pack_wt};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn push_in(g: &mut Graph, ins: &mut Vec<Port>, ty: TensorType, role: Role) -> NodeId {
    let port = ins.len() as u32;
    ins.push(Port {
        role,
        ty: ty.clone(),
    });
    push_node(g, Op::Input { entry: 0, port }, Vec::new(), ty)
}

struct PipeCfg(u64, u64, u64, u64, u64, u64, u32, u32, u32, u32);

#[rustfmt::skip]
fn push_rope_heads(g: &mut Graph, x: NodeId, cos: NodeId, sin: NodeId, inv: bool) -> NodeId {
    let cat = |t: &[DimExpr]| [Heads.into(), Rows.into()].into_iter().chain(t.iter().cloned()).collect::<Vec<_>>();
    let sl = |axis, s: u64, l: u64| Op::View(View::Slice { axis, start: s.into(), len: l.into() });
    let rsh = |sh: &[DimExpr]| Op::View(View::Reshape(sh.to_vec().into()));
    let mut op = |o, a, s| push_node(g, o, a, TensorType::new(s, DType::F32));
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let (h, p, r) = (cat(&[32u64.into(), 1u64.into()]), cat(&[32u64.into(), 2u64.into()]), cat(&[64u64.into()]));
    let xw = op(perm.clone(), vec![x], cat(&[HeadDim.into()]));
    let rsl = op(sl(2, 448, 64), vec![xw], r.clone());
    let pairs = op(rsh(&p), vec![rsl], p.clone());
    let (ev, od) = (op(sl(3, 0, 1), vec![pairs], h.clone()), op(sl(3, 1, 1), vec![pairs], h.clone()));
    let cs = vec![Rows.into(), 32u64.into(), 1u64.into()];
    let (cv, sv) = (op(rsh(&cs), vec![cos], cs.clone()), op(rsh(&cs), vec![sin], cs));
    let sg = if inv { 1.0f32 } else { -1.0f32 };
    let mut rot = |a, b, sc| {
        let p0 = op(Op::Row(Row(vec![Stage::Mul])), vec![a, cv], h.clone());
        let p1 = op(Op::Row(Row(vec![Stage::Mul, Stage::Scale(sc)])), vec![b, sv], h.clone());
        op(Op::Row(Row(vec![Stage::Add])), vec![p0, p1], h.clone())
    };
    let (r0, r1) = (rot(ev, od, sg), rot(od, ev, -sg));
    let rr = op(Op::View(View::Concat), vec![r0, r1], p);
    let nsl = op(sl(2, 0, 448), vec![xw], cat(&[448u64.into()]));
    let rf = op(rsh(&r), vec![rr], r);
    let jn = op(Op::View(View::Concat), vec![nsl, rf], cat(&[HeadDim.into()]));
    op(perm, vec![jn], vec![Rows.into(), Heads.into(), HeadDim.into()])
}

fn ds41_pipeline_graph(cfg: PipeCfg) -> Graph {
    ds41_pipe_graph_opt(cfg, false)
}

#[rustfmt::skip]
fn ds41_pipe_graph_opt(cfg: PipeCfg, with_rope: bool) -> Graph {
    let PipeCfg(seqs, cap, heads, dim, ih, id, window, ratio, topk, ctopk) = cfg;
    let (c, r) = (DimExpr::Const, u64::from(ratio));
    let f32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::F32);
    let u32t = |ds: Vec<DimExpr>| TensorType::new(ds, DType::U32);
    let (rw, sq, cx) = (|| DimExpr::from(Rows), || DimExpr::from(Seqs), || DimExpr::from(Context));
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs), Dim::bounded(Rows, 4096), Dim::bounded(Context, cap),
        Dim::fixed(Heads, heads), Dim::fixed(HeadDim, dim),
    ]);
    let mut ins = Vec::new();
    let mut pin = |ty, role| push_in(&mut g, &mut ins, ty, role);
    let q = pin(TensorType::new([Rows, Heads, HeadDim], DType::F32), Role::Tokens);
    let kv = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let gate = pin(f32t(vec![rw(), c(dim)]), Role::Tokens);
    let norm = pin(TensorType::new([HeadDim], DType::F32), Role::Tokens);
    let idx_q = pin(f32t(vec![rw(), c(ih), c(id)]), Role::Tokens);
    let idx_w = pin(f32t(vec![rw(), c(ih)]), Role::Tokens);
    let idx_k = pin(f32t(vec![rw(), c(id)]), Role::Tokens);
    let sinks = pin(TensorType::new([Heads], DType::F32), Role::Tokens);
    let slots = pin(TensorType::new([Rows], DType::U32), Role::Slots);
    let pos = pin(TensorType::new([Rows], DType::U32), Role::FramePositions);
    let cs = with_rope.then(|| {
        let ty = f32t(vec![rw(), c(32)]);
        (pin(ty.clone(), Role::Tokens), pin(ty, Role::Tokens))
    });
    drop(pin);

    // Kept slots: SWA, pool state, comp KV, comp idx_k.
    g.kept = vec![
        f32t(vec![sq(), cx(), c(1), c(dim)]), f32t(vec![sq(), c(r), c(2 * dim)]),
        f32t(vec![sq(), cx(), c(dim / r)]), f32t(vec![sq(), cx(), c(id / r)]),
    ];
    let (k0, k2, k3) = (g.kept[0].clone(), g.kept[2].clone(), g.kept[3].clone());
    let mut op = |o, a, t| push_node(&mut g, o, a, t);
    let d4 = vec![rw(), c(1), c(dim)];
    let kv_4d = op(Op::View(View::Reshape(d4.clone().into())), vec![kv], f32t(d4));
    let swa = op(Op::Append(0), vec![kv_4d, slots, pos], k0);
    let pool_op = Op::PoolKv(PoolKv { ratio, eps: 1e-6, state: Some(1) });
    let pooled = op(pool_op, vec![kv, gate, norm, slots, pos], f32t(vec![rw(), c(dim)]));
    let comp = op(Op::CacheComp(CacheComp { kept: 2, ratio }), vec![pooled, slots, pos], k2);
    let ck = op(Op::CacheComp(CacheComp { kept: 3, ratio }), vec![idx_k, slots, pos], k3);
    let si = |cand_topk, has_cand, cand_off| Op::SparseIndex(SparseIndex {
        ratio, topk, cand_topk, has_cand, cand_off, block_size: 8, ragged: true,
    });
    let idx = op(si(ctopk, false, 0), vec![idx_q, idx_w, ck, slots, pos], u32t(vec![rw(), c(u64::from(topk + ctopk))]));
    drop(op);
    let da = Op::DualAttend(DualAttend { scale: 1.0 / (dim as f32).sqrt(), window, ratio, topk, ragged: true });
    let q_in = cs.map_or(q, |(cos, sin)| push_rope_heads(&mut g, q, cos, sin, false));
    let out0 = push_node(&mut g, da, vec![q_in, swa, comp, idx, sinks, slots, pos], TensorType::new([Rows, Heads, HeadDim], DType::F32));
    let out = cs.map_or(out0, |(cos, sin)| push_rope_heads(&mut g, out0, cos, sin, true));
    let mk_o = |role, node| Output { role, node };
    let mut outputs = vec![mk_o(Role::Logits, out), mk_o(Role::Candidates, idx)];
    if ctopk > 0 {
        let idx2 = push_node(&mut g, si(0, true, topk), vec![idx_q, idx_w, ck, idx, slots, pos], u32t(vec![rw(), c(u64::from(topk))]));
        outputs.push(mk_o(Role::Candidates, idx2));
    }
    g.entries.push(Entry { kind: EntryKind::Step, inputs: ins, outputs });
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

fn pipe_step_rope(
    dims: [usize; 4],
    ns: (&Tensor, &Tensor),
    sp: (Vec<u32>, Vec<u32>),
    rng: &mut Noise,
) -> Vec<Tensor> {
    let r = sp.0.len();
    let mut v = pipe_step(dims, ns, sp, rng);
    let ang: Vec<f32> = (0..r * 32).map(|_| rng.draw() * 3.0).collect();
    v.push(x_pair_of(vec![r, 32], ang.iter().map(|a| a.cos()).collect(), true).0);
    v.push(x_pair_of(vec![r, 32], ang.iter().map(|a| a.sin()).collect(), true).0);
    v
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
#[rustfmt::skip]
fn lowers_sm121() {
    let g = ds41_pipeline_graph(PipeCfg(1, 1_048_576, 16, 512, 32, 128, 128, 2, 512, 2048));
    for kept in [BF16_FORM, FP8_FORM, NVFP4_FORM] {
        for (rows, ctx) in [(1, 8192), (6, 8192), (1024, 1_048_576)] {
            let plan = lower(&g, 0, &[(Rows, rows), (Seqs, 1), (Context, ctx)], &gb10_dev(kept)).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            for step_name in ["fast_ds41_pool", "fast_ds41_cache_comp", "fast_ds41_index", "fast_ds41_dual_attend"] {
                assert!(names.contains(&step_name), "kept={} rows={rows} ctx={ctx}: missing {step_name}; steps={names:?}", kept.name());
            }
            assert!(!names.iter().any(|n| n.contains("widen")), "kept={} rows={rows} ctx={ctx}: widen; steps={names:?}", kept.name());
            if rows >= 4 {
                let da = find_step(&plan, "fast_ds41_dual_attend");
                let want_e = match kept.name() { "nvfp4" | "nvfp4_g16" => "tessera_ds41_da_mx8n", "fp8" => "tessera_ds41_da_mx8f", _ => "tessera_ds41_da_tc512" };
                assert_eq!(da.kernel.source().entry(), want_e);
            }
        }
    }
    let idx_of = |cfgs: &[&str], sz: &[(DimName, u64)]| {
        let mut d = gb10_dev(NVFP4_FORM);
        for c in cfgs { d.knobs.parse(&format!("fast_ds41_index:{c}")).unwrap(); }
        let p = lower(&g, 0, sz, &d).unwrap();
        let s = find_step(&p, "fast_ds41_index");
        (s.kernel.source().entry().to_string(), s.kernel.needs().dynamic_shared, s.kernel.launches(s).len())
    };
    let (hi, sm) = ([(Rows, 1024), (Seqs, 1), (Context, 131_072)], [(Rows, 16), (Seqs, 1), (Context, 384)]);
    let ((_, sm_u, n_u), (_, sm_d, n_d)) = (idx_of(&["stream_tile=0"], &hi), idx_of(&[], &hi));
    assert_eq!((sm_u, n_u, idx_of(&["stream_tile=0", "scratch_mb=16"], &hi).2), (0, 8, 32));
    assert_eq!((sm_d, n_d, idx_of(&["l2_mb=16"], &hi).2), (24_640, 32, 64));
    let mid = [(Rows, 64), (Seqs, 1), (Context, 24_576)];
    assert_eq!(idx_of(&["stream_tile=8192"], &mid).0, "tessera_dsi_tiled_mx8");
    for dec_r in [1u64, 8, 32, 63] {
        let ds = [(Rows, dec_r), (Seqs, 1), (Context, 1_048_576)];
        assert_eq!(idx_of(&[], &ds), idx_of(&["stream_tile=0"], &ds));
    }
    let r32 = [(Rows, 32), (Seqs, 1), (Context, 131_072)];
    assert_eq!(idx_of(&["stream_rows=32"], &r32).0, "tessera_dsi_tiled_mx8");
    assert_eq!((idx_of(&["radix11=1"], &hi).1, idx_of(&["radix11=1"], &sm).1), (24_640, 24_640));
    let ((e3, sm3, _), (e2, sm2, _)) = (idx_of(&["mx8=2", "radix11=3"], &hi), idx_of(&["radix11=2"], &hi));
    assert_eq!((e3.as_str(), sm3, e2.as_str(), sm2), ("tessera_dsi_batch_nvf4", 29_248, "tessera_dsi_tiled_mx8", 24_640));
}

#[test]
fn ds41_cuda_parity() {
    let (seqs, ctx, heads, dim, ih, id) = (2u64, 128u64, 16u64, 512u64, 32u64, 128u64);
    let g = ds41_pipeline_graph(PipeCfg(seqs, ctx, heads, dim, ih, id, 16, 2, 16, 4));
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

#[rustfmt::skip]
fn attach_stacked_wo(
    g: &mut Graph, x0: NodeId, [b, n, k]: [u64; 3], dt: DType, wo_b: Option<(u64, bool)>,
) -> (NodeId, Option<NodeId>) {
    let ty = |d, dims: Vec<DimExpr>| TensorType::new(dims, d);
    let push_wt = |g: &mut Graph, r: u64, c: u64| {
        let wty = ty(DType::F32, vec![r.into(), c.into()]);
        let wi = g.weights.len() as u32;
        g.weights.push(GWeight { path: vec![], ty: wty.clone() });
        push_node(g, Op::Weight(wi), vec![], wty)
    };
    let wl = push_wt(g, b * n, k);
    let wb = wo_b.map(|(nb, _)| push_wt(g, nb, b * n));
    let x_sh = vec![Rows.into(), b.into(), k.into()];
    let same = g.nodes[x0.0 as usize].ty.shape.0 == x_sh;
    let mut op = |o, a, t| push_node(g, o, a, t);
    let x_in = if same { x0 } else { op(Op::View(View::Reshape(x_sh.clone().into())), vec![x0], ty(dt, x_sh)) };
    let perm = Op::View(View::Permute(vec![1, 0, 2]));
    let xp = op(perm.clone(), vec![x_in], ty(dt, vec![b.into(), Rows.into(), k.into()]));
    let w3 = vec![b.into(), n.into(), k.into()];
    let wr = op(Op::View(View::Reshape(w3.clone().into())), vec![wl], ty(DType::F32, w3));
    let mm = op(Op::Matmul, vec![xp, wr], ty(DType::F32, vec![b.into(), Rows.into(), n.into()]));
    let out = op(perm, vec![mm], ty(DType::F32, vec![Rows.into(), b.into(), n.into()]));
    match wo_b.zip(wb) {
        Some(((nb, leak), wb)) => {
            let msh = vec![Rows.into(), (b * n).into()];
            let mid = op(Op::View(View::Reshape(msh.clone().into())), vec![out], ty(DType::F32, msh));
            let y = op(Op::Matmul, vec![mid, wb], ty(DType::F32, vec![Rows.into(), nb.into()]));
            (y, leak.then_some(mid))
        }
        None => (out, None),
    }
}

#[rustfmt::skip]
fn stacked_wo_graph(b: u64, n: u64, k: u64, dt: DType, wo_b: Option<(u64, bool)>) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let in_ty = TensorType::new(vec![Rows.into(), b.into(), k.into()], dt);
    let x0 = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], in_ty.clone());
    let (node, leak) = attach_stacked_wo(&mut g, x0, [b, n, k], dt, wo_b);
    let mut outputs = vec![Output { role: Role::Tokens, node }];
    if let Some(m) = leak { outputs.push(Output { role: Role::Tokens, node: m }); }
    g.entries.push(Entry { kind: EntryKind::Step, inputs: vec![Port { role: Role::Tokens, ty: in_ty }], outputs });
    g
}

#[rustfmt::skip]
fn da_stacked_wo_graph(with_rope: bool, wo_b: Option<u64>, leak_o: bool) -> Graph {
    let mut g = ds41_pipe_graph_opt(PipeCfg(1, 256, 64, 512, 32, 128, 32, 2, 64, 0), with_rope);
    let o = g.entries[0].outputs[0].node;
    let (y, _) = attach_stacked_wo(&mut g, o, [8, 128, 4096], DType::F32, wo_b.map(|nb| (nb, false)));
    g.entries[0].outputs[0].node = y;
    if leak_o { g.entries[0].outputs.push(Output { role: Role::Logits, node: o }); }
    g
}

#[test]
#[rustfmt::skip]
fn ds41_stacked_mx8_lowering() {
    let lo = |gr: &Graph, r, d: &Device| lower(gr, 0, &[(Rows, r)], d).unwrap();
    let has_prep = |p: &Plan| p.steps.iter().any(|s| s.rule == "cuda_stacked_mx8_prep");
    for (fname, pref) in [("mxfp8", "ds41_stacked_mx8_"), ("mxfp8p", "ds41_stacked_mx8p_")] {
        let form = named(fname).unwrap();
        let g = stacked_wo_graph(8, 256, 512, DType::Bf16, None);
        let (bf16, exact) = (mx_dev("sm_121", form, Compute::Bf16), mx_dev("sm_121", form, Compute::Exact));
        let cases = [
            (&bf16, 1u64, "r1"), (&bf16, 4, "r4"), (&bf16, 5, "tc8"), (&bf16, 16, "tc16"),
            (&bf16, 24, "tc32"), (&bf16, 64, "tc64"), (&bf16, 128, "tc128"), (&bf16, 2048, "tc128"),
            (&exact, 64, "r8"),
        ];
        for (d, rows, suf) in cases {
            let p = lo(&g, rows, d);
            assert_eq!((p.steps.len(), p.steps[0].rule, p.steps[0].kernel.source().entry()),
                       (1, "cuda_stacked_mx8", format!("{pref}{suf}").as_str()));
        }
        let gp = stacked_wo_graph(8, 1024, 4096, DType::Bf16, Some((5120, false)));
        for arch in ["sm_121", "sm_120"] {
            let dev = mx_dev(arch, form, Compute::Bf16);
            for rows in [128u64, 195, 1536] {
                let p = lo(&gp, rows, &dev);
                assert_eq!((p.steps[0].rule, p.steps[0].kernel.source().entry()),
                           ("cuda_stacked_mx8_prep", format!("{pref}tc128_prep").as_str()));
                assert!(p.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
            }
        }
        let mut off = bf16.clone();
        off.knobs.parse("cuda_stacked_mx8:prep=0").unwrap();
        let gl = stacked_wo_graph(4, 128, 256, DType::Bf16, Some((256, true)));
        assert!(!has_prep(&lo(&gp, 1536, &off)) && !has_prep(&lo(&gp, 64, &bf16)) && !has_prep(&lo(&gl, 256, &bf16)));
        let gk = stacked_wo_graph(2, 64, 4096, DType::Bf16, None);
        for (rows, ks, suf, one_ch) in [(6u64, 4u32, "sk8", false), (6, 8, "sk8", true), (12, 4, "sk16", false)] {
            let mut d = bf16.clone();
            d.knobs.parse(&format!("cuda_stacked_mx8:tc16_splits={ks}")).unwrap();
            let p = lo(&gk, rows, &d);
            assert_eq!(p.steps[0].rule, "cuda_stacked_mx8");
            let tessera_lower::Source::Fixed { entry, text, .. } = p.steps[0].kernel.source() else { panic!("fixed") };
            assert_eq!((entry, text[tessera_device::Backend::Cuda].contains("DS41_SMX8_ONE_CHUNK 1")),
                       (format!("{pref}{suf}").as_str(), one_ch));
        }
    }
}

#[test]
#[rustfmt::skip]
fn ds41_stacked_mx8_parity() {
    let g0 = stacked_wo_graph(8, 128, 256, DType::F32, None);
    run_cuda_pipe(&g0, &[(Rows, 1)], |plat, _, launch| {
        let (mut rng, bf) = (Noise(0x8841_57AC), Compute::Bf16);
        let mut check = |form, [b, n, rows, k]: [u64; 4], bf16, comp, kvs: &[&str], reps, nb: Option<u64>| {
            let g = stacked_wo_graph(b, n, k, DType::F32, nb.map(|v| (v, false)));
            let io = if bf16 { BF16_FORM } else { F32_FORM };
            let mut dev = Device::default().on(plat.clone())
                .pinned(Pins::all(form).activations(io).outputs(io)).with_compute(comp);
            kvs.iter().for_each(|kv| dev.knobs.parse(kv).unwrap());
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            let rule = nb.map_or("cuda_stacked_mx8", |_| "cuda_stacked_mx8_prep");
            assert!(plan.steps.iter().any(|s| s.rule == rule));
            if nb.is_some() {
                let want_e = if form.name() == "mxfp8p" { "ds41_stacked_mx8p_tc128_prep" } else { "ds41_stacked_mx8_tc128_prep" };
                assert!(plan.steps.iter().any(|s| s.rule == "cuda_stacked_mx8_prep" && s.kernel.source().entry() == want_e));
                if !kvs.is_empty() { assert!(plan.steps.iter().any(|s| s.kernel.source().entry().contains("256x128"))); }
                assert!(plan.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
            }
            let (wr, w) = pack_wt(form, vec![(b * n) as usize, k as usize], &mut rng);
            let wb = nb.map(|v| pack_wt(form, vec![v as usize, (b * n) as usize], &mut rng));
            let raw: Vec<f32> = (0..(rows * b * k) as usize).map(|_| rng.draw() * 0.5).collect();
            let data = if bf16 { BF16_FORM.roundtrip(&raw) } else { raw };
            let x_t = Tensor::f32(vec![rows as usize, b as usize, k as usize], data);
            let ws: Vec<_> = std::iter::once(wr).chain(wb.as_ref().map(|(r, _)| r.clone())).collect();
            let want = run(&g, &ws, 0, std::slice::from_ref(&x_t)).unwrap();
            let nst = plan.steps.len();
            let mut exe = launch(plan);
            exe.load_weight(0, &w).unwrap();
            if let Some((_, w1)) = &wb {
                (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).expect("attrs").local_bytes, 0, "spill {i}"));
                exe.load_weight(1, w1).unwrap();
            }
            let tc = comp == bf && rows >= 5 && plat.mxfp8_tile().is_some();
            let tol = nb.map_or(if tc { 0.999 } else { 0.9999 }, |_| 0.998);
            for _ in 0..reps {
                let got = exe.run(&[x_t.view()]).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(cos > tol, "{} r={rows} k={k} nb={nb:?}: {cos}", form.name());
            }
        };
        let b256 = [
            "cuda_mm_mxfp8_prefill:min_rows_256=256", "cuda_mm_mxfp8_prefill:min_groups_256=1",
            "cuda_mm_mxfp8_prefill:min_rows_128=512", "cuda_mm_mxfp8_prefill:planar_min_rows=512",
        ];
        let base_cases = [
            (1u64, 512u64, true, bf), (1, 96, false, Compute::Exact), (1, 256, false, Compute::Exact),
            (4, 512, true, bf), (7, 1024, true, bf), (12, 1024, true, bf), (29, 256, false, bf),
            (64, 512, true, bf), (64, 512, false, bf), (75, 256, true, bf),
            (140, 512, true, bf), (140, 256, false, bf), (140, 768, true, bf),
        ];
        let prep_cases = [(128, true, &[][..]), (195, true, &[]), (195, false, &[]), (256, true, &b256[..])];
        let sk_cases = [(6, 4096, "4", 2), (6, 4096, "8", 2), (12, 4096, "4", 1), (12, 4096, "8", 1), (6, 1536, "2", 1), (6, 1024, "4", 1)];
        for fname in ["mxfp8", "mxfp8p"] {
            let form = named(fname).unwrap();
            for (rows, k, bf16, comp) in base_cases {
                if (k as usize).is_multiple_of(form.align()) {
                    check(form, [8, 128, rows, k], bf16, comp, &[], 1, None);
                }
            }
            if plat.mxfp8_tile().is_none() { continue; }
            for (r, is_bf, kvs) in prep_cases {
                check(form, [2, 128, r, 256], is_bf, bf, kvs, 1, Some(256));
            }
            for (rows, k, ks, reps) in sk_cases {
                let kstr = format!("cuda_stacked_mx8:tc16_splits={ks}");
                check(form, [2, 64, rows, k], true, bf, &[&kstr], reps, None);
            }
        }
    });
}

#[test]
fn da_hg64_parity() {
    let mk = |heads| PipeCfg(1, 256, heads, 512, 32, 128, 32, 2, 64, 8);
    let (g16, g64) = (ds41_pipeline_graph(mk(16)), ds41_pipeline_graph(mk(64)));
    let (g16r, g64r) = (
        ds41_pipe_graph_opt(mk(16), true),
        ds41_pipe_graph_opt(mk(64), true),
    );
    let sz = |r: u64| [(Rows, r), (Seqs, 1), (Context, 256)];
    let mut d = gb10_dev(NVFP4_FORM);
    d.knobs.parse("fast_ds41_dual_attend:hg64=1").unwrap();
    let p16 = lower(&g16, 0, &sz(128), &d).unwrap();
    let s16 = find_step(&p16, "fast_ds41_dual_attend");
    assert_eq!(s16.kernel.source().entry(), "tessera_ds41_da_mx8n");
    let p64 = lower(&g64, 0, &sz(128), &d).unwrap();
    let s64 = find_step(&p64, "fast_ds41_dual_attend");
    let n64 = s64.kernel.needs();
    assert_eq!((n64.dynamic_shared, n64.group_threads), (71 * 1024, 256));
    assert_eq!(s64.kernel.source().entry(), "tessera_ds41_da_mx8n64");
    let p96 = lower(&g64, 0, &sz(96), &d).unwrap();
    let m96 = find_step(&p96, "fast_ds41_dual_merge").kernel.needs();
    assert_eq!((m96.group_bytes, m96.group_threads), (512, 128));
    d.knobs
        .parse("fast_ds41_dual_attend:hg64_split_wave=48")
        .unwrap();
    let p96w = lower(&g64, 0, &sz(96), &d).unwrap();
    assert!(
        !p96w
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_ds41_dual_merge")
    );
    let p16w = lower(&g16, 0, &sz(96), &d).unwrap();
    find_step(&p16w, "fast_ds41_dual_merge");
    let rope_n = |p: &Plan| {
        p.steps
            .iter()
            .filter(|s| s.rule == "fast_ds41_rope_tail")
            .count()
    };
    #[rustfmt::skip]
    let cases: &[(&Graph, &[&str], &str, [usize; 3])] = &[
        (&g64r, &["hg64=1", "splits=1"], "tessera_ds41_da_mx8n64", [2, 71 * 1024, 256]),
        (&g64r, &["hg64=1", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n64", [0, 71 * 1024, 256]),
        (&g64r, &["hg64=1", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n64", [2, 71 * 1024, 256]),
        (&g64r, &["hg64=2", "splits=1"], "tessera_ds41_da_mx8n64_w16", [2, 92 * 1024, 512]),
        (&g64r, &["hg64=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n64_w16", [0, 92 * 1024, 512]),
        (&g64r, &["hg64=2", "splits=2", "fuse_rope=1"], "tessera_ds41_da_mx8n64_w16", [2, 92 * 1024, 512]),
        (&g64r, &["hg64=0", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g16r, &["hg64=1", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
        (&g16r, &["hg64=2", "splits=1", "fuse_rope=1"], "tessera_ds41_da_mx8n", [2, 0, 256]),
    ];
    for &(g, cfgs, entry, [want_rope, smem, thr]) in cases {
        let mut dr = gb10_dev(NVFP4_FORM);
        for k in cfgs {
            dr.knobs
                .parse(&format!("fast_ds41_dual_attend:{k}"))
                .unwrap();
        }
        let pr = lower(g, 0, &sz(128), &dr).unwrap();
        let st = find_step(&pr, "fast_ds41_dual_attend");
        let nd = st.kernel.needs();
        assert_eq!(
            (
                st.kernel.source().entry(),
                rope_n(&pr),
                nd.dynamic_shared,
                nd.group_threads
            ),
            (entry, want_rope, smem, thr)
        );
    }
    run_cuda_pipe(&g64r, &sz(1), |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 92 * 1024 {
            return;
        }
        let pins = Pins::default().kept(NVFP4_FORM).activations(BF16_FORM);
        let mut rng = Noise(0xF006_4242);
        let (norm, sinks) = (
            fill_bf16(vec![512], &mut rng, 0.5),
            fill_bf16(vec![64], &mut rng, 0.25),
        );
        let ins: Vec<_> = [0u32, 96]
            .into_iter()
            .map(|b| {
                pipe_step_rope(
                    [64, 512, 32, 128],
                    (&norm, &sinks),
                    (vec![0; 96], (b..b + 96).collect()),
                    &mut rng,
                )
            })
            .collect();
        let eval = |sp: u32, hg64: u32, fr: u32| {
            let mut dev = base_dev.clone().pinned(pins.clone());
            for k in [
                format!("splits={sp}"),
                format!("hg64={hg64}"),
                format!("fuse_rope={fr}"),
            ] {
                dev.knobs
                    .parse(&format!("fast_ds41_dual_attend:{k}"))
                    .unwrap();
            }
            let plan = lower(&g64r, 0, &sz(96), &dev).unwrap();
            if sp > 1 {
                find_step(&plan, "fast_ds41_dual_merge");
            }
            let mut exe = launch(plan);
            ins.iter()
                .map(|x| {
                    exe.run(&x.iter().map(Tensor::view).collect::<Vec<_>>())
                        .unwrap()
                        .remove(0)
                })
                .collect::<Vec<_>>()
        };
        for sp in [1u32, 2] {
            let want = eval(sp, 0, 0);
            for hg in [1u32, 2] {
                let unfused = eval(sp, hg, 0);
                for (i, (w, got)) in want.iter().zip(&unfused).enumerate() {
                    let (wf, gf) = (w.floats().unwrap(), got.floats().unwrap());
                    let bad = wf.iter().zip(gf).fold(0.0f32, |m, (&a, &b)| {
                        let d = (a - b).abs();
                        if d <= 0.008 * a.abs().max(b.abs()) + 1e-4 {
                            m
                        } else {
                            m.max(d)
                        }
                    });
                    let cos = cosine_f32(gf, wf);
                    assert!(
                        bad == 0.0 && cos >= 0.999999,
                        "sp={sp} hg={hg} step={i} bad={bad} cos={cos}"
                    );
                }
                if sp == 1 {
                    for (i, (w, got)) in unfused.iter().zip(eval(1, hg, 1)).enumerate() {
                        let cos = cosine_f32(got.floats().unwrap(), w.floats().unwrap());
                        assert!(cos >= 0.9999, "rope hg={hg} step={i} cos={cos}");
                    }
                }
            }
        }
    });
}

#[test]
#[rustfmt::skip]
fn da_stacked_xmx8_parity() {
    let sz = |r: u64| [(Rows, r), (Seqs, 1), (Context, 256)];
    let (da, sm) = ("fast_ds41_dual_attend", "cuda_stacked_mx8");
    let set_k = |d: &mut Device, p, kvs: &[&str]| {
        kvs.iter().for_each(|kv| d.knobs.parse(&format!("{p}:{kv}")).unwrap());
    };
    let (g_plain, g2) = (da_stacked_wo_graph(false, Some(128), false), da_stacked_wo_graph(true, None, false));
    let (g3, g_leak) = (da_stacked_wo_graph(true, Some(128), false), da_stacked_wo_graph(true, Some(128), true));
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.source().entry() == e);
    let lo = |g: &Graph, r, d: &Device| lower(g, 0, &sz(r), d).unwrap();
    let mk_p = |f| Pins::all(named(f).unwrap()).kept(NVFP4_FORM).activations(BF16_FORM).outputs(BF16_FORM);
    for (fname, pref) in [("mxfp8p", "ds41_stacked_mx8p_"), ("mxfp8", "ds41_stacked_mx8_")] {
        let pins = mk_p(fname);
        for (hg, da_e) in [(1u32, "tessera_ds41_da_mx8n64_mx8"), (2, "tessera_ds41_da_mx8n64_w16_mx8")] {
            for arch in ["sm_121", "sm_120"] {
                let mut d = Device::default().on(Platform::preset("cuda", arch).unwrap())
                    .pinned(pins.clone()).with_compute(Compute::Bf16);
                set_k(&mut d, da, &["splits=1", &format!("hg64={hg}"), "fuse_rope=1"]);
                let (p2, p3, pp) = (lo(&g2, 195, &d), lo(&g3, 195, &d), lo(&g_plain, 195, &d));
                assert!(has(&p2, da_e) && has(&p2, &format!("{pref}tc128_xmx8")));
                assert!(has(&p3, da_e) && has(&p3, &format!("{pref}tc128_xmx8_prep")));
                assert!(p3.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
                assert!(has(&pp, da_e) && has(&pp, &format!("{pref}tc128_xmx8_prep")));
                if arch == "sm_121" {
                    let (mut no_x, mut no_p, mut no_r) = (d.clone(), d.clone(), d.clone());
                    set_k(&mut no_x, sm, &["x_mx8=0"]);
                    set_k(&mut no_p, sm, &["prep=0"]);
                    set_k(&mut no_r, da, &["fuse_rope=0"]);
                    let px = lo(&g3, 195, &no_x);
                    assert!(!has(&px, da_e) && has(&px, &format!("{pref}tc128_prep")));
                    let np = lo(&g3, 195, &no_p);
                    assert!(has(&np, da_e) && has(&np, &format!("{pref}tc128_xmx8")));
                    assert!(!has(&lo(&g3, 195, &no_r), da_e));
                    assert!(!has(&lo(&g_leak, 195, &d), da_e) && !has(&lo(&g3, 64, &d), da_e));
                }
            }
        }
    }
    run_cuda_pipe(&g3, &sz(1), |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 92 * 1024 { return; }
        let mut rng = Noise(0xF750_1214);
        let (norm, sinks) = (fill_bf16(vec![512], &mut rng, 0.5), fill_bf16(vec![64], &mut rng, 0.25));
        let ins = pipe_step_rope([64, 512, 32, 128], (&norm, &sinks), (vec![0; 195], (0..195).collect()), &mut rng);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        for fname in ["mxfp8p", "mxfp8"] {
            let (wf, pins) = (named(fname).unwrap(), mk_p(fname));
            let (_, wa) = pack_wt(wf, vec![1024, 4096], &mut rng);
            let (_, wb) = pack_wt(wf, vec![128, 1024], &mut rng);
            for (gr, has_wb) in [(&g2, false), (&g3, true)] {
                let eval = |hg: u32, xm: u32, pr: u32| {
                    let mut dev = base_dev.clone().pinned(pins.clone()).with_compute(Compute::Bf16);
                    set_k(&mut dev, da, &["splits=1", &format!("hg64={hg}"), "fuse_rope=1"]);
                    set_k(&mut dev, sm, &[&format!("x_mx8={xm}"), &format!("prep={pr}")]);
                    let plan = lo(gr, 195, &dev);
                    if xm == 1 && pr == 1 && has_wb {
                        let e = if fname == "mxfp8p" { "ds41_stacked_mx8p_tc128_xmx8_prep" } else { "ds41_stacked_mx8_tc128_xmx8_prep" };
                        assert!(has(&plan, e) && plan.steps.iter().all(|s| s.kernel.name() != "cuda_mm_mxfp8_prep"));
                    }
                    let nst = plan.steps.len();
                    let mut exe = launch(plan);
                    (0..nst).for_each(|i| assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "spill {i}"));
                    exe.load_weight(0, &wa).unwrap();
                    if has_wb { exe.load_weight(1, &wb).unwrap(); }
                    exe.run(&vs).unwrap().remove(0)
                };
                for hg in [1u32, 2] {
                    let (want, got) = (eval(hg, 0, 0), eval(hg, 1, u32::from(has_wb)));
                    let cos = cosine_f32(got.floats().unwrap(), want.floats().unwrap());
                    assert!(cos > 0.997, "da_stacked_xmx8 {fname} hg={hg} wb={has_wb} cos={cos}");
                }
            }
        }
    });
}

#[test]
fn da_merge_parity() {
    let g16 = ds41_pipeline_graph(PipeCfg(1, 256, 16, 512, 32, 128, 32, 2, 64, 8));
    let sz = [(Rows, 4), (Seqs, 1), (Context, 256)];
    let mk_dev = |base: &Device, act, sp: u32| {
        let p = Pins::default()
            .kept(BF16_FORM)
            .activations(act)
            .outputs(act);
        let mut dev = base.clone().pinned(p);
        for k in ["tc_min_rows=256", &format!("splits={sp}")] {
            dev.knobs
                .parse(&format!("fast_ds41_dual_attend:{k}"))
                .unwrap();
        }
        dev
    };
    let check_plan = |plan: &Plan, act_name: &str, sp: u32| {
        let da = find_step(plan, "fast_ds41_dual_attend");
        assert_eq!(da.kernel.source().entry(), "tessera_ds41_da_dec512");
        if sp > 1 {
            let m = find_step(plan, "fast_ds41_dual_merge");
            let mn = m.kernel.needs();
            assert_eq!(
                (mn.group_bytes, mn.group_threads, m.write.form.name()),
                (512, 128, act_name)
            );
        }
    };
    for arch in ["sm_120", "sm_121"] {
        let base = Device::default().on(Platform::preset("cuda", arch).unwrap());
        for act in [BF16_FORM, F32_FORM] {
            for sp in [1u32, 2, 48, 64] {
                let plan = lower(&g16, 0, &sz, &mk_dev(&base, act, sp)).unwrap();
                check_plan(&plan, act.name(), sp);
            }
        }
    }
    run_cuda_pipe(&g16, &sz, |_, base_dev, launch| {
        let mut rng = Noise(0xDA73_4242);
        let (norm, sinks) = (
            fill_bf16(vec![512], &mut rng, 0.5),
            fill_bf16(vec![16], &mut rng, 0.25),
        );
        // 160 positions populate 96 live keys across 64 splits.
        let ins: Vec<_> = (0..40u32)
            .map(|k| {
                let b = k * 4;
                pipe_step(
                    [16, 512, 32, 128],
                    (&norm, &sinks),
                    (vec![0; 4], (b..b + 4).collect()),
                    &mut rng,
                )
            })
            .collect();
        let run_sp = |act, sp: u32| {
            let plan = lower(&g16, 0, &sz, &mk_dev(&base_dev, act, sp)).unwrap();
            check_plan(&plan, act.name(), sp);
            let mut exe = launch(plan);
            ins.iter()
                .map(|x| {
                    exe.run(&x.iter().map(Tensor::view).collect::<Vec<_>>())
                        .unwrap()
                        .remove(0)
                })
                .collect::<Vec<_>>()
        };
        for (act, tol) in [(BF16_FORM, 2e-2f32), (F32_FORM, 1e-4f32)] {
            let base = run_sp(act, 1);
            for sp in [2u32, 48, 64] {
                for (i, (w, g)) in base.iter().zip(run_sp(act, sp)).enumerate() {
                    let (err, cos) = (
                        max_diff(w, &g),
                        cosine_f32(g.floats().unwrap(), w.floats().unwrap()),
                    );
                    assert!(
                        err <= tol && cos >= 0.99999,
                        "merge {} sp={sp} step={i} err={err} cos={cos}",
                        act.name()
                    );
                }
            }
        }
    });
}

#[test]
fn ds41_index_nvf4_parity() {
    let mk_g = |cap, topk, ctopk| {
        ds41_pipeline_graph(PipeCfg(2, cap, 16, 512, 32, 128, 16, 2, topk, ctopk))
    };
    let set_idx = |d: &mut Device, kvs: &[(&str, u32)]| {
        for &(k, v) in kvs {
            d.knobs.parse(&format!("fast_ds41_index:{k}={v}")).unwrap();
        }
    };
    let (g_lo, sz_lo) = (mk_g(384, 32, 8), [(Rows, 96), (Seqs, 2), (Context, 384)]);
    for (r11, tc, want) in [(2, 64, (12, 3)), (3, 64, (12, 3)), (3, 192, (12, 1))] {
        let mut d = gb10_dev(NVFP4_FORM);
        set_idx(&mut d, &[("mx8", 2), ("radix11", r11), ("tile_cols", tc)]);
        let p = lower(&g_lo, 0, &sz_lo, &d).unwrap();
        let st = find_step(&p, "fast_ds41_index");
        assert_eq!(st.kernel.source().entry(), "tessera_dsi_batch_nvf4");
        assert_eq!(
            st.kernel.launches(st)[0].shape,
            tessera_lower::Shape::grid(want, 256)
        );
    }
    // Large klen (2304), >1024-tie refine, ctopk=0/32, mixed slots.
    let sz = [(Rows, 256), (Seqs, 2), (Context, 4608)];
    let g_c = mk_g(4608, 64, 32);
    run_cuda_pipe(&g_c, &sz, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 29_248 {
            return;
        }
        let pins = Pins::default().kept(NVFP4_FORM).activations(BF16_FORM);
        let mut rng = Noise(0x41F4_3100);
        let z = [
            fill_bf16(vec![256, 16, 512], &mut rng, 0.2),
            fill_bf16(vec![256, 512], &mut rng, 0.2),
            fill_bf16(vec![512], &mut rng, 0.5),
            fill_bf16(vec![256, 32, 128], &mut rng, 0.3),
            fill_bf16(vec![256, 32], &mut rng, 0.4),
            fill_bf16(vec![16], &mut rng, 0.25),
        ];
        let mk_k = |rng: &mut Noise| {
            let mut v: Vec<f32> = (0..256 * 128).map(|_| rng.draw() * 0.3).collect();
            (0..256).for_each(|r| v[r * 128] = 1.0);
            x_pair_of(vec![256, 128], v, true).0
        };
        #[rustfmt::skip]
        let step_in = |iq, iw, ik, sl, pos| vec![z[0].clone(), z[1].clone(), z[1].clone(), z[2].clone(), iq, iw, ik, z[5].clone(), Tensor::u32(vec![256], sl), Tensor::u32(vec![256], pos)];
        let mut fills: Vec<Vec<Tensor>> = (0..18u32)
            .map(|c| (0u32, c * 256))
            .chain([(1, 0)])
            .map(|(sl, st)| {
                let (s, p) = (vec![sl; 256], (st..st + 256).collect());
                step_in(z[3].clone(), z[4].clone(), mk_k(&mut rng), s, p)
            })
            .collect();
        let mut q_raw: Vec<f32> = (0..256 * 4096).map(|_| rng.draw() * 0.3).collect();
        let mut w_raw: Vec<f32> = (0..256 * 32).map(|_| rng.draw() * 0.4).collect();
        // Row 6 forces all-zero ties and row 7 tight-bin ties.
        q_raw[6 * 4096..7 * 4096].fill(0.0);
        w_raw[6 * 32..7 * 32].fill(0.0);
        for h in 0..32 {
            q_raw[7 * 4096 + h * 128] = 1.1;
            (1..128).for_each(|d| q_raw[7 * 4096 + h * 128 + d] = rng.draw() * 0.08);
            w_raw[7 * 32 + h] = 1.0 / 32.0;
        }
        let (mut qs, mut qp) = (vec![1u32; 256], vec![0u32; 256]);
        for i in 0..16u32 {
            qs[i as usize] = if i < 8 { 0 } else { i & 1 };
            qp[i as usize] = if qs[i as usize] == 0 { 4600 } else { 240 } + (i & 7);
        }
        let qq = x_pair_of(vec![256, 32, 128], q_raw, true).0;
        let qw = x_pair_of(vec![256, 32], w_raw, true).0;
        fills.push(step_in(qq, qw, mk_k(&mut rng), qs, qp));
        for (ctopk, w) in [(32u32, 96usize), (0, 64)] {
            let g2 = if ctopk == 32 {
                g_c.clone()
            } else {
                mk_g(4608, 64, 0)
            };
            let eval = |kvs: &[(&str, u32)]| {
                let mut dev = base_dev.clone().pinned(pins.clone());
                set_idx(&mut dev, &[("scratch_mb", 4)]);
                set_idx(&mut dev, kvs);
                let mut exe = launch(lower(&g2, 0, &sz, &dev).unwrap());
                let (mut f0, mut last) = (Vec::new(), Vec::new());
                for (i, f) in fills.iter().enumerate() {
                    let vs: Vec<_> = f.iter().map(Tensor::view).collect();
                    last = exe.run(&vs).unwrap();
                    if i == 0 {
                        f0 = last[1].indices().unwrap()[..128 * w].to_vec();
                    }
                }
                (f0, last)
            };
            let (f1, r1) = eval(&[("mx8", 1), ("radix11", 0)]);
            let (f2, r2) = eval(&[("mx8", 2), ("radix11", 0)]);
            let i1 = &r1[1].indices().unwrap()[..16 * w];
            let i2 = &r2[1].indices().unwrap()[..16 * w];
            assert_eq!(f2, f1, "c={ctopk} klen<=topk");
            for r11 in [1u32, 2] {
                let g = &eval(&[("mx8", 1), ("radix11", r11)]).1[1];
                assert_eq!(&g.indices().unwrap()[..16 * w], i1, "c={ctopk} m1 r={r11}");
            }
            for (r11, tc) in [(1u32, 0u32), (2, 0), (2, 64), (3, 0), (3, 64)] {
                let mut kvs = vec![("mx8", 2), ("radix11", r11)];
                if tc > 0 {
                    kvs.push(("tile_cols", tc));
                }
                let (fg, go) = eval(&kvs);
                assert_eq!(fg, f1, "c={ctopk} r={r11} tc={tc} klen<=topk");
                let gi = &go[1].indices().unwrap()[..16 * w];
                assert_eq!(gi, i2, "c={ctopk} m2 r={r11} tc={tc}");
            }
            if ctopk == 32 {
                let (a, b) = (r2[0].floats().unwrap(), r1[0].floats().unwrap());
                let cos = cosine_f32(&a[..49_152], &b[..49_152]);
                let ov = idx_ov(&r1[1], &r2[1], 0, 64);
                let cov = idx_ov(&r1[1], &r2[1], 64, 32);
                assert!(cos >= 0.96 && ov >= 0.80 && cov >= 0.80, "{cos} {ov} {cov}");
            }
        }
    });
}

#[test]
#[rustfmt::skip]
fn ds41_index_l2tile_parity() {
    let mk_g = |cap: u64, topk: u32, ctopk: u32, bs: u32| {
        let ft = |d: Vec<DimExpr>| TensorType::new(d, DType::F32);
        let ut = |d: Vec<DimExpr>| TensorType::new(d, DType::U32);
        let mut g = Graph::new(vec![Dim::bounded(Seqs, 2), Dim::bounded(Rows, 2048), Dim::bounded(Context, cap)]);
        let mut ins = Vec::new();
        let iq = push_in(&mut g, &mut ins, ft(vec![Rows.into(), 32u64.into(), 128u64.into()]), Role::Tokens);
        let iw = push_in(&mut g, &mut ins, ft(vec![Rows.into(), 32u64.into()]), Role::Tokens);
        let ik = push_in(&mut g, &mut ins, ft(vec![Rows.into(), 128u64.into()]), Role::Tokens);
        let sk = push_in(&mut g, &mut ins, ut(vec![Rows.into()]), Role::Slots);
        let pk = push_in(&mut g, &mut ins, ut(vec![Rows.into()]), Role::FramePositions);
        let sq = push_in(&mut g, &mut ins, ut(vec![Rows.into()]), Role::Slots);
        let pq = push_in(&mut g, &mut ins, ut(vec![Rows.into()]), Role::FramePositions);
        let k0 = ft(vec![Seqs.into(), Context.into(), 128u64.into()]);
        g.kept = vec![k0.clone()];
        let kc = push_node(&mut g, Op::Append(0), vec![ik, sk, pk], k0);
        let si = Op::SparseIndex(SparseIndex { ratio: 1, topk, cand_topk: ctopk, has_cand: false, cand_off: 0, block_size: bs, ragged: true });
        let out = push_node(&mut g, si, vec![iq, iw, kc, sq, pq], ut(vec![Rows.into(), u64::from(topk + ctopk).into()]));
        g.entries.push(Entry { kind: EntryKind::Step, inputs: ins, outputs: vec![Output { role: Role::Candidates, node: out }] });
        g
    };
    let (cap, nr) = (20_000u64, 2000usize);
    let sz = [(Rows, nr as u64), (Seqs, 2), (Context, cap)];
    let g_c = mk_g(cap, 64, 128, 8);
    let (g_pr, sz_pr) = (mk_g(256, 8, 0, 1), [(Rows, 1), (Seqs, 1), (Context, 256)]);
    run_cuda_pipe(&g_pr, &sz_pr, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 29_248 { return; }
        let (mut rng, pins) = (Noise(0x711E_2026), Pins::default().kept(NVFP4_FORM).activations(BF16_FORM));
        let k_one = |rng: &mut Noise, sc: f32, dup: bool| {
            let pat: Vec<f32> = (0..128).map(|_| rng.draw() * sc).collect();
            let v: Vec<f32> = (0..nr * 128).map(|i| if dup && ((i >> 7) & 3) == 0 { pat[i & 127] } else { rng.draw() * sc }).collect();
            x_pair_of(vec![nr, 128], v, true).0
        };
        let (zfq, zfw) = (fill_bf16(vec![nr, 32, 128], &mut rng, 0.2), fill_bf16(vec![nr, 32], &mut rng, 0.2));
        let (sq_off, pz, sk_sink) = (Tensor::u32(vec![nr], vec![99; nr]), Tensor::u32(vec![nr], vec![0; nr]), Tensor::u32(vec![nr], vec![1; nr]));
        let mut steps: Vec<Vec<Tensor>> = (0..10u32).map(|c| {
            let pos = Tensor::u32(vec![nr], (c * nr as u32..(c + 1) * nr as u32).collect());
            vec![zfq.clone(), zfw.clone(), k_one(&mut rng, if c == 5 { 0.9 } else { 0.25 }, true), Tensor::u32(vec![nr], vec![0; nr]), pos, sq_off.clone(), pz.clone()]
        }).collect();
        steps.push(vec![zfq, zfw, k_one(&mut rng, 0.3, false), sk_sink.clone(), Tensor::u32(vec![nr], (0..nr as u32).collect()), sq_off, pz.clone()]);
        let (mut qr, mut wr) = ((0..nr * 4096).map(|_| rng.draw() * 0.3).collect::<Vec<_>>(), (0..nr * 32).map(|_| rng.draw() * 0.4).collect::<Vec<_>>());
        qr[0..4096].fill(0.0); wr[0..32].fill(0.0);
        let (mut qs, mut qp) = (vec![0u32; nr], vec![19_999u32; nr]);
        for (i, &p) in [19_999u32, 0, 31, 63, 64, 8191, 8192, 16_384, 19_998].iter().enumerate() { qp[i] = p; }
        for i in 16..24 { qs[i] = (i & 1) as u32; qp[i] = if qs[i] == 0 { 19_990 + i as u32 - 16 } else { 1500 + i as u32 }; }
        steps.push(vec![x_pair_of(vec![nr, 32, 128], qr, true).0, x_pair_of(vec![nr, 32], wr, true).0, k_one(&mut rng, 0.2, false), sk_sink, pz, Tensor::u32(vec![nr], qs), Tensor::u32(vec![nr], qp)]);
        for (ctopk, bs) in [(128u32, 8u32), (2048, 8), (0, 1)] {
            let g2 = if ctopk == 128 { g_c.clone() } else { mk_g(cap, 64, ctopk, bs) };
            for mx8 in [1u32, 2] {
                let eval = |st: u32| {
                    let mut d = base_dev.clone().pinned(pins.clone());
                    for kv in [format!("mx8={mx8}"), format!("stream_tile={st}"), "scratch_mb=16".into(), "l2_mb=16".into()] {
                        d.knobs.parse(&format!("fast_ds41_index:{kv}")).unwrap();
                    }
                    let mut exe = launch(lower(&g2, 0, &sz, &d).unwrap());
                    let mut last = Vec::new();
                    for s in &steps { last = exe.run(&s.iter().map(Tensor::view).collect::<Vec<_>>()).unwrap(); }
                    last.remove(0).indices().unwrap().to_vec()
                };
                let want = eval(0);
                for st in [8192u32, 16_384] { assert_eq!(eval(st), want, "l2tile ctopk={ctopk} mx8={mx8} st={st}"); }
            }
        }
    });
}
