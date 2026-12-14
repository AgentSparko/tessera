//! Lowering and CUDA parity tests for DeepSeek-V4.1 CUDA rules.

use tessera_cuda_ds41 as _;
use tessera_hca as _;

use std::collections::BTreeSet;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{
    CacheComp, DType, Dim, DimExpr, DualAttend, Entry, EntryKind, Graph, Node, NodeId, Op, Output,
    PoolKv, Port, Role, SparseIndex, TensorType, View,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load, NVFP4_FORM, Pins};
use tessera_lower::{Device, Limits, lower};
use tessera_rule_cases::testing::cuda::find_step;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn cuda_sm121(kept: &'static dyn Load) -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "GB10".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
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

fn ds41_pipeline_graph(c: PipeCfg) -> Graph {
    let PipeCfg {
        seqs,
        cap,
        heads,
        dim,
        ih,
        id,
        window,
        ratio,
        topk,
        ctopk,
    } = c;
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, 4096),
        Dim::bounded(Context, cap),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, dim),
    ]);
    let r = u64::from(ratio);
    let mut ins = Vec::new();
    let q = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
        Role::Tokens,
    );
    let kv = push_in(
        &mut g,
        &mut ins,
        TensorType::new(vec![Rows.into(), DimExpr::Const(dim)], DType::F32),
        Role::Tokens,
    );
    let gate = push_in(
        &mut g,
        &mut ins,
        TensorType::new(vec![Rows.into(), DimExpr::Const(dim)], DType::F32),
        Role::Tokens,
    );
    let norm = push_in(
        &mut g,
        &mut ins,
        TensorType::new([HeadDim], DType::F32),
        Role::Tokens,
    );
    let idx_q = push_in(
        &mut g,
        &mut ins,
        TensorType::new(
            vec![Rows.into(), DimExpr::Const(ih), DimExpr::Const(id)],
            DType::F32,
        ),
        Role::Tokens,
    );
    let idx_w = push_in(
        &mut g,
        &mut ins,
        TensorType::new(vec![Rows.into(), DimExpr::Const(ih)], DType::F32),
        Role::Tokens,
    );
    let idx_k = push_in(
        &mut g,
        &mut ins,
        TensorType::new(vec![Rows.into(), DimExpr::Const(id)], DType::F32),
        Role::Tokens,
    );
    let sinks = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Heads], DType::F32),
        Role::Tokens,
    );
    let slots = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::Slots,
    );
    let pos = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::FramePositions,
    );

    // Kept slots: SWA, pool state, comp KV, comp idx_k.
    g.kept = vec![
        TensorType::new(
            vec![
                Seqs.into(),
                Context.into(),
                DimExpr::Const(1),
                DimExpr::Const(dim),
            ],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), DimExpr::Const(r), DimExpr::Const(2 * dim)],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), Context.into(), DimExpr::Const(dim / r)],
            DType::F32,
        ),
        TensorType::new(
            vec![Seqs.into(), Context.into(), DimExpr::Const(id / r)],
            DType::F32,
        ),
    ];

    let kv_4d = push_op(
        &mut g,
        Op::View(View::Reshape(
            vec![Rows.into(), DimExpr::Const(1), DimExpr::Const(dim)].into(),
        )),
        vec![kv],
        TensorType::new(
            vec![Rows.into(), DimExpr::Const(1), DimExpr::Const(dim)],
            DType::F32,
        ),
    );
    let k0 = g.kept[0].clone();
    let k2 = g.kept[2].clone();
    let k3 = g.kept[3].clone();
    let swa = push_op(&mut g, Op::Append(0), vec![kv_4d, slots, pos], k0);
    let pooled = push_op(
        &mut g,
        Op::PoolKv(PoolKv {
            ratio,
            eps: 1e-6,
            state: Some(1),
        }),
        vec![kv, gate, norm, slots, pos],
        TensorType::new(vec![Rows.into(), DimExpr::Const(dim)], DType::F32),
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
    let idx = push_op(
        &mut g,
        Op::SparseIndex(SparseIndex {
            ratio,
            topk,
            cand_topk: ctopk,
            has_cand: false,
            cand_off: 0,
            block_size: 8,
            ragged: true,
        }),
        vec![idx_q, idx_w, ck, slots, pos],
        TensorType::new(
            vec![Rows.into(), DimExpr::Const(u64::from(topk + ctopk))],
            DType::U32,
        ),
    );
    let out = push_op(
        &mut g,
        Op::DualAttend(DualAttend {
            scale: 1.0 / (dim as f32).sqrt(),
            window,
            ratio,
            topk,
            ragged: true,
        }),
        vec![q, swa, comp, idx, sinks, slots, pos],
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
    );
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![
            Output {
                role: Role::Logits,
                node: out,
            },
            Output {
                role: Role::Candidates,
                node: idx,
            },
        ],
    });
    g
}

fn fill_bf16(shape: Vec<usize>, rng: &mut Noise, scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let raw = (0..n).map(|_| rng.draw() * scale).collect();
    x_pair_of(shape, raw, true).0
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
        }
    }
}

#[test]
fn ds41_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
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
        ctopk: 8,
    });
    let sizes = |rows: usize| [(Rows, rows as u64), (Seqs, seqs), (Context, ctx)];
    let probe = lower(&g, 0, &sizes(1), &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if platform.fp16_tile().is_none() {
        return;
    }
    for (kept, max_err, min_cos, min_overlap) in [
        (BF16_FORM, 2e-2f32, 0.9999f32, 0.95f64),
        (FP8_FORM, 8e-2f32, 0.998f32, 0.85f64),
        (NVFP4_FORM, 3e-1f32, 0.985f32, 0.70f64),
    ] {
        let mut pins = Pins::default().kept(kept);
        pins.activations = BF16_FORM;
        let dev = Device::guess(&settings).on(platform.clone()).pinned(pins);
        let mut rng = Noise(4101);
        let norm = fill_bf16(vec![dim as usize], &mut rng, 0.5);
        let sinks = fill_bf16(vec![heads as usize], &mut rng, 0.25);
        let mut mk = |slots: Vec<u32>, pos: Vec<u32>| {
            let r = slots.len();
            vec![
                fill_bf16(vec![r, heads as usize, dim as usize], &mut rng, 0.25),
                fill_bf16(vec![r, dim as usize], &mut rng, 0.25),
                fill_bf16(vec![r, dim as usize], &mut rng, 0.25),
                norm.clone(),
                fill_bf16(vec![r, ih as usize, id as usize], &mut rng, 0.3),
                fill_bf16(vec![r, ih as usize], &mut rng, 0.4),
                fill_bf16(vec![r, id as usize], &mut rng, 0.3),
                sinks.clone(),
                Tensor::u32(vec![r], slots),
                Tensor::u32(vec![r], pos),
            ]
        };
        // Case 1: 48-row prefill on TC + 4-row mx8 indexer path.
        {
            let plan = lower(&g, 0, &sizes(48), &dev).unwrap();
            find_step(&plan, "fast_ds41_dual_attend");
            let mut run = open(plan, &settings).unwrap();
            let mut store = Store::default();
            let inputs = mk(vec![0; 48], (0u32..48).collect());
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = run.run(&views).unwrap();
            let (wf, gf) = (want[0].floats().unwrap(), got[0].floats().unwrap());
            let err = wf
                .iter()
                .zip(gf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let cos = cosine_f32(gf, wf);
            assert!(
                err <= max_err && cos >= min_cos,
                "{} tc48 err={err} > {max_err} or cos={cos} < {min_cos}",
                kept.name()
            );
            let wi = want[1].indices().unwrap();
            let gi = got[1].indices().unwrap();
            let row_last = 47 * 24;
            let ws: BTreeSet<usize> = wi[row_last..row_last + 16].iter().copied().collect();
            let gs: BTreeSet<usize> = gi[row_last..row_last + 16].iter().copied().collect();
            let ov = ws.intersection(&gs).count() as f64 / ws.len().max(1) as f64;
            assert!(
                ov >= min_overlap,
                "{} tc48 overlap={ov} < {min_overlap}",
                kept.name()
            );
        }
        // Case 2: 20-step decode on split-K path.
        {
            let plan = lower(&g, 0, &sizes(1), &dev).unwrap();
            find_step(&plan, "fast_ds41_dual_attend");
            let mut run = open(plan, &settings).unwrap();
            let mut store = Store::default();
            for step_i in 0..20u32 {
                let inputs = mk(vec![0], vec![step_i]);
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = run.run(&views).unwrap();
                let (wf, gf) = (want[0].floats().unwrap(), got[0].floats().unwrap());
                let err = wf
                    .iter()
                    .zip(gf.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cos = cosine_f32(gf, wf);
                assert!(
                    err <= max_err && cos >= min_cos,
                    "{} dec step={step_i} err={err} > {max_err} or cos={cos} < {min_cos}",
                    kept.name()
                );
            }
        }
    }
}
