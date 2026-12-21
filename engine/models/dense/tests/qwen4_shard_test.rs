//! TP sharding regressions for Qwen 3.8, DFlash and MTP.

use tessera_graph::DimName::{Context, Embedding, Hidden, Picks, Rows, Segments, Seqs, Vocab};
use tessera_graph::{
    DType, Dim, DimExpr, DimName, EntryKind, Graph, NodeId, Op, Outer, Parts, PathSeg, Placement,
    Port, Role, Select, Stage, TensorType, View,
};
use tessera_graph_passes::{MoeShard, Sharded, shard_mode};
use tessera_interp::{Tensor, run, run_parts, run_ranks};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Cluster, Device, Pins, Settings, T, Term, Tree, Wants, lower};
use tessera_models_core::{Stack, dflash_shard};
use tessera_models_dense::qwen4_exp::{self, Moe, Ple, RotatedMoe};
use tessera_models_dense::qwen35::Recurrent;
use tessera_models_dense::{decoder, dflash};
use tessera_models_moe::{mla, mtp};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::{Model, Norm};

/// Asserts no whole placements and the expected live `AllReduce` count.
fn assert_clean_shard(sh: &Sharded, want_ar: usize, label: &str) {
    assert!(
        sh.whole.is_empty(),
        "{label}: {:?}",
        &sh.whole[..sh.whole.len().min(5)]
    );
    let g = &sh.graph;
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        if !std::mem::replace(&mut live[id.0 as usize], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    let ar = g
        .nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count();
    assert_eq!(ar, want_ar, "{label}");
}

#[test]
fn qwen38_tp2_shard_clean() {
    let base = qwen4_exp::Config::qwen4_27b(1, 2048);
    let cfg = qwen4_exp::Config {
        stack: Stack::sized([248_320, 2560, 48, 16, 256, 512], 1, 2048),
        kv_heads: 2,
        hc_rank: 320,
        experts: 512,
        top_k: 10,
        shared_ffn: 512,
        linear: Recurrent {
            value_heads: 32,
            ..base.linear
        },
        layers: base.layers[..48].to_vec(),
        ple: Some(Ple {
            layers: vec![1],
            dim: 256,
            window: 4,
            dilation: 3,
            heads: 16,
            ngram_vocab_size_base: 20_000_000,
            seed: 1234,
        }),
        eos_token: 151_645,
        ..base
    };
    let g = qwen4_exp::stepper::<RotatedMoe>(&cfg);
    for (mode, want_split) in [(MoeShard::Ep, 1057usize), (MoeShard::Tp, 913)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        assert_clean_shard(&sh, 96, &format!("{mode:?}"));
        let split_w = sh
            .graph
            .weights
            .iter()
            .filter(|w| w.ty.placement != Placement::Replicated)
            .count();
        assert_eq!(split_w, want_split, "{mode:?}");
    }
    let dg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::Config::qwen4_27b(1, 2048));
    let dsh = shard_mode(&dg, &Parts::even(2), &|_, _, _, _| true, MoeShard::Ep).unwrap();
    assert!(dsh.whole.is_empty());
    let embed = dsh
        .graph
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "embed")
        .unwrap();
    assert_eq!(embed.ty.placement, Placement::Replicated);
}

#[test]
fn qwen4_35b_shard() {
    let cfg = qwen4_exp::Config::qwen4_35b_a3b(1, 2048);
    let place = |sh: &Sharded, path: &str| {
        sh.graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .unwrap()
            .ty
            .placement
    };
    let splits = |sh: &Sharded| {
        sh.graph
            .weights
            .iter()
            .filter(|w| w.ty.placement != Placement::Replicated)
            .count()
    };
    let plain = qwen4_exp::stepper::<Moe>(&cfg);
    let rot = qwen4_exp::stepper::<RotatedMoe>(&cfg);
    let p0 = Placement::split(0);
    for (kind, g, ep_n, tp_n) in [("plain", &plain, 643, 643), ("rot", &rot, 883, 763)] {
        for (mode, want_split, gu, dn) in [
            (MoeShard::Ep, ep_n, p0, p0),
            (MoeShard::Tp, tp_n, Placement::split(1), Placement::split(2)),
        ] {
            let sh = shard_mode(g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
            assert_clean_shard(&sh, 80, &format!("{kind}/{mode:?}"));
            assert_eq!(splits(&sh), want_split, "{kind}/{mode:?}");
            assert_eq!(place(&sh, "embed"), Placement::Replicated);
            assert_ne!(place(&sh, "head"), Placement::Replicated);
            assert_eq!(place(&sh, "layers.0.moe.gate"), gu);
            assert_eq!(place(&sh, "layers.0.moe.up"), gu);
            assert_eq!(place(&sh, "layers.0.moe.down"), dn);
            for s in ["gate", "up", "down"] {
                assert_ne!(
                    place(&sh, &format!("layers.0.moe.shared.{s}")),
                    Placement::Replicated
                );
            }
            assert!(
                sh.graph
                    .weights
                    .iter()
                    .any(|w| PathSeg::dotted(&w.path) == "layers.1.ple.key_proj")
            );
        }
    }
    // Four ranks leave 10 full-attention blocks whole.
    let grid_p = |axis| Placement::Group {
        axis,
        tp: 2,
        outer: Outer::Split,
        groups: 0,
    };
    for (kind, g, ep4_split, grid_split) in [
        ("plain", &plain, 623usize, 623usize),
        ("rot", &rot, 863, 863),
    ] {
        let ep = shard_mode(g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep).unwrap();
        assert_eq!((ep.whole.len(), splits(&ep)), (20, ep4_split), "{kind}/ep4");
        assert_eq!(place(&ep, "layers.0.moe.gate"), Placement::split(0));
        let grid = shard_mode(g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Grid(2)).unwrap();
        assert_eq!(
            (grid.whole.len(), splits(&grid)),
            (20, grid_split),
            "{kind}/grid4"
        );
        assert_eq!(place(&grid, "layers.0.moe.gate"), grid_p(1));
        assert_eq!(place(&grid, "layers.0.moe.down"), grid_p(2));
        if kind == "rot" {
            assert_eq!(place(&ep, "layers.0.moe.gate_su"), Placement::split(0));
            assert_eq!(place(&grid, "layers.0.moe.gate_sv"), grid_p(1));
        }
    }
}

#[test]
fn qwen4_35b_parity() {
    let mut cfg = qwen4_exp::Config::moe_tiny();
    cfg.stack.ffn = 512;
    cfg.ple = Some(Ple {
        layers: vec![1],
        dim: 32,
        window: 4,
        dilation: 3,
        heads: 16,
        ngram_vocab_size_base: 10_000_000,
        seed: 1234,
    });
    cfg.eos_token = 15;
    let g = qwen4_exp::program::<Moe>(&cfg);
    let mut noise = Noise(4035);
    let w = weights(&g, &mut noise);
    let feeds = [
        Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]),
        Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::f32(
            vec![1, 6, 32],
            (0..6 * 32).map(|_| noise.draw() * 0.1).collect(),
        ),
    ];
    let want = run(&g, &w, 0, &feeds).unwrap();
    let parts = Parts::even(2);
    for (mode, want_gate) in [
        (MoeShard::Ep, Placement::split(0)),
        (MoeShard::Tp, Placement::split(1)),
    ] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        assert!(sh.whole.is_empty(), "{mode:?}: {:?}", sh.whole);
        let gate = sh
            .graph
            .weights
            .iter()
            .find(|wt| PathSeg::dotted(&wt.path) == "layers.0.moe.gate")
            .unwrap();
        assert_eq!(gate.ty.placement, want_gate, "{mode:?}");
        let got = run_parts(&sh.graph, &w, 0, &feeds, &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "{mode:?} diff={diff:.3e}");
    }
}

#[test]
fn dflash_rotated_tp2_clean() {
    let target = dflash::TargetSpec {
        vocab: 248_320,
        hidden: 2560,
        layers: 48,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&target, 16, 0, 1, 2048);
    cfg.stack = Stack::sized([248_320, 2560, 5, 16, 128, 512], 1, 2048);
    cfg.kv_heads = 2;
    cfg.target_layers = vec![1, 12, 24, 36, 47];
    let g = dflash::stepper_rotated::<Norm>(&cfg);
    let sh =
        tessera_models_core::dflash_shard::shard(&g, &Parts::even(2), &|_, _, _, _| true).unwrap();
    assert_clean_shard(&sh, 10, "dflash");
    let has = |suf: &str| {
        sh.graph
            .weights
            .iter()
            .filter(|w| {
                let p = PathSeg::dotted(&w.path);
                (p.ends_with(suf) || p == suf) && w.ty.placement != Placement::Replicated
            })
            .count()
    };
    for s in [
        ".q.w", ".q.svh", ".k.w", ".k.svh", ".v.w", ".v.svh", ".o.w", ".o.suh",
    ] {
        assert_eq!(has(s), 5, "{s}");
    }
    assert_eq!((has("fc.w"), has("fc.svh")), (1, 1));
}

/// Checks exact f32 forms on integer-cast chains and bf16 elsewhere.
fn assert_exact_chain(tree: &Tree, expect_gather: bool) {
    let (mut cast_u32, mut cast_f32, mut exact_concat, mut exact_gather) = (0, 0, 0, 0);
    let (mut bf16_val_branch, mut bf16_matmuls) = (0, 0);
    for i in 0..tree.len() {
        let n = tree.node(T(i as u32));
        if matches!(n.term, Term::Op(Op::Matmul)) && n.form.name() == "bf16" {
            bf16_matmuls += 1;
        }
        if n.term != Term::Op(Op::Cast(DType::U32)) {
            continue;
        }
        cast_u32 += 1;
        let (mut stack, mut seen) = (vec![n.args[0]], vec![false; tree.len()]);
        while let Some(cur) = stack.pop() {
            if std::mem::replace(&mut seen[cur.0 as usize], true) {
                continue;
            }
            let cn = tree.node(cur);
            assert_eq!(cn.form.name(), "f32", "term {:?} rounded", cn.term);
            match &cn.term {
                Term::Op(Op::Cast(DType::F32)) => {
                    assert_eq!(tree.node(cn.args[0]).form.dtype(), DType::U32);
                    cast_f32 += 1;
                }
                Term::Op(Op::View(View::Concat)) => {
                    exact_concat += 1;
                    for &a in &cn.args {
                        if tree.node(a).form.name() == "bf16" {
                            bf16_val_branch += 1;
                        } else {
                            stack.push(a);
                        }
                    }
                }
                Term::Op(Op::View(_) | Op::Select(Select::Take | Select::Gather)) => {
                    stack.push(cn.args[0]);
                }
                Term::Stage(Stage::AllGather) => {
                    exact_gather += 1;
                    stack.push(cn.args[0]);
                }
                _ => {}
            }
        }
    }
    assert!(cast_u32 > 0 && cast_f32 > 0 && exact_concat > 0 && bf16_matmuls > 0);
    if expect_gather {
        assert!(exact_gather > 0 && bf16_val_branch > 0);
        let val_slice = (0..tree.len()).any(|i| {
            let n = tree.node(T(i as u32));
            matches!(
                &n.term,
                Term::Op(Op::View(View::Slice { axis: 1, .. }))
                    if n.form.name() == "bf16"
                        && tree.node(n.args[0]).term == Term::Stage(Stage::AllGather)
            )
        });
        assert!(val_slice, "gathered value slice must stay bf16");
    }
}

#[test]
fn bf16_store_forms() {
    let (pins, kept) = (
        Pins::default().activations(BF16_FORM),
        Device::default().kept,
    );
    let check_tree = |g: &tessera_graph::Graph,
                      sizes: &[(tessera_graph::DimName, u64)],
                      parts: &Parts,
                      rank: u32,
                      gather: bool| {
        let wants = Wants::role(g, 0, Role::Tokens);
        let tree = Tree::upto(g, 0, wants, sizes, &[], &pins, kept, parts, rank).unwrap();
        assert_exact_chain(&tree, gather);
    };

    // TP=2 shard_topk_from at Qwen 3.8 vocab size.
    let target = dflash::TargetSpec {
        vocab: 248_320,
        hidden: 64,
        layers: 4,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&target, 4, 0, 1, 32);
    cfg.target_layers = vec![1, 2];
    let parts = Parts::even(2);
    let sh = tessera_models_core::dflash_shard::shard(
        &dflash::stepper::<Norm>(&cfg),
        &parts,
        &|_, _, _, _| true,
    )
    .unwrap()
    .graph
    .wired(DType::F32);
    let sizes = [
        (Seqs, 1),
        (Rows, 4),
        (Context, 16),
        (Segments, 1),
        (Picks, 1),
    ];
    for rank in 0..2 {
        check_tree(&sh, &sizes, &parts, rank, true);
    }

    // TP=1 MarkovWeights::walk lowering and execution > 256.
    let mk_target = dflash::TargetSpec {
        vocab: 1024,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut mk_cfg = dflash::Config::toy(&mk_target, 4, 0, 1, 24);
    (mk_cfg.sliding_window, mk_cfg.sample_from_anchor) = (Some(16), true);
    mk_cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let mk_g = dflash::stepper::<Norm>(&mk_cfg);
    let mk_dims = [
        (Seqs, 1),
        (Rows, 2),
        (Context, 6),
        (Segments, 1),
        (Picks, 1),
    ];
    check_tree(&mk_g, &mk_dims, &Parts::even(1), 0, false);

    let mut mk_w = weights(&mk_g, &mut Noise(89));
    let head = mk_g
        .weights
        .iter()
        .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == "head"))
        .unwrap();
    let cols = mk_w[head].shape[1];
    let mut hdata = vec![0.0f32; mk_w[head].shape[0] * cols];
    hdata[777 * cols..778 * cols].fill(100.0);
    hdata[779 * cols..780 * cols].fill(-100.0);
    mk_w[head] = Tensor::f32(mk_w[head].shape.clone(), hdata);
    let tap_w = mk_g
        .dims
        .iter()
        .find(|d| d.name == Embedding)
        .unwrap()
        .size
        .max() as usize;
    let feeds = vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4, 3], [0, 63, 0].repeat(4)),
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ];
    let want = run(&mk_g, &mk_w, 0, &feeds).unwrap()[0]
        .indices()
        .unwrap()
        .to_vec();
    assert!(want.iter().all(|&id| id == 777 || id == 779));
    // Verify shortlist Markov lowers to walk and conf on sm_121.
    let sm121 = Device::default()
        .on(tessera_gpukit::platform::Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins.clone())
        .with_compute(tessera_lower::Compute::Bf16);
    let mut cu_cache = Cache::default();
    let check_cu = |g: &tessera_graph::Graph,
                    dims: &[(tessera_graph::DimName, u64)],
                    dev: &Device,
                    cc: &mut Cache| {
        let w = Wants::roles(g, 0, &[Role::Tokens, Role::Taps]);
        let (p, _) = cc.wanting(g, 0, w, dims, &[], dev).unwrap();
        let ns: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            ns.contains(&"cuda_dspark_shortlist_walk")
                && ns.contains(&"cuda_dspark_shortlist_conf")
                && !ns.contains(&"cuda_dspark_step_peaks")
        );
    };
    check_cu(&mk_g, &mk_dims, &sm121, &mut cu_cache);
    let wants = Wants::role(&mk_g, 0, Role::Tokens);
    for settings in runs() {
        let dev = Device::guess(&settings).pinned(pins.clone());
        let mut cache = Cache::default();
        let (plan, _) = cache.wanting(&mk_g, 0, wants, &mk_dims, &[], &dev).unwrap();
        let mut runner = open(plan.clone(), &settings).unwrap();
        for (i, t) in mk_w.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        assert_eq!(runner.run(&views).unwrap()[0].indices().unwrap(), want);
    }
}

#[test]
fn bf16_store_roundtrip() {
    let m = Model::new(vec![Dim::bounded(Rows, 4)]);
    let r = DimExpr::from(Rows);
    let p = |role, dt| Port {
        role,
        ty: TensorType::new(vec![r.clone(), 4u64.into()], dt),
    };
    let [vals, ids, pick] = m.entry(
        EntryKind::Forward,
        [
            p(Role::Logits, DType::F32),
            p(Role::Tokens, DType::U32),
            p(Role::Positions, DType::U32),
        ],
    );
    let v3 = vals
        .scale(1.0)
        .reshape(vec![r.clone(), 4u64.into(), 1u64.into()]);
    let i3 = ids
        .cast(DType::F32)
        .reshape(vec![r.clone(), 4u64.into(), 1u64.into()]);
    let both = v3.concat(&i3).permute(&[0, 2, 1]);
    let s_val = both
        .slice(1, 0u64, 1u64)
        .reshape(vec![r.clone(), 4u64.into()]);
    let s_idx = both.slice(1, 1u64, 1u64).reshape(vec![r, 4u64.into()]);
    let g = m.finish([
        (Role::Tokens, &s_idx.take(&pick).cast(DType::U32)),
        (Role::Logits, &s_val.take(&pick)),
    ]);

    let pins = Pins::default().activations(BF16_FORM);
    let tree = Tree::new(&g, 0, &[(Rows, 1)], &pins, Device::default().kept).unwrap();
    let bf16_slices = (0..tree.len())
        .filter(|&i| {
            let n = tree.node(T(i as u32));
            matches!(n.term, Term::Op(Op::View(View::Slice { .. }))) && n.form.name() == "bf16"
        })
        .count();
    assert_eq!(bf16_slices, 1, "value slice stays bf16");

    let want_ids = vec![257u32, 777, 131_073, 248_319];
    let in_vals = Tensor::f32(vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]);
    let in_ids = Tensor::u32(vec![1, 4], want_ids.clone());
    let in_pick = Tensor::u32(vec![1, 4], vec![0, 1, 2, 3]);
    for settings in runs() {
        let plan = lower(
            &g,
            0,
            &[(Rows, 1)],
            &Device::guess(&settings).pinned(pins.clone()),
        )
        .unwrap();
        let got = open(plan, &settings)
            .unwrap()
            .run(&[in_vals.view(), in_ids.view(), in_pick.view()])
            .unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_ids.iter().map(|&v| v as usize).collect::<Vec<_>>()
        );
    }
}

fn target_spec(vocab: u64, hidden: u64, layers: u64, tied: bool) -> dflash::TargetSpec {
    dflash::TargetSpec {
        vocab,
        hidden,
        layers,
        tied,
    }
}

/// One-slot toy DFlash drafter configs, one per variant.
fn dflash2_cfg(spec: &dflash::TargetSpec) -> dflash::Config {
    let mut cfg = dflash::Config::toy(spec, 4, 0, 1, 24);
    (cfg.sliding_window, cfg.conv) = (Some(16), Some(conv4()));
    cfg.selector = Some(dflash::SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    cfg
}

fn kfly_cfg(spec: &dflash::TargetSpec) -> dflash::Config {
    let mut cfg = dflash::Config::toy(spec, 4, 0, 1, 24);
    (cfg.stack.layers, cfg.causal, cfg.conv) = (2, true, Some(conv4()));
    cfg.bridge = Some(dflash::BridgeConfig {
        code_size: 16,
        rank: 8,
        top_k: 4,
        eps: 1e-6,
    });
    cfg
}

fn dspark_cfg(spec: &dflash::TargetSpec) -> dflash::Config {
    let mut cfg = dflash::Config::toy(spec, 4, 0, 1, 24);
    (cfg.sliding_window, cfg.sample_from_anchor) = (Some(16), true);
    cfg.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    cfg
}

fn conv4() -> dflash::ConvConfig {
    dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    }
}

/// An indexed MLA toy target with an MTP tap.
fn mla_cfg(vocab: u64) -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 24);
    cfg.stack.ffn = 512;
    cfg.index = Some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    cfg.stack.vocab = vocab;
    cfg
}

/// Zeros the weight matching `field` inside `w`.
fn zero_weight(g: &Graph, w: &mut [Tensor], field: &str) {
    let at = g
        .weights
        .iter()
        .position(|wt| matches!(wt.path.last(), Some(PathSeg::Field(f)) if f == field))
        .unwrap();
    w[at] = Tensor::f32(w[at].shape.clone(), vec![0.0; w[at].len()]);
}

/// Returns the maximum size of dimension `name` in `g`.
fn dim_max(g: &Graph, name: DimName) -> usize {
    g.dims.iter().find(|d| d.name == name).unwrap().size.max() as usize
}

/// Verifies sharded head argmax and tied-head tie-breaking match `g`.
fn check_sharded_head(
    g: &Graph,
    sharded: &Graph,
    w: &[Tensor],
    feeds: &[Tensor],
) -> (Vec<Tensor>, Vec<Tensor>) {
    let want = run(g, w, 0, feeds).unwrap();
    let got = run_ranks(sharded, w, 0, feeds, 2).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    let mut tied = w.to_vec();
    zero_weight(g, &mut tied, "head");
    let want_tie = run(g, &tied, 0, feeds).unwrap();
    let got_tie = run_ranks(sharded, &tied, 0, feeds, 2).unwrap();
    assert_eq!(
        got_tie[0].indices().unwrap(),
        want_tie[0].indices().unwrap()
    );
    (want, got)
}

/// Returns `all_gather` output lengths for a 2-rank sharded plan.
fn plan_gathers(g: &Graph, parts: &Parts, rows: u64, wants: Wants) -> Vec<usize> {
    let dev = Device::guess(&Settings::default())
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1])
        .uneven(parts.0.clone())
        .as_rank(0);
    let mut cache = Cache::default();
    let mut dims = vec![(Seqs, 1), (Rows, rows), (Context, rows), (Segments, 1)];
    if g.dims.iter().any(|d| d.name == Picks) {
        dims.push((Picks, 1));
    }
    let (plan, _) = cache
        .wanting(g, 0, wants, &dims, &[Context, Segments], &dev)
        .unwrap();
    plan.steps
        .iter()
        .filter(|s| s.kernel.name() == "all_gather")
        .map(|s| s.write.len)
        .collect()
}

/// Asserts `got` is near `want`, with tolerance scaled past 1.
fn assert_close(got: &Tensor, want: &Tensor, tol: f32) {
    for (a, b) in got.floats().unwrap().iter().zip(want.floats().unwrap()) {
        assert!((a - b).abs() < tol * b.abs().max(1.0), "{a} vs {b}");
    }
}

/// A rotated DFlash2 drafter config with 128-wide heads.
fn rotated_cfg() -> dflash::Config {
    let mut rot_cfg = dflash2_cfg(&target_spec(32, 256, 2, false));
    rot_cfg.stack.head_dim = 128;
    rot_cfg.stack.ffn = 256;
    rot_cfg.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 16,
    });
    rot_cfg
}

fn toy_feeds(g: &Graph, tap_w: usize) -> Vec<Tensor> {
    let attend = if g.entries[0].inputs[3].role == Role::Allowed {
        Tensor::u32(vec![4, 3], [0u32, 63, 0].repeat(4))
    } else {
        Tensor::u32(vec![4], vec![5; 4])
    };
    vec![
        Tensor::u32(vec![4], vec![2, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        attend,
        Tensor::f32(vec![2, tap_w], vec![0.1; 2 * tap_w]),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ]
}

fn verify_local_topk(g: &Graph, seed: u64, k: usize, selector: bool) {
    let parts = Parts::even(2);
    let sharded = dflash_shard::shard(g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::F32);
    let (vocab, tap_w) = (dim_max(g, Vocab), dim_max(g, Embedding));
    let w = weights(g, &mut Noise(seed));
    let feeds = toy_feeds(g, tap_w);
    let (want, got) = check_sharded_head(g, &sharded, &w, &feeds);
    assert_close(&got[1], &want[1], 1e-3);
    let wants = match selector {
        true => Wants::roles(&sharded, 0, &[Role::Candidates, Role::Taps]),
        false => Wants::role(&sharded, 0, Role::Tokens),
    };
    let gathers = plan_gathers(&sharded, &parts, 4, wants);
    assert!(
        gathers.contains(&(2 * 3 * 2 * k)),
        "missing top-k gather: {gathers:?}"
    );
    assert!(
        !gathers.contains(&(3 * vocab)),
        "full logits gather remained: {gathers:?}"
    );
    let logits_gathers = plan_gathers(&sharded, &parts, 4, Wants::role(&sharded, 0, Role::Logits));
    assert!(logits_gathers.contains(&(3 * vocab)));
}

#[test]
fn dflash_tp2_parity() {
    let mut t_cfg = decoder::Config::toy(1, 24);
    t_cfg.tied = false;
    t_cfg.stack.taps = vec![1, 2];
    let spec = target_spec(
        t_cfg.stack.vocab,
        t_cfg.stack.hidden,
        t_cfg.stack.layers,
        false,
    );

    let d1_g = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 24));
    verify_local_topk(&d1_g, 67, 1, false);

    let d2_g = dflash::stepper::<Norm>(&dflash2_cfg(&spec));
    verify_local_topk(&d2_g, 71, 4, true);

    let d4_g = dflash::stepper::<Norm>(&dspark_cfg(&spec));
    let parts = Parts::even(2);
    let d4_sharded = dflash_shard::shard(&d4_g, &parts, &|_, _, _, _| true)
        .unwrap()
        .graph
        .wired(DType::F32);
    let d4_vocab = dim_max(&d4_g, Vocab);
    let d4_tap_w = dim_max(&d4_g, Embedding);
    let d4_w = weights(&d4_g, &mut Noise(79));
    let d4_feeds = toy_feeds(&d4_g, d4_tap_w);
    let (d4_want, d4_got) = check_sharded_head(&d4_g, &d4_sharded, &d4_w, &d4_feeds);
    assert_close(&d4_got[1], &d4_want[1], 1e-3);
    let d4_gathers = plan_gathers(
        &d4_sharded,
        &parts,
        4,
        Wants::roles(&d4_sharded, 0, &[Role::Tokens, Role::Taps]),
    );
    assert_eq!(
        d4_gathers.iter().filter(|&&n| n == 4).count(),
        4,
        "missing per-step top-k gathers: {d4_gathers:?}"
    );
    assert!(
        !d4_gathers.contains(&(4 * d4_vocab))
            && d4_gathers.iter().filter(|&&n| n == d4_vocab).count() <= 1,
        "full logits gather remained: {d4_gathers:?}"
    );
    let d4_logits_gathers = plan_gathers(
        &d4_sharded,
        &parts,
        4,
        Wants::role(&d4_sharded, 0, Role::Logits),
    );
    assert!(
        d4_logits_gathers.iter().filter(|&&n| n == d4_vocab).count() >= 4,
        "missing logits gathers: {d4_logits_gathers:?}"
    );
    let w2 = d4_sharded
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "markov_head.markov_w2")
        .unwrap();
    assert!(w2.ty.placement != Placement::Replicated);

    let mut rot_cfg = rotated_cfg();
    for causal in [false, true] {
        rot_cfg.causal = causal;
        let rot_g = dflash::stepper_rotated::<Norm>(&rot_cfg);
        let sharded = dflash_shard::shard(&rot_g, &Parts::even(2), &|_, _, _, _| true)
            .unwrap()
            .graph;
        for name in [
            "fc.w",
            "fc.svh",
            "layers.0.o.w",
            "layers.0.o.suh",
            "layers.0.mlp.down.w",
            "layers.0.mlp.down.suh",
            "head",
        ] {
            let w = sharded
                .weights
                .iter()
                .find(|w| PathSeg::dotted(&w.path) == name)
                .unwrap_or_else(|| panic!("missing {name} (causal={causal})"));
            assert_ne!(
                w.ty.placement,
                Placement::Replicated,
                "{name} (causal={causal})"
            );
        }
        if !causal {
            verify_local_topk(&rot_g, 79, 4, true);
        } else {
            let mut br_cfg = rot_cfg.clone();
            br_cfg.selector = None;
            br_cfg.bridge = Some(dflash::BridgeConfig {
                code_size: 32,
                rank: 16,
                top_k: 4,
                eps: 1e-6,
            });
            let br_g = dflash::stepper_rotated::<Norm>(&br_cfg);
            verify_local_topk(&br_g, 81, 4, true);
        }
    }
}

#[test]
fn rotated_hadamard_guard() {
    let rot_g = dflash::stepper_rotated::<Norm>(&rotated_cfg());
    // TP=4 cuts 128-wide Hadamard blocks, leaving weights replicated.
    let sharded = dflash_shard::shard(&rot_g, &Parts::even(4), &|_, _, _, count| {
        count.is_multiple_of(16)
    })
    .unwrap()
    .graph
    .wired(DType::F32);
    for name in [
        "fc.w",
        "fc.svh",
        "layers.0.o.w",
        "layers.0.o.suh",
        "layers.0.mlp.gate.w",
        "layers.0.mlp.gate.svh",
        "layers.0.mlp.up.w",
        "layers.0.mlp.up.svh",
        "layers.0.mlp.down.w",
        "layers.0.mlp.down.suh",
    ] {
        let w = sharded
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(
            w.ty.placement,
            Placement::Replicated,
            "{name} cut Hadamard block"
        );
    }
    let tap_w = dim_max(&rot_g, Embedding);
    let w = weights(&rot_g, &mut Noise(83));
    let feeds = toy_feeds(&rot_g, tap_w);
    let want = run(&rot_g, &w, 0, &feeds).unwrap();
    let got = run_ranks(&sharded, &w, 0, &feeds, 4).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    assert_close(&got[1], &want[1], 1e-3);
}

#[test]
fn dflash_tp3_ragged() {
    let spec = target_spec(64, 32, 2, false);
    for mut cfg in [dflash2_cfg(&spec), kfly_cfg(&spec)] {
        cfg.stack.heads = 8;
        cfg.kv_heads = 4;
        cfg.stack.head_dim = 4;
        cfg.stack.ffn = 64;
        let g = dflash::stepper::<Norm>(&cfg);
        let sh = dflash_shard::shard(&g, &Parts::even(3), &|_, _, _, _| true).unwrap();
        assert!(sh.whole.is_empty(), "{:?}", sh.whole);
        let sharded = sh.graph.wired(DType::F32);
        let tap_w = dim_max(&g, Embedding);
        let w = weights(&g, &mut Noise(91));
        let feeds = toy_feeds(&g, tap_w);
        let want = run(&g, &w, 0, &feeds).unwrap();
        let got = run_ranks(&sharded, &w, 0, &feeds, 3).unwrap();
        assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
        for (a, b) in got[1]
            .floats()
            .unwrap()
            .iter()
            .zip(want[1].floats().unwrap())
        {
            assert!((a - b).abs() < 1e-4, "dflash tp3 {a} vs {b}");
        }
    }
}

#[test]
fn kfly_bridge_weights_replicated() {
    let spec = target_spec(64, 32, 2, false);
    let mut cfg = kfly_cfg(&spec);
    cfg.stack.heads = 8;
    cfg.kv_heads = 4;
    cfg.stack.head_dim = 4;
    cfg.stack.ffn = 64;
    let g = dflash::stepper::<Norm>(&cfg);
    let sh = dflash_shard::shard(&g, &Parts::even(2), &|_, _, _, _| true).unwrap();
    // 2*(o + down) + refine head-dot = 5 AllReduces.
    assert_clean_shard(&sh, 5, "kfly_tp2_bridge_replicated");
    for name in [
        "bridge.gate",
        "bridge.gate_bias",
        "bridge.pred_gate",
        "bridge.prev",
        "layers.0.bridge_write",
        "layers.1.bridge_write",
    ] {
        let w = sh
            .graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(w.ty.placement, Placement::Replicated, "{name}");
    }
    let sharded = sh.graph.wired(DType::F32);
    let feeds = toy_feeds(&g, dim_max(&g, Embedding));
    let w = weights(&g, &mut Noise(97));
    let want = run(&g, &w, 0, &feeds).unwrap();
    let got = run_ranks(&sharded, &w, 0, &feeds, 2).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    assert_close(&got[1], &want[1], 1e-4);
}

fn verify_local_argmax(g: &Graph, seed: u64, moe_tp: bool) {
    let parts = Parts::even(2);
    let sharded = mtp::shard(g, &parts, &|_, _, _, _| true, moe_tp)
        .unwrap()
        .graph
        .wired(DType::F32);
    let (vocab, hidden) = (dim_max(g, Vocab), dim_max(g, Hidden));
    let w = weights(g, &mut Noise(seed));
    for rows in [1usize, 3] {
        let feeds = vec![
            Tensor::u32(vec![rows], (0..rows as u32).map(|i| i + 1).collect()),
            Tensor::u32(vec![rows], (0..rows as u32).collect()),
            Tensor::u32(vec![rows], vec![0; rows]),
            Tensor::f32(vec![rows, hidden], vec![0.25; rows * hidden]),
            Tensor::f32(vec![rows, 1], vec![1.0; rows]),
        ];
        check_sharded_head(g, &sharded, &w, &feeds);
    }
    for rows in [1u64, 4] {
        let expect = vec![rows as usize * hidden, 2 * rows as usize * 2];
        for wants in [
            Wants::role(&sharded, 0, Role::Tokens),
            Wants::roles(&sharded, 0, &[Role::Tokens, Role::Taps]),
        ] {
            let gathers = plan_gathers(&sharded, &parts, rows, wants);
            assert_eq!(gathers, expect, "rows={rows}");
            assert!(!gathers.contains(&(rows as usize * vocab)), "rows={rows}");
        }
        let logits_gathers = plan_gathers(
            &sharded,
            &parts,
            rows,
            Wants::role(&sharded, 0, Role::Logits),
        );
        assert!(logits_gathers.contains(&(rows as usize * vocab)));
    }
}

#[test]
fn mtp_tp_local_argmax() {
    let t_cfg = mla_cfg(128);
    let m_graph = mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true));
    verify_local_argmax(&m_graph, 67, false);
    verify_local_argmax(&m_graph, 73, true);
}

#[test]
fn taps_only_skips_head() {
    let cfg = mla_cfg(600);
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true));
    let parts = Parts::even(2);
    let sh = mtp::shard(&mg, &parts, &|_, _, _, _| true, true)
        .unwrap()
        .graph;
    let sharded = sh.wired(DType::F32);
    let rows = 4u64;
    let g = plan_gathers(&sharded, &parts, rows, Wants::role(&sharded, 0, Role::Taps));
    assert!(!g.contains(&(2 * rows as usize * 2)) && !g.contains(&(rows as usize * 600)));
    let dev = Device::guess(&Settings::default());
    let dims = [(Seqs, 1), (Rows, rows), (Context, rows), (Segments, 1)];
    let mut cache = Cache::default();
    let mut count = |w| {
        let p = cache
            .wanting(&tg, 0, w, &dims, &[Context, Segments], &dev)
            .unwrap()
            .0;
        (
            p.steps.len(),
            p.steps.iter().any(|s| s.write.len == rows as usize * 600),
        )
    };
    let (ts, tv) = count(Wants::role(&tg, 0, Role::Taps));
    let (bs, bv) = count(Wants::roles(&tg, 0, &[Role::Tokens, Role::Taps]));
    assert!(ts < bs && bv && !tv);
}
