use super::{Config, Moe, engram_specs, program, rope_tables, stepper};
use tessera_graph::{DimName, Parts, PathSeg, Placement, verify};
use tessera_graph_passes::shard;
use tessera_interp::{Store, Tensor, run, run_kept, run_parts};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn engram_specs_match_release() {
    let cfg = Config::ds41_flash(1, 64);
    let specs = engram_specs(cfg.engram.as_ref().unwrap()).unwrap();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[0].multipliers,
        vec![
            76632096046245,
            4839876093313,
            35959672319349,
            73987337458391
        ]
    );
    assert_eq!(
        specs[1].multipliers,
        vec![
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591
        ]
    );
    assert_eq!(
        (specs[0].vocab_sizes[0], specs[0].vocab_sizes[23]),
        (16000057, 16000463)
    );
    assert_eq!(
        (specs[1].vocab_sizes[0], specs[1].vocab_sizes[23]),
        (16000477, 16000889)
    );
    assert_eq!(
        (specs[0].total_rows, specs[1].total_rows),
        (384_006_168, 384_016_682)
    );
}

fn fill_weights(g: &tessera_graph::Graph, cfg: &Config) -> Vec<Tensor> {
    let [[pc, ps], [yc, ys], [rc, rs]] = rope_tables(cfg);
    let mut ws = weights(g, &mut Noise(7));
    for (w, t) in g.weights.iter().zip(&mut ws) {
        let nm = PathSeg::dotted(&w.path);
        let sh = t.shape.clone();
        let ov = match nm.as_str() {
            "plain_cos" => Some(pc.clone()),
            "plain_sin" => Some(ps.clone()),
            "yarn_cos" => Some(yc.clone()),
            "yarn_sin" => Some(ys.clone()),
            "yarn_cos_r2" => Some(rc.clone()),
            "yarn_sin_r2" => Some(rs.clone()),
            _ if nm.ends_with(".scale") => Some(vec![0.1f32; t.len()]),
            _ => None,
        };
        if let Some(d) = ov {
            *t = Tensor::f32(sh, d);
        }
    }
    ws
}

#[test]
fn trace_and_shard() {
    let cfg = Config::ds41_small();
    let fwd = program::<Moe>(&cfg);
    verify(&fwd).unwrap();
    let stp = stepper::<Moe>(&cfg);
    verify(&stp).unwrap();
    let parts = Parts::even(4);
    let sh = shard(&fwd, &parts).unwrap();
    verify(&sh.graph).unwrap();
    let sh_stp = shard(&stp, &parts).unwrap();
    verify(&sh_stp.graph).unwrap();
    let split_n = sh_stp
        .graph
        .weights
        .iter()
        .filter(|w| !matches!(w.ty.placement, Placement::Replicated))
        .count();
    assert!(split_n > 20, "expected TP=4 sharded weights, got {split_n}");
    let fl = stepper::<Moe>(&Config::ds41_flash(16, 1_048_576));
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let sh_fl = tessera_graph_passes::shard_with(
        &fl,
        &parts,
        &any,
        tessera_graph_passes::MoeShard::Tp,
        200_000_000,
    )
    .unwrap()
    .graph
    .wired(tessera_graph::DType::Fp8);
    let ow = tessera_graph_passes::own_rows(&sh_fl).unwrap();
    assert!(ow.nodes.iter().any(|n| matches!(&n.op, tessera_graph::Op::Row(r) if r.0.contains(&tessera_graph::Stage::ReduceScatter))));
    let owa = tessera_graph_passes::own_rows_attn(&sh_fl).unwrap();
    let rs = |g: &tessera_graph::Graph| {
        g.nodes.iter().filter(|n| matches!(&n.op, tessera_graph::Op::Row(r) if r.0.contains(&tessera_graph::Stage::ReduceScatter))).count()
    };
    assert_eq!(rs(&owa) + 40, rs(&ow));

    // Forward vs TP=4 sharded forward vs chunked+decode step parity.
    let ws = fill_weights(&fwd, &cfg);
    let (seqs, ctx, vocab) = (1usize, 7usize, cfg.stack.vocab as usize);
    let toks: Vec<u32> = vec![3, 11, 27, 5, 42, 19, 8];
    let pos: Vec<u32> = (0..ctx as u32).collect();
    let fwd_in = [
        Tensor::u32(vec![seqs, ctx], toks.clone()),
        Tensor::u32(vec![seqs, ctx], pos),
    ];
    let want = run(&fwd, &ws, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let got4 = run_parts(&sh.graph, &ws, 0, &fwd_in, &parts).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&got4, &want) < 1e-4);
    let owa_stp = tessera_graph_passes::own_rows_attn(&sh_stp.graph).unwrap();
    let ins4 = [
        Tensor::u32(vec![4], toks[..4].to_vec()),
        Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        Tensor::u32(vec![4], vec![0; 4]),
    ];
    let got_owa = run_parts(&owa_stp, &ws, 0, &ins4, &parts).unwrap();
    assert!(max_abs_diff(got_owa[1].floats().unwrap(), &want[..4 * vocab]) < 1e-4);

    let mut st1 = Store::default();
    let mut cur = 0usize;
    for len in [4usize, 1, 1, 1] {
        let ins = [
            Tensor::u32(vec![len], toks[cur..cur + len].to_vec()),
            Tensor::u32(vec![len], (cur as u32..(cur + len) as u32).collect()),
            Tensor::u32(vec![len], vec![0u32; len]),
        ];
        let g1 = run_kept(&stp, &ws, &mut st1, 0, &ins).unwrap()[1]
            .floats()
            .unwrap()
            .to_vec();
        assert!(max_abs_diff(&g1, &want[cur * vocab..(cur + len) * vocab]) < 1e-4);
        cur += len;
    }

    // Compiled CPU and GPU parity across DS4.1 step graph.
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
        let mut sr: Option<Box<dyn Run>> = None;
        let mut cur = 0usize;
        for len in [4usize, 1, 1, 1] {
            let sizes = [
                (DimName::Seqs, seqs as u64),
                (DimName::Context, ctx as u64),
                (DimName::Rows, len as u64),
            ];
            let sp = lower(&stp, 0, &sizes, &dev).unwrap();
            let r = match sr.as_mut() {
                Some(prev) => {
                    prev.replan(&sp).unwrap();
                    prev
                }
                None => {
                    let mut run = open(sp, &s).unwrap();
                    for (i, t) in ws.iter().enumerate() {
                        run.load(i as u32, t.view()).unwrap();
                    }
                    sr.insert(run)
                }
            };
            let ins = [
                Tensor::u32(vec![len], toks[cur..cur + len].to_vec()),
                Tensor::u32(vec![len], (cur as u32..(cur + len) as u32).collect()),
                Tensor::u32(vec![len], vec![0u32; len]),
            ];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let out = r.run(&views).unwrap()[1].floats().unwrap().to_vec();
            let e = max_abs_diff(&out, &want[cur * vocab..(cur + len) * vocab]);
            assert!(
                e < 1e-3,
                "compiled {:?} cur={cur} len={len} err={e}",
                s.backend.name()
            );
            cur += len;
        }
    }
}

fn engram_cfg(multimodal: bool) -> Config {
    let mut cfg = Config::ds41_small();
    cfg.engram = Some(super::EngramCfg {
        layers: vec![1, 3],
        num_embeddings: vec![256, 256],
        max_ngram: 4,
        vocab_size: 16,
        heads: 2,
        head_dim: 8,
        pad_token: 2,
        compressed_vocab: 64,
    });
    cfg.multimodal = multimodal;
    cfg
}

fn check_mm_step(stp: &tessera_graph::Graph, ws: &[Tensor], ins: &[Tensor; 6], want: &[f32]) {
    let ctx = ins[0].shape[0] as u64;
    let sizes = [
        (DimName::Seqs, 1),
        (DimName::Context, ctx),
        (DimName::Rows, ctx),
    ];
    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
        let mut r = open(lower(stp, 0, &sizes, &dev).unwrap(), &s).unwrap();
        for (i, t) in ws.iter().enumerate() {
            r.load(i as u32, t.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let out = r.run(&views).unwrap()[1].floats().unwrap().to_vec();
        let err = max_abs_diff(&out, want);
        assert!(err < 1e-3, "mm {:?} err={err}", s.backend.name());
    }
}

#[test]
fn engram_and_multimodal() {
    let parts = Parts::even(4);
    let cfg = engram_cfg(false);
    let (fwd, stp) = (program::<Moe>(&cfg), stepper::<Moe>(&cfg));
    verify(&fwd).unwrap();
    verify(&stp).unwrap();
    let sh = shard(&fwd, &parts).unwrap();
    verify(&sh.graph).unwrap();
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let raw_stp = tessera_graph_passes::shard_with(
        &stp,
        &parts,
        &any,
        tessera_graph_passes::MoeShard::Tp,
        200_000_000,
    )
    .unwrap()
    .graph;
    let ow_stp =
        tessera_graph_passes::own_rows(&raw_stp.clone().wired(tessera_graph::DType::F32)).unwrap();
    assert!(ow_stp.nodes.iter().any(|n| matches!(
        &n.op,
        tessera_graph::Op::Row(r) if r.0.as_slice() == [tessera_graph::Stage::OwnRows]
    )));
    assert!(ow_stp.nodes.iter().any(|n| {
        matches!(n.op, tessera_graph::Op::SparseIndex(_))
            && n.ty.placement == tessera_graph::Placement::Owned { axis: 0 }
    }));
    let ow_fp8 = tessera_graph_passes::own_rows(&raw_stp.wired(tessera_graph::DType::Fp8)).unwrap();
    assert!(ow_fp8.nodes.iter().all(|n| {
        n.ty.dtype != tessera_graph::DType::U32
            || !matches!(&n.op, tessera_graph::Op::Row(r) if r.0 == [tessera_graph::Stage::GatherRows])
            || n.numerics.and_then(|num| num.wire) == Some(tessera_graph::DType::F32)
    }));

    let ws = fill_weights(&fwd, &cfg);
    let (ctx, hid, vocab) = (5usize, cfg.stack.hidden as usize, cfg.stack.vocab as usize);
    let eng = cfg.engram.as_ref().unwrap();
    let pdim = (eng.layer_dim() * eng.layers.len() as u64) as usize;
    let (toks, pos) = (
        vec![3u32, 11, 27, 5, 42],
        (0..ctx as u32).collect::<Vec<_>>(),
    );
    let ple: Vec<f32> = (0..ctx * pdim)
        .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let fwd_in = [
        Tensor::u32(vec![1, ctx], toks.clone()),
        Tensor::u32(vec![1, ctx], pos.clone()),
        Tensor::f32(vec![1, ctx, pdim], ple.clone()),
    ];
    let want = run(&fwd, &ws, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let g4 = run_parts(&sh.graph, &ws, 0, &fwd_in, &parts).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&g4, &want) < 1e-4);
    let ow_in = [
        Tensor::u32(vec![4], toks[..4].to_vec()),
        Tensor::u32(vec![4], pos[..4].to_vec()),
        Tensor::u32(vec![4], vec![0u32; 4]),
        Tensor::f32(vec![4, pdim], ple[..4 * pdim].to_vec()),
    ];
    let ow4 = run_parts(&ow_stp, &ws, 0, &ow_in, &parts).unwrap()[1]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&ow4, &want[..4 * vocab]) < 1e-4);
    let (mut st, mut cur) = (Store::default(), 0usize);
    for len in [3usize, 1, 1] {
        let ins = [
            Tensor::u32(vec![len], toks[cur..cur + len].to_vec()),
            Tensor::u32(vec![len], (cur as u32..(cur + len) as u32).collect()),
            Tensor::u32(vec![len], vec![0u32; len]),
            Tensor::f32(
                vec![len, pdim],
                ple[cur * pdim..(cur + len) * pdim].to_vec(),
            ),
        ];
        let g = run_kept(&stp, &ws, &mut st, 0, &ins).unwrap()[1]
            .floats()
            .unwrap()
            .to_vec();
        assert!(max_abs_diff(&g, &want[cur * vocab..(cur + len) * vocab]) < 1e-4);
        cur += len;
    }

    // Multimodal splice, router bias_vl, and Engram dead-row masking.
    let mcfg = engram_cfg(true);
    let (mfwd, mstp) = (program::<Moe>(&mcfg), stepper::<Moe>(&mcfg));
    verify(&mfwd).unwrap();
    verify(&mstp).unwrap();
    let msh = shard(&mfwd, &parts).unwrap();
    verify(&msh.graph).unwrap();
    verify(&shard(&mstp, &parts).unwrap().graph).unwrap();
    let mut mws = fill_weights(&mfwd, &mcfg);
    let mask = vec![1.0f32, 0.0, 0.0, 1.0, 1.0];
    let mut vis = vec![0.0f32; ctx * hid];
    for r in [1usize, 2] {
        for c in 0..hid {
            vis[r * hid + c] = (((r * 17 + c) % 19) as f32 - 9.0) * 0.05;
        }
    }
    let mk = |p: Vec<f32>| {
        [
            Tensor::u32(vec![1, ctx], toks.clone()),
            Tensor::u32(vec![1, ctx], pos.clone()),
            Tensor::f32(vec![1, ctx, pdim], p),
            Tensor::f32(vec![1, ctx, hid], vis.clone()),
            Tensor::f32(vec![1, ctx, 1], mask.clone()),
        ]
    };
    let mw = run(&mfwd, &mws, 0, &mk(ple.clone())).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let mg4 = run_parts(&msh.graph, &mws, 0, &mk(ple.clone()), &parts).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&mg4, &mw) < 1e-4);

    let mut ple_alt = ple.clone();
    ple_alt[pdim..3 * pdim].fill(99.0);
    assert_eq!(
        run(&mfwd, &mws, 0, &mk(ple_alt)).unwrap()[0]
            .floats()
            .unwrap(),
        mw.as_slice()
    );

    for (i, w) in mfwd.weights.iter().enumerate() {
        if PathSeg::dotted(&w.path).ends_with(".router_bias_vl") {
            let v: Vec<f32> = (0..mcfg.experts).map(|e| e as f32 * 5.0).collect();
            mws[i] = Tensor::f32(vec![mcfg.experts as usize], v);
        }
    }
    let mvl = run(&mfwd, &mws, 0, &mk(ple.clone())).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert_eq!(&mvl[..vocab], &mw[..vocab]);
    assert_ne!(&mvl[vocab..2 * vocab], &mw[vocab..2 * vocab]);
    let stp_in = [
        Tensor::u32(vec![ctx], toks),
        Tensor::u32(vec![ctx], pos),
        Tensor::u32(vec![ctx], vec![0u32; ctx]),
        Tensor::f32(vec![ctx, pdim], ple),
        Tensor::f32(vec![ctx, hid], vis),
        Tensor::f32(vec![ctx, 1], mask),
    ];
    check_mm_step(&mstp, &mws, &stp_in, &mvl);
}

#[test]
fn wo_a_matmul_weights() {
    let stp = stepper::<Moe>(&Config::ds41_small());
    let sh = tessera_graph_passes::shard(&stp, &tessera_graph::Parts::even(2))
        .unwrap()
        .graph;
    for gr in [&stp, &sh] {
        let mw = gr.matmul_weights();
        let wo: Vec<bool> = gr
            .weights
            .iter()
            .zip(&mw)
            .filter(|(w, _)| PathSeg::dotted(&w.path).ends_with(".wo_a"))
            .map(|(_, &m)| m)
            .collect();
        assert!(!wo.is_empty() && wo.iter().all(|&m| m));
    }
}
