use super::{Config, Moe, engram_specs, program, rope_tables, stepper};
use tessera_graph::{DimName, Parts, Placement, shard, verify};
use tessera_interp::{Store, Tensor, run, run_kept, run_parts};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;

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
    let dim_val = |d: DimName| {
        cfg.dims()
            .into_iter()
            .find(|x| x.name == d)
            .unwrap()
            .size
            .max() as usize
    };
    let eval = |e: &tessera_graph::DimExpr| -> usize {
        e.value(&cfg.dims(), &|n| Some(dim_val(n) as u64)).unwrap() as usize
    };
    g.weights
        .iter()
        .enumerate()
        .map(|(wi, w)| {
            let sh: Vec<usize> = w.ty.shape.0.iter().map(eval).collect();
            let n: usize = sh.iter().product();
            let name = tessera_graph::PathSeg::dotted(&w.path);
            let data = match name.as_str() {
                "plain_cos" => pc.clone(),
                "plain_sin" => ps.clone(),
                "yarn_cos" => yc.clone(),
                "yarn_sin" => ys.clone(),
                "yarn_cos_r2" => rc.clone(),
                "yarn_sin_r2" => rs.clone(),
                _ if name.ends_with("_norm") || name.ends_with(".norm") || name == "norm" => {
                    vec![1.0f32; n]
                }
                _ if name.ends_with(".scale") => vec![0.1f32; n],
                _ => (0..n)
                    .map(|i| {
                        let mut x = (i as u32).wrapping_mul(0x9e37_79b9)
                            ^ (wi as u32).wrapping_mul(0x85eb_ca6b)
                            ^ 0xc2b2_ae35;
                        x ^= x >> 16;
                        x = x.wrapping_mul(0x7feb_352d);
                        x ^= x >> 15;
                        ((x & 0xffff) as f32 / 32768.0 - 1.0) * 0.25
                    })
                    .collect(),
            };
            Tensor::f32(sh, data)
        })
        .collect()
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
    let e4 = got4
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(e4 < 1e-4, "tp4 forward err={e4}");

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
        let exp = &want[cur * vocab..(cur + len) * vocab];
        let e1 = g1
            .iter()
            .zip(exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(e1 < 1e-4, "step cur={cur} len={len} err={e1}");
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
            let exp = &want[cur * vocab..(cur + len) * vocab];
            let e = out
                .iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                e < 1e-3,
                "compiled {:?} cur={cur} len={len} err={e}",
                s.backend.name()
            );
            cur += len;
        }
    }
}

#[test]
fn engram_step_tp4() {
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
    let fwd = program::<Moe>(&cfg);
    verify(&fwd).unwrap();
    let stp = stepper::<Moe>(&cfg);
    verify(&stp).unwrap();
    let parts = Parts::even(4);
    let sh = shard(&fwd, &parts).unwrap();
    verify(&sh.graph).unwrap();
    let sh_stp = shard(&stp, &parts).unwrap();
    verify(&sh_stp.graph).unwrap();

    let ws = fill_weights(&fwd, &cfg);
    let (seqs, ctx, vocab) = (1usize, 5usize, cfg.stack.vocab as usize);
    let eng = cfg.engram.as_ref().unwrap();
    let ple_dim = (eng.layer_dim() * eng.layers.len() as u64) as usize;
    let toks = vec![3u32, 11, 27, 5, 42];
    let pos: Vec<u32> = (0..ctx as u32).collect();
    let ple: Vec<f32> = (0..ctx * ple_dim)
        .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let fwd_in = [
        Tensor::u32(vec![seqs, ctx], toks.clone()),
        Tensor::u32(vec![seqs, ctx], pos),
        Tensor::f32(vec![seqs, ctx, ple_dim], ple.clone()),
    ];
    let want = run(&fwd, &ws, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let got4 = run_parts(&sh.graph, &ws, 0, &fwd_in, &parts).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let e4 = got4
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(e4 < 1e-4, "engram tp4 err={e4}");

    let mut st = Store::default();
    let mut cur = 0usize;
    for len in [3usize, 1, 1] {
        let ins = [
            Tensor::u32(vec![len], toks[cur..cur + len].to_vec()),
            Tensor::u32(vec![len], (cur as u32..(cur + len) as u32).collect()),
            Tensor::u32(vec![len], vec![0u32; len]),
            Tensor::f32(
                vec![len, ple_dim],
                ple[cur * ple_dim..(cur + len) * ple_dim].to_vec(),
            ),
        ];
        let g = run_kept(&stp, &ws, &mut st, 0, &ins).unwrap()[1]
            .floats()
            .unwrap()
            .to_vec();
        let exp = &want[cur * vocab..(cur + len) * vocab];
        let e = g
            .iter()
            .zip(exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(e < 1e-4, "engram step cur={cur} err={e}");
        cur += len;
    }
}
