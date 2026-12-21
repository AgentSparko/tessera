//! Shortlist Markov exact-agreement and branch repair unit tests.

use super::markov::{branch_graph, score_branch, top_children};
use super::{Config, MarkovConfig, TargetSpec, stepper};
use tessera_graph::{DType, DimName::Embedding, Parts, PathSeg};
use tessera_interp::{Tensor, run, run_ranks};
use tessera_models_core::dflash_shard::shard;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn mk_feeds(b: usize, c: usize, tw: usize, anc: u32, m: u32, taps: Vec<f32>) -> Vec<Tensor> {
    let mut tok = vec![m; b];
    tok[0] = anc;
    let pos: Vec<u32> = (c as u32..(c + b) as u32).collect();
    vec![
        Tensor::u32(vec![b], tok),
        Tensor::u32(vec![b], pos.clone()),
        Tensor::u32(vec![b], vec![0; b]),
        Tensor::u32(vec![b], pos),
        Tensor::f32(vec![c, tw], taps),
        Tensor::u32(vec![c + b], (0..(c + b) as u32).collect()),
        Tensor::u32(vec![c + b], vec![0; c + b]),
    ]
}

fn mk_cfg(vocab: u64, layers: u64, blk: u64, rank: u64, k: u64, confidence: Option<bool>) -> Config {
    let spec = TargetSpec { vocab, hidden: 32, layers, tied: false };
    let mut c = Config::toy(&spec, blk, (vocab - 1) as u32, 1, 32);
    (c.sliding_window, c.causal, c.sample_from_anchor) = (Some(16), true, true);
    (c.markov_shortlist, c.markov) = (k, Some(MarkovConfig { rank, confidence }));
    c
}

#[test]
fn shortlist_exact_and_branch() {
    let ec = mk_cfg(1024, 2, 5, 16, 0, Some(true));
    let mut fc = mk_cfg(1024, 2, 5, 16, 64, Some(true));
    let (ge, gf) = (stepper::<Norm>(&ec), stepper::<Norm>(&fc));
    let emb_w = |g: &tessera_graph::Graph| g.dims.iter().find(|d| d.name == Embedding).unwrap().size.max() as usize;
    let is_h =
        |w: &tessera_graph::Weight| matches!(w.path.last(), Some(PathSeg::Field(f)) if f == "head");
    let mut ns = Noise(211);
    let mut ws = weights(&ge, &mut ns);
    let hi = ge.weights.iter().position(is_h).unwrap();
    let cols = ws[hi].shape[1];
    let mut hd = vec![0.0f32; 1024 * cols];
    for r in 0..16 {
        hd[r * cols..(r + 1) * cols].fill(12.0 - r as f32 * 0.25);
    }
    ws[hi] = Tensor::f32(ws[hi].shape.clone(), hd);
    let tw = emb_w(&ge);
    let feeds = mk_feeds(5, 6, tw, 3, 1023, (0..6 * tw).map(|_| ns.draw()).collect());
    let (we, wf) = (
        run(&ge, &ws, 0, &feeds).unwrap(),
        run(&gf, &ws, 0, &feeds).unwrap(),
    );
    assert_eq!(we[0].indices().unwrap(), wf[0].indices().unwrap());
    let (ce, cf) = (we[1].floats().unwrap(), wf[1].floats().unwrap());
    assert!(ce.iter().zip(cf).all(|(a, b)| (a - b).abs() < 1e-4));

    let (v, r, k) = (128usize, 16usize, 32usize);
    let w1: Vec<f32> = (0..v * r).map(|i| (i as f32 * 0.13).sin() * 0.25).collect();
    let w2s: Vec<f32> = (0..k * r).map(|i| (i as f32 * 0.17).cos() * 0.25).collect();
    let base: Vec<f32> = (0..k).map(|i| 6.0 - i as f32 * 0.1).collect();
    let (cands, pars) = ((0..k as u32).collect::<Vec<_>>(), vec![5u32, 19, 77]);
    let g = branch_graph(128, 16, 32, 3, true, 0.9, Some(15.0));
    let ins = [
        Tensor::u32(vec![3], pars.clone()),
        Tensor::f32(vec![1, k], base.clone()),
        Tensor::f32(vec![1, k, r], w2s.clone()),
    ];
    let got = run(&g, &[Tensor::f32(vec![v, r], w1.clone())], 0, &ins).unwrap();
    let gs = got[0].floats().unwrap();
    for (bi, &u) in pars.iter().enumerate() {
        let row = &w1[u as usize * r..(u as usize + 1) * r];
        let want = score_branch(&cands, &base, &w2s, row, v as u32, 0.9, Some(15.0));
        assert!(
            gs[bi * k..(bi + 1) * k]
                .iter()
                .zip(&want)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
        let top = top_children(&cands, &want, v as u32, 4);
        assert!(top.len() == 4 && top.windows(2).all(|w| w[0].1 >= w[1].1) && top[0].1 <= 0.0);
    }
    let ln2 = 2.0f32.ln();
    let big = top_children(&[1, 2], &[1e20, 1e20], 10, 2);
    assert!((big[0].1 + ln2).abs() < 1e-5 && (big[1].1 + ln2).abs() < 1e-5);
    assert!(top_children(&[1, 2], &[f32::NAN, 1.0], 10, 2) == [(2, 0.0), (1, f32::NEG_INFINITY)]);
    assert!(
        top_children(&[1, 2], &[f32::INFINITY, 1.0], 10, 2) == [(1, 0.0), (2, f32::NEG_INFINITY)]
    );
    assert!(top_children(&[8, 4], &[0.0, -3.0], 8, 2) == [(4, 0.0)]);
    assert_eq!(top_children(&[7, 8], &[-0.0, 0.0], 10, 2)[0].0, 7);
    fc.output_multiplier = -1.0;
    assert_eq!(fc.active_shortlist(), None);
    fc.output_multiplier = 1.0;
    fc.stack.vocab = (1u64 << 24) + 1;
    assert_eq!(fc.active_shortlist(), None);

    let pg = stepper::<Norm>(&mk_cfg(8, 1, 3, 8, 2, None));
    let ps = shard(&pg, &Parts::even(2), &|_, _, _, _| true).unwrap().graph.wired(DType::F32);
    let w2 = ps.weights.iter().find(|w| PathSeg::dotted(&w.path) == "markov_head.markov_w2").unwrap();
    assert_eq!(w2.ty.placement, tessera_graph::Placement::Replicated);
    let mut pws = weights(&pg, &mut ns);
    let phi = pg.weights.iter().position(is_h).unwrap();
    let pcols = pws[phi].shape[1];
    let mut phd = vec![f32::NEG_INFINITY; 8 * pcols];
    phd[4 * pcols..5 * pcols].fill(-0.1);
    pws[phi] = Tensor::f32(pws[phi].shape.clone(), phd);
    let pf = mk_feeds(3, 2, emb_w(&pg), 1, 7, vec![0.25; 2 * emb_w(&pg)]);
    let o1 = run(&pg, &pws, 0, &pf).unwrap();
    let o2 = run_ranks(&ps, &pws, 0, &pf, 2).unwrap();
    let p1 = o1[0].indices().unwrap().to_vec();
    let p2 = o2[0].indices().unwrap().to_vec();
    assert!(p1 == [4, 4, 4] && p1 == p2);
    let (l1, l2) = (o1[1].floats().unwrap(), o2[1].floats().unwrap());
    assert!(l1.iter().zip(l2).all(|(a, b)| (a.is_nan() && b.is_nan())
        || (a.is_infinite() && b.is_infinite() && a.signum() == b.signum())
        || (a - b).abs() < 1e-4));
    // Finite-weight TP=2 shortlist parity for both Role::Tokens and Role::Logits.
    let fws = weights(&pg, &mut ns);
    let fo1 = run(&pg, &fws, 0, &pf).unwrap();
    let fo2 = run_ranks(&ps, &fws, 0, &pf, 2).unwrap();
    assert_eq!(fo1[0].indices().unwrap(), fo2[0].indices().unwrap());
    assert!(
        fo1[1]
            .floats()
            .unwrap()
            .iter()
            .zip(fo2[1].floats().unwrap())
            .all(|(a, b)| (a - b).abs() < 1e-4)
    );
}
