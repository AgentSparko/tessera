//! End-to-end MLA+DSA and KFly lattice tree-verify speculative parity tests.

use crate::testing::{open_drafter, open_tp_dflash, spec_events, target_spec};
use tessera_engine::testing::{collect_ids, host_settings, loopback_links, open_engine, req};
use tessera_engine::{Event, Recipe, Request, Sampling};
use tessera_engine_hooks::{Hooks, TapsBuf};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::{Pins, Settings, form::F32_FORM, kept};
use tessera_models::{dflash, glm53f, mla};
use tessera_run_device::testing::runs;
use tessera_speculate::Speculate;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

type Pair<'a> = (&'a Graph, &'a [Tensor], &'a Graph, &'a [Tensor]);

fn knob(b: usize, g: bool, cap: usize) -> impl Fn(&str, &str) -> Option<usize> {
    move |k, n| match (k, n) {
        ("spec", "tree_budget") => Some(b),
        ("spec", "tree_width") => Some(4),
        ("spec", "gumbel_coupled") => Some(usize::from(g)),
        ("spec", "draft_temp_cap") => Some(cap),
        ("spec", "suffix_max") => Some(0),
        _ => None,
    }
}

fn lps(evs: &[Event]) -> Vec<f32> {
    evs.iter()
        .filter_map(|e| match e {
            Event::Logprob(l) => Some(l.logprob),
            _ => None,
        })
        .collect()
}

fn run_sp(
    p: Pair<'_>,
    (ctx, kept, s): (usize, &'static dyn kept::Layout, &Settings),
    (b, g, cap): (usize, bool, usize),
    r: Request,
) -> (Vec<u32>, Vec<f32>, usize) {
    let rec = Recipe {
        pins: Pins::all(F32_FORM),
        kept,
        ..Recipe::default()
    };
    let (mut t, mut d) = (
        open_engine(p.0, p.1, ctx, &rec, s),
        open_drafter(p.2, p.3, ctx, 4, 0, s),
    );
    d.set_causal(true);
    assert!(t.has_tree_verify() && d.has_lattice());
    let mut sp = Speculate::new(&mut t, &mut d)
        .unwrap()
        .with_knobs(knob(b, g, cap));
    let (evs, st) = spec_events(|e| sp.generate(r, e));
    (collect_ids(&evs), lps(&evs), st.drafted)
}

/// Verifies MLA+DSA + KFly tree-verify parity, taps gather, and TP=2.
pub fn run_tree_checks() {
    let (ctx, pr) = (48usize, [3u32, 9, 4, 11, 2, 7]);
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, ctx as u64);
    (cfg.stack.taps, cfg.tree_verify) = (vec![2], true);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, 1, false);
    let mut dc = dflash::Config::toy(&spec, 4, 0, 1, ctx as u64);
    dc.bridge = Some(dflash::BridgeConfig {
        code_size: 4,
        rank: 4,
        top_k: 4,
        eps: 1e-6,
    });
    let (tg, dg) = (
        mla::stepper::<mla::RotatedMoe>(&cfg),
        dflash::stepper::<Norm>(&dc),
    );
    let (tw, dw) = (weights(&tg, &mut Noise(31)), weights(&dg, &mut Noise(37)));
    let p = (&tg, tw.as_slice(), &dg, dw.as_slice());
    let sreq = |n| {
        let mut r = req(&pr, n);
        r.sampling = Sampling {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 8,
            min_p: 0.02,
            seed: Some(42),
            ..Sampling::default()
        };
        r.logprobs = Some(2);
        r
    };
    let ok = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 5e-4)
    };
    for s in runs() {
        for kept in [kept::DENSE as &dyn kept::Layout, &kept::PAGED16] {
            let env = (ctx, kept, &s);
            let (gl, _, _) = run_sp(p, env, (0, false, 0), req(&pr, 12));
            let win = tessera_engine::SpecStats::metrics_window();
            let (gt, _, gd) = run_sp(p, env, (12, false, 0), req(&pr, 12));
            let m = win.finish();
            assert!(gd > 0 && gt == gl);
            assert!(
                m["tessera:spec_tree_nodes_total"] > 0
                    && m["tessera:spec_draft_us_total"] > 0
                    && m["tessera:spec_verify_us_total"] > 0,
                "{m:?}"
            );
            let rec = Recipe {
                pins: Pins::all(F32_FORM),
                kept,
                ..Recipe::default()
            };
            let (mut base, mut evs) = (open_engine(&tg, &tw, ctx, &rec, &s), Vec::new());
            base.generate(sreq(10), &mut |e| evs.push(e)).unwrap();
            let (st, stp, sd) = run_sp(p, env, (12, false, 0), sreq(10));
            assert!(sd > 0 && st == collect_ids(&evs) && ok(&stp, &lps(&evs)));
            let (cl, clp, _) = run_sp(p, env, (0, true, 500), sreq(10));
            let (ct, ctp, cd) = run_sp(p, env, (12, true, 500), sreq(10));
            assert!(cd > 0 && ct == cl && ok(&ctp, &clp));
        }
    }
    let s = host_settings();
    let eng = open_engine(&tg, &tw, ctx, &Recipe::default(), &s);
    let r = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let pick = |i: &[usize]| TapsBuf::Host(r.into()).select_rows(eng.runner(), i, 2);
    assert_eq!(
        pick(&[0, 1]).unwrap().into_host(eng.runner(), 2).unwrap(),
        &r[..4]
    );
    assert_eq!(
        pick(&[0, 2]).unwrap().into_host(eng.runner(), 2).unwrap(),
        [1., 2., 5., 6.]
    );
    assert!(pick(&[3]).is_err());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg1, dg1, sc) = (tg.clone(), dg.clone(), s.clone());
    let fol = std::thread::spawn(move || {
        let lk = (Box::new(s1) as _, c1);
        let (mut te, mut dr) = open_tp_dflash((&tg1, 31), (&dg1, 37), ctx, false, &sc, lk);
        dr.set_causal(true);
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let lk = (Box::new(s0) as _, c0);
    let (mut te0, mut dr0) = open_tp_dflash((&tg, 31), (&dg, 37), ctx, false, &s, lk);
    dr0.set_causal(true);
    let mut sp = Speculate::new(&mut te0, &mut dr0)
        .unwrap()
        .with_knobs(knob(12, true, 500));
    let (evs, st) = spec_events(|e| sp.generate(sreq(8), e));
    drop(sp);
    te0.dismiss().unwrap();
    fol.join().unwrap();
    assert!(
        st.drafted > 0
            && collect_ids(&evs) == run_sp(p, (ctx, kept::DENSE, &s), (0, true, 500), sreq(8)).0
    );
    // Plain and focused-d2t logits drafters build greedy and Gumbel trees.
    let dc_plain = dflash::Config::toy(&spec, 4, 0, 1, ctx as u64);
    let mut dc_d2t = dc_plain.clone();
    dc_d2t.draft_vocab = Some(8);
    let (dg_p, dg_d) = (
        dflash::stepper::<Norm>(&dc_plain),
        dflash::stepper::<Norm>(&dc_d2t),
    );
    let (dw_p, dw_d) = (
        weights(&dg_p, &mut Noise(41)),
        weights(&dg_d, &mut Noise(43)),
    );
    let d2t_map: Vec<u32> = (0..8).map(|i| (i * 2) as u32).collect();
    let run_logits = |s: &Settings, dg: &Graph, dw: &[Tensor], map: Option<&[u32]>, b, g, r| {
        let rec = Recipe {
            pins: Pins::all(F32_FORM),
            kept: kept::DENSE,
            ..Recipe::default()
        };
        let (mut t, mut d) = (
            open_engine(&tg, &tw, ctx, &rec, s),
            open_drafter(dg, dw, ctx, 4, 0, s),
        );
        if let Some(m) = map {
            d.set_d2t(m.to_vec()).unwrap();
        }
        assert!(t.has_tree_verify() && !d.has_lattice() && d.has_logits());
        let mut sp = Speculate::new(&mut t, &mut d)
            .unwrap()
            .with_knobs(move |k, n| match (k, n) {
                ("spec", "tree_budget") => Some(b),
                ("spec", "tree_width") => Some(4),
                ("spec", "tree_gumbel_mix") => Some(250),
                ("spec", "tree_cost_prune") => Some(1),
                ("spec", "gumbel_coupled") => Some(usize::from(g)),
                ("spec", "suffix_max") => Some(0),
                _ => None,
            });
        let (evs, st) = spec_events(|e| sp.generate(r, e));
        (collect_ids(&evs), lps(&evs), st.drafted)
    };
    for s in runs() {
        for (dg, dw, map) in [
            (&dg_p, &dw_p, None),
            (&dg_d, &dw_d, Some(d2t_map.as_slice())),
        ] {
            let (pl, _, _) = run_logits(&s, dg, dw, map, 0, false, req(&pr, 10));
            let pwin = tessera_engine::SpecStats::metrics_window();
            let (pt, _, pd) = run_logits(&s, dg, dw, map, 12, false, req(&pr, 10));
            assert!(pd > 0 && pt == pl && pwin.finish()["tessera:spec_tree_nodes_total"] > 0);
            let (psl, pslp, _) = run_logits(&s, dg, dw, map, 0, true, sreq(8));
            let (pst, pstp, psd) = run_logits(&s, dg, dw, map, 12, true, sreq(8));
            assert!(psd > 0 && pst == psl && ok(&pstp, &pslp));
        }
    }
    // Stateful GLM-5.3-Flash KDA + DSA tree-verify parity.
    let mut gcfg = glm53f::Config::glm53f_small();
    (gcfg.stack.max_seqs, gcfg.stack.max_context) = (1, ctx as u64);
    (gcfg.stack.taps, gcfg.tree_verify) = (vec![1, 2], true);
    let gspec = target_spec(gcfg.stack.vocab, gcfg.stack.hidden, 2, false);
    let mut gdc = dflash::Config::toy(&gspec, 4, 0, 1, ctx as u64);
    gdc.bridge = dc.bridge;
    let (gg, gdg) = (
        glm53f::stepper::<glm53f::Plain>(&gcfg),
        dflash::stepper::<Norm>(&gdc),
    );
    let (gw, gdw) = (weights(&gg, &mut Noise(47)), weights(&gdg, &mut Noise(53)));
    let gp = (&gg, gw.as_slice(), &gdg, gdw.as_slice());
    let gpr = [3u32, 9, 4, 11, 2, 7, 1, 8, 5, 12];
    for s in runs() {
        for kept in [kept::DENSE as &dyn kept::Layout, &kept::PAGED16] {
            let env = (ctx, kept, &s);
            let (gl, _, _) = run_sp(gp, env, (0, false, 0), req(&gpr, 10));
            let (gt, _, gd) = run_sp(gp, env, (12, false, 0), req(&gpr, 10));
            assert!(gd > 0 && gt == gl);
            let gsr = || {
                let mut sr = req(&gpr, 8);
                sr.sampling = sreq(8).sampling;
                sr.logprobs = Some(2);
                sr
            };
            let (cl, clp, _) = run_sp(gp, env, (0, true, 500), gsr());
            let (ct, ctp, cd) = run_sp(gp, env, (12, true, 500), gsr());
            assert!(cd > 0 && ct == cl && ok(&ctp, &clp));
        }
    }
}
