//! End-to-end MLA+DSA and KFly lattice tree-verify speculative parity tests.

use super::helpers::open_tp_dflash_block;
use crate::testing::{open_drafter, open_tp_dflash, spec_events, target_spec};
use tessera_engine::testing::{
    argmax_rows, collect_ids, host_settings, loopback_links, open_engine, req, row,
};
use tessera_engine::{Engine, Event, Recipe, Request, Row, Sampling};
use tessera_engine_hooks::{Hooks, Pick, TapsBuf, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::{Pins, Settings, form::F32_FORM, kept};
use tessera_models::{bailing, dflash, glm53f, mla};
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

fn tree_meta(base: u32, parents: &[i32]) -> Vec<u32> {
    let mut masks = Vec::with_capacity(parents.len());
    parents
        .iter()
        .enumerate()
        .flat_map(|(i, &p)| {
            let mask = (1u64 << i) | usize::try_from(p).ok().map_or(0, |j| masks[j]);
            masks.push(mask);
            [base, mask as u32, (mask >> 32) as u32]
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0f32, |acc, (&x, &y)| {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        acc.max((x - y).abs())
    })
}

fn rows_at(toks: &[u32], base: u32) -> Vec<Row> {
    toks.iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, base + i as u32))
        .collect()
}

fn linear_ref(
    (g, w, ctx): (&Graph, &[Tensor], usize),
    (recipe, settings): (&Recipe, &Settings),
    (prompt, branch): (&[u32], &[u32]),
    tap_w: usize,
) -> (Engine, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let base = prompt.len() as u32;
    let (mut ls, mut ts) = (Vec::new(), Vec::new());
    for (d, &tok) in branch.iter().enumerate() {
        let r = [row(0, tok, base + d as u32)];
        let (out, tb) = Hooks::step_verify_rows(&mut eng, &r, &[Pick::Host]).unwrap();
        let VerifyOut::Logits(l, _) = out else {
            panic!("expected linear host logits");
        };
        ls.push(l);
        ts.push(tb.into_host(eng.runner(), tap_w).unwrap());
        eng.commit(1).unwrap();
    }
    (eng, ls, ts)
}

struct SpecTree<'a> {
    tokens: &'a [u32],
    parents: &'a [i32],
    depths: &'a [u32],
    accept: &'a [usize],
}

impl SpecTree<'_> {
    fn step(
        &self,
        eng: &mut Engine,
        base: u32,
        pick: Pick,
        taps: bool,
    ) -> (VerifyOut, Option<TapsBuf>) {
        let rows = rows_at(self.tokens, base);
        let rope: Vec<u32> = self.depths.iter().map(|&d| base + d).collect();
        let meta = tree_meta(base, self.parents);
        let picks = vec![pick; self.tokens.len()];
        eng.step_tree_verify(&rows, &rope, &meta, &picks, taps)
            .unwrap()
    }

    fn commit(&self, eng: &mut Engine, base: u32) {
        let mut keep = vec![false; self.tokens.len()];
        for &node in self.accept {
            keep[node] = true;
        }
        eng.commit_rows(&keep).unwrap();
        let slots = vec![0u32; self.accept.len()];
        let src: Vec<u32> = self.accept.iter().map(|&n| base + n as u32).collect();
        let dst: Vec<u32> = (0..self.accept.len()).map(|i| base + i as u32).collect();
        Hooks::compact_kv(eng, &slots, &src, &dst).unwrap();
    }
}

fn assert_decode_parity(eng: &mut Engine, reference: &mut Engine, start: u32, toks: &[u32]) {
    for (k, &tok) in toks.iter().enumerate() {
        let r = [row(0, tok, start + k as u32)];
        let (got, _) = eng.last_logits(&r).unwrap();
        let (want, _) = reference.last_logits(&r).unwrap();
        assert!(max_diff(&got, &want) <= 5e-4);
        assert_eq!(argmax_rows(&got, got.len()), argmax_rows(&want, want.len()));
    }
}

fn layout_rounds(
    (g, w, ctx): (&Graph, &[Tensor], usize),
    (recipe, settings): (&Recipe, &Settings),
    prompt: &[u32],
    tw: usize,
) {
    let base = prompt.len() as u32;
    let round1 = SpecTree {
        tokens: &[5, 12, 14, 1, 8, 6, 13],
        parents: &[-1, 0, 0, 1, 1, 2, 4],
        depths: &[0, 1, 1, 2, 2, 2, 3],
        accept: &[0, 1, 4, 6],
    };
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    assert!(Hooks::has_tree_verify(&eng));
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let (out, taps) = round1.step(&mut eng, base, Pick::Host, true);
    let VerifyOut::Logits(tl, vocab) = out else {
        panic!("expected host logits");
    };
    let tt = taps.unwrap().into_host(eng.runner(), tw).unwrap();
    let branches: [&[usize]; 3] = [round1.accept, &[0, 1, 3], &[0, 2, 5]];
    let mut ref_a = None;
    for (bi, &path) in branches.iter().enumerate() {
        let bt: Vec<u32> = path.iter().map(|&i| round1.tokens[i]).collect();
        let (re, rl, rt) = linear_ref((g, w, ctx), (recipe, settings), (prompt, &bt), tw);
        for (d, &node) in path.iter().enumerate() {
            let le = max_diff(&tl[node * vocab..(node + 1) * vocab], &rl[d]);
            let te = max_diff(&tt[node * tw..(node + 1) * tw], &rt[d]);
            assert!(le <= 5e-4 && te <= 5e-4, "b={base} n={node}: l={le} t={te}");
        }
        if bi == 0 {
            ref_a = Some(re);
        }
    }
    let mut top = open_engine(g, w, ctx, recipe, settings);
    top.fill(&rows_at(prompt, 0)).unwrap();
    let VerifyOut::Ids(tids) = round1.step(&mut top, base, Pick::Top, false).0 else {
        panic!("expected greedy ids");
    };
    assert_eq!(tids, argmax_rows(&tl, vocab));
    round1.commit(&mut eng, base);
    let mut ref_a = ref_a.unwrap();
    assert_decode_parity(&mut eng, &mut ref_a, base + 4, &[10, 15, 4, 7]);
    let b2 = base + 8;
    let round2 = SpecTree {
        tokens: &[2, 9, 3, 14, 1],
        parents: &[-1, 0, 0, 1, 2],
        depths: &[0, 1, 1, 2, 2],
        accept: &[0, 1, 3],
    };
    let VerifyOut::Logits(tl2, _) = round2.step(&mut eng, b2, Pick::Host, true).0 else {
        panic!("expected round 2 logits");
    };
    for (d, &nd) in round2.accept.iter().enumerate() {
        let (rl, _) = ref_a
            .last_logits(&[row(0, round2.tokens[nd], b2 + d as u32)])
            .unwrap();
        let le = max_diff(&tl2[nd * vocab..(nd + 1) * vocab], &rl);
        assert!(le <= 5e-4, "r2 b={b2} n={nd}: l={le}");
    }
    round2.commit(&mut eng, b2);
    assert_decode_parity(&mut eng, &mut ref_a, b2 + 3, &[6, 11]);
}

fn glm53f_layout(settings: &Settings, layout: &'static dyn kept::Layout, prompt: &[u32]) {
    let mut cfg = glm53f::Config::glm53f_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 32);
    (cfg.stack.taps, cfg.tree_verify) = (vec![1, 2], true);
    let g = glm53f::stepper::<glm53f::Plain>(&cfg);
    let (w, ctx) = (weights(&g, &mut Noise(37)), 32usize);
    let recipe = Recipe {
        kept: layout,
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let tw = cfg.stack.hidden as usize * cfg.stack.taps.len();
    layout_rounds((&g, &w, ctx), (&recipe, settings), prompt, tw);
}

fn glm53f_shards() {
    use tessera_graph::{
        EntryKind, MoeShard, Parts, Role, own_rows, own_rows_attn, shard_mode, split_batch, trim,
        verify,
    };
    let (parts, all) = (Parts::even(2), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    for taps in [vec![], vec![2]] {
        let mut cfg = glm53f::Config::glm53f_small();
        (cfg.stack.taps, cfg.tree_verify) = (taps, true);
        let g = glm53f::stepper::<glm53f::Plain>(&cfg);
        verify(&g).unwrap();
        let at = |role| {
            g.entries
                .iter()
                .position(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
                .unwrap()
        };
        let (tree_at, comp_at) = (at(Role::TreeMeta), at(Role::CompactSrc));
        assert_eq!(at(Role::TreeParents), tree_at);
        assert!(tree_at > 0 && comp_at > tree_at);
        let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
        for mode in [MoeShard::Tp, MoeShard::Ep] {
            let sh = shard_mode(&tr, &parts, &all, mode).unwrap();
            verify(&sh.graph).unwrap();
            if mode == MoeShard::Ep {
                verify(&own_rows(&sh.graph).unwrap()).unwrap();
                verify(&own_rows_attn(&sh.graph).unwrap()).unwrap();
                assert!(split_batch(&sh.graph, 0).is_err());
            }
        }
    }
}

/// Verifies GLM-5.3-Flash tree-verify parity, compaction, and sharding.
pub fn run_glm53f_tree() {
    glm53f_shards();
    let dense = [3u32, 9, 4, 11, 2, 7];
    let sparse = [3u32, 9, 4, 11, 2, 7, 1, 8, 5, 12];
    for settings in runs() {
        glm53f_layout(&settings, kept::DENSE, &dense);
        glm53f_layout(&settings, &kept::PAGED16, &dense);
        glm53f_layout(&settings, kept::DENSE, &sparse);
        glm53f_layout(&settings, &kept::PAGED16, &sparse);
    }
}

fn bailing_config() -> bailing::Config {
    let mut cfg = bailing::Config::small();
    (cfg.base.stack.max_seqs, cfg.base.stack.max_context) = (1, 32);
    (cfg.base.stack.taps, cfg.base.tree_verify) = (vec![1, 2], true);
    cfg
}

fn bailing_layout(settings: &Settings, layout: &'static dyn kept::Layout, prompt: &[u32]) {
    let cfg = bailing_config();
    let g = bailing::stepper::<bailing::Moe>(&cfg);
    let (w, ctx) = (weights(&g, &mut Noise(59)), 32usize);
    let recipe = Recipe {
        kept: layout,
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let tw = cfg.base.stack.hidden as usize * cfg.base.stack.taps.len();
    let base = prompt.len() as u32;
    // Linear-chain tree verify matches sequential stepping row by row.
    let chain = SpecTree {
        tokens: &[5, 12, 14, 1, 8],
        parents: &[-1, 0, 1, 2, 3],
        depths: &[0, 1, 2, 3, 4],
        accept: &[0, 1, 2, 3, 4],
    };
    let mut eng = open_engine(&g, &w, ctx, &recipe, settings);
    assert!(Hooks::has_tree_verify(&eng));
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let (out, taps) = chain.step(&mut eng, base, Pick::Host, true);
    let VerifyOut::Logits(tl, vocab) = out else {
        panic!("expected host logits");
    };
    let tt = taps.unwrap().into_host(eng.runner(), tw).unwrap();
    let (re, rl, rt) = linear_ref(
        (&g, &w, ctx),
        (&recipe, settings),
        (prompt, chain.tokens),
        tw,
    );
    for d in 0..chain.tokens.len() {
        let le = max_diff(&tl[d * vocab..(d + 1) * vocab], &rl[d]);
        let te = max_diff(&tt[d * tw..(d + 1) * tw], &rt[d]);
        assert!(le <= 5e-4 && te <= 5e-4, "chain n={d}: l={le} t={te}");
    }
    let mut top = open_engine(&g, &w, ctx, &recipe, settings);
    top.fill(&rows_at(prompt, 0)).unwrap();
    let VerifyOut::Ids(tids) = chain.step(&mut top, base, Pick::Top, false).0 else {
        panic!("expected greedy ids");
    };
    assert_eq!(tids, argmax_rows(&tl, vocab));
    let _ = re;
    layout_rounds((&g, &w, ctx), (&recipe, settings), prompt, tw);
}

fn bailing_dflash2_parts(
    block: u64,
    causal: bool,
) -> (Graph, Graph, Vec<Tensor>, Vec<Tensor>, usize) {
    let ctx = 48usize;
    let mut cfg = bailing::Config::small();
    (cfg.base.stack.max_seqs, cfg.base.stack.max_context) = (1, ctx as u64);
    (cfg.base.stack.taps, cfg.base.tree_verify) = (vec![1, 2, 3, 4], true);
    let spec = target_spec(
        cfg.base.stack.vocab,
        cfg.base.stack.hidden,
        cfg.base.stack.layers,
        false,
    );
    let mut dc = dflash::Config::toy(&spec, block, 0, 1, ctx as u64);
    dc.causal = causal;
    dc.conv = Some(dflash::ConvConfig {
        taps: 2,
        group_size: 4,
    });
    dc.selector = Some(dflash::SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let (tg, dg) = (
        bailing::stepper::<bailing::Moe>(&cfg),
        dflash::stepper::<Norm>(&dc),
    );
    let (tw, dw) = (weights(&tg, &mut Noise(61)), weights(&dg, &mut Noise(67)));
    (tg, dg, tw, dw, ctx)
}

fn bailing_dflash2(settings: &Settings, layout: &'static dyn kept::Layout) {
    let (tg, dg, tw, dw, ctx) = bailing_dflash2_parts(4, true);
    let pr = [3u32, 9, 4, 11, 2, 7];
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let run = |budget: usize, g: bool, cap: usize, r: Request| {
        let (mut t, mut d) = (
            open_engine(&tg, &tw, ctx, &recipe, settings),
            open_drafter(&dg, &dw, ctx, 4, 0, settings),
        );
        d.set_causal(true);
        assert!(t.has_tree_verify() && d.has_lattice());
        let mut sp = Speculate::new(&mut t, &mut d)
            .unwrap()
            .with_knobs(knob(budget, g, cap));
        let (evs, st) = spec_events(|e| sp.generate(r, e));
        (collect_ids(&evs), lps(&evs), st.drafted)
    };
    let (gl, _, _) = run(0, false, 0, req(&pr, 10));
    let win = tessera_engine::SpecStats::metrics_window();
    let (gt, _, gd) = run(12, false, 0, req(&pr, 10));
    let m = win.finish();
    assert!(gd > 0 && gt == gl);
    assert!(
        m["tessera:spec_tree_nodes_total"] > 0
            && m["tessera:spec_draft_us_total"] > 0
            && m["tessera:spec_verify_us_total"] > 0,
        "{m:?}"
    );
    let sreq = || {
        let mut r = req(&pr, 8);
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
    let (cl, clp, _) = run(0, true, 500, sreq());
    let (ct, ctp, cd) = run(12, true, 500, sreq());
    assert!(cd > 0 && ct == cl);
    assert!(clp.len() == ctp.len() && clp.iter().zip(&ctp).all(|(a, b)| (a - b).abs() <= 5e-4));
}

fn bailing_dflash2_tp(settings: &Settings, layout: &'static dyn kept::Layout) {
    let (tg, dg, tw, dw, ctx) = bailing_dflash2_parts(8, false);
    let pr = [3u32, 9, 4, 11, 2, 7];
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let mut t = open_engine(&tg, &tw, ctx, &recipe, settings);
    let mut d = open_drafter(&dg, &dw, ctx, 8, 0, settings);
    assert!(t.has_tree_verify() && d.has_lattice());
    let mut sp = Speculate::new(&mut t, &mut d)
        .unwrap()
        .with_knobs(knob(0, false, 0));
    let (bevs, _) = spec_events(|e| sp.generate(req(&pr, 8), e));
    let base = collect_ids(&bevs);
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg1, dg1, sc) = (tg.clone(), dg.clone(), settings.clone());
    let fol = std::thread::spawn(move || {
        let lk = (Box::new(s1) as _, c1);
        let (mut te, mut dr) = open_tp_dflash_block((&tg1, 61), (&dg1, 67), ctx, 8, false, &sc, lk);
        Speculate::new(&mut te, &mut dr).unwrap().follow().unwrap();
    });
    let lk = (Box::new(s0) as _, c0);
    let (mut te0, mut dr0) =
        open_tp_dflash_block((&tg, 61), (&dg, 67), ctx, 8, false, settings, lk);
    let win = tessera_engine::SpecStats::metrics_window();
    let mut sp = Speculate::new(&mut te0, &mut dr0)
        .unwrap()
        .with_knobs(knob(12, false, 0));
    let (evs, st) = spec_events(|e| sp.generate(req(&pr, 8), e));
    let m = win.finish();
    drop(sp);
    te0.dismiss().unwrap();
    fol.join().unwrap();
    assert!(st.drafted > 0 && collect_ids(&evs) == base);
    assert!(m["tessera:spec_tree_nodes_total"] > 0, "{m:?}");
}

/// Verifies Ling-3.2-Flash KDA+MLA tree-verify parity, compaction, and DFlash2 drafting.
pub fn run_bailing_tree() {
    let dense = [3u32, 9, 4, 11, 2, 7];
    for settings in runs() {
        bailing_layout(&settings, kept::DENSE, &dense);
        bailing_layout(&settings, &kept::PAGED16, &dense);
        bailing_dflash2(&settings, kept::DENSE);
        bailing_dflash2(&settings, &kept::PAGED16);
    }
    bailing_dflash2_tp(&host_settings(), kept::DENSE);
}
