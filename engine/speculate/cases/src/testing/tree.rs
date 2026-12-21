//! End-to-end MLA+DSA and KFly lattice tree-verify speculative parity tests.

use super::ranks;
use crate::testing::{open_drafter, open_tp_dflash, spec_events, target_spec};
use tessera_engine::comm::Sockets;
use tessera_engine::testing::{argmax_rows, collect_ids, host_settings, open_engine, req, row};
use tessera_engine::{Engine, Event, Recipe, Request, Row, Sampling};
use tessera_engine_hooks::{Hooks, Pick, TapsBuf, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::{Pins, Settings, form::F32_FORM, kept};
use tessera_models::{dflash, glm53f, mistral5, mla};
use tessera_run_device::testing::runs;
use tessera_speculate::{Drafter, Speculate};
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
    run_sp_mode(p, (ctx, kept, s), (b, g, cap, true), r)
}

fn run_sp_mode(
    p: Pair<'_>,
    (ctx, kept, s): (usize, &'static dyn kept::Layout, &Settings),
    (b, g, cap, causal): (usize, bool, usize, bool),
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
    if causal {
        d.set_causal(true);
    }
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
    let open = |_, sum: Sockets, ctl| {
        let lk = (Box::new(sum) as _, ctl);
        let (te, mut dr) = open_tp_dflash((&tg, 31), (&dg, 37), ctx, false, &s, lk);
        dr.set_causal(true);
        (te, dr)
    };
    let lead = |(te, dr): &mut (Engine, Drafter)| {
        let mut sp = Speculate::new(te, dr)
            .unwrap()
            .with_knobs(knob(12, true, 500));
        let out = spec_events(|e| sp.generate(sreq(8), e));
        drop(sp);
        te.dismiss().unwrap();
        out
    };
    let follow =
        |(te, dr): &mut (Engine, Drafter)| Speculate::new(te, dr).unwrap().follow().unwrap();
    let ((evs, st), ()) = ranks(open, lead, follow);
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

fn stateful_layout(
    (g, w, ctx, tw): (&Graph, &[Tensor], usize, usize),
    settings: &Settings,
    layout: &'static dyn kept::Layout,
    prompt: &[u32],
) {
    let recipe = Recipe {
        kept: layout,
        pins: Pins::all(F32_FORM),
        ..Recipe::default()
    };
    let round1 = SpecTree {
        tokens: &[5, 12, 14, 1, 8, 6, 13],
        parents: &[-1, 0, 0, 1, 1, 2, 4],
        depths: &[0, 1, 1, 2, 2, 2, 3],
        accept: &[0, 1, 4, 6],
    };
    let base = prompt.len() as u32;
    let mut eng = open_engine(g, w, ctx, &recipe, settings);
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
        let (re, rl, rt) = linear_ref((g, w, ctx), (&recipe, settings), (prompt, &bt), tw);
        for (d, &node) in path.iter().enumerate() {
            let le = max_diff(&tl[node * vocab..(node + 1) * vocab], &rl[d]);
            let te = max_diff(&tt[node * tw..(node + 1) * tw], &rt[d]);
            assert!(le <= 5e-4 && te <= 5e-4, "b={base} n={node}: l={le} t={te}");
        }
        if bi == 0 {
            ref_a = Some(re);
        }
    }
    let mut top = open_engine(g, w, ctx, &recipe, settings);
    top.fill(&rows_at(prompt, 0)).unwrap();
    let VerifyOut::Ids(tids) = round1.step(&mut top, base, Pick::Top, false).0 else {
        panic!("expected greedy ids");
    };
    assert_eq!(tids, argmax_rows(&tl, vocab));
    // Commit accepted branch A before compacting DSA KV cache.
    round1.commit(&mut eng, base);
    let mut ref_a = ref_a.unwrap();
    assert_decode_parity(&mut eng, &mut ref_a, base + 4, &[10, 15, 4, 7]);
    // Run a second tree round across group boundaries.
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
    let w = weights(&g, &mut Noise(37));
    let tw = cfg.stack.hidden as usize * cfg.stack.taps.len();
    stateful_layout((&g, &w, 32, tw), settings, layout, prompt);
}

fn glm53f_shards() {
    use tessera_engine::split_batch;
    use tessera_graph::{EntryKind, Parts, Role, trim, verify};
    use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_mode};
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

/// Verifies Mistral-5 GDP tree-verify, compaction, and Tree-DFlash2 parity.
pub fn run_mistral5_tree() {
    let ctx = 48usize;
    let mut cfg = mistral5::Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, ctx as u64);
    (cfg.stack.taps, cfg.tree_verify) = (vec![1, 4], true);
    let tg = mistral5::stepper::<mistral5::Moe>(&cfg);
    let tw = weights(&tg, &mut Noise(53));
    let tap_w = cfg.stack.hidden as usize * cfg.stack.taps.len();
    let dense = [3u32, 9, 4, 11, 2, 7];
    let sparse = [3u32, 9, 4, 11, 2, 7, 1, 8, 5, 12];
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, 2, false);
    let mut dc = dflash::Config::toy(&spec, 4, 0, 1, ctx as u64);
    dc.selector = Some(dflash::SelectorConfig {
        rank: 8,
        top_k: 4,
        svd_rank: None,
    });
    let dg = dflash::stepper::<Norm>(&dc);
    let dw = weights(&dg, &mut Noise(59));
    let pair = (&tg, tw.as_slice(), &dg, dw.as_slice());
    let sreq = |n| {
        let mut r = req(&dense, n);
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
        for layout in [kept::DENSE as &dyn kept::Layout, &kept::PAGED16] {
            stateful_layout((&tg, &tw, ctx, tap_w), &s, layout, &dense);
            stateful_layout((&tg, &tw, ctx, tap_w), &s, layout, &sparse);
            let env = (ctx, layout, &s);
            let (gl, _, _) = run_sp_mode(pair, env, (0, false, 0, false), req(&dense, 12));
            let (gt, _, gd) = run_sp_mode(pair, env, (12, false, 0, false), req(&dense, 12));
            assert!(gd > 0 && gt == gl);
            let (cl, clp, _) = run_sp_mode(pair, env, (0, true, 500, false), sreq(10));
            let (ct, ctp, cd) = run_sp_mode(pair, env, (12, true, 500, false), sreq(10));
            assert!(cd > 0 && ct == cl && ok(&ctp, &clp));
        }
    }
}

fn run_linear(
    (g, w, ctx): (&Graph, &[Tensor], usize),
    (recipe, settings): (&Recipe, &Settings),
    (prompt, branch): (&[u32], &[u32]),
) -> (Engine, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut eng = open_engine(g, w, ctx, recipe, settings);
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let base = prompt.len() as u32;
    let (mut ls, mut ts) = (Vec::new(), Vec::new());
    for (d, &tok) in branch.iter().enumerate() {
        let r = [row(0, tok, base + d as u32)];
        ls.push(eng.last_logits(&r).unwrap().0);
        ts.push(eng.step_taps(&r).unwrap().1);
    }
    (eng, ls, ts)
}

fn check_tree_layout(settings: &Settings, layout: &'static dyn tessera_lower::kept::Layout) {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 32);
    (cfg.stack.taps, cfg.tree_verify) = (vec![2], true);
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let (w, ctx) = (weights(&g, &mut Noise(19)), 32usize);
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let (prompt, base) = ([3u32, 9, 4, 11, 2, 7], 6u32);
    // Branching 7-node tree across 3 distinct branches (depths 0..=3).
    let parents = [-1i32, 0, 0, 1, 1, 2, 4];
    let depths = [0u32, 1, 1, 2, 2, 2, 3];
    let tokens = [5u32, 12, 14, 1, 8, 6, 13];
    let tr = rows_at(&tokens, base);
    let rp: Vec<u32> = depths.iter().map(|&d| base + d).collect();
    let meta = tree_meta(base, &parents);
    let mut eng = open_engine(&g, &w, ctx, &recipe, settings);
    assert!(Hooks::has_tree_verify(&eng));
    eng.fill(&rows_at(&prompt, 0)).unwrap();
    let hp = vec![Pick::Host; tokens.len()];
    let (out, taps) = Hooks::step_tree_verify(&mut eng, &tr, &rp, &meta, &hp).unwrap();
    let VerifyOut::Logits(tl, vocab) = out else {
        panic!("expected host logits");
    };
    let tw = cfg.stack.hidden as usize;
    let tt = taps.into_host(eng.runner(), tw).unwrap();
    assert_eq!(
        (tl.len(), tt.len()),
        (tokens.len() * vocab, tokens.len() * tw)
    );
    // Compare every tree node against independent linear target runs.
    let branches: [&[usize]; 3] = [&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]];
    let mut ref_a = None;
    for (bi, &path) in branches.iter().enumerate() {
        let bt: Vec<u32> = path.iter().map(|&i| tokens[i]).collect();
        let (re, rl, rt) = run_linear((&g, &w, ctx), (&recipe, settings), (&prompt, &bt));
        for (d, &node) in path.iter().enumerate() {
            let le = max_diff(&tl[node * vocab..(node + 1) * vocab], &rl[d]);
            let te = max_diff(&tt[node * tw..(node + 1) * tw], &rt[d]);
            assert!(le <= 5e-4 && te <= 5e-4, "node {node}: l={le} t={te}");
        }
        if bi == 0 {
            ref_a = Some(re);
        }
    }
    // Greedy Pick::Top mode must match exact argmax of tree logits.
    let mut top = open_engine(&g, &w, ctx, &recipe, settings);
    top.fill(&rows_at(&prompt, 0)).unwrap();
    let tp = vec![Pick::Top; tokens.len()];
    let (tout, _) = top.step_tree_verify(&tr, &rp, &meta, &tp, false).unwrap();
    let VerifyOut::Ids(tids) = tout else {
        panic!("expected greedy ids");
    };
    assert_eq!(tids, argmax_rows(&tl, vocab));
    // Compact accepted branch A and decode 3 follow-up tokens.
    let (s4, d4) = (
        [base, base + 1, base + 4, base + 6],
        [base, base + 1, base + 2, base + 3],
    );
    Hooks::compact_kv(&mut eng, &[0; 4], &s4, &d4).unwrap();
    let mut ref_a = ref_a.unwrap();
    for (k, &tok) in [10u32, 15, 4].iter().enumerate() {
        let r = [row(0, tok, base + 4 + k as u32)];
        let ((gl, _), (wl, _)) = (eng.last_logits(&r).unwrap(), ref_a.last_logits(&r).unwrap());
        let best = |l: &[f32]| argmax_rows(l, l.len());
        assert!(max_diff(&gl, &wl) <= 1e-4 && best(&gl) == best(&wl));
    }
    // Verify odd-length padding and empty-slice invariant checks.
    let (s3, d3) = ([base, base + 1, base + 3], [base, base + 1, base + 2]);
    top.compact_kv(&[0; 3], &s3, &d3).unwrap();
    assert!(top.compact_kv(&[], &[1], &[2]).is_err());
    top.compact_kv(&[], &[], &[]).unwrap();
    cfg.tree_verify = false;
    let pg = mla::stepper::<mla::RotatedMoe>(&cfg);
    let pw = weights(&pg, &mut Noise(23));
    let mut plain = open_engine(&pg, &pw, ctx, &recipe, settings);
    assert!(!plain.has_tree_verify() && plain.compact_kv(&[], &[], &[]).is_err());
}

pub fn mla_tree_shards() {
    use tessera_engine::split_batch;
    use tessera_graph::{EntryKind, Parts, Role, trim, verify};
    use tessera_graph_passes::{MoeShard, own_rows, own_rows_attn, shard_mode};
    let (parts, all) = (Parts::even(2), |_: u32, _: &[usize], _: usize, _: usize| {
        true
    });
    let diff = |b: &Graph, a: &Graph| {
        a.weights
            .iter()
            .zip(&b.weights)
            .filter(|(x, y)| x.ty.placement != y.ty.placement)
            .count()
    };
    let build = |c: &mla::Config, host: bool| {
        if host {
            mla::stepper_host_embed::<mla::RotatedMoe>(c)
        } else {
            mla::stepper::<mla::RotatedMoe>(c)
        }
    };
    let entry_of = |g: &Graph, role: Role| {
        g.entries
            .iter()
            .position(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
            .unwrap()
    };
    for (taps, host) in [(vec![], false), (vec![2], false), (vec![2], true)] {
        let mut cfg = mla::Config::glm53_small();
        cfg.stack.taps = taps;
        let sh_base = shard_mode(&build(&cfg, host), &parts, &all, MoeShard::Ep).unwrap();
        let want = diff(&sh_base.graph, &own_rows_attn(&sh_base.graph).unwrap());
        assert!(want > 0);
        cfg.tree_verify = true;
        let g = build(&cfg, host);
        verify(&g).unwrap();
        let (tree_at, comp_at) = (entry_of(&g, Role::TreeMeta), entry_of(&g, Role::CompactSrc));
        assert!(tree_at > 0 && comp_at > tree_at);
        let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
        for mode in [MoeShard::Tp, MoeShard::Ep] {
            let sh = shard_mode(&tr, &parts, &all, mode).unwrap();
            verify(&sh.graph).unwrap();
            if mode == MoeShard::Ep {
                verify(&own_rows(&sh.graph).unwrap()).unwrap();
                let oa = own_rows_attn(&sh.graph).unwrap();
                verify(&oa).unwrap();
                assert_eq!(diff(&sh.graph, &oa), want);
                let sp = split_batch(&sh.graph, 0).unwrap();
                let sp_oa = own_rows_attn(&sp).unwrap();
                verify(&sp_oa).unwrap();
                assert_eq!(diff(&sp, &sp_oa), want);
            }
        }
    }
}

pub fn mla_tree_parity() {
    for settings in runs() {
        check_tree_layout(&settings, kept::DENSE);
        check_tree_layout(&settings, &kept::PAGED16);
    }
}

fn stateful_tree_graph() -> Graph {
    use DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs, Vocab};
    use tessera_graph::{
        DType, Dim, DimExpr, DimName, EntryKind, Mask, PathSeg, Port, Role, TensorType,
    };
    use tessera_trace::{Act, Linear, Model};
    let [taps, hist] = ["Taps", "Hist"].map(DimName::named);
    let m = Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Rows, 32),
        Dim::bounded(Context, 32),
        Dim::fixed(Vocab, 16),
        Dim::fixed(Hidden, 8),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 4),
        Dim::fixed(taps, 4),
        Dim::fixed(hist, 3),
    ]);
    let w = |name: &str, ds: [DimName; 2]| {
        m.weight(
            &[PathSeg::Field(name.into())],
            TensorType::new(ds, DType::F32),
        )
    };
    let (emb, cw) = (w("emb", [Vocab, Hidden]), w("cw", [Hidden, taps]));
    let [wq, wk, wv, wd] = ["wq", "wk", "wv", "wd"].map(|n| Linear::of(w(n, [Hidden, Hidden])));
    let (wr, lm) = (
        Linear::of(w("wr", [Heads, Hidden])),
        Linear::of(w("lm", [Vocab, Hidden])),
    );
    let conv_st = m.kept(TensorType::new([Seqs, hist, Hidden], DType::F32));
    let delta_st = m.kept(TensorType::new([Seqs, Heads, HeadDim, HeadDim], DType::F32));
    let kv_ty = TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32);
    let (kv_k, kv_v) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let port = |role, ds: &[DimName]| Port {
        role,
        ty: TensorType::new(
            ds.iter().copied().map(Into::into).collect::<Vec<_>>(),
            DType::U32,
        ),
    };
    let layer = |toks: &tessera_trace::Tensor,
                 sl: &tessera_trace::Tensor,
                 po: &tessera_trace::Tensor,
                 tree: Option<(&tessera_trace::Tensor, &tessera_trace::Tensor)>| {
        let x = emb.gather(toks);
        let c = match tree {
            Some((_, pa)) => x.conv_tree_rows_raw(&cw, 1, &conv_st, [sl, po, pa]),
            None => x.conv_rows_dynamic(&cw, 1, &conv_st, [sl, po]),
        };
        let q = c.matmul(&wq).reshape([Rows, Heads, HeadDim]);
        let k = c.matmul(&wk).reshape([Rows, Heads, HeadDim]);
        let v = c.matmul(&wv).reshape([Rows, Heads, HeadDim]);
        let dc = c
            .matmul(&wd)
            .reshape([Rows, Heads, HeadDim])
            .act(Act::Sigmoid)
            .scale(-0.5);
        let rt = c.matmul(&wr).act(Act::Sigmoid);
        let d = match tree {
            Some((_, pa)) => {
                m.delta_tree_rows(0.5, &delta_st, [&q, &k, &v], [&dc, &rt], [sl, po, pa])
            }
            None => m.delta_rows(0.5, &delta_st, [&q, &k, &v], [&dc, &rt], [sl, po]),
        };
        let (ka, va) = (k.append(&kv_k, [sl, po]), v.append(&kv_v, [sl, po]));
        let a = match tree {
            Some((meta, _)) => m.attend_tree_rows(
                Mask::Causal,
                0.5,
                [&q, &ka, &va],
                [sl, po],
                [None, None],
                meta,
            ),
            None => m.attend_rows(Mask::Causal, 0.5, [&q, &ka, &va], [sl, po], None),
        };
        d.add(&a).reshape([Rows, Hidden]).matmul(&lm)
    };
    let e0 = m.entry_many(
        EntryKind::Step,
        &[
            port(Role::Tokens, &[Rows]),
            port(Role::Positions, &[Rows]),
            port(Role::Slots, &[Rows]),
        ],
    );
    let o0 = layer(&e0[0], &e0[2], &e0[1], None);
    let _ = m.finish([(Role::Logits, &o0)]);
    let e1 = m.entry_many(
        EntryKind::Step,
        &[
            port(Role::Tokens, &[Rows]),
            port(Role::Positions, &[Rows]),
            port(Role::Slots, &[Rows]),
            port(Role::RopePositions, &[Rows]),
            Port {
                role: Role::TreeMeta,
                ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(3)], DType::U32),
            },
            port(Role::TreeParents, &[Rows]),
        ],
    );
    let o1 = layer(&e1[0], &e1[2], &e1[1], Some((&e1[4], &e1[5])));
    let _ = m.finish([(Role::Logits, &o1)]);
    let [cs, csrc, cdst] = m.entry(
        EntryKind::Step,
        [
            port(Role::Slots, &[Rows]),
            port(Role::CompactSrc, &[Rows]),
            port(Role::CompactDst, &[Rows]),
        ],
    );
    let c0 = m.compact_kept(&kv_k, &cs, &csrc, &cdst);
    let c1 = m.compact_kept(&kv_v, &cs, &csrc, &cdst);
    m.finish([(Role::CompactDst, &c0), (Role::CompactDst, &c1)])
}

pub fn stateful_tree_verify() {
    use tessera_engine::Error;
    let g = stateful_tree_graph();
    let (w, ctx) = (weights(&g, &mut Noise(41)), 32usize);
    let settings = Settings {
        backend: tessera_lower::Pick::Cpu,
        ..Default::default()
    };
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: kept::DENSE,
        ..Recipe::default()
    };
    let (prompt, base) = ([3u32, 9, 4, 11, 2, 7], 6u32);
    let parents = [-1i32, 0, 0, 1, 1, 2, 4];
    let depths = [0u32, 1, 1, 2, 2, 2, 3];
    let tokens = [5u32, 12, 14, 1, 8, 6, 13];
    let tr = rows_at(&tokens, base);
    let rp: Vec<u32> = depths.iter().map(|&d| base + d).collect();
    let meta = tree_meta(base, &parents);
    let hp = vec![Pick::Host; tokens.len()];
    let mut eng = open_engine(&g, &w, ctx, &recipe, &settings);
    assert!(eng.stateful() && eng.has_tree_verify());
    eng.fill(&rows_at(&prompt, 0)).unwrap();
    // Reject trees wider than 64 nodes before lowering.
    let too_many: Vec<Row> = (0..65).map(|i| row(0, i % 16, i % 32)).collect();
    let err = eng.step_tree_verify(
        &too_many,
        &vec![0; 65],
        &vec![0; 65 * 3],
        &vec![Pick::Host; 65],
        false,
    );
    assert!(matches!(err, Err(Error::Rows)));
    let (VerifyOut::Logits(tl, vocab), _) =
        eng.step_tree_verify(&tr, &rp, &meta, &hp, false).unwrap()
    else {
        panic!("expected host logits");
    };
    let branches: [&[usize]; 3] = [&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]];
    let mut ref_a = None;
    for (bi, &path) in branches.iter().enumerate() {
        let mut re = open_engine(&g, &w, ctx, &recipe, &settings);
        re.fill(&rows_at(&prompt, 0)).unwrap();
        for (d, &node) in path.iter().enumerate() {
            let (rl, _) = re
                .last_logits(&[row(0, tokens[node], base + d as u32)])
                .unwrap();
            let le = max_diff(&tl[node * vocab..(node + 1) * vocab], &rl);
            assert!(le <= 1e-4, "branch {bi} node {node}: diff={le}");
        }
        if bi == 0 {
            ref_a = Some(re);
        }
    }
    // Commit branch A, compact KV, then check follow-up tokens.
    let keep_a = [true, true, false, false, true, false, true];
    eng.commit_rows(&keep_a).unwrap();
    let (s4, d4) = (
        [base, base + 1, base + 4, base + 6],
        [base, base + 1, base + 2, base + 3],
    );
    eng.compact_kv(&[0; 4], &s4, &d4).unwrap();
    let mut ref_a = ref_a.unwrap();
    for (k, &tok) in [10u32, 15, 4].iter().enumerate() {
        let r = [row(0, tok, base + 4 + k as u32)];
        let ((gl, _), (wl, _)) = (eng.last_logits(&r).unwrap(), ref_a.last_logits(&r).unwrap());
        assert!(max_diff(&gl, &wl) <= 1e-4 && argmax_rows(&gl, vocab) == argmax_rows(&wl, vocab));
    }
    // Compacting KV before commit marks verified state stale.
    let mut stale = open_engine(&g, &w, ctx, &recipe, &settings);
    stale.fill(&rows_at(&prompt, 0)).unwrap();
    stale.step_tree_verify(&tr, &rp, &meta, &hp, false).unwrap();
    stale.compact_kv(&[0; 4], &s4, &d4).unwrap();
    assert!(matches!(stale.commit_rows(&keep_a), Err(Error::Wire)));
}
