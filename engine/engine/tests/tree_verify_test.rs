//! End-to-end MLA tree-mask verification and snapshot KV compaction parity.

use tessera_engine::testing::{argmax_rows, open_engine, row};
use tessera_engine::{Engine, Row};
use tessera_engine_hooks::{Hooks, Pick, VerifyOut};
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Pins, Recipe, Settings, kept};
use tessera_models::glm53f;
use tessera_models::mla::{self, Config, RotatedMoe};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};

fn make_meta(base: u32, parents: &[i32]) -> Vec<u32> {
    let mut masks = vec![0u64; parents.len()];
    for (i, &p) in parents.iter().enumerate() {
        let anc = if p < 0 { 0u64 } else { masks[p as usize] };
        masks[i] = anc | (1u64 << i);
    }
    let mut out = Vec::with_capacity(parents.len() * 3);
    for m in masks {
        out.extend_from_slice(&[base, m as u32, (m >> 32) as u32]);
    }
    out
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

fn run_linear(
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

fn check_tree_layout(settings: &Settings, layout: &'static dyn tessera_lower::kept::Layout) {
    let mut cfg = Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 32);
    (cfg.stack.taps, cfg.tree_verify) = (vec![2], true);
    let g = mla::stepper::<RotatedMoe>(&cfg);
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
    let meta = make_meta(base, &parents);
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
        let (re, rl, rt) = run_linear((&g, &w, ctx), (&recipe, settings), (&prompt, &bt), tw);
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
    let pg = mla::stepper::<RotatedMoe>(&cfg);
    let pw = weights(&pg, &mut Noise(23));
    let mut plain = open_engine(&pg, &pw, ctx, &recipe, settings);
    assert!(!plain.has_tree_verify() && plain.compact_kv(&[], &[], &[]).is_err());
}

#[test]
fn mla_tree_shards() {
    use tessera_graph::{
        EntryKind, MoeShard, Parts, Role, own_rows, own_rows_attn, shard_mode, split_batch, trim,
        verify,
    };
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
    let build = |c: &Config, host: bool| {
        if host {
            mla::stepper_host_embed::<RotatedMoe>(c)
        } else {
            mla::stepper::<RotatedMoe>(c)
        }
    };
    let entry_of = |g: &Graph, role: Role| {
        g.entries
            .iter()
            .position(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
            .unwrap()
    };
    for (taps, host) in [(vec![], false), (vec![2], false), (vec![2], true)] {
        let mut cfg = Config::glm53_small();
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

#[test]
fn mla_tree_parity() {
    for settings in runs() {
        check_tree_layout(&settings, kept::DENSE);
        check_tree_layout(&settings, &kept::PAGED16);
    }
}

fn check_glm53f_layout(
    settings: &Settings,
    layout: &'static dyn tessera_lower::kept::Layout,
    prompt: &[u32],
) {
    let mut cfg = glm53f::Config::glm53f_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 32);
    (cfg.stack.taps, cfg.tree_verify) = (vec![1, 2], true);
    let g = glm53f::stepper::<glm53f::Plain>(&cfg);
    let (w, ctx) = (weights(&g, &mut Noise(37)), 32usize);
    let recipe = Recipe {
        pins: Pins::all(F32_FORM),
        kept: layout,
        ..Recipe::default()
    };
    let base = prompt.len() as u32;
    let parents = [-1i32, 0, 0, 1, 1, 2, 4];
    let depths = [0u32, 1, 1, 2, 2, 2, 3];
    let tokens = [5u32, 12, 14, 1, 8, 6, 13];
    let tr = rows_at(&tokens, base);
    let rp: Vec<u32> = depths.iter().map(|&d| base + d).collect();
    let meta = make_meta(base, &parents);
    let mut eng = open_engine(&g, &w, ctx, &recipe, settings);
    assert!(Hooks::has_tree_verify(&eng));
    eng.fill(&rows_at(prompt, 0)).unwrap();
    let hp = vec![Pick::Host; tokens.len()];
    let (out, taps) = Hooks::step_tree_verify(&mut eng, &tr, &rp, &meta, &hp).unwrap();
    let VerifyOut::Logits(tl, vocab) = out else {
        panic!("expected host logits");
    };
    let tw = cfg.stack.hidden as usize * cfg.stack.taps.len();
    let tt = taps.into_host(eng.runner(), tw).unwrap();
    let branches: [&[usize]; 3] = [&[0, 1, 4, 6], &[0, 1, 3], &[0, 2, 5]];
    let mut ref_a = None;
    for (bi, &path) in branches.iter().enumerate() {
        let bt: Vec<u32> = path.iter().map(|&i| tokens[i]).collect();
        let (re, rl, rt) = run_linear((&g, &w, ctx), (&recipe, settings), (prompt, &bt), tw);
        for (d, &node) in path.iter().enumerate() {
            let le = max_diff(&tl[node * vocab..(node + 1) * vocab], &rl[d]);
            let te = max_diff(&tt[node * tw..(node + 1) * tw], &rt[d]);
            assert!(le <= 5e-4 && te <= 5e-4, "b={base} n={node}: l={le} t={te}");
        }
        if bi == 0 {
            ref_a = Some(re);
        }
    }
    // Check greedy Pick::Top and all-true chain commit path.
    let mut top = open_engine(&g, &w, ctx, &recipe, settings);
    top.fill(&rows_at(prompt, 0)).unwrap();
    let tp = vec![Pick::Top; tokens.len()];
    let (tout, _) = top.step_tree_verify(&tr, &rp, &meta, &tp, false).unwrap();
    let VerifyOut::Ids(tids) = tout else {
        panic!("expected greedy ids");
    };
    assert_eq!(tids, argmax_rows(&tl, vocab));
    // Commit accepted branch A before compacting DSA KV cache.
    let keep_a = [true, true, false, false, true, false, true];
    eng.commit_rows(&keep_a).unwrap();
    let (s4, d4) = (
        [base, base + 1, base + 4, base + 6],
        [base, base + 1, base + 2, base + 3],
    );
    Hooks::compact_kv(&mut eng, &[0; 4], &s4, &d4).unwrap();
    let mut ref_a = ref_a.unwrap();
    for (k, &tok) in [10u32, 15, 4, 7].iter().enumerate() {
        let r = [row(0, tok, base + 4 + k as u32)];
        let ((gl, _), (wl, _)) = (eng.last_logits(&r).unwrap(), ref_a.last_logits(&r).unwrap());
        let best = |l: &[f32]| argmax_rows(l, l.len());
        assert!(max_diff(&gl, &wl) <= 5e-4 && best(&gl) == best(&wl));
    }
    // Run a second tree round across group boundaries.
    let b2 = base + 8;
    let p2 = [-1i32, 0, 0, 1, 2];
    let r2 = [b2, b2 + 1, b2 + 1, b2 + 2, b2 + 2];
    let t2 = [2u32, 9, 3, 14, 1];
    let m2 = make_meta(b2, &p2);
    let hp2 = vec![Pick::Host; t2.len()];
    let (o2, _) = Hooks::step_tree_verify(&mut eng, &rows_at(&t2, b2), &r2, &m2, &hp2).unwrap();
    let VerifyOut::Logits(tl2, _) = o2 else {
        panic!("expected round 2 logits");
    };
    for (d, &nd) in [0usize, 1, 3].iter().enumerate() {
        let (rl, _) = ref_a.last_logits(&[row(0, t2[nd], b2 + d as u32)]).unwrap();
        let le = max_diff(&tl2[nd * vocab..(nd + 1) * vocab], &rl);
        assert!(le <= 5e-4, "r2 b={b2} n={nd}: l={le}");
    }
    eng.commit_rows(&[true, true, false, true, false]).unwrap();
    Hooks::compact_kv(
        &mut eng,
        &[0; 3],
        &[b2, b2 + 1, b2 + 3],
        &[b2, b2 + 1, b2 + 2],
    )
    .unwrap();
    for (k, &tok) in [6u32, 11].iter().enumerate() {
        let r = [row(0, tok, b2 + 3 + k as u32)];
        let ((gl, _), (wl, _)) = (eng.last_logits(&r).unwrap(), ref_a.last_logits(&r).unwrap());
        assert!(max_diff(&gl, &wl) <= 5e-4);
    }
}

#[test]
fn glm53f_tree_parity() {
    let dense = [3u32, 9, 4, 11, 2, 7];
    let sparse = [3u32, 9, 4, 11, 2, 7, 1, 8, 5, 12];
    for settings in runs() {
        check_glm53f_layout(&settings, kept::DENSE, &dense);
        check_glm53f_layout(&settings, &kept::PAGED16, &dense);
        check_glm53f_layout(&settings, kept::DENSE, &sparse);
        check_glm53f_layout(&settings, &kept::PAGED16, &sparse);
    }
}

#[test]
fn glm53f_tree_shards() {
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
