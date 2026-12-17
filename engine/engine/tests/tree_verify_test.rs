//! End-to-end MLA tree-mask verification and snapshot KV compaction parity.

use tessera_engine::testing::{argmax_rows, open_engine, row};
use tessera_engine::{Engine, Error, Row};
use tessera_engine_hooks::{Hooks, Pick, VerifyOut};
use tessera_graph::{
    DType, Dim, DimExpr, DimName, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Pins, Recipe, Settings, kept};
use tessera_models::mla::{self, Config, RotatedMoe};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, weights};
use tessera_trace::{Act, Linear, Model};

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
    let pg = mla::stepper::<RotatedMoe>(&cfg);
    let pw = weights(&pg, &mut Noise(23));
    let mut plain = open_engine(&pg, &pw, ctx, &recipe, settings);
    assert!(!plain.has_tree_verify() && plain.compact_kv(&[], &[], &[]).is_err());
}

#[test]
fn mla_tree_shards() {
    use tessera_engine::split_batch;
    use tessera_graph::{
        EntryKind, MoeShard, Parts, Role, own_rows, own_rows_attn, shard_mode, trim, verify,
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

fn stateful_tree_graph() -> Graph {
    use DimName::{Context, HeadDim, Heads, Hidden, Rows, Seqs, Vocab};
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

#[test]
fn stateful_tree_verify() {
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
    let meta = make_meta(base, &parents);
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
