//! Tree pattern matchers for `cuda_dspark_shortlist`.

use crate::dflash_shortlist::{DS_THREADS, DSparkShortlist, Kind, ShortlistCfg};
use crate::kit::{all_fixed, form_bf16};
use tessera_graph::{Act, DType, Op, Select, Stage, View};
use tessera_lower::form::{plain, writable};
use tessera_lower::{Compute, Draft, T, Term, Tree, sites};

const MAX_DIM: usize = (u32::MAX as usize) - DS_THREADS * 8;

fn pack_u16(bits: &[bool]) -> u16 {
    bits.iter()
        .enumerate()
        .fold(0u16, |acc, (i, &b)| acc | (u16::from(b) << i))
}

fn bounds_ok(grid_x: usize, threads: usize, dims: &[usize]) -> bool {
    grid_x > 0
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && dims.iter().all(|&v| v <= MAX_DIM)
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn peel_reshapes_bf16(tree: &Tree, mut t: T) -> Option<(T, bool)> {
    let mut bf16 = form_bf16(tree.node(t).form)?;
    while matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
        bf16 |= form_bf16(tree.node(t).form)?;
    }
    Some((t, bf16))
}

fn match_slice1(tree: &Tree, t: T, want_start: usize, want_len: usize) -> Option<T> {
    let inner = peel_reshapes(tree, t);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &tree.node(inner).term
    else {
        return None;
    };
    (tree.eval(start)? == want_start as u64 && tree.eval(len)? == want_len as u64)
        .then_some(tree.node(inner).args[0])
}

fn match_pad_mask(
    tree: &Tree,
    t: T,
    step: usize,
    picks: usize,
    steps: usize,
    k: usize,
) -> Option<(T, usize)> {
    let pad3 = match_slice1(tree, t, step, 1)?;
    if tree.node(pad3).shape != [picks, steps, k] {
        return None;
    }
    let s2 = peel_reshapes(tree, pad3);
    let Term::Stage(Stage::Scale(hi)) = tree.node(s2).term else {
        return None;
    };
    if (hi - 1e10).abs() > 1.0 {
        return None;
    }
    let s1 = tree.node(s2).args[0];
    let Term::Stage(Stage::Scale(lo)) = tree.node(s1).term else {
        return None;
    };
    if (lo + 1e30).abs() > 1e24 {
        return None;
    }
    let mn = tree.node(s1).args[0];
    if tree.node(mn).term != Term::Stage(Stage::Min(1.0)) {
        return None;
    }
    let mx = tree.node(mn).args[0];
    if tree.node(mx).term != Term::Stage(Stage::Max(0.0)) {
        return None;
    }
    let sh = tree.node(mx).args[0];
    let Term::Stage(Stage::Shift(by)) = tree.node(sh).term else {
        return None;
    };
    if !by.is_finite() || by > 0.0 {
        return None;
    }
    let vocab = (-by).round() as usize + 1;
    if ((vocab - 1) as f32 + by).abs() > 1e-3 {
        return None;
    }
    let cf = tree.node(sh).args[0];
    if tree.node(cf).term != Term::Op(Op::Cast(DType::F32)) {
        return None;
    }
    Some((tree.node(cf).args[0], vocab))
}

struct PostInfo {
    add_t: T,
    mult: f32,
    cap: Option<f32>,
}

fn peel_post(tree: &Tree, mut t: T) -> Option<PostInfo> {
    let mut cap = None;
    if let Term::Stage(Stage::Scale(c)) = tree.node(t).term
        && c.is_finite()
        && c > 0.0
    {
        let th_t = tree.node(t).args[0];
        if !tree.root(th_t) && tree.node(th_t).term == Term::Stage(Stage::Act(Act::Tanh)) {
            let inv_t = tree.node(th_t).args[0];
            if !tree.root(inv_t)
                && let Term::Stage(Stage::Scale(inv)) = tree.node(inv_t).term
                && (inv * c - 1.0).abs() < 1e-4
            {
                cap = Some(c);
                t = tree.node(inv_t).args[0];
                if tree.root(t) {
                    return None;
                }
            }
        }
    }
    let mut mult = 1.0f32;
    if let Term::Stage(Stage::Scale(m)) = tree.node(t).term
        && m.is_finite()
    {
        mult = m;
        t = tree.node(t).args[0];
        if tree.root(t) {
            return None;
        }
    }
    if tree.node(t).term != Term::Stage(Stage::Add) || tree.node(t).args.len() != 2 {
        return None;
    }
    Some(PostInfo {
        add_t: t,
        mult,
        cap,
    })
}

fn split_add_mm(tree: &Tree, add_t: T) -> Option<(T, T)> {
    let [a0, a1] = tree.node(add_t).args[..] else {
        return None;
    };
    let is_mm = |x: T| tree.node(peel_reshapes(tree, x)).term == Term::Op(Op::Matmul);
    if is_mm(a0) {
        Some((a1, peel_reshapes(tree, a0)))
    } else if is_mm(a1) {
        Some((a0, peel_reshapes(tree, a1)))
    } else {
        None
    }
}

fn collect_leaves(
    tree: &Tree,
    t: T,
    picks: usize,
    allow_bf16: bool,
    out: &mut Vec<T>,
) -> Option<()> {
    if out.len() > MAX_DIM {
        return None;
    }
    let cur = peel_reshapes(tree, t);
    let n = tree.node(cur);
    let form_ok = if allow_bf16 {
        form_bf16(n.form).is_some()
    } else {
        n.form.name() == "f32"
    };
    if !form_ok {
        return None;
    }
    match &n.term {
        Term::Op(Op::View(View::Concat)) if n.args.len() == 2 => {
            if (n.shape.len() == 2 && n.shape[0] != picks)
                || (n.shape.len() == 1 && picks != 1)
                || n.shape.len() > 2
            {
                return None;
            }
            collect_leaves(tree, n.args[0], picks, allow_bf16, out)?;
            collect_leaves(tree, n.args[1], picks, allow_bf16, out)?;
            Some(())
        }
        Term::Op(Op::Select(Select::Take)) => {
            if tree.elements(cur) != picks {
                return None;
            }
            out.push(cur);
            Some(())
        }
        _ => None,
    }
}

fn match_anchor_tok(tree: &Tree, t: T, picks: usize) -> Option<(T, usize)> {
    let src = match_slice1(tree, t, 0, 1)?;
    let [p, block_size] = tree.node(src).shape[..] else {
        return None;
    };
    if p != picks || block_size == 0 {
        return None;
    }
    let cast_t = peel_reshapes(tree, src);
    if tree.node(cast_t).term != Term::Op(Op::Cast(DType::F32)) {
        return None;
    }
    let blk = tree.node(cast_t).args[0];
    if tree.node(blk).form.name() != "u32" || !all_fixed(tree, blk) {
        return None;
    }
    Some((blk, block_size))
}

struct WalkStep {
    cands: T,
    base: T,
    w2: T,
    w1: T,
    block_tokens: Option<(T, usize)>,
    k: usize,
    rank: usize,
    mult: f32,
    cap: Option<f32>,
    pad_vocab: Option<usize>,
    dot_bf16: bool,
    out_bf16: bool,
    emb_bf16: bool,
    w2_use_bf16: bool,
    base_use_bf16: bool,
}

fn parse_step(
    tree: &Tree,
    leaf: T,
    step: usize,
    picks: usize,
    steps: usize,
    prev_leaf: Option<T>,
) -> Option<WalkStep> {
    let [cands_s, pick_s] = tree.node(leaf).args[..] else {
        return None;
    };
    let cands_f3 = match_slice1(tree, cands_s, step, 1)?;
    let sites::Top {
        x: mut cur_s,
        rows,
        width: k,
        k: 1,
        first: 0,
        whole,
    } = tree.site(pick_s)?
    else {
        return None;
    };
    if rows != picks || k == 0 || whole != k || tree.node(cands_f3).shape != [picks, steps, k] {
        return None;
    }
    let cands_f = peel_reshapes(tree, cands_f3);
    if tree.node(cands_f).term != Term::Op(Op::Cast(DType::F32)) {
        return None;
    }
    let cands = tree.node(cands_f).args[0];
    let out_bf16 = form_bf16(tree.node(cur_s).form)?;
    let mut pad_vocab = None;
    if tree.node(cur_s).term == Term::Stage(Stage::Add) && tree.node(cur_s).args.len() == 2 {
        let [a0, a1] = tree.node(cur_s).args[..] else {
            return None;
        };
        if !tree.root(a0)
            && let Some((pc, pv)) = match_pad_mask(tree, a1, step, picks, steps, k)
            && pc == cands
        {
            pad_vocab = Some(pv);
            cur_s = a0;
        } else if !tree.root(a1)
            && let Some((pc, pv)) = match_pad_mask(tree, a0, step, picks, steps, k)
            && pc == cands
        {
            pad_vocab = Some(pv);
            cur_s = a1;
        }
    }
    let post = peel_post(tree, cur_s)?;
    let (base_s, mm_t) = split_add_mm(tree, post.add_t)?;
    if tree.compute_at(mm_t) == Compute::Exact {
        return None;
    }
    let dot_bf16 = form_bf16(tree.node(mm_t).form)?;
    let [emb_t, w2_s] = tree.node(mm_t).args[..] else {
        return None;
    };
    let mut base_use_bf16 = form_bf16(tree.node(base_s).form)?;
    let mut w2_use_bf16 = form_bf16(tree.node(w2_s).form)?;
    let (emb, mut emb_bf16) = peel_reshapes_bf16(tree, emb_t)?;
    let base_3 = match_slice1(tree, base_s, step, 1)?;
    if tree.node(base_3).shape != [picks, steps, k] {
        return None;
    }
    let (base, b3_bf16) = peel_reshapes_bf16(tree, base_3)?;
    base_use_bf16 |= b3_bf16;
    let w2_4 = match_slice1(tree, w2_s, step, 1)?;
    let [wp, ws, wk, rank] = tree.node(w2_4).shape[..] else {
        return None;
    };
    if wp != picks || ws != steps || wk != k {
        return None;
    }
    let (w2, w2_4_bf16) = peel_reshapes_bf16(tree, w2_4)?;
    w2_use_bf16 |= w2_4_bf16;
    let (w1, block_tokens) = if let Some(prev) = prev_leaf {
        if tree.node(emb).term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let [w1, tok_u] = tree.node(emb).args[..] else {
            return None;
        };
        let tok_c = peel_reshapes(tree, tok_u);
        if tree.node(tok_c).term != Term::Op(Op::Cast(DType::U32)) {
            return None;
        }
        if peel_reshapes(tree, tree.node(tok_c).args[0]) != prev {
            return None;
        }
        (w1, None)
    } else {
        let emb_g3 = match_slice1(tree, emb, 0, 1)?;
        let [p, block_size, r] = tree.node(emb_g3).shape[..] else {
            return None;
        };
        if p != picks || block_size == 0 || r != rank {
            return None;
        }
        let (g_t, g_bf16) = peel_reshapes_bf16(tree, emb_g3)?;
        emb_bf16 |= g_bf16;
        if tree.node(g_t).term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let [w1, blk] = tree.node(g_t).args[..] else {
            return None;
        };
        (w1, Some((blk, block_size)))
    };
    Some(WalkStep {
        cands,
        base,
        w2,
        w1,
        block_tokens,
        k,
        rank,
        mult: post.mult,
        cap: post.cap,
        pad_vocab,
        dot_bf16,
        out_bf16,
        emb_bf16,
        w2_use_bf16,
        base_use_bf16,
    })
}

fn match_gumbel_add(tree: &Tree, t: T, picks: usize, steps: usize) -> Option<(T, T)> {
    let cur = peel_reshapes(tree, t);
    if tree.node(cur).term != Term::Stage(Stage::Add) || tree.node(cur).args.len() != 2 {
        return None;
    }
    let check_zero = |z: T| -> Option<T> {
        let exp = peel_reshapes(tree, z);
        let Term::Op(Op::View(View::Expand { axis: 1, to })) = &tree.node(exp).term else {
            return None;
        };
        if tree.eval(to)? != steps as u64 {
            return None;
        }
        let sc = peel_reshapes(tree, tree.node(exp).args[0]);
        let Term::Stage(Stage::Scale(s)) = tree.node(sc).term else {
            return None;
        };
        if s != 0.0 {
            return None;
        }
        let sl = match_slice1(tree, tree.node(sc).args[0], 0, 1)?;
        let cf = peel_reshapes(tree, sl);
        if tree.node(cf).term != Term::Op(Op::Cast(DType::F32)) {
            return None;
        }
        let g = tree.node(cf).args[0];
        let ok = tree.node(g).form.name() == "u32"
            && tree.node(g).shape == [picks, 8]
            && all_fixed(tree, g);
        ok.then_some(g)
    };
    let [a0, a1] = tree.node(cur).args[..] else {
        return None;
    };
    if let Some(g) = check_zero(a1) {
        Some((a0, g))
    } else {
        check_zero(a0).map(|g| (a1, g))
    }
}

/// Matches the full sequential Top-K shortlist Markov walk at `ids`.
pub(crate) fn match_walk(tree: &Tree, at: T, cfg: ShortlistCfg) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Cast(DType::U32)) || !all_fixed(tree, at) {
        return None;
    }
    let raw_inner = peel_reshapes(tree, n.args[0]);
    let (inner, gumbel_in) = if tree.node(raw_inner).term == Term::Stage(Stage::Add)
        && tree.node(raw_inner).args.len() == 2
    {
        let [a0, a1] = tree.node(raw_inner).args[..] else {
            return None;
        };
        let try_side = |ids_side: T| -> Option<(T, T)> {
            let ids_inner = peel_reshapes(tree, ids_side);
            let picks = match tree.node(ids_inner).shape.as_slice() {
                [p, _] => *p,
                [_] => 1,
                _ => return None,
            };
            if picks == 0 {
                return None;
            }
            let total = tree.elements(ids_inner);
            if total == 0 || !total.is_multiple_of(picks) {
                return None;
            }
            let steps = total / picks;
            let (_, g) = match_gumbel_add(tree, raw_inner, picks, steps)?;
            Some((ids_inner, g))
        };
        if let Some((i, g)) = try_side(a0) {
            (i, Some(g))
        } else if let Some((i, g)) = try_side(a1) {
            (i, Some(g))
        } else {
            return None;
        }
    } else {
        (raw_inner, None)
    };
    let picks = match tree.node(inner).shape.as_slice() {
        [p, _] => *p,
        [_] => 1,
        _ => return None,
    };
    if picks == 0 {
        return None;
    }
    let mut leaves = Vec::new();
    collect_leaves(tree, inner, picks, gumbel_in.is_some(), &mut leaves)?;
    let steps = leaves.len();
    if steps == 0 || steps > MAX_DIM {
        return None;
    }
    let out_len = picks.checked_mul(steps)?;
    let s0 = parse_step(tree, leaves[0], 0, picks, steps, None)?;
    if gumbel_in.is_some() && s0.k > 512 {
        return None;
    }
    let (blk, block_size) = s0.block_tokens?;
    for (i, &leaf) in leaves.iter().enumerate().skip(1) {
        let si = parse_step(tree, leaf, i, picks, steps, Some(leaves[i - 1]))?;
        if si.cands != s0.cands
            || si.base != s0.base
            || si.w2 != s0.w2
            || si.w1 != s0.w1
            || si.k != s0.k
            || si.rank != s0.rank
            || si.mult.to_bits() != s0.mult.to_bits()
            || si.cap.map(f32::to_bits) != s0.cap.map(f32::to_bits)
            || si.pad_vocab != s0.pad_vocab
            || si.dot_bf16 != s0.dot_bf16
            || si.out_bf16 != s0.out_bf16
            || si.emb_bf16 != s0.emb_bf16
            || si.w2_use_bf16 != s0.w2_use_bf16
            || si.base_use_bf16 != s0.base_use_bf16
        {
            return None;
        }
    }
    let [vocab, rank] = tree.node(s0.w1).shape[..] else {
        return None;
    };
    if rank != s0.rank || rank == 0 || vocab == 0 || tree.share(s0.w1).is_some() {
        return None;
    }
    if let Some(pv) = s0.pad_vocab
        && pv != vocab
    {
        return None;
    }
    let (w2_in, fused_w2, w2_gather_bf16) = if tree.node(s0.w2).term
        == Term::Op(Op::Select(Select::Gather))
        && let [w2_tbl, idx] = tree.node(s0.w2).args[..]
        && peel_reshapes(tree, idx) == s0.cands
        && tree.share(w2_tbl).is_none()
        && tree.node(w2_tbl).shape == [vocab, rank]
        && all_fixed(tree, w2_tbl)
        && form_bf16(plain(tree.node(w2_tbl).form)).is_some()
    {
        (w2_tbl, true, form_bf16(tree.node(s0.w2).form)?)
    } else {
        (s0.w2, false, false)
    };
    let mut inputs = vec![blk, s0.w1, w2_in, s0.base, s0.cands];
    if let Some(g) = gumbel_in {
        inputs.push(g);
    }
    let want_w2_elems = if fused_w2 {
        vocab.checked_mul(rank)?
    } else {
        out_len.checked_mul(s0.k)?.checked_mul(rank)?
    };
    if inputs.iter().any(|&t| !all_fixed(tree, t))
        || tree.node(blk).form.name() != "u32"
        || tree.node(s0.cands).form.name() != "u32"
        || tree.elements(blk) != picks.checked_mul(block_size)?
        || tree.elements(s0.cands) != out_len.checked_mul(s0.k)?
        || tree.elements(s0.base) != out_len.checked_mul(s0.k)?
        || tree.elements(w2_in) != want_w2_elems
    {
        return None;
    }
    let w1_bf16 = form_bf16(plain(tree.node(s0.w1).form))?;
    let w2_bf16 = form_bf16(plain(tree.node(w2_in).form))?;
    let base_bf16 = form_bf16(plain(tree.node(s0.base).form))?;
    let flags = pack_u16(&[
        w1_bf16,
        w2_bf16,
        base_bf16,
        s0.dot_bf16,
        s0.out_bf16,
        s0.emb_bf16 && !w1_bf16,
        (s0.w2_use_bf16 || w2_gather_bf16) && !w2_bf16,
        s0.base_use_bf16 && !base_bf16,
        s0.pad_vocab.is_some(),
        fused_w2,
        gumbel_in.is_some(),
    ]);
    let kernel = DSparkShortlist {
        kind: Kind::Walk,
        dims: [picks, block_size, steps, s0.k, rank, vocab],
        strides: [0, 0],
        flags,
        mult_bits: s0.mult.to_bits(),
        cap_bits: s0.cap.unwrap_or(0.0).to_bits(),
        cfg,
    };
    if !bounds_ok(
        picks,
        (cfg.warps as usize) * 32,
        &[picks, block_size, steps, s0.k, rank, vocab, out_len],
    ) {
        return None;
    }
    Some(vec![Draft::new(kernel, inputs, out_len)])
}

/// Matches shortlist confidence head reading `w1` via `[anchor, ids]`.
pub(crate) fn match_conf(tree: &Tree, at: T, cfg: ShortlistCfg) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Act(Act::Sigmoid)) || !all_fixed(tree, at) {
        return None;
    }
    let add_t = n.args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a0, a1] = tree.node(add_t).args[..] else {
        return None;
    };
    let (mm_t, bias) = match (
        tree.node(a0).shape.as_slice(),
        tree.node(a1).shape.as_slice(),
    ) {
        ([_, 1], [1]) => (a0, a1),
        ([1], [_, 1]) => (a1, a0),
        _ => return None,
    };
    if tree.root(mm_t)
        || tree.node(mm_t).term != Term::Op(Op::Matmul)
        || tree.compute_at(mm_t) == Compute::Exact
    {
        return None;
    }
    let [feat_t, proj] = tree.node(mm_t).args[..] else {
        return None;
    };
    let rows = tree.node(mm_t).shape[0];
    let [1, in_dim] = tree.node(proj).shape[..] else {
        return None;
    };
    if rows == 0
        || tree.elements(at) != rows
        || tree.root(feat_t)
        || tree.node(feat_t).term != Term::Op(Op::View(View::Concat))
        || tree.node(feat_t).args.len() != 2
    {
        return None;
    }
    let [draft, stacked] = tree.node(feat_t).args[..] else {
        return None;
    };
    let [dr, hidden] = tree.node(draft).shape[..] else {
        return None;
    };
    let [sr, rank] = tree.node(stacked).shape[..] else {
        return None;
    };
    if dr != rows || sr != rows || hidden == 0 || rank == 0 || hidden + rank != in_dim {
        return None;
    }
    if tree.node(stacked).term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let [w1, prev_toks] = tree.node(stacked).args[..] else {
        return None;
    };
    let [vocab, w1_r] = tree.node(w1).shape[..] else {
        return None;
    };
    if w1_r != rank || vocab == 0 || tree.share(w1).is_some() {
        return None;
    }
    if tree.node(prev_toks).term != Term::Op(Op::Cast(DType::U32)) {
        return None;
    }
    let prev_f = peel_reshapes(tree, tree.node(prev_toks).args[0]);
    let (picks, steps, block_size, blk, ids) = if tree.node(prev_f).term
        == Term::Op(Op::View(View::Concat))
        && tree.node(prev_f).args.len() == 2
    {
        let [anc_f, ids_sl] = tree.node(prev_f).args[..] else {
            return None;
        };
        let [p, st] = tree.node(prev_f).shape[..] else {
            return None;
        };
        if p == 0 || st < 2 || p.checked_mul(st) != Some(rows) {
            return None;
        }
        let (blk, block_size) = match_anchor_tok(tree, anc_f, p)?;
        let ids_2d = match_slice1(tree, ids_sl, 0, st - 1)?;
        if tree.node(ids_2d).shape != [p, st] {
            return None;
        }
        let ids_cast = peel_reshapes(tree, ids_2d);
        if tree.node(ids_cast).term != Term::Op(Op::Cast(DType::F32)) {
            return None;
        }
        let ids = tree.node(ids_cast).args[0];
        if tree.node(ids).form.name() != "u32" || tree.elements(ids) != rows {
            return None;
        }
        (p, st, block_size, blk, ids)
    } else {
        let (blk, block_size) = match_anchor_tok(tree, prev_f, rows)?;
        (rows, 1, block_size, blk, blk)
    };
    let inputs = [draft, proj, bias, w1, blk, ids];
    if inputs.iter().any(|&t| !all_fixed(tree, t))
        || tree.elements(blk) != picks.checked_mul(block_size)?
    {
        return None;
    }
    let draft_bf16 = form_bf16(plain(tree.node(draft).form))?;
    let w1_bf16 = form_bf16(plain(tree.node(w1).form))?;
    let proj_bf16 = form_bf16(plain(tree.node(proj).form))?;
    let bias_bf16 = form_bf16(plain(tree.node(bias).form))?;
    let out_bf16 = form_bf16(writable(n.form))?;
    let dot_bf16 = form_bf16(tree.node(mm_t).form)?;
    let add_bf16 = form_bf16(tree.node(add_t).form)?;
    let feat_bf16 = form_bf16(tree.node(feat_t).form)?;
    if form_bf16(tree.node(stacked).form)? != feat_bf16 && w1_bf16 != feat_bf16 {
        return None;
    }
    let flags = pack_u16(&[
        draft_bf16, w1_bf16, proj_bf16, bias_bf16, out_bf16, dot_bf16, add_bf16, feat_bf16,
    ]);
    let kernel = DSparkShortlist {
        kind: Kind::Conf,
        dims: [picks, block_size, steps, hidden, rank, vocab],
        strides: [0, 0],
        flags,
        mult_bits: 0,
        cap_bits: 0,
        cfg,
    };
    bounds_ok(
        rows,
        DS_THREADS,
        &[picks, block_size, steps, hidden, rank, in_dim, vocab, rows],
    )
    .then(|| vec![Draft::new(kernel, inputs, rows)])
}

/// Matches parent-conditioned shortlist branch scoring `base + w1[u] @ w2_s^T`.
pub(crate) fn match_branch(tree: &Tree, at: T, cfg: ShortlistCfg) -> Option<Vec<Draft>> {
    if !all_fixed(tree, at) {
        return None;
    }
    let [branches, k] = tree.node(at).shape[..] else {
        return None;
    };
    if branches == 0 || k == 0 {
        return None;
    }
    let post = peel_post(tree, at)?;
    let out_bf16 = form_bf16(writable(tree.node(at).form))?;
    let (base_t, mm_t) = split_add_mm(tree, post.add_t)?;
    if tree.compute_at(mm_t) == Compute::Exact {
        return None;
    }
    let dot_bf16 = form_bf16(tree.node(mm_t).form)?;
    let [emb_t, w2_t] = tree.node(mm_t).args[..] else {
        return None;
    };
    let (emb, emb_use_bf16) = peel_reshapes_bf16(tree, emb_t)?;
    let w2_use_bf16 = form_bf16(tree.node(w2_t).form)?;
    let base_use_bf16 = form_bf16(tree.node(base_t).form)?;
    if tree.node(emb).term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let [w1, parents] = tree.node(emb).args[..] else {
        return None;
    };
    let [vocab, rank] = tree.node(w1).shape[..] else {
        return None;
    };
    if vocab == 0
        || rank == 0
        || tree.share(w1).is_some()
        || tree.node(parents).form.name() != "u32"
        || tree.elements(parents) != branches
    {
        return None;
    }
    let (base_in, base_stride) = if matches!(
        tree.node(base_t).term,
        Term::Op(Op::View(View::Expand { axis: 0, .. }))
    ) {
        let src = tree.node(base_t).args[0];
        if tree.node(src).shape != [1, k] {
            return None;
        }
        (src, 0usize)
    } else if tree.node(base_t).shape == [branches, k] {
        (base_t, k)
    } else {
        return None;
    };
    let (w2_in, w2_stride) = if matches!(
        tree.node(w2_t).term,
        Term::Op(Op::View(View::Expand { axis: 0, .. }))
    ) {
        let src = tree.node(w2_t).args[0];
        if tree.node(src).shape != [1, k, rank] {
            return None;
        }
        (src, 0usize)
    } else if tree.node(w2_t).shape == [branches, k, rank] {
        (w2_t, k.checked_mul(rank)?)
    } else {
        return None;
    };
    let inputs = [parents, w1, w2_in, base_in];
    if inputs.iter().any(|&t| !all_fixed(tree, t)) {
        return None;
    }
    let w1_bf16 = form_bf16(plain(tree.node(w1).form))?;
    let w2_bf16 = form_bf16(plain(tree.node(w2_in).form))?;
    let base_bf16 = form_bf16(plain(tree.node(base_in).form))?;
    let flags = pack_u16(&[
        w1_bf16,
        w2_bf16,
        base_bf16,
        dot_bf16,
        out_bf16,
        emb_use_bf16 && !w1_bf16,
        w2_use_bf16 && !w2_bf16,
        base_use_bf16 && !base_bf16,
    ]);
    let out_len = branches.checked_mul(k)?;
    let kernel = DSparkShortlist {
        kind: Kind::Branch,
        dims: [branches, k, rank, vocab, 0, 0],
        strides: [base_stride, w2_stride],
        flags,
        mult_bits: post.mult.to_bits(),
        cap_bits: post.cap.unwrap_or(0.0).to_bits(),
        cfg,
    };
    bounds_ok(
        branches,
        (cfg.warps as usize) * 32,
        &[branches, k, rank, vocab, base_stride, w2_stride, out_len],
    )
    .then(|| vec![Draft::new(kernel, inputs, out_len)])
}
