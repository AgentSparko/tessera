//! Tree pattern matchers for `cuda_dspark_markov`.

use crate::dflash_markov::{DSparkMarkov, Kind, MAX_STEPS, MAX_WIDTH, MarkovCfg, base};
use crate::kit::{all_fixed, flag_bf16, form_bf16, match_u32_leaves, pack_flags, peel_reshapes};
use tessera_graph::{Act, DType, Op, Select, Stage, View};
use tessera_lower::form::{plain, writable};
use tessera_lower::{Compute, Draft, Extent, Read, T, Term, Tree, sites};

type StepAdd = (T, T, T, usize, usize, usize, u8);

fn bounds_ok(grid_x: usize, threads: usize, counts: &[usize]) -> bool {
    grid_x > 0
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

fn match_slice1(tree: &Tree, t: T, want_start: usize, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &n.term
    else {
        return None;
    };
    (*tree.eval(start).as_ref()? as usize == want_start
        && *tree.eval(len).as_ref()? as usize == want_len
        && tree.node(n.args[0]).form.name() == n.form.name())
    .then_some(n.args[0])
}

/// Matches `w1.gather(block_tokens).reshape([P, B, R]).slice(1, 0, 1)`.
pub(crate) fn match_anchor(tree: &Tree, at: T, tune: base::Tune) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &n.term
    else {
        return None;
    };
    if n.shape.len() != 3 || tree.eval(start)? != 0 || tree.eval(len)? != 1 || !all_fixed(tree, at)
    {
        return None;
    }
    let root_reshape = !tree.root(at)
        && tree.users(at).iter().copied().any(|u| {
            tree.root(u)
                && matches!(tree.node(u).term, Term::Op(Op::View(View::Reshape(_))))
                && tree.node(u).args.as_slice() == [at]
                && tree.node(u).form.name() == n.form.name()
        });
    if !tree.root(at) && !root_reshape {
        return None;
    }
    let [picks, _, rank] = n.shape[..] else {
        return None;
    };
    let inner = n.args[0];
    if tree.root(inner) || tree.node(inner).shape.len() != 3 || !all_fixed(tree, inner) {
        return None;
    }
    let [ip, block, ir] = tree.node(inner).shape[..] else {
        return None;
    };
    if ip != picks || ir != rank || block < 2 || rank == 0 || !rank.is_multiple_of(4) {
        return None;
    }
    let g_t = peel_reshapes(tree, inner);
    if tree.root(g_t) || tree.node(g_t).term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let [table, ids] = tree.node(g_t).args[..] else {
        return None;
    };
    if tree.node(g_t).form.name() != tree.node(inner).form.name()
        || tree.node(ids).form.name() != "u32"
        || tree.node(table).shape.len() != 2
        || tree.node(table).shape[1] != rank
        || !all_fixed(tree, table)
        || !all_fixed(tree, ids)
    {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let out_len = picks.checked_mul(rank)?;
    if tree.elements(ids) != pb || rank > MAX_WIDTH {
        return None;
    }
    let vocab = tree.node(table).shape[0];
    let first = tree.share(table).and_then(|s| s.first_axis0()).unwrap_or(0);
    let flags = pack_flags(&[
        form_bf16(tree.node(table).form)?,
        form_bf16(writable(n.form))?,
        form_bf16(tree.node(g_t).form)?,
    ]);
    let k = DSparkMarkov {
        kind: Kind::Anchor,
        dims: [picks, block, rank, 0],
        first,
        whole: vocab,
        n_reads: 2,
        flags,
        p_tile: 0,
        tune,
    };
    bounds_ok(
        k.grid_x(),
        k.kind.threads(),
        &[picks, block, rank, vocab, first, pb],
    )
    .then(|| vec![Draft::new(k, [table, ids], out_len)])
}

fn match_step_add(tree: &Tree, x: T, picks: usize, width: usize) -> Option<StepAdd> {
    if picks == 0 || width < 512 {
        return None;
    }
    let xn = tree.node(x);
    if xn.term != Term::Stage(Stage::Add) || xn.args.len() != 2 {
        return None;
    }
    let out_bf16 = form_bf16(xn.form)?;
    let [a, b] = xn.args[..] else {
        return None;
    };
    for (mm_t, base_t) in [(a, b), (b, a)] {
        if tree.root(mm_t)
            || tree.node(mm_t).term != Term::Op(Op::Matmul)
            || tree.compute_at(mm_t) == Compute::Exact
        {
            continue;
        }
        let mm = tree.node(mm_t);
        let [emb, w2] = mm.args[..] else {
            continue;
        };
        if tree.node(w2).form.name() != "bf16"
            || tree.node(w2).shape.len() != 2
            || tree.node(w2).shape[0] != width
            || !all_fixed(tree, emb)
            || !all_fixed(tree, w2)
        {
            continue;
        }
        let rank = tree.node(w2).shape[1];
        if rank == 0
            || rank > 1024
            || !rank.is_multiple_of(8)
            || tree.node(emb).shape != [picks, rank]
        {
            continue;
        }
        let Some(emb_bf16) = form_bf16(tree.node(emb).form) else {
            continue;
        };
        if !emb_bf16 {
            continue;
        }
        let Some(dot_bf16) = form_bf16(mm.form) else {
            continue;
        };
        let sl_t = peel_reshapes(tree, base_t);
        let (base_src, n_steps, step_idx) = if !tree.root(sl_t)
            && let Term::Op(Op::View(View::Slice {
                axis: 1,
                start,
                len,
            })) = &tree.node(sl_t).term
            && tree.eval(len) == Some(1)
            && let Some(st) = tree.eval(start).map(|v| v as usize)
            && let parent = tree.node(sl_t).args[0]
            && tree.node(parent).form.name() == tree.node(sl_t).form.name()
            && tree.node(parent).shape.len() == 3
            && tree.node(parent).shape[0] == picks
            && tree.node(parent).shape[2] == width
            && st < tree.node(parent).shape[1]
            && all_fixed(tree, parent)
        {
            let ns = tree.node(parent).shape[1];
            let src = peel_reshapes(tree, parent);
            if tree.elements(src) == picks * ns * width && all_fixed(tree, src) {
                (src, ns, st)
            } else {
                (base_t, 1, 0)
            }
        } else {
            (base_t, 1, 0)
        };
        if !all_fixed(tree, base_src)
            || tree.elements(base_src) != picks * n_steps * width
            || (n_steps == 1
                && tree.node(base_src).shape != [picks, width]
                && !(picks == 1 && tree.node(base_src).shape == [width]))
        {
            continue;
        }
        let Some(base_bf16) = form_bf16(tree.node(base_src).form) else {
            continue;
        };
        let sflags = pack_flags(&[emb_bf16, base_bf16, dot_bf16, out_bf16]);
        return Some((emb, w2, base_src, rank, n_steps, step_idx, sflags));
    }
    None
}

fn build_argmax(
    tree: &Tree,
    (x, x_sole): (T, bool),
    (rows, width, first, whole): (usize, usize, usize, usize),
    flags: u8,
    pair: bool,
    cfg: MarkovCfg,
    tune: base::Tune,
) -> Option<Vec<Draft>> {
    if rows == 0 || width == 0 || width > MAX_WIDTH {
        return None;
    }
    let out_len = if pair { rows.checked_mul(2)? } else { rows };
    let reduce_kind = if pair { Kind::ReducePair } else { Kind::Reduce };
    if cfg.step_fuse
        && x_sole
        && let Some((emb, w2, base_src, rank, n_steps, step_idx, sflags)) =
            match_step_add(tree, x, rows, width)
    {
        let parts = width
            .div_ceil(128)
            .max(48)
            .min(cfg.step_parts)
            .clamp(1, width);
        let scratch_len = rows.checked_mul(parts)?.checked_mul(2)?;
        let sp = DSparkMarkov {
            kind: Kind::StepPeaks,
            dims: [rows, width, rank, parts],
            first: step_idx,
            whole: n_steps,
            n_reads: 3,
            flags: sflags,
            p_tile: cfg.step_p_tile.clamp(1, 16) as u8,
            tune,
        };
        let reduce = DSparkMarkov {
            kind: reduce_kind,
            dims: [rows, width, parts, 0],
            first,
            whole,
            n_reads: 1,
            flags,
            p_tile: 0,
            tune,
        };
        let ok = bounds_ok(
            sp.grid_x(),
            sp.kind.threads(),
            &[rows, width, rank, parts, n_steps, step_idx, scratch_len],
        ) && bounds_ok(
            reduce.grid_x(),
            reduce.kind.threads(),
            &[rows, width, parts, first, whole],
        );
        if ok {
            return Some(vec![
                Draft::new(
                    sp,
                    [Read::Node(emb), Read::Node(w2), Read::Node(base_src)],
                    scratch_len,
                ),
                Draft::new(reduce, [Read::Draft(0)], out_len),
            ]);
        }
    }
    if !(pair || flag_bf16(flags, 0)) {
        return None;
    }
    if width <= cfg.single_max {
        let kind = if pair { Kind::ArgmaxPair } else { Kind::Argmax };
        let k = DSparkMarkov {
            kind,
            dims: [rows, width, 0, 0],
            first,
            whole,
            n_reads: 1,
            flags,
            p_tile: 0,
            tune,
        };
        return bounds_ok(k.grid_x(), k.kind.threads(), &[rows, width, first, whole])
            .then(|| vec![Draft::new(k, [x], out_len)]);
    }
    let max_parts = if width.is_multiple_of(4) {
        width / 4
    } else {
        width
    };
    let parts = cfg.peaks_parts.min(max_parts).max(1);
    let scratch_len = rows.checked_mul(parts)?.checked_mul(2)?;
    let peaks = DSparkMarkov {
        kind: Kind::Peaks,
        dims: [rows, width, parts, 0],
        first: 0,
        whole: 0,
        n_reads: 1,
        flags,
        p_tile: 0,
        tune,
    };
    let reduce = DSparkMarkov {
        kind: reduce_kind,
        dims: [rows, width, parts, 0],
        first,
        whole,
        n_reads: 1,
        flags,
        p_tile: 0,
        tune,
    };
    let ok = bounds_ok(
        peaks.grid_x(),
        peaks.kind.threads(),
        &[rows, width, parts, first, whole, scratch_len],
    ) && bounds_ok(
        reduce.grid_x(),
        reduce.kind.threads(),
        &[rows, width, parts],
    );
    ok.then(|| {
        vec![
            Draft::new(peaks, [Read::Node(x)], scratch_len),
            Draft::new(reduce, [Read::Draft(0)], out_len),
        ]
    })
}

/// Strips an out-of-range `-inf` pad around `Take(x, idx)`.
fn unpad_val(tree: &Tree, t: T, idx_f: T) -> (T, Option<(T, f32)>) {
    let n = tree.node(t);
    let (Term::Stage(Stage::Add), [raw, p]) = (&n.term, &n.args[..]) else {
        return (t, None);
    };
    let mut p = *p;
    for s in [Stage::Scale(1e10), Stage::Scale(-1e30)] {
        if tree.root(p) || tree.node(p).term != Term::Stage(s) {
            return (t, None);
        }
        p = tree.node(p).args[0];
    }
    if !tree.root(p) && tree.node(p).term == Term::Stage(Stage::Min(1.0)) {
        p = tree.node(p).args[0];
    }
    if tree.root(p) || tree.node(p).term != Term::Stage(Stage::Max(0.0)) {
        return (t, None);
    }
    p = tree.node(p).args[0];
    if !tree.root(p)
        && !tree.root(*raw)
        && let Term::Stage(Stage::Shift(b)) = tree.node(p).term
        && tree.node(p).args == [idx_f]
    {
        (*raw, Some((p, b)))
    } else {
        (t, None)
    }
}

/// Matches `shard_topk_from` pre-`AllGather` `[val, global_idx_f]` pair.
pub(crate) fn match_argmax_pair(
    tree: &Tree,
    at: T,
    cfg: MarkovCfg,
    tune: base::Tune,
) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::View(View::Concat))
        || n.args.len() != 2
        || n.form.name() != "f32"
        || n.shape.len() != 3
        || n.shape[1] != 1
        || n.shape[2] != 2
        || !all_fixed(tree, at)
    {
        return None;
    }
    let rows = n.shape[0];
    let v_t = peel_reshapes(tree, n.args[0]);
    let (mut idx_user, mut i_t) = (at, n.args[1]);
    while matches!(tree.node(i_t).term, Term::Op(Op::View(View::Reshape(_)))) {
        if tree.root(i_t) {
            return None;
        }
        idx_user = i_t;
        i_t = tree.node(i_t).args[0];
    }
    if tree.root(v_t) {
        return None;
    }
    let out_bf16 = form_bf16(tree.node(v_t).form)?;
    let (v_t, pad) = unpad_val(tree, v_t, i_t);
    let bias = match pad {
        None => (!tree.root(i_t)).then_some(None)?,
        Some((shift_t, b)) => {
            let users = tree.users(i_t);
            let is_out = tree.outputs.iter().any(|(o, _)| *o == i_t);
            let only_pair = !is_out
                && users.len() == 2
                && users.contains(&shift_t)
                && users.contains(&idx_user);
            only_pair.then_some(Some(b))?
        }
    };
    let v_n = tree.node(v_t);
    let i_n = tree.node(i_t);
    if v_n.term != Term::Op(Op::Select(Select::Take))
        || form_bf16(v_n.form) != Some(out_bf16)
        || i_n.term != Term::Op(Op::Cast(DType::F32))
        || i_n.form.name() != "f32"
    {
        return None;
    }
    let [x, idx_t] = v_n.args[..] else {
        return None;
    };
    if peel_reshapes(tree, i_n.args[0]) != idx_t || !all_fixed(tree, x) {
        return None;
    }
    let sites::Top {
        x: tx,
        rows: trows,
        width,
        k: 1,
        first,
        whole,
    } = tree.site(idx_t)?
    else {
        return None;
    };
    if tx != x
        || trows != rows
        || tree.row_share(x).0 != first
        || bias.is_some_and(|b| b != -((whole.saturating_sub(1)) as f32))
    {
        return None;
    }
    let x_users = tree.users(x);
    let x_sole = !tree.outputs.iter().any(|(o, _)| *o == x)
        && x_users.len() == 2
        && x_users.contains(&v_t)
        && x_users.contains(&idx_t);
    let flags = pack_flags(&[form_bf16(tree.node(x).form)?, out_bf16]);
    build_argmax(
        tree,
        (x, x_sole),
        (rows, width, first, whole),
        flags,
        true,
        cfg,
        tune,
    )
}

/// Matches BF16 `TopK(1)` or Markov `base + emb @ w2` argmax.
pub(crate) fn match_argmax(
    tree: &Tree,
    at: T,
    cfg: MarkovCfg,
    tune: base::Tune,
) -> Option<Vec<Draft>> {
    if !all_fixed(tree, at) {
        return None;
    }
    let sites::Top {
        x,
        rows,
        width,
        k: 1,
        first,
        whole,
    } = tree.site(at)?
    else {
        return None;
    };
    if width <= 512 || !all_fixed(tree, x) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let x_sole = !tree.outputs.iter().any(|(o, _)| *o == x) && tree.users(x) == [at];
    if !x_bf16 && !(cfg.step_fuse && x_sole && match_step_add(tree, x, rows, width).is_some()) {
        return None;
    }
    build_argmax(
        tree,
        (x, x_sole),
        (rows, width, first, whole),
        u8::from(x_bf16),
        false,
        cfg,
        tune,
    )
}

type WinnerPad = (f32, bool, bool);

/// Unwraps optional `Concat(all_idx_f, pad_col)` around gathered indices.
fn unwrap_idx_ext(
    tree: &Tree,
    idx_in: T,
    rows: usize,
    ranks: usize,
) -> Option<(T, Option<WinnerPad>)> {
    let n = tree.node(idx_in);
    if n.term != Term::Op(Op::View(View::Concat)) {
        return Some((idx_in, None));
    }
    let [all_idx_f, pad_col] = n.args[..] else {
        return None;
    };
    if n.shape != [rows, ranks + 1]
        || tree.node(all_idx_f).form.name() != "f32"
        || tree.node(all_idx_f).shape != [rows, ranks]
        || tree.root(pad_col)
    {
        return None;
    }
    let pad_bf16 = form_bf16(tree.node(pad_col).form)?;
    let Term::Stage(Stage::Shift(pad_id)) = tree.node(pad_col).term else {
        return None;
    };
    let sc = tree.node(pad_col).args[0];
    if tree.root(sc) || tree.node(sc).term != Term::Stage(Stage::Scale(0.0)) {
        return None;
    }
    let first_idx = tree.node(sc).args[0];
    let fn_ = tree.node(first_idx);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &fn_.term
    else {
        return None;
    };
    if tree.root(first_idx)
        || tree.eval(start)? != 0
        || tree.eval(len)? != 1
        || fn_.args[0] != all_idx_f
    {
        return None;
    }
    let first_bf16 = form_bf16(fn_.form)?;
    let is_out = tree.outputs.iter().any(|(o, _)| *o == all_idx_f);
    let users = tree.users(all_idx_f);
    let only_pair =
        !is_out && users.len() == 2 && users.contains(&idx_in) && users.contains(&first_idx);
    only_pair.then_some((all_idx_f, Some((pad_id, pad_bf16, first_bf16))))
}

/// Peels reshapes, optionally allowing `t` to be a root.
fn peel_inner_reshapes(tree: &Tree, mut t: T, skip_first: bool) -> Option<T> {
    let mut first = skip_first;
    while matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        if !first && tree.root(t) {
            return None;
        }
        first = false;
        t = tree.node(t).args[0];
    }
    if !first && tree.root(t) {
        return None;
    }
    Some(t)
}

/// Matches `shard_topk_from` post-`AllGather` global winner extraction.
pub(crate) fn match_winner(tree: &Tree, at: T, tune: base::Tune) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Cast(DType::U32)) || !all_fixed(tree, at) {
        return None;
    }
    let tk_t = peel_reshapes(tree, n.args[0]);
    if tree.root(tk_t) {
        return None;
    }
    let tk = tree.node(tk_t);
    if tk.term != Term::Op(Op::Select(Select::Take)) || tk.form.name() != "f32" {
        return None;
    }
    let [idx_in, pick_t] = tk.args[..] else {
        return None;
    };
    if tree.root(pick_t) || tree.root(idx_in) || tree.node(idx_in).form.name() != "f32" {
        return None;
    }
    let sites::Top {
        x: val_flat,
        rows,
        width: ranks,
        k: 1,
        first: 0,
        whole,
    } = tree.site(pick_t)?
    else {
        return None;
    };
    if ranks < 2 || whole != ranks || tree.elements(at) != rows {
        return None;
    }
    let (idx_flat, pad) = unwrap_idx_ext(tree, idx_in, rows, ranks)?;
    let idx_sl = peel_inner_reshapes(tree, idx_flat, pad.is_some())?;
    let val_sl = peel_reshapes(tree, val_flat);
    if tree.root(val_sl) {
        return None;
    }
    let g_idx = match_slice1(tree, idx_sl, 1, 1)?;
    let val_n = tree.node(val_sl);
    let Term::Op(Op::View(View::Slice {
        axis: 1,
        start,
        len,
    })) = &val_n.term
    else {
        return None;
    };
    if tree.eval(start)? != 0 || tree.eval(len)? != 1 {
        return None;
    }
    let gathered = val_n.args[0];
    if gathered != g_idx
        || !all_fixed(tree, gathered)
        || tree.node(gathered).form.name() != "f32"
        || tree.node(gathered).shape != [rows, 2, ranks]
    {
        return None;
    }
    let val_bf16 = form_bf16(val_n.form)?;
    if form_bf16(tree.node(val_flat).form) != Some(val_bf16) {
        return None;
    }
    let (pad_bits, has_pad, pad_bf16, first_bf16) = match pad {
        Some((id, pb, fb)) => (id.to_bits() as usize, true, pb, fb),
        None => (0, false, false, false),
    };
    let k = DSparkMarkov {
        kind: Kind::Winner,
        dims: [rows, ranks, 0, 0],
        first: 0,
        whole: pad_bits,
        n_reads: 1,
        flags: pack_flags(&[val_bf16, has_pad, pad_bf16, first_bf16]),
        p_tile: 0,
        tune,
    };
    bounds_ok(k.grid_x(), k.kind.threads(), &[rows, ranks])
        .then(|| vec![Draft::new(k, [gathered], rows)])
}

fn collect_u32_leaves(tree: &Tree, t: T, picks: usize, out: &mut Vec<T>) -> Option<()> {
    if out.len() > MAX_STEPS || tree.root(t) {
        return None;
    }
    let cur = peel_reshapes(tree, t);
    if tree.root(cur) {
        return None;
    }
    let n = tree.node(cur);
    if n.form.name() != "f32" {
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
            collect_u32_leaves(tree, n.args[0], picks, out)?;
            collect_u32_leaves(tree, n.args[1], picks, out)?;
            Some(())
        }
        Term::Op(Op::Cast(DType::F32)) => {
            let src = n.args[0];
            if tree.node(src).form.name() != "u32"
                || !all_fixed(tree, src)
                || tree.elements(src) != picks
            {
                return None;
            }
            out.push(src);
            Some(())
        }
        _ => None,
    }
}

/// Matches `Cast(U32)(Concat(...Cast(F32, tok_i)...))` packing.
pub(crate) fn match_pack(tree: &Tree, at: T, tune: base::Tune) -> Option<Vec<Draft>> {
    let (picks, out_len, leaves) = match_u32_leaves(
        tree,
        at,
        2,
        MAX_STEPS,
        true,
        peel_reshapes,
        collect_u32_leaves,
    )?;
    let steps = leaves.len();
    let k = DSparkMarkov {
        kind: Kind::Pack,
        dims: [picks, steps, 0, 0],
        first: 0,
        whole: 0,
        n_reads: steps as u8,
        flags: 0,
        p_tile: 0,
        tune,
    };
    bounds_ok(k.grid_x(), k.kind.threads(), &[picks, steps, out_len])
        .then(|| vec![Draft::new(k, leaves, out_len)])
}

fn collect_emb_leaves(
    tree: &Tree,
    t: T,
    picks: usize,
    rank: usize,
    out: &mut Vec<T>,
) -> Option<()> {
    if out.len() > MAX_STEPS {
        return None;
    }
    if !tree.root(t)
        && let Some((a, b, _, _, _)) = crate::dflash_bridge::match_join1(tree, t)
    {
        collect_emb_leaves(tree, a, picks, rank, out)?;
        collect_emb_leaves(tree, b, picks, rank, out)?;
        return Some(());
    }
    let leaf = peel_reshapes(tree, t);
    if !all_fixed(tree, leaf) || tree.elements(leaf) != picks.checked_mul(rank)? {
        return None;
    }
    out.push(leaf);
    Some(())
}

/// Matches confidence head with or without concatenated Markov embeddings.
pub(crate) fn match_conf(tree: &Tree, at: T, tune: base::Tune) -> Option<Vec<Draft>> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Act(Act::Sigmoid)) || !all_fixed(tree, at) {
        return None;
    }
    let add_t = n.args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add = tree.node(add_t);
    let [a0, a1] = add.args[..] else {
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
    let mm = tree.node(mm_t);
    let [feat_t, proj] = mm.args[..] else {
        return None;
    };
    let rows = mm.shape[0];
    if rows == 0 || tree.elements(at) != rows || !all_fixed(tree, proj) || !all_fixed(tree, bias) {
        return None;
    }
    let [1, in_dim] = tree.node(proj).shape[..] else {
        return None;
    };
    let proj_bf16 = form_bf16(plain(tree.node(proj).form))?;
    let bias_bf16 = form_bf16(plain(tree.node(bias).form))?;
    let out_bf16 = form_bf16(writable(n.form))?;
    let dot_bf16 = form_bf16(mm.form)?;
    let add_bf16 = form_bf16(add.form)?;

    let (draft, emb_bf16, picks, steps, hidden, rank, reads) = if !tree.root(feat_t)
        && tree.node(feat_t).term == Term::Op(Op::View(View::Concat))
        && tree.node(feat_t).args.len() == 2
        && tree.node(feat_t).shape == [rows, in_dim]
    {
        let [draft, stacked_t] = tree.node(feat_t).args[..] else {
            return None;
        };
        let [dr, hidden] = tree.node(draft).shape[..] else {
            return None;
        };
        let [sr, rank] = tree.node(stacked_t).shape[..] else {
            return None;
        };
        if dr != rows
            || sr != rows
            || hidden == 0
            || rank == 0
            || hidden + rank != in_dim
            || !hidden.is_multiple_of(4)
            || !rank.is_multiple_of(4)
            || !all_fixed(tree, draft)
        {
            return None;
        }
        let st_inner = peel_reshapes(tree, stacked_t);
        if tree.root(st_inner) {
            return None;
        }
        let picks = match tree.node(st_inner).shape.as_slice() {
            [p, s, r] if *r == rank && p.checked_mul(*s) == Some(rows) => *p,
            [p, r] if *p == rows && *r == rank => rows,
            _ => return None,
        };
        let mut embs = Vec::new();
        collect_emb_leaves(tree, st_inner, picks, rank, &mut embs)?;
        let steps = embs.len();
        if !(1..=MAX_STEPS).contains(&steps) || picks.checked_mul(steps) != Some(rows) {
            return None;
        }
        let ef = form_bf16(tree.node(embs[0]).form)?;
        if embs
            .iter()
            .any(|&e| form_bf16(tree.node(e).form) != Some(ef))
        {
            return None;
        }
        let mut r = Vec::with_capacity(3 + steps);
        r.extend([draft, proj, bias]);
        r.extend(embs);
        (draft, ef, picks, steps, hidden, rank, r)
    } else {
        let [dr, hidden] = tree.node(feat_t).shape[..] else {
            return None;
        };
        if dr != rows
            || hidden != in_dim
            || hidden == 0
            || !hidden.is_multiple_of(4)
            || !all_fixed(tree, feat_t)
        {
            return None;
        }
        (feat_t, false, rows, 1, hidden, 0, vec![feat_t, proj, bias])
    };
    if hidden > MAX_WIDTH || rank > MAX_WIDTH {
        return None;
    }
    let draft_bf16 = form_bf16(tree.node(draft).form)?;
    let feat_bf16 = form_bf16(tree.node(feat_t).form)?;
    if proj_bf16 && !feat_bf16 && (!draft_bf16 || (rank > 0 && !emb_bf16)) {
        return None;
    }
    let flags = pack_flags(&[
        draft_bf16, emb_bf16, proj_bf16, bias_bf16, out_bf16, dot_bf16, add_bf16, feat_bf16,
    ]);
    let n_reads = reads.len();
    let k = DSparkMarkov {
        kind: Kind::Conf,
        dims: [picks, steps, hidden, rank],
        first: 0,
        whole: 0,
        n_reads: n_reads as u8,
        flags,
        p_tile: 0,
        tune,
    };
    let ok = reads.iter().all(|&r| {
        tree.node(r)
            .extents
            .iter()
            .all(|e| matches!(e, Extent::Fixed(_)))
    }) && bounds_ok(
        k.grid_x(),
        k.kind.threads(),
        &[picks, steps, hidden, rank, rows],
    );
    ok.then(|| vec![Draft::new(k, reads, rows)])
}
