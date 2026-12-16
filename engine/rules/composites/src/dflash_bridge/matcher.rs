//! Graph pattern matchers for DFlash bridge and refine kernels.

use super::{Kind, Matched, all_fixed, form_bf16, pack_flags, peel_reshapes};
use tessera_graph::{Act, Op, Select, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Compute, Extent, Home, T, Term, Tree};

const MAX_DOT_M: usize = 32;
const MAX_DOT_N: usize = 64;

fn match_slice(tree: &Tree, t: T, want_axis: u32, want_start: usize, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, len })) = &n.term else {
        return None;
    };
    (*axis == want_axis
        && tree.eval(start)? as usize == want_start
        && tree.eval(len)? as usize == want_len
        && tree.node(n.args[0]).form.name() == n.form.name())
    .then_some(n.args[0])
}

/// Matches axis-1 `Permute([0,2,1]) -> Concat -> Permute([0,2,1])`.
pub fn match_join1(tree: &Tree, at: T) -> Option<(T, T, usize, usize, usize)> {
    let n = tree.node(at);
    let Term::Op(Op::View(View::Permute(ord))) = &n.term else {
        return None;
    };
    if ord.as_slice() != [0, 2, 1] || n.shape.len() != 3 || !all_fixed(tree, at) {
        return None;
    }
    let cat = n.args[0];
    if tree.root(cat)
        || tree.node(cat).term != Term::Op(Op::View(View::Concat))
        || tree.node(cat).args.len() != 2
        || tree.node(cat).form.name() != n.form.name()
    {
        return None;
    }
    let [pa, pb] = [tree.node(cat).args[0], tree.node(cat).args[1]];
    let ok = |p: T| {
        !tree.root(p)
            && matches!(&tree.node(p).term, Term::Op(Op::View(View::Permute(o))) if o.as_slice() == [0, 2, 1])
            && tree.node(p).form.name() == n.form.name()
            && tree.node(tree.node(p).args[0]).form.name() == n.form.name()
    };
    let (a, b) = (ok(pa) && ok(pb)).then(|| (tree.node(pa).args[0], tree.node(pb).args[0]))?;
    Some((a, b, n.shape[0], n.shape[1], n.shape[2]))
}

fn form_ok(src: &dyn Stored, dst: &dyn Stored, allow_narrow: bool) -> bool {
    src.name() == dst.name() || (allow_narrow && src.name() == "f32" && dst.name() == "bf16")
}

fn match_slice_b(
    tree: &Tree,
    t: T,
    want_start: usize,
    allow_narrow: bool,
) -> Option<(T, [usize; 3], bool)> {
    let sl_t = peel_reshapes(tree, t);
    if tree.root(sl_t) {
        return None;
    }
    let sl = tree.node(sl_t);
    let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &sl.term else {
        return None;
    };
    if tree.eval(start)? as usize != want_start || sl.shape.len() != 3 {
        return None;
    }
    let inner = sl.args[0];
    let in_form = tree.node(inner).form;
    if !form_ok(in_form, sl.form, allow_narrow)
        || tree.node(inner).shape.len() != 3
        || !all_fixed(tree, inner)
    {
        return None;
    }
    let [picks, block, width] = tree.node(inner).shape[..] else {
        return None;
    };
    if block < 2 || sl.shape != [picks, block - 1, width] {
        return None;
    }
    let src = peel_reshapes(tree, inner);
    let total = picks.checked_mul(block)?.checked_mul(width)?;
    let narrowed = in_form.name() == "f32" && sl.form.name() == "bf16";
    (tree.elements(src) == total).then_some((src, [picks, block, width], narrowed))
}

fn match_tail_k(tree: &Tree, t: T, allow_narrow: bool) -> Option<(T, [usize; 4], bool)> {
    let exp_t = peel_reshapes(tree, t);
    if tree.root(exp_t) {
        return None;
    }
    let exp = tree.node(exp_t);
    if !matches!(exp.term, Term::Op(Op::View(View::Expand { axis: 1, .. })))
        || exp.shape.len() != 3
        || !matches!(exp.extents[1], Extent::Fixed(_))
    {
        return None;
    }
    let (k, inner) = (exp.shape[1], exp.args[0]);
    if tree.node(inner).form.name() != exp.form.name() {
        return None;
    }
    let (src, [picks, block, width], narrowed) = match_slice_b(tree, inner, 1, allow_narrow)?;
    let pn = picks.checked_mul(block - 1)?;
    (k > 0 && exp.shape == [pn, k, width]).then_some((src, [picks, block, k, width], narrowed))
}

fn match_gather(
    tree: &Tree,
    t: T,
    allow_int4: bool,
    allow_fp8: bool,
) -> Option<(T, T, usize, usize)> {
    let g_t = peel_reshapes(tree, t);
    let g = tree.node(g_t);
    if g.term != Term::Op(Op::Select(Select::Gather)) || g.args.len() != 2 {
        return None;
    }
    let (tbl, ids) = (g.args[0], g.args[1]);
    let tbl_form = tree.node(tbl).form.name();
    let widen_ok = tbl_form == "bf16" && g.form.name() == "f32";
    let quant_ok = form_bf16(g.form).is_some()
        && ((allow_int4 && tbl_form == "int4_g32") || (allow_fp8 && tbl_form == "fp8_g128"));
    if matches!(tree.node(tbl).term, Term::Op(Op::Append(_)))
        || tree.node(ids).form.name() != "u32"
        || tree.node(tbl).shape.len() != 2
        || !(tbl_form == g.form.name() || widen_ok || quant_ok)
    {
        return None;
    }
    let first = tree.share(tbl).and_then(|s| s.first_axis0()).unwrap_or(0);
    Some((tbl, ids, tree.node(tbl).shape[0], first))
}

fn match_codes(tree: &Tree, at: T) -> Option<Matched> {
    let (a, b, picks, block, width) = match_join1(tree, at)?;
    if block < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let out_len = pb.checked_mul(width)?;
    let a_node = tree.node(a);
    let Term::Stage(Stage::Scale(scale)) = a_node.term else {
        return None;
    };
    if !scale.is_finite() || tree.root(a_node.args[0]) {
        return None;
    }
    let a_r = match_slice(tree, a_node.args[0], 1, 0, 1)?;
    let (cb, toks, vocab, first) = match_gather(tree, a_r, false, false)?;
    let b_in = match_slice(tree, b, 1, 1, block - 1)?;
    if tree.node(cb).shape[1] != width
        || tree.elements(toks) != pb
        || tree.node(a_r).shape != [picks, block, width]
        || tree.node(b_in).shape != [picks, block, width]
    {
        return None;
    }
    let rms_t = peel_reshapes(tree, b_in);
    if tree.root(rms_t)
        || tree.node(rms_t).form.name() != tree.node(at).form.name()
        || tree.node(rms_t).shape.last() != Some(&width)
    {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_t).term else {
        return None;
    };
    let proj_in = tree.node(rms_t).args[0];
    if !eps.is_finite() || eps < 0.0 || tree.elements(proj_in) != out_len {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(proj_in).form)?,
        form_bf16(tree.node(cb).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let d = [picks, block, width, 0, 0];
    Some(
        Matched::new(
            Kind::Codes,
            vec![proj_in, cb, toks],
            out_len,
            d,
            flags,
            width,
            pb,
        )
        .with_table(vocab, first)
        .with_floats(eps, scale)
        .with_aux(pb),
    )
}

fn match_rms(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    if n.term != Term::Op(Op::Mean(1)) {
        return None;
    }
    let mul_t = n.args[0];
    if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let mul = tree.node(mul_t);
    let [rows, width] = mul.shape[..] else {
        return None;
    };
    let [a, b] = mul.args[..] else { return None };
    let is_rms = |r: T, x: T| {
        matches!(tree.node(r).term, Term::Stage(Stage::Rms { .. }))
            && tree.node(r).args.first() == Some(&x)
    };
    if tree.node(a).shape != [rows, width]
        || tree.node(b).shape != [rows, width]
        || !(is_rms(a, b) || is_rms(b, a))
    {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(a).form)?,
        form_bf16(tree.node(b).form)?,
        form_bf16(writable(n.form))?,
        form_bf16(mul.form)?,
    ]);
    Some(Matched::new(
        Kind::Rms,
        vec![a, b],
        rows,
        [rows, width, 0, 0, 0],
        flags,
        width,
        rows,
    ))
}

fn match_bias_sig(tree: &Tree, sig_t: T) -> Option<(T, T, T, usize, [bool; 3])> {
    let sig = tree.node(sig_t);
    if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let sig_bf16 = form_bf16(sig.form)?;
    let add2_t = sig.args[0];
    if tree.root(add2_t) || tree.node(add2_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add2 = tree.node(add2_t);
    let add2_bf16 = form_bf16(add2.form)?;
    let rank = *sig.shape.last()?;
    let (add1_t, bias) = match (
        tree.node(add2.args[0]).shape.as_slice(),
        tree.node(add2.args[1]).shape.as_slice(),
    ) {
        (_, sb) if sb == [rank] => (add2.args[0], add2.args[1]),
        (sa, _) if sa == [rank] => (add2.args[1], add2.args[0]),
        _ => return None,
    };
    if tree.root(add1_t) || tree.node(add1_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add1 = tree.node(add1_t);
    let add1_bf16 = form_bf16(add1.form)?;
    let [x0, x1] = add1.args[..] else {
        return None;
    };
    if tree.node(x0).shape != add2.shape || tree.node(x1).shape != add2.shape {
        return None;
    }
    Some((x0, x1, bias, rank, [add1_bf16, add2_bf16, sig_bf16]))
}

fn match_gate(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = n.args[..] else { return None };
    let out_f = form_bf16(writable(n.form))?;
    for (sig_t, v_t) in [(a, b), (b, a)] {
        if tree.root(sig_t) || tree.node(sig_t).shape != tree.node(v_t).shape {
            continue;
        }
        let Some((x0, x1, bias, br, mid)) = match_bias_sig(tree, sig_t) else {
            continue;
        };
        let bias_f = form_bf16(plain(tree.node(bias).form))?;
        if let Some((v, [vp, vb, vw], _)) = match_slice_b(tree, v_t, 0, false) {
            for (q_sl, s_sl) in [(x0, x1), (x1, x0)] {
                let (Some((q, [qp, qb, qw], _)), Some((s, [sp, sb, sw], _))) = (
                    match_slice_b(tree, q_sl, 1, false),
                    match_slice_b(tree, s_sl, 0, false),
                ) else {
                    continue;
                };
                if br != qw || (qp, qb, qw) != (vp, vb, vw) || (sp, sb, sw) != (vp, vb, vw) {
                    continue;
                }
                let (pb, pn) = (qp.checked_mul(qb)?, qp.checked_mul(qb - 1)?);
                let out_len = pn.checked_mul(qw)?;
                let flags = pack_flags(&[
                    form_bf16(tree.node(q).form)?,
                    form_bf16(tree.node(s).form)?,
                    bias_f,
                    form_bf16(tree.node(v).form)?,
                    out_f,
                    mid[0],
                    mid[1],
                    mid[2],
                ]);
                let d = [qp, qb, qw, 0, 0];
                return Some(
                    Matched::new(Kind::Gate, vec![q, s, bias, v], out_len, d, flags, qw, pn)
                        .with_aux(pb),
                );
            }
        }
        for (q_tk, s) in [(x0, x1), (x1, x0)] {
            let Some((q, [picks, block, k, rank], _)) = match_tail_k(tree, q_tk, false) else {
                continue;
            };
            let pb = picks.checked_mul(block)?;
            let rows = picks.checked_mul(block - 1)?.checked_mul(k)?;
            let out_len = rows.checked_mul(rank)?;
            if br != rank || tree.elements(s) != out_len || tree.elements(v_t) != out_len {
                continue;
            }
            let flags = pack_flags(&[
                form_bf16(tree.node(q).form)?,
                form_bf16(tree.node(s).form)?,
                bias_f,
                form_bf16(tree.node(v_t).form)?,
                out_f,
                mid[0],
                mid[1],
                mid[2],
            ]);
            let d = [picks, block, k, rank, 0];
            return Some(
                Matched::new(
                    Kind::RefineGate,
                    vec![q, s, bias, v_t],
                    out_len,
                    d,
                    flags,
                    rank,
                    rows,
                )
                .with_aux(pb),
            );
        }
    }
    None
}

fn match_rms_mul(
    tree: &Tree,
    prod_t: T,
    exp_axis: u32,
    exp_shape: &[usize],
    delta_len: usize,
) -> Option<(T, T, &'static dyn Stored)> {
    if tree.root(prod_t) || tree.node(prod_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let prod = tree.node(prod_t);
    let [m0, m1] = prod.args[..] else {
        return None;
    };
    for (rms_exp, delta) in [(m0, m1), (m1, m0)] {
        if tree.root(rms_exp) || tree.elements(delta) != delta_len {
            continue;
        }
        let re = tree.node(rms_exp);
        if matches!(&re.term, Term::Op(Op::View(View::Expand { axis, .. })) if *axis == exp_axis)
            && re.shape == exp_shape
            && tree.node(re.args[0]).form.name() == re.form.name()
        {
            return Some((re.args[0], delta, prod.form));
        }
    }
    None
}

fn match_out(tree: &Tree, at: T) -> Option<Matched> {
    let (a, b, picks, block, hidden) = match_join1(tree, at)?;
    if block < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let out_len = pb.checked_mul(hidden)?;
    let tail_rows = picks.checked_mul(block - 1)?;
    let tail_len = tail_rows.checked_mul(hidden)?;
    let raw = peel_reshapes(tree, match_slice(tree, a, 1, 0, 1)?);
    let add_t = peel_reshapes(tree, b);
    if tree.elements(raw) != out_len
        || tree.root(add_t)
        || tree.node(add_t).term != Term::Stage(Stage::Add)
    {
        return None;
    }
    let [x0, x1] = tree.node(add_t).args[..] else {
        return None;
    };
    for (raw_sl, prod_t) in [(x0, x1), (x1, x0)] {
        let Some((raw_b, [rp, rb, rh], _)) = match_slice_b(tree, raw_sl, 1, false) else {
            continue;
        };
        if raw_b != raw || (rp, rb, rh) != (picks, block, hidden) {
            continue;
        }
        let Some((rms_in, delta, prod_form)) =
            match_rms_mul(tree, prod_t, 1, &[tail_rows, hidden], tail_len)
        else {
            continue;
        };
        let Some((rms, [sp, sb, sw], _)) = match_slice_b(tree, rms_in, 1, false) else {
            continue;
        };
        if (sp, sb, sw) != (picks, block, 1) {
            continue;
        }
        let flags = pack_flags(&[
            form_bf16(tree.node(raw).form)?,
            form_bf16(tree.node(rms).form)?,
            form_bf16(tree.node(delta).form)?,
            form_bf16(writable(tree.node(at).form))?,
            form_bf16(prod_form)?,
        ]);
        let d = [picks, block, hidden, 0, 0];
        return Some(
            Matched::new(
                Kind::Out,
                vec![raw, rms, delta],
                out_len,
                d,
                flags,
                hidden,
                pb,
            )
            .with_aux(pb),
        );
    }
    None
}

fn match_gpred(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    let (join_t, scale, has_scale) = match n.term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => (peel_reshapes(tree, n.args[0]), s, true),
        _ => (at, 1.0f32, false),
    };
    if has_scale && tree.root(join_t) {
        return None;
    }
    let (a, b, picks, n_steps, kw) = match_join1(tree, join_t)?;
    if n_steps < 2 || tree.root(a) || tree.root(b) {
        return None;
    }
    let a_exp_t = peel_reshapes(tree, a);
    if tree.root(a_exp_t) {
        return None;
    }
    let a_exp = tree.node(a_exp_t);
    if !matches!(a_exp.term, Term::Op(Op::View(View::Expand { axis: 1, .. })))
        || a_exp.shape.len() != 3
    {
        return None;
    }
    let (k, width) = (a_exp.shape[1], a_exp.shape[2]);
    if k == 0 || width == 0 || k.checked_mul(width) != Some(kw) {
        return None;
    }
    let a_sl = a_exp.args[0];
    if tree.root(a_sl) || tree.node(a_sl).form.name() != a_exp.form.name() {
        return None;
    }
    let a_r = match_slice(tree, a_sl, 1, 0, 1)?;
    let block = *tree.node(a_r).shape.get(1)?;
    if block != n_steps + 1 {
        return None;
    }
    let pb = picks.checked_mul(block)?;
    let rows = picks.checked_mul(n_steps)?.checked_mul(k)?;
    let out_len = picks.checked_mul(n_steps)?.checked_mul(kw)?;
    let (tbl_a, block_tokens, vocab, first) = match_gather(tree, a_r, false, false)?;
    let tbl_f = tree.node(tbl_a).form.name();
    let join_f = tree.node(join_t).form.name();
    if tree.node(tbl_a).shape[1] != width
        || tree.elements(block_tokens) != pb
        || !(join_f == tbl_f || (tbl_f == "bf16" && join_f == "f32"))
    {
        return None;
    }
    let (tbl_b, cands_flat, _, _) =
        match_gather(tree, match_slice(tree, b, 1, 0, n_steps - 1)?, false, false)?;
    if tbl_b != tbl_a || tree.elements(cands_flat) != rows {
        return None;
    }
    let flags = pack_flags(&[
        form_bf16(tree.node(tbl_a).form)?,
        form_bf16(writable(n.form))?,
        has_scale,
    ]);
    let d = [picks, block, k, width, 0];
    Some(
        Matched::new(
            Kind::GatherPred,
            vec![tbl_a, block_tokens, cands_flat],
            out_len,
            d,
            flags,
            width,
            rows,
        )
        .with_table(vocab, first)
        .with_floats(scale, 0.0)
        .with_aux(pb),
    )
}

fn match_rnorm(tree: &Tree, at: T) -> Option<Matched> {
    let n = tree.node(at);
    let Term::Stage(Stage::RmsNorm { eps }) = n.term else {
        return None;
    };
    if !eps.is_finite() || eps < 0.0 || n.args.len() != 2 {
        return None;
    }
    let (add_t, norm_w) = (n.args[0], n.args[1]);
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let add = tree.node(add_t);
    let [x0, x1] = add.args[..] else { return None };
    for (raw_tk, prod_t) in [(x0, x1), (x1, x0)] {
        let Some((raw, [picks, block, k, hidden], raw_sl_bf16)) = match_tail_k(tree, raw_tk, true)
        else {
            continue;
        };
        if tree.node(norm_w).shape.as_slice() != [hidden] {
            continue;
        }
        let pb = picks.checked_mul(block)?;
        let tail_rows = picks.checked_mul(block - 1)?;
        let rows = tail_rows.checked_mul(k)?;
        let out_len = rows.checked_mul(hidden)?;
        let Some((rms_in, delta, prod_form)) =
            match_rms_mul(tree, prod_t, 2, &[tail_rows, k, hidden], out_len)
        else {
            continue;
        };
        let Some((rms, [sp, sb, sk, sw], _)) = match_tail_k(tree, rms_in, false) else {
            continue;
        };
        if (sp, sb, sk, sw) != (picks, block, k, 1) {
            continue;
        }
        let flags = pack_flags(&[
            form_bf16(tree.node(raw).form)?,
            form_bf16(tree.node(rms).form)?,
            form_bf16(tree.node(delta).form)?,
            form_bf16(plain(tree.node(norm_w).form))?,
            form_bf16(writable(n.form))?,
            form_bf16(prod_form)?,
            form_bf16(add.form)?,
            raw_sl_bf16,
        ]);
        let d = [picks, block, k, hidden, 0];
        return Some(
            Matched::new(
                Kind::RefineNorm,
                vec![raw, rms, delta, norm_w],
                out_len,
                d,
                flags,
                hidden,
                rows,
            )
            .with_floats(eps, 0.0)
            .with_aux(pb),
        );
    }
    None
}

fn match_dot(tree: &Tree, at: T, allow_fp8: bool) -> Option<Matched> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul)
        || node.args.len() != 2
        || tree.compute_at(at) == Compute::Exact
    {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let wn = tree.node(w);
    if (matches!(wn.term, Term::Op(Op::Select(_))) && !tree.appends(wn.args[0]))
        || wn.shape.len() != 3
        || tree.node(x).shape.len() != 3
    {
        return None;
    }
    let [batches, n, k] = wn.shape[..] else {
        return None;
    };
    if batches == 0
        || n == 0
        || k == 0
        || tree.node(x).shape[2] != k
        || node.shape.last() != Some(&n)
    {
        return None;
    }
    let nk = n.checked_mul(k)?;
    let (len, x_len, w_len) = (tree.elements(at), tree.elements(x), tree.elements(w));
    if !len.is_multiple_of(n) || !x_len.is_multiple_of(k) || w_len != batches.checked_mul(nk)? {
        return None;
    }
    let (rows, x_rows) = (len / n, x_len / k);
    if !rows.is_multiple_of(batches) || x_rows == 0 || !rows.is_multiple_of(x_rows) {
        return None;
    }
    let (m, x_div) = (rows / batches, rows / x_rows);
    let ok_x = (x_div == 1 && tree.node(x).shape[0] == batches) || (x_rows == 1 && m == 1);
    if m == 0 || m > MAX_DOT_M || n > MAX_DOT_N || !ok_x {
        return None;
    }
    let bn = batches.checked_mul(n)?;
    let (xf, of) = (
        form_bf16(tree.node(x).form)?,
        form_bf16(writable(node.form))?,
    );
    let d = [batches, m, n, k, x_div];
    let w_inner = peel_reshapes(tree, w);
    if !tree.root(w_inner)
        && let Some((table, ids, vocab, first)) = match_gather(tree, w_inner, true, allow_fp8)
        && tree.node(table).shape[1] == k
        && tree.elements(ids) == bn
    {
        let t_form = tree.node(table).form;
        let table_flags = match t_form.name() {
            "int4_g32" if k.is_multiple_of(32) => Some((false, true, false)),
            "fp8_g128" if allow_fp8 && k.is_multiple_of(128) => Some((false, false, true)),
            _ => form_bf16(t_form).map(|tf| (tf, false, false)),
        };
        if let Some((tf, w_int4, w_fp8)) = table_flags {
            let flags = pack_flags(&[xf, tf, of, w_int4, w_fp8]);
            return Some(
                Matched::new(Kind::GatherDot, vec![x, table, ids], len, d, flags, k, rows)
                    .with_table(vocab, first)
                    .with_aux(bn),
            );
        }
    }
    if matches!(
        wn.term,
        Term::Leaf(Home::Weight(_) | Home::Part(..))
            | Term::Op(Op::View(View::Permute(_) | View::Slice { .. }))
    ) {
        return None;
    }
    let flags = pack_flags(&[xf, form_bf16(wn.form)?, of]);
    Some(Matched::new(Kind::Dot, vec![x, w], len, d, flags, k, rows).with_aux(bn))
}

/// Matches any DFlash bridge or refine subgraph at `at`.
pub fn match_bridge(tree: &Tree, at: T, allow_fp8: bool) -> Option<Matched> {
    let m = match_codes(tree, at)
        .or_else(|| match_rms(tree, at))
        .or_else(|| match_gate(tree, at))
        .or_else(|| match_out(tree, at))
        .or_else(|| match_gpred(tree, at))
        .or_else(|| match_rnorm(tree, at))
        .or_else(|| match_dot(tree, at, allow_fp8))?;
    (all_fixed(tree, at) && m.reads.iter().all(|&r| all_fixed(tree, r))).then_some(m)
}
