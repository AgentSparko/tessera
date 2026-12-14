//! Portable CPU and GPU rules for `Op::SparseIndex`.

use crate::pool::step_name;
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    ZoneKind,
};

const SCORE_THREADS: u32 = 128;
const SEL_THREADS: u32 = 32;
const HEAP_DEPTH: u32 = 12;

/// Computes ReLU MQA indexer scores for dense or candidate keys.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn ds_idx_score<const RAGGED: bool, const HAS_CAND: bool>(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(k_form)] k: Buf<Dyn>,
    cand: Buf<U32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut scores: BufMut<F32>,
    seqs: u32,
    total_rows: u32,
    ctx: u32,
    max_cols: u32,
    cols_per_row: u32,
    #[build] ih: u32,
    #[build] id: u32,
    #[build] ratio: u32,
    #[build] kd: u32,
    #[build] cand_stride: u32,
    #[build] cand_off: u32,
    #[build] cand_len: u32,
    #[build] bs: u32,
    #[build] q_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] k_form: &'static dyn Stored,
) {
    let g = gid() / SCORE_THREADS;
    let row = g / cols_per_row;
    let c = (g % cols_per_row) * SCORE_THREADS + lid();
    let limit = if RAGGED { total_rows } else { seqs * ctx };
    if row >= limit || c >= max_cols {
        return;
    }
    let out_off = row as u64 * max_cols as u64 + c as u64;
    let s = if RAGGED { slots[row as u64] } else { row / ctx };
    let p = if RAGGED {
        positions[row as u64]
    } else {
        row % ctx
    };
    if s >= seqs || p >= ctx {
        scores[out_off] = f32::NEG_INFINITY;
        return;
    }
    let klen = (p + 1) / ratio;
    let mut tok = c;
    if HAS_CAND {
        let cb = c / bs;
        if cb >= cand_len {
            scores[out_off] = f32::NEG_INFINITY;
            return;
        }
        let b = cand[row as u64 * cand_stride as u64 + (cand_off + cb) as u64];
        if b == 0xffff_ffffu32 {
            scores[out_off] = f32::NEG_INFINITY;
            return;
        }
        tok = b * bs + (c % bs);
    }
    if tok >= klen {
        scores[out_off] = f32::NEG_INFINITY;
        return;
    }
    let k_base = if RAGGED {
        kept_row(s, tok * ratio) as u64 * kd as u64
    } else {
        (s as u64 * ctx as u64 + (tok * ratio + ratio - 1) as u64) * id as u64
    };
    let q_base = row as u64 * (ih * id) as u64;
    let w_base = row as u64 * ih as u64;
    let mut tot = 0.0f32;
    for h in 0..ih {
        let qh = q_base + h as u64 * id as u64;
        let mut dot = 0.0f32;
        for d in 0..id {
            dot += q[qh + d as u64] * k[k_base + d as u64];
        }
        if dot > 0.0f32 {
            tot += dot * w[w_base + h as u64];
        }
    }
    scores[out_off] = tot;
}

/// Selects top-k indices and optional candidate blocks per query row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn ds_idx_select<const RAGGED: bool, const HAS_CAND: bool, const HAS_CTOPK: bool>(
    scores: Buf<F32>,
    cand: Buf<U32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U32>,
    mut scratch: BufMut<F32>,
    seqs: u32,
    total_rows: u32,
    ctx: u32,
    max_cols: u32,
    half_scratch: u32,
    #[build] ratio: u32,
    #[build] topk: u32,
    #[build] ctopk: u32,
    #[build] cand_stride: u32,
    #[build] cand_off: u32,
    #[build] bs: u32,
) {
    let row = gid() / SEL_THREADS;
    let limit = if RAGGED { total_rows } else { seqs * ctx };
    if row >= limit || lid() != 0 {
        return;
    }
    let out_w = topk + ctopk;
    let out_base = row as u64 * out_w as u64;
    for i in 0..out_w {
        out[out_base + i as u64] = 0xffff_ffffu32;
    }
    let s = if RAGGED { slots[row as u64] } else { row / ctx };
    let p = if RAGGED {
        positions[row as u64]
    } else {
        row % ctx
    };
    if s >= seqs || p >= ctx {
        return;
    }
    let klen = (p + 1) / ratio;
    if klen == 0 {
        return;
    }
    let sc_base = row as u64 * max_cols as u64;
    let cap = if ctopk > topk { ctopk } else { topk };
    let hv = row as u64 * cap as u64;
    let hi = half_scratch as u64 + hv;
    let n_cols = if HAS_CAND {
        max_cols
    } else if klen < max_cols {
        klen
    } else {
        max_cols
    };
    let nblk = (klen + bs - 1) / bs;
    let passes = if HAS_CTOPK { 2u32 } else { 1u32 };
    for pass in 0..passes {
        let limit_k = if pass == 0 { topk } else { ctopk };
        let count = if pass == 0 { n_cols } else { nblk };
        let dst_off = out_base + if pass == 0 { 0u64 } else { topk as u64 };
        let mut sz = 0u32;
        for item in 0..count {
            let mut v = f32::NEG_INFINITY;
            let mut ok = false;
            let mut id = item;
            if pass == 0 {
                v = scores[sc_base + item as u64];
                ok = v != f32::NEG_INFINITY;
                if HAS_CAND && ok {
                    let b = cand[row as u64 * cand_stride as u64 + (cand_off + item / bs) as u64];
                    if b == 0xffff_ffffu32 {
                        ok = false;
                    } else {
                        id = b * bs + (item % bs);
                        if id >= klen {
                            ok = false;
                        }
                    }
                }
            } else {
                if item + 1 == nblk {
                    v = f32::INFINITY;
                } else {
                    for o in 0..bs {
                        let j = item * bs + o;
                        if j < n_cols {
                            v = max(v, scores[sc_base + j as u64]);
                        }
                    }
                }
                ok = v != f32::NEG_INFINITY;
            }
            if ok {
                let id_f = id as f32;
                if sz < limit_k {
                    let mut cur = sz;
                    sz += 1;
                    scratch[hv + cur as u64] = v;
                    scratch[hi + cur as u64] = id_f;
                    for lvl in 0..HEAP_DEPTH {
                        if cur > 0 {
                            let par = (cur - 1) / 2;
                            let pv = scratch[hv + par as u64];
                            let pi = scratch[hi + par as u64];
                            if v < pv || (v == pv && id_f > pi) {
                                scratch[hv + cur as u64] = pv;
                                scratch[hi + cur as u64] = pi;
                                scratch[hv + par as u64] = v;
                                scratch[hi + par as u64] = id_f;
                                cur = par;
                            } else {
                                cur = 0;
                            }
                        }
                    }
                } else {
                    let rv = scratch[hv];
                    let ri = scratch[hi];
                    if v > rv || (v == rv && id_f < ri) {
                        scratch[hv] = v;
                        scratch[hi] = id_f;
                        let mut cur = 0u32;
                        for lvl in 0..HEAP_DEPTH {
                            let l = cur * 2 + 1;
                            if l < limit_k {
                                let mut sm = l;
                                let r_ch = l + 1;
                                if r_ch < limit_k {
                                    let lv = scratch[hv + l as u64];
                                    let li = scratch[hi + l as u64];
                                    let rvv = scratch[hv + r_ch as u64];
                                    let rii = scratch[hi + r_ch as u64];
                                    if rvv < lv || (rvv == lv && rii > li) {
                                        sm = r_ch;
                                    }
                                }
                                let cv = scratch[hv + cur as u64];
                                let ci = scratch[hi + cur as u64];
                                let sv = scratch[hv + sm as u64];
                                let si = scratch[hi + sm as u64];
                                if sv < cv || (sv == cv && si > ci) {
                                    scratch[hv + cur as u64] = sv;
                                    scratch[hi + cur as u64] = si;
                                    scratch[hv + sm as u64] = cv;
                                    scratch[hi + sm as u64] = ci;
                                    cur = sm;
                                } else {
                                    cur = limit_k;
                                }
                            }
                        }
                    }
                }
            }
        }
        for i in 0..sz {
            out[dst_off + i as u64] = scratch[hi + i as u64] as u32;
        }
        for i in 1..sz {
            let key = out[dst_off + i as u64];
            let mut pos = i;
            for step in 0..i {
                let j = i - step;
                let prev = out[dst_off + (j - 1) as u64];
                if pos == j && prev > key {
                    out[dst_off + j as u64] = prev;
                    pos = j - 1;
                }
            }
            out[dst_off + pos as u64] = key;
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.total_rows.most(), self.max_cols],
    work = self.total_rows.most() * self.max_cols * self.ih,
    runs_on = self.zone,
    accepts = sc_accepts,
    emits = sc_emits,
    source = sc_source(self),
    launches = sc_launches,
    shape = Shape::grid((self.groups().max(1), 1), SCORE_THREADS as usize),
    load = sc_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.context, self.max_cols, self.ih, self.id, self.ratio), (self.kd, self.cand_stride, self.cand_off, self.cand_len, self.bs, self.ragged, self.has_cand, self.k_sparse, self.has_dep), (self.k_kept.name(), self.q_form.name(), self.w_form.name(), self.k_form.name()))),
    unproven,
)]
struct ScoreStep {
    zone: ZoneKind,
    ragged: bool,
    has_cand: bool,
    has_dep: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    context: usize,
    max_cols: usize,
    ih: usize,
    id: usize,
    ratio: usize,
    kd: usize,
    cand_stride: usize,
    cand_off: usize,
    cand_len: usize,
    bs: usize,
    k_kept: &'static dyn Layout,
    k_sparse: bool,
    q_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    k_form: &'static dyn Stored,
}

impl ScoreStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "ds_idx_score",
                "ds_idx_score_rows",
                "cpu_ds_idx_score",
                "cpu_ds_idx_score_rows",
            ],
        )
    }

    fn cols_per_row(&self) -> usize {
        self.max_cols.max(1).div_ceil(SCORE_THREADS as usize)
    }

    fn groups(&self) -> usize {
        self.total_rows.most() * self.cols_per_row()
    }
}

fn sc_accepts(k: &ScoreStep, input: usize, form: &dyn Stored) -> bool {
    let cand_i = 3;
    let sl_i = 3 + usize::from(k.has_cand);
    let dep_i = sl_i + 2 * usize::from(k.ragged);
    if input == 0 {
        form.name() == k.q_form.name()
    } else if input == 1 {
        form.name() == k.w_form.name()
    } else if input == 2 {
        form.name() == k.k_form.name()
    } else if (k.has_cand && input == cand_i) || (k.ragged && (input == sl_i || input == sl_i + 1))
    {
        form.name() == "u32"
    } else if k.has_dep && input == dep_i {
        form.name() == "f32"
    } else {
        false
    }
}

fn sc_emits(_: &ScoreStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn sc_source(k: &ScoreStep) -> Source {
    let [ih, id, r, kd, cs, co, cl, bs] = [
        k.ih as u32,
        k.id as u32,
        k.ratio as u32,
        k.kd as u32,
        k.cand_stride as u32,
        k.cand_off as u32,
        k.cand_len as u32,
        k.bs as u32,
    ];
    let raw = match (k.ragged, k.has_cand) {
        (false, false) => ds_idx_score_ir::<false, false>(
            ih, id, r, kd, cs, co, cl, bs, k.q_form, k.w_form, k.k_form,
        ),
        (false, true) => ds_idx_score_ir::<false, true>(
            ih, id, r, kd, cs, co, cl, bs, k.q_form, k.w_form, k.k_form,
        ),
        (true, false) => ds_idx_score_ir::<true, false>(
            ih, id, r, kd, cs, co, cl, bs, k.q_form, k.w_form, k.k_form,
        ),
        (true, true) => ds_idx_score_ir::<true, true>(
            ih, id, r, kd, cs, co, cl, bs, k.q_form, k.w_form, k.k_form,
        ),
    };
    let layout = if k.ragged { k.k_kept } else { kept::DENSE };
    let body = kept::attach(raw, layout);
    let entry = format!(
        "plan_ds_sc_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}_{}",
        usize::from(k.ragged),
        usize::from(k.has_cand),
        layout.name(),
        k.q_form.name(),
        k.w_form.name(),
        k.k_form.name(),
        ih,
        id,
        r,
        cs,
        co,
        cl,
        bs
    );
    Source::named(body, entry)
}

fn sc_launches(k: &ScoreStep, step: &Step) -> Vec<Launch> {
    let cand_arg = if k.has_cand {
        step.read(3)
    } else {
        step.read(0)
    };
    let sl_base = 3 + usize::from(k.has_cand);
    let (sl_arg, pos_arg) = if k.ragged {
        (step.read(sl_base), step.read(sl_base + 1))
    } else {
        (step.read(0), step.read(0))
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        cand_arg,
        sl_arg,
        pos_arg,
        step.out(),
    ];
    if k.ragged {
        args.extend(step.kept_for(k.k_kept, !k.k_sparse));
    }
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.max_cols),
        Arg::count(k.cols_per_row()),
    ]);
    let layout = if k.ragged { k.k_kept } else { kept::DENSE };
    args.extend(
        layout
            .values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch {
        args,
        shape: Shape::grid((k.groups().max(1), 1), SCORE_THREADS as usize),
    }]
}

fn sc_load(k: &ScoreStep, _: usize) -> Option<Load> {
    let bytes = (k.total_rows.most() * k.max_cols * k.id * 4) as f64;
    Some(Load {
        threads: k.groups().max(1) * SCORE_THREADS as usize,
        group: SCORE_THREADS as usize,
        trips: k.ih as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.total_rows.most() * k.max_cols * 4) as f64,
        ..Default::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.total_rows.most(), self.max_cols],
    work = self.total_rows.most() * self.max_cols,
    runs_on = self.zone,
    accepts = sel_accepts,
    emits = sel_emits,
    source = sel_source(self),
    launches = sel_launches,
    shape = Shape::grid((self.total_rows.most().max(1), 1), SEL_THREADS as usize),
    load = sel_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.max_cols, self.half_scratch, self.ratio, self.topk), (self.ctopk, self.cand_stride, self.cand_off, self.bs, self.ragged, self.has_cand))),
    unproven,
)]
struct SelectStep {
    zone: ZoneKind,
    ragged: bool,
    has_cand: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    max_cols: usize,
    half_scratch: usize,
    ratio: usize,
    topk: usize,
    ctopk: usize,
    cand_stride: usize,
    cand_off: usize,
    bs: usize,
}

impl SelectStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "ds_idx_sel",
                "ds_idx_sel_rows",
                "cpu_ds_idx_sel",
                "cpu_ds_idx_sel_rows",
            ],
        )
    }
}

fn sel_accepts(k: &SelectStep, input: usize, form: &dyn Stored) -> bool {
    let sl_i = 1 + usize::from(k.has_cand);
    if input == 0 {
        form.name() == "f32"
    } else if (k.has_cand && input == 1) || (k.ragged && (input == sl_i || input == sl_i + 1)) {
        form.name() == "u32"
    } else {
        false
    }
}

fn sel_emits(_: &SelectStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn sel_source(k: &SelectStep) -> Source {
    let [r, tk, ck, cs, co, bs] = [
        k.ratio as u32,
        k.topk as u32,
        k.ctopk as u32,
        k.cand_stride as u32,
        k.cand_off as u32,
        k.bs as u32,
    ];
    let has_c = k.ctopk > 0;
    let body = match (k.ragged, k.has_cand, has_c) {
        (false, false, false) => ds_idx_select_ir::<false, false, false>(r, tk, ck, cs, co, bs),
        (false, false, true) => ds_idx_select_ir::<false, false, true>(r, tk, ck, cs, co, bs),
        (false, true, false) => ds_idx_select_ir::<false, true, false>(r, tk, ck, cs, co, bs),
        (false, true, true) => ds_idx_select_ir::<false, true, true>(r, tk, ck, cs, co, bs),
        (true, false, false) => ds_idx_select_ir::<true, false, false>(r, tk, ck, cs, co, bs),
        (true, false, true) => ds_idx_select_ir::<true, false, true>(r, tk, ck, cs, co, bs),
        (true, true, false) => ds_idx_select_ir::<true, true, false>(r, tk, ck, cs, co, bs),
        (true, true, true) => ds_idx_select_ir::<true, true, true>(r, tk, ck, cs, co, bs),
    };
    let entry = format!(
        "plan_ds_sel_{}_{}_{}_{}_{}_{}_{}_{}_{}",
        usize::from(k.ragged),
        usize::from(k.has_cand),
        usize::from(has_c),
        r,
        tk,
        ck,
        cs,
        co,
        bs
    );
    Source::named(body, entry)
}

fn sel_launches(k: &SelectStep, step: &Step) -> Vec<Launch> {
    let sl_i = 1 + usize::from(k.has_cand);
    let args = vec![
        step.read(0),
        if k.has_cand { step.read(1) } else { step.out() },
        if k.ragged {
            step.read(sl_i)
        } else {
            step.out()
        },
        if k.ragged {
            step.read(sl_i + 1)
        } else {
            step.out()
        },
        step.out(),
        step.out_at(1),
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.max_cols),
        Arg::count(k.half_scratch),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.total_rows.most().max(1), 1), SEL_THREADS as usize),
    }]
}

fn sel_load(k: &SelectStep, _: usize) -> Option<Load> {
    let bytes = (k.total_rows.most() * k.max_cols * 4) as f64;
    Some(Load {
        threads: k.total_rows.most().max(1) * SEL_THREADS as usize,
        group: SEL_THREADS as usize,
        trips: k.max_cols as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.total_rows.most() * (k.topk + k.ctopk) * 4) as f64,
        ..Default::default()
    })
}

fn propose(zone: ZoneKind, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::SparseIndex(cfg)) = &node.term else {
        return None;
    };
    let (q, w, k_t) = (node.args[0], node.args[1], node.args[2]);
    let (seqs, total_rows, context, live_ctx, ih, id, kd, k_kept, k_sparse, k_read, dep, k_form) =
        if cfg.ragged {
            let &[_, ih, id] = &tree.node(q).shape[..] else {
                return None;
            };
            let kn = tree.node(k_t);
            let &[seqs, _, kd] = &kn.shape[..] else {
                return None;
            };
            let (ki, k_read, dep, kf) = match kn.term {
                Term::Op(Op::Append(ki)) => (ki, Read::Node(k_t), None, plain(kn.form)),
                Term::Op(Op::CacheComp(c)) => (
                    c.kept,
                    Read::Kept(c.kept),
                    Some(Read::Node(k_t)),
                    plain(tree.kept_row_form(c.kept)),
                ),
                _ => return None,
            };
            let (_, kl, ctx) = tree.kept_layout(ki)?;
            (
                seqs,
                tree.node(q).extents[0],
                ctx,
                kn.extents[1],
                ih,
                id,
                kd,
                kl,
                tree.is_sparse_kept(ki),
                k_read,
                dep,
                kf,
            )
        } else {
            let qn = tree.node(q);
            if qn.extents[0].runtime() {
                return None;
            }
            let &[seqs, ctx, ih, id] = &qn.shape[..] else {
                return None;
            };
            (
                seqs,
                Extent::Fixed(seqs * qn.extents[1].most()),
                ctx,
                qn.extents[1],
                ih,
                id,
                id,
                kept::DENSE,
                false,
                Read::Node(k_t),
                None,
                plain(tree.node(k_t).form),
            )
        };
    let ratio = cfg.ratio as usize;
    let bs = cfg.block_size.max(1) as usize;
    let cand_stride = if cfg.has_cand {
        *tree.node(node.args[3]).shape.last()?
    } else {
        0
    };
    let cand_off = (cfg.cand_off as usize).min(cand_stride);
    let cand_len = cand_stride.saturating_sub(cand_off);
    let max_cols = if cfg.has_cand {
        (cand_len * bs).max(1)
    } else {
        (context / ratio).max(1)
    };
    let mut sc_reads = vec![Read::Node(q), Read::Node(w), k_read];
    if cfg.has_cand {
        sc_reads.push(Read::Node(node.args[3]));
    }
    if cfg.ragged {
        let b = 3 + usize::from(cfg.has_cand);
        sc_reads.push(Read::Node(node.args[b]));
        sc_reads.push(Read::Node(node.args[b + 1]));
    }
    if let Some(d) = dep {
        sc_reads.push(d);
    }
    let sc = ScoreStep {
        zone,
        ragged: cfg.ragged,
        has_cand: cfg.has_cand,
        has_dep: dep.is_some(),
        seqs,
        total_rows,
        live_ctx,
        context,
        max_cols,
        ih,
        id,
        ratio,
        kd,
        cand_stride,
        cand_off,
        cand_len,
        bs,
        k_kept,
        k_sparse,
        q_form: plain(tree.node(q).form),
        w_form: plain(tree.node(w).form),
        k_form,
    };
    let cap = (cfg.topk.max(cfg.cand_topk) as usize).max(1);
    let hlen = (total_rows.most() * cap).max(1);
    let sc_len = (total_rows.most() * max_cols).max(1);
    let out_len = total_rows.most() * cfg.out_len() as usize;
    let mut sel_reads = vec![Read::Draft(0)];
    if cfg.has_cand {
        sel_reads.push(Read::Node(node.args[3]));
    }
    if cfg.ragged {
        let b = 3 + usize::from(cfg.has_cand);
        sel_reads.push(Read::Node(node.args[b]));
        sel_reads.push(Read::Node(node.args[b + 1]));
    }
    let sel = SelectStep {
        zone,
        ragged: cfg.ragged,
        has_cand: cfg.has_cand,
        seqs,
        total_rows,
        live_ctx,
        max_cols,
        half_scratch: hlen,
        ratio,
        topk: cfg.topk as usize,
        ctopk: cfg.cand_topk as usize,
        cand_stride,
        cand_off,
        bs,
    };
    Some(vec![
        Draft::new(sc, sc_reads, sc_len),
        Draft::new(sel, sel_reads, out_len).scratch(2 * hlen),
    ])
}

fn on_cpu(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Cpu, t, at)
}
fn on_gpu(t: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(ZoneKind::Gpu, t, at)
}

tessera_lower::rule!("cpu_sparse_index", on_cpu);
tessera_lower::rule!("sparse_index", on_gpu);
