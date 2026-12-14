//! Fused AdaLN modulation and segmented gated residual rules.

mod kernel;

use kernel::{adaln_kern_ir, gated_kern_ir, make_launch, pick_warps};
use tessera_graph::{DimExpr, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, ToArg,
    Tree,
};

const WIDE: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ModSpec {
    stride: usize,
    sc_off: usize,
    sh_off: usize,
    per_seq: bool,
}

impl ModSpec {
    fn aligned(self, check_shift: bool) -> bool {
        self.sc_off.is_multiple_of(WIDE)
            && (!check_shift || self.sh_off.is_multiple_of(WIDE))
            && (!self.per_seq || self.stride.is_multiple_of(WIDE))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.segs > 1 { "seg_adaln" } else { "adaln" },
    sizes = [self.seqs.most(), self.rows.most(), self.width, self.segs],
    work = self.seqs.most() * self.rows.most() * self.width * 6,
    accepts = adaln_accepts,
    emits = form.name() == self.o_form.name(),
    needs = adaln_needs(self),
    source = adaln_source(self),
    launches = adaln_launches,
    load = adaln_load,
    load_key = tessera_lower::load_key((
        self.seqs, self.rows, self.width, self.segs, self.has_shift, self.wide(),
        self.eps.to_bits(), self.lanes, self.warps,
        self.x_form.name(), self.m_form.name(), self.o_form.name(),
    )),
)]
struct Adaln {
    seqs: Extent,
    rows: Extent,
    width: usize,
    segs: usize,
    r0: Extent,
    r1: Extent,
    mods: [ModSpec; 3],
    has_shift: bool,
    eps: f32,
    lanes: usize,
    warps: usize,
    x_form: &'static dyn Stored,
    m_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl Adaln {
    fn wide(&self) -> bool {
        if !self.width.is_multiple_of(WIDE) {
            return false;
        }
        if self.segs == 1 {
            self.mods[0].aligned(false) && (!self.has_shift || self.mods[1].aligned(true))
        } else {
            self.mods[..self.segs]
                .iter()
                .all(|m| m.aligned(self.has_shift))
        }
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        adaln_kern_ir(
            self.segs as u32,
            self.has_shift,
            self.wide(),
            self.lanes as u32,
            self.warps as u32,
            self.x_form,
            self.m_form,
            self.o_form,
        )
    }
}

fn adaln_accepts(k: &Adaln, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.x_form.name()
    } else {
        form.name() == k.m_form.name()
    }
}

fn adaln_needs(k: &Adaln) -> Needs {
    Needs {
        lanes: k.lanes,
        group_bytes: if k.warps > 1 { 8 * k.warps } else { 0 },
        group_threads: k.warps * k.lanes,
        ..Needs::default()
    }
}

fn adaln_source(k: &Adaln) -> Source {
    let stem = format!(
        "adaln_s{}{}{}_w{}",
        k.segs,
        if k.has_shift { "b" } else { "" },
        if k.wide() { "_x4" } else { "" },
        k.warps,
    );
    Source::named(
        k.body(),
        plan_entry(&stem, &[k.x_form.name(), k.m_form.name(), k.o_form.name()]),
    )
}

fn adaln_launches(k: &Adaln, step: &Step) -> Vec<Launch> {
    let m0 = step.read(1);
    let m1 = if (k.segs == 1 && k.has_shift) || k.segs >= 2 {
        step.read(2)
    } else {
        m0.clone()
    };
    let m2 = if k.segs == 3 {
        step.read(3)
    } else {
        m0.clone()
    };
    let reads = [step.read(0), m0, m1, m2];
    let scalars = [
        ("seqs", Arg::size(k.seqs)),
        ("rows", Arg::size(k.rows)),
        ("width", k.width.arg()),
        ("r0", Arg::size(k.r0)),
        ("r1", Arg::size(k.r1)),
        ("ms0", k.mods[0].stride.arg()),
        ("ms1", k.mods[1].stride.arg()),
        ("ms2", k.mods[2].stride.arg()),
        ("sc0", k.mods[0].sc_off.arg()),
        ("sh0", k.mods[0].sh_off.arg()),
        ("sc1", k.mods[1].sc_off.arg()),
        ("sh1", k.mods[1].sh_off.arg()),
        ("sc2", k.mods[2].sc_off.arg()),
        ("sh2", k.mods[2].sh_off.arg()),
        ("ps0", usize::from(k.mods[0].per_seq).arg()),
        ("ps1", usize::from(k.mods[1].per_seq).arg()),
        ("ps2", usize::from(k.mods[2].per_seq).arg()),
        ("eps", k.eps.arg()),
    ];
    let shape = Shape::Grid {
        across: k.seqs.most() * k.rows.most(),
        down: 1,
        threads: k.warps * k.lanes,
    };
    make_launch(&k.body(), step, shape, &scalars, &reads)
}

fn adaln_load(k: &Adaln, _: usize) -> Option<Load> {
    let elems = k.seqs.most() * k.rows.most() * k.width;
    let group = k.warps * k.lanes;
    let m_bytes = k.m_form.bytes(k.seqs.most() * k.width) as f64;
    let extra = if k.segs == 1 && k.has_shift {
        2
    } else {
        k.segs
    };
    let mut reads = vec![k.x_form.bytes(elems) as f64];
    reads.extend(std::iter::repeat_n(m_bytes, extra));
    Some(Load {
        threads: k.seqs.most() * k.rows.most() * group,
        group,
        group_bytes: if k.warps > 1 {
            (8 * k.warps) as f64
        } else {
            0.0
        },
        trips: k.width.div_ceil(group * if k.wide() { 4 } else { 1 }) as f64,
        trip: k.body().trip(),
        reads,
        written: k.o_form.bytes(elems) as f64,
        flight: k.x_form.element_bytes() * if k.wide() { 4.0 } else { 1.0 },
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.segs > 1 { "seg_gated_resid" } else { "gated_resid" },
    sizes = [self.seqs.most(), self.rows.most(), self.width, self.segs, usize::from(self.has_b)],
    work = self.seqs.most() * self.rows.most() * self.width * if self.has_b { 3 } else { 2 },
    accepts = gated_accepts,
    emits = form.name() == self.o_form.name(),
    needs = Needs::default(),
    source = gated_source(self),
    launches = gated_launches,
    load = gated_load,
    load_key = tessera_lower::load_key((
        self.seqs, self.rows, self.width, self.segs, self.has_b, self.wide(),
        self.x_form.name(), self.a_form.name(), self.b_form.name(),
        self.g_form.name(), self.o_form.name(),
    )),
)]
struct GatedResid {
    seqs: Extent,
    rows: Extent,
    width: usize,
    segs: usize,
    has_b: bool,
    r0: Extent,
    r1: Extent,
    gates: [ModSpec; 3],
    x_form: &'static dyn Stored,
    a_form: &'static dyn Stored,
    b_form: &'static dyn Stored,
    g_form: &'static dyn Stored,
    o_form: &'static dyn Stored,
}

impl GatedResid {
    fn wide(&self) -> bool {
        self.width.is_multiple_of(WIDE) && self.gates[..self.segs].iter().all(|g| g.aligned(false))
    }

    fn w_step(&self) -> usize {
        if self.wide() {
            self.width / WIDE
        } else {
            self.width
        }
    }

    fn multi_seq(&self) -> bool {
        self.seqs.most() > 1
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        gated_kern_ir(
            self.segs as u32,
            self.has_b,
            self.wide(),
            self.multi_seq(),
            self.x_form,
            self.a_form,
            self.b_form,
            self.g_form,
            self.o_form,
        )
    }
}

fn gated_accepts(k: &GatedResid, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.a_form.name(),
        2 if k.has_b => form.name() == k.b_form.name(),
        _ => form.name() == k.g_form.name(),
    }
}

fn gated_source(k: &GatedResid) -> Source {
    let stem = format!(
        "gated_s{}{}{}{}",
        k.segs,
        if k.has_b { "b" } else { "" },
        if k.wide() { "_x4" } else { "" },
        if k.multi_seq() { "m" } else { "" },
    );
    Source::named(
        k.body(),
        plan_entry(
            &stem,
            &[
                k.x_form.name(),
                k.a_form.name(),
                k.b_form.name(),
                k.g_form.name(),
                k.o_form.name(),
            ],
        ),
    )
}

fn gated_launches(k: &GatedResid, step: &Step) -> Vec<Launch> {
    let a = step.read(1);
    let b = if k.has_b { step.read(2) } else { a.clone() };
    let gi = if k.has_b { 3 } else { 2 };
    let g0 = step.read(gi);
    let g1 = if k.segs >= 2 {
        step.read(gi + 1)
    } else {
        g0.clone()
    };
    let g2 = if k.segs == 3 {
        step.read(gi + 2)
    } else {
        g0.clone()
    };
    let reads = [step.read(0), a, b, g0, g1, g2];
    let w_step = k.w_step();
    let total = if k.seqs.runtime() {
        k.seqs.times(k.rows.most() * w_step)
    } else {
        k.rows.times(k.seqs.most() * w_step)
    };
    let scalars = [
        ("total", Arg::size(total)),
        ("rows", Arg::size(k.rows)),
        ("w_step", w_step.arg()),
        ("r0", Arg::size(k.r0)),
        ("r1", Arg::size(k.r1)),
        ("gs0", k.gates[0].stride.arg()),
        ("gs1", k.gates[1].stride.arg()),
        ("gs2", k.gates[2].stride.arg()),
        ("go0", k.gates[0].sc_off.arg()),
        ("go1", k.gates[1].sc_off.arg()),
        ("go2", k.gates[2].sc_off.arg()),
        ("ps0", usize::from(k.gates[0].per_seq).arg()),
        ("ps1", usize::from(k.gates[1].per_seq).arg()),
        ("ps2", usize::from(k.gates[2].per_seq).arg()),
    ];
    make_launch(&k.body(), step, Shape::line(total), &scalars, &reads)
}

fn gated_load(k: &GatedResid, _: usize) -> Option<Load> {
    let elems = k.seqs.most() * k.rows.most() * k.width;
    let g_bytes = k.g_form.bytes(k.seqs.most() * k.width) as f64;
    let mut reads = vec![k.x_form.bytes(elems) as f64, k.a_form.bytes(elems) as f64];
    if k.has_b {
        reads.push(k.b_form.bytes(elems) as f64);
    }
    reads.extend(std::iter::repeat_n(g_bytes, k.segs));
    Some(Load {
        threads: k.seqs.most() * k.rows.most() * k.w_step(),
        trip: k.body().trip(),
        reads,
        written: k.o_form.bytes(elems) as f64,
        flight: k.x_form.element_bytes() * if k.wide() { 4.0 } else { 1.0 },
        ..Load::default()
    })
}

#[derive(Clone, Copy)]
struct ModVec {
    buf: T,
    stride: usize,
    off: usize,
    per_seq: bool,
}

fn plain_float(tree: &Tree, t: T) -> Option<&'static dyn Stored> {
    let f = tree.node(t).form;
    (plain(f).name() == f.name() && f.dtype().is_float() && f.block() == 1).then_some(f)
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = &tree.node(t).term {
        let p = tree.node(t).args[0];
        if tree.root(t) || tree.node(p).form.name() != tree.node(t).form.name() {
            break;
        }
        t = p;
    }
    t
}

fn match_mod_vec(
    tree: &Tree,
    t: T,
    row_axis: usize,
    seqs: usize,
    rows: usize,
    width: usize,
) -> Option<ModVec> {
    let tn = tree.node(t);
    let (inner, from_expand) = match &tn.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if *axis as usize == row_axis => {
            if tree.root(t)
                || tn.shape.get(row_axis) != Some(&rows)
                || tree.elements(t) != seqs.checked_mul(rows)?.checked_mul(width)?
            {
                return None;
            }
            let src = tn.args[0];
            if tree.node(src).shape.get(row_axis) != Some(&1) {
                return None;
            }
            (src, true)
        }
        _ => (t, false),
    };
    let cur = peel_reshapes(tree, inner);
    let cn = tree.node(cur);
    let per_seq = if seqs > 1 && from_expand && tree.elements(cur) == seqs * width {
        true
    } else if tree.elements(cur) == width {
        false
    } else {
        return None;
    };
    if cn.shape.last() != Some(&width) {
        return None;
    }
    if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, len })) = &cn.term
        && let Some(last) = cn.shape.len().checked_sub(1)
        && *axis as usize == last
        && tree.eval(len) == Some(width as u64)
        && let Some(off) = tree.eval(start).and_then(|v| usize::try_from(v).ok())
    {
        let p = cn.args[0];
        let pn = tree.node(p);
        if let Some(&stride) = pn.shape.last()
            && off + width <= stride
            && pn.form.name() == cn.form.name()
            && tree.elements(p) == if per_seq { seqs * stride } else { stride }
            && plain_float(tree, p).is_some()
        {
            return Some(ModVec {
                buf: p,
                stride,
                off,
                per_seq,
            });
        }
    }
    plain_float(tree, cur)?;
    Some(ModVec {
        buf: cur,
        stride: width,
        off: 0,
        per_seq,
    })
}

fn match_ln_src(tree: &Tree, n: T, width: usize) -> Option<(T, f32)> {
    let nn = tree.node(n);
    let Term::Stage(Stage::Rms { eps }) = nn.term else {
        return None;
    };
    if nn.shape.last() != Some(&width) {
        return None;
    }
    let c = nn.args[0];
    if tree.root(c) || tree.node(c).term != Term::Stage(Stage::Center) {
        return None;
    }
    let x = tree.node(c).args[0];
    if tree.node(x).shape != nn.shape || plain_float(tree, x).is_none() {
        return None;
    }
    Some((x, eps))
}

struct AdalnBranch {
    x: T,
    eps: f32,
    sc: ModVec,
    sh: Option<ModVec>,
}

fn match_adaln_branch(
    tree: &Tree,
    at: T,
    row_axis: usize,
    seqs: usize,
    width: usize,
) -> Option<AdalnBranch> {
    let node = tree.node(at);
    let rows = *node.shape.get(row_axis)?;
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let [la, lb] = [node.args[0], node.args[1]];
    let try_core = |core: T, sh: Option<ModVec>| -> Option<AdalnBranch> {
        let cn = tree.node(core);
        if cn.term != Term::Stage(Stage::Add) || cn.args.len() != 2 {
            return None;
        }
        let [a, b] = [cn.args[0], cn.args[1]];
        for (mul_t, n_t) in [(a, b), (b, a)] {
            if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
                continue;
            }
            let mn = tree.node(mul_t);
            if mn.args.len() != 2 {
                continue;
            }
            let sc_t = if mn.args[0] == n_t {
                mn.args[1]
            } else if mn.args[1] == n_t {
                mn.args[0]
            } else {
                continue;
            };
            let Some((x, eps)) = match_ln_src(tree, n_t, width) else {
                continue;
            };
            let Some(sc) = match_mod_vec(tree, sc_t, row_axis, seqs, rows, width) else {
                continue;
            };
            return Some(AdalnBranch { x, eps, sc, sh });
        }
        None
    };
    for (core, sh_t) in [(la, lb), (lb, la)] {
        if !tree.root(core)
            && let Some(sh) = match_mod_vec(tree, sh_t, row_axis, seqs, rows, width)
            && let Some(br) = try_core(core, Some(sh))
        {
            return Some(br);
        }
    }
    try_core(at, None)
}

/// Unwraps `Permute -> Concat -> Permute` row join along `row_axis`.
fn unwrap_join(tree: &Tree, t: T, row_axis: usize) -> Option<(T, T)> {
    let is_swap = |u: T| -> Option<T> {
        let Term::Op(Op::View(View::Permute(ord))) = &tree.node(u).term else {
            return None;
        };
        let ok = (row_axis == 1 && ord.as_slice() == [0, 2, 1])
            || (row_axis == 0 && ord.as_slice() == [1, 0]);
        ok.then_some(tree.node(u).args[0])
    };
    let cat = is_swap(t)?;
    if tree.root(cat) {
        return None;
    }
    let cn = tree.node(cat);
    if cn.term != Term::Op(Op::View(View::Concat)) || cn.args.len() != 2 {
        return None;
    }
    let (pa, pb) = (cn.args[0], cn.args[1]);
    if tree.root(pa) || tree.root(pb) {
        return None;
    }
    Some((is_swap(pa)?, is_swap(pb)?))
}

/// Flattens left-associated row-join chain into 2 or 3 parts.
fn split_concat(tree: &Tree, at: T, row_axis: usize) -> Option<Vec<T>> {
    let n = tree.node(at);
    let (a, b) = unwrap_join(tree, at, row_axis)?;
    if tree.node(a).shape.len() != n.shape.len() || tree.node(b).shape.len() != n.shape.len() {
        return None;
    }
    if !tree.root(a)
        && let Some((a0, a1)) = unwrap_join(tree, a, row_axis)
        && tree.node(a0).shape[row_axis]
            + tree.node(a1).shape[row_axis]
            + tree.node(b).shape[row_axis]
            == n.shape[row_axis]
    {
        return Some(vec![a0, a1, b]);
    }
    if tree.node(a).shape[row_axis] + tree.node(b).shape[row_axis] == n.shape[row_axis] {
        return Some(vec![a, b]);
    }
    None
}

/// Matches contiguous axis-`row_axis` slices of one shared parent tensor.
fn match_slices(
    tree: &Tree,
    nodes: &[T],
    row_axis: usize,
    total_rows: usize,
) -> Option<(T, [Extent; 2])> {
    let mut parent = None;
    let mut lens_expr: Vec<DimExpr> = Vec::with_capacity(nodes.len());
    let mut exts = [Extent::Fixed(0); 2];
    let mut fixed_sum = 0usize;
    for (idx, &t) in nodes.iter().enumerate() {
        if tree.root(t) {
            return None;
        }
        let sn = tree.node(t);
        let Term::Op(Op::View(View::Slice { axis, start, len })) = &sn.term else {
            return None;
        };
        if *axis as usize != row_axis {
            return None;
        }
        let p = sn.args[0];
        if let Some(prev) = parent
            && prev != p
        {
            return None;
        }
        parent = Some(p);
        let seg_ext = sn.extents[row_axis];
        let want_start = if idx == 0 {
            DimExpr::from(0u64)
        } else if idx == 1 {
            lens_expr[0].clone()
        } else {
            lens_expr[0].clone() + lens_expr[1].clone()
        };
        let exact_ok = *start == want_start;
        let fixed_ok = !seg_ext.runtime()
            && !exts[0].runtime()
            && (idx < 2 || !exts[1].runtime())
            && tree.eval(start) == Some(fixed_sum as u64);
        if !exact_ok && !fixed_ok {
            return None;
        }
        if idx < 2 {
            exts[idx] = seg_ext;
        }
        fixed_sum += sn.shape[row_axis];
        lens_expr.push(len.clone());
    }
    let p = parent?;
    if fixed_sum != total_rows || tree.node(p).shape[row_axis] != total_rows {
        return None;
    }
    Some((p, exts))
}

fn shape_info(tree: &Tree, at: T) -> Option<(usize, Extent, Extent, usize)> {
    let n = tree.node(at);
    let rank = n.shape.len();
    if rank < 2 {
        return None;
    }
    let row_axis = rank - 2;
    let Extent::Fixed(width) = n.extents[rank - 1] else {
        return None;
    };
    let rows = n.extents[row_axis];
    let mut fixed = 1usize;
    let mut rt = None;
    for &e in &n.extents[..row_axis] {
        match e {
            Extent::Fixed(v) => fixed = fixed.checked_mul(v)?,
            Extent::Dim { .. } => {
                if rt.is_some() {
                    return None;
                }
                rt = Some(e);
            }
        }
    }
    let seqs = match rt {
        Some(e) => e.times(fixed),
        None => Extent::Fixed(fixed),
    };
    if seqs.runtime() && rows.runtime() {
        return None;
    }
    let total = seqs.most().checked_mul(rows.most())?.checked_mul(width)?;
    if total == 0 || total > u32::MAX as usize {
        return None;
    }
    Some((row_axis, seqs, rows, width))
}

fn finish_adaln(mut k: Adaln, reads: Vec<Read>, len: usize) -> Option<Vec<Draft>> {
    k.warps = pick_warps(k.width, k.lanes, k.wide());
    let threads = k
        .seqs
        .most()
        .checked_mul(k.rows.most())?
        .checked_mul(k.warps * k.lanes)?;
    (threads <= u32::MAX as usize).then(|| vec![Draft::new(k, reads, len)])
}

fn propose_adaln(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (row_axis, seqs, rows, width) = shape_info(tree, at)?;
    let o_form = writable(tree.node(at).form);
    let len = tree.elements(at);
    if let Some(parts) = split_concat(tree, at, row_axis) {
        let mut brs = Vec::with_capacity(parts.len());
        for &p in &parts {
            if tree.root(p) {
                return None;
            }
            brs.push(match_adaln_branch(tree, p, row_axis, seqs.most(), width)?);
        }
        let xs_parts: Vec<T> = brs.iter().map(|b| b.x).collect();
        let (xs, [r0, r1]) = match_slices(tree, &xs_parts, row_axis, rows.most())?;
        let x_form = plain_float(tree, xs)?;
        let eps = brs[0].eps;
        let has_shift = brs[0].sh.is_some();
        let m_form = plain_float(tree, brs[0].sc.buf)?;
        let mut mods = [ModSpec {
            stride: width,
            sc_off: 0,
            sh_off: 0,
            per_seq: false,
        }; 3];
        let mut reads = vec![Read::Node(xs)];
        for (i, b) in brs.iter().enumerate() {
            if b.eps != eps
                || b.sh.is_some() != has_shift
                || plain_float(tree, b.sc.buf)?.name() != m_form.name()
            {
                return None;
            }
            let sh_off = match b.sh {
                Some(sh)
                    if sh.buf == b.sc.buf
                        && sh.stride == b.sc.stride
                        && sh.per_seq == b.sc.per_seq =>
                {
                    sh.off
                }
                Some(_) => return None,
                None => 0,
            };
            mods[i] = ModSpec {
                stride: b.sc.stride,
                sc_off: b.sc.off,
                sh_off,
                per_seq: b.sc.per_seq,
            };
            reads.push(Read::Node(b.sc.buf));
        }
        return finish_adaln(
            Adaln {
                seqs,
                rows,
                width,
                segs: brs.len(),
                r0,
                r1,
                mods,
                has_shift,
                eps,
                lanes: tree.lanes,
                warps: 1,
                x_form,
                m_form,
                o_form,
            },
            reads,
            len,
        );
    }
    let br = match_adaln_branch(tree, at, row_axis, seqs.most(), width)?;
    let (x_form, m_form) = (plain_float(tree, br.x)?, plain_float(tree, br.sc.buf)?);
    let mut mods = [ModSpec {
        stride: br.sc.stride,
        sc_off: br.sc.off,
        sh_off: 0,
        per_seq: br.sc.per_seq,
    }; 3];
    let mut reads = vec![Read::Node(br.x), Read::Node(br.sc.buf)];
    if let Some(sh) = br.sh {
        if plain_float(tree, sh.buf)?.name() != m_form.name() {
            return None;
        }
        mods[0].sh_off = sh.off;
        mods[1] = ModSpec {
            stride: sh.stride,
            sc_off: 0,
            sh_off: sh.off,
            per_seq: sh.per_seq,
        };
        reads.push(Read::Node(sh.buf));
    }
    finish_adaln(
        Adaln {
            seqs,
            rows,
            width,
            segs: 1,
            r0: rows,
            r1: Extent::Fixed(0),
            mods,
            has_shift: br.sh.is_some(),
            eps: br.eps,
            lanes: tree.lanes,
            warps: 1,
            x_form,
            m_form,
            o_form,
        },
        reads,
        len,
    )
}

struct GatedBranch {
    x: T,
    y: T,
    g: ModVec,
}

fn match_gated_branch(
    tree: &Tree,
    at: T,
    row_axis: usize,
    seqs: usize,
    width: usize,
) -> Option<GatedBranch> {
    let n = tree.node(at);
    let rows = *n.shape.get(row_axis)?;
    if n.term != Term::Stage(Stage::Add) || n.args.len() != 2 {
        return None;
    }
    let [a, b] = [n.args[0], n.args[1]];
    let len = tree.elements(at);
    for (x, mul_t) in [(a, b), (b, a)] {
        if tree.elements(x) != len
            || tree.root(mul_t)
            || tree.node(mul_t).term != Term::Stage(Stage::Mul)
        {
            continue;
        }
        let mn = tree.node(mul_t);
        if mn.args.len() != 2 {
            continue;
        }
        for (y, g_t) in [(mn.args[0], mn.args[1]), (mn.args[1], mn.args[0])] {
            if tree.elements(y) != len {
                continue;
            }
            if let Some(g) = match_mod_vec(tree, g_t, row_axis, seqs, rows, width) {
                return Some(GatedBranch { x, y, g });
            }
        }
    }
    None
}

struct SumSrc {
    a: T,
    b: Option<T>,
    a_form: &'static dyn Stored,
    b_form: &'static dyn Stored,
}

fn unwrap_sum(tree: &Tree, y: T, len: usize) -> Option<SumSrc> {
    let yn = tree.node(y);
    if !tree.root(y)
        && yn.term == Term::Stage(Stage::Add)
        && yn.args.len() == 2
        && tree.elements(yn.args[0]) == len
        && tree.elements(yn.args[1]) == len
        && let (Some(a_form), Some(b_form)) =
            (plain_float(tree, yn.args[0]), plain_float(tree, yn.args[1]))
    {
        return Some(SumSrc {
            a: yn.args[0],
            b: Some(yn.args[1]),
            a_form,
            b_form,
        });
    }
    let a_form = plain_float(tree, y)?;
    Some(SumSrc {
        a: y,
        b: None,
        a_form,
        b_form: a_form,
    })
}

fn propose_gated(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (row_axis, seqs, rows, width) = shape_info(tree, at)?;
    let o_form = writable(tree.node(at).form);
    let len = tree.elements(at);
    if let Some(parts) = split_concat(tree, at, row_axis) {
        let mut brs = Vec::with_capacity(parts.len());
        for &p in &parts {
            if tree.root(p) {
                return None;
            }
            brs.push(match_gated_branch(tree, p, row_axis, seqs.most(), width)?);
        }
        let xs_p: Vec<T> = brs.iter().map(|b| b.x).collect();
        let y_p: Vec<T> = brs.iter().map(|b| b.y).collect();
        let (xs, [r0, r1]) = match_slices(tree, &xs_p, row_axis, rows.most())?;
        let (y, [yr0, yr1]) = match_slices(tree, &y_p, row_axis, rows.most())?;
        if r0 != yr0 || r1 != yr1 {
            return None;
        }
        let x_form = plain_float(tree, xs)?;
        let SumSrc {
            a,
            b: b_opt,
            a_form,
            b_form,
        } = unwrap_sum(tree, y, len)?;
        let g_form = plain_float(tree, brs[0].g.buf)?;
        let mut gates = [ModSpec {
            stride: width,
            sc_off: 0,
            sh_off: 0,
            per_seq: false,
        }; 3];
        let mut reads = vec![Read::Node(xs), Read::Node(a)];
        if let Some(b) = b_opt {
            reads.push(Read::Node(b));
        }
        for (i, br) in brs.iter().enumerate() {
            if plain_float(tree, br.g.buf)?.name() != g_form.name() {
                return None;
            }
            gates[i] = ModSpec {
                stride: br.g.stride,
                sc_off: br.g.off,
                sh_off: 0,
                per_seq: br.g.per_seq,
            };
            reads.push(Read::Node(br.g.buf));
        }
        let kernel = GatedResid {
            seqs,
            rows,
            width,
            segs: brs.len(),
            has_b: b_opt.is_some(),
            r0,
            r1,
            gates,
            x_form,
            a_form,
            b_form,
            g_form,
            o_form,
        };
        return Some(vec![Draft::new(kernel, reads, len)]);
    }
    let br = match_gated_branch(tree, at, row_axis, seqs.most(), width)?;
    let x_form = plain_float(tree, br.x)?;
    let SumSrc {
        a,
        b: b_opt,
        a_form,
        b_form,
    } = unwrap_sum(tree, br.y, len)?;
    let g_form = plain_float(tree, br.g.buf)?;
    let mut reads = vec![Read::Node(br.x), Read::Node(a)];
    if let Some(b) = b_opt {
        reads.push(Read::Node(b));
    }
    reads.push(Read::Node(br.g.buf));
    let gate = ModSpec {
        stride: br.g.stride,
        sc_off: br.g.off,
        sh_off: 0,
        per_seq: br.g.per_seq,
    };
    let kernel = GatedResid {
        seqs,
        rows,
        width,
        segs: 1,
        has_b: b_opt.is_some(),
        r0: rows,
        r1: Extent::Fixed(0),
        gates: [gate; 3],
        x_form,
        a_form,
        b_form,
        g_form,
        o_form,
    };
    Some(vec![Draft::new(kernel, reads, len)])
}

tessera_lower::rule!("adaln", propose_adaln);
tessera_lower::rule!("gated_resid", propose_gated);
