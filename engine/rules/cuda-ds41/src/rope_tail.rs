//! CUDA Blackwell fused rule for partial-RoPE tails (`rope_tail_at` and `rope_heads`).

use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const ROPE_SRC: &str = include_str!("rope_tail.cu");
const THREADS: usize = 256;

tessera_device::device_module!(ds41_rope_mod = Cuda("ds41_rope_tail.cu", ROPE_SRC));

fn rt_source(entry: &'static str) -> Source {
    let text = ds41_rope_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

#[derive(Clone, Copy, Debug)]
struct RopeTailCore {
    rows: Extent,
    heads: usize,
    nope: usize,
    half: usize,
    cos_off: usize,
    inv: bool,
    x_bf16: bool,
    c_bf16: bool,
    s_bf16: bool,
}

impl RopeTailCore {
    fn key(&self) -> impl std::hash::Hash + '_ {
        (
            self.rows,
            self.heads,
            self.nope,
            self.half,
            self.inv,
            self.x_bf16,
            self.c_bf16,
            self.s_bf16,
        )
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => io_match(self.x_bf16, form),
            1 => io_match(self.c_bf16, form),
            2 => io_match(self.s_bf16, form),
            _ => false,
        }
    }

    fn launch(&self, step: &Step, out_bf16: Option<bool>) -> Vec<Launch> {
        let dim_half = if out_bf16.is_some() {
            self.nope / 2 + self.half
        } else {
            self.half
        };
        let total = (self.rows.most() * self.heads * dim_half).max(1);
        let sign = if self.inv { 1.0f32 } else { -1.0f32 };
        let mut args = if out_bf16.is_some() {
            vec![step.read(0), step.read(1), step.read(2), step.out()]
        } else {
            vec![step.out(), step.read(1), step.read(2)]
        };
        args.extend([
            Arg::size(self.rows),
            Arg::count(self.heads),
            Arg::count(self.nope),
            Arg::count(self.half),
            Arg::count(self.cos_off),
            Arg::value(&sign),
            Arg::count(usize::from(self.x_bf16)),
            Arg::count(usize::from(self.c_bf16)),
            Arg::count(usize::from(self.s_bf16)),
        ]);
        if let Some(o_bf16) = out_bf16 {
            args.push(Arg::count(usize::from(o_bf16)));
        }
        vec![Launch {
            args,
            shape: Shape::grid((total.div_ceil(THREADS), 1), THREADS),
        }]
    }

    fn load(&self, out_bf16: Option<bool>) -> Option<Load> {
        let rows = self.rows.most().max(1);
        let width = |bf16: bool| if bf16 { 2 } else { 4 };
        let (elems, threads, o_b) = match out_bf16 {
            Some(o) => (
                rows * self.heads * (self.nope + self.half * 2),
                rows * self.heads * (self.nope / 2 + self.half),
                width(o),
            ),
            None => (
                rows * self.heads * self.half * 2,
                rows * self.heads * self.half,
                width(self.x_bf16),
            ),
        };
        let cs = rows * self.half;
        Some(Load {
            threads: threads.max(1),
            group: THREADS,
            trips: 1.0,
            trip: Ops::default(),
            reads: vec![
                (elems * width(self.x_bf16)) as f64,
                (cs * width(self.c_bf16)) as f64,
                (cs * width(self.s_bf16)) as f64,
            ],
            written: (elems * o_b) as f64,
            ..Default::default()
        })
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_rope_tail_inplace",
    sizes = [self.0.rows.most(), self.0.heads, self.0.nope, self.0.half],
    work = self.0.rows.most() * self.0.heads * self.0.half * 2,
    accepts = rti_accepts,
    emits = rti_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = rt_source("tessera_ds41_rope_tail_inplace"),
    launches = rti_launches,
    load = rti_load,
    load_key = load_key(self.0.key()),
    overwrites,
    unproven,
)]
struct Ds41RopeTailInPlace(RopeTailCore);

fn rti_accepts(k: &Ds41RopeTailInPlace, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn rti_emits(k: &Ds41RopeTailInPlace, form: &dyn Stored) -> bool {
    io_match(k.0.x_bf16, form)
}

fn rti_launches(k: &Ds41RopeTailInPlace, step: &Step) -> Vec<Launch> {
    k.0.launch(step, None)
}

fn rti_load(k: &Ds41RopeTailInPlace, _: usize) -> Option<Load> {
    k.0.load(None)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_rope_tail_copy",
    sizes = [self.core.rows.most(), self.core.heads, self.core.nope, self.core.half],
    work = self.core.rows.most() * self.core.heads * (self.core.nope + self.core.half * 2),
    accepts = rtc_accepts,
    emits = rtc_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = rt_source("tessera_ds41_rope_tail_copy"),
    launches = rtc_launches,
    load = rtc_load,
    load_key = load_key((self.core.key(), self.out_bf16)),
    unproven,
)]
struct Ds41RopeTailCopy {
    core: RopeTailCore,
    out_bf16: bool,
}

fn rtc_accepts(k: &Ds41RopeTailCopy, input: usize, form: &dyn Stored) -> bool {
    k.core.accepts(input, form)
}

fn rtc_emits(k: &Ds41RopeTailCopy, form: &dyn Stored) -> bool {
    io_match(k.out_bf16, form)
}

fn rtc_launches(k: &Ds41RopeTailCopy, step: &Step) -> Vec<Launch> {
    k.core.launch(step, Some(k.out_bf16))
}

fn rtc_load(k: &Ds41RopeTailCopy, _: usize) -> Option<Load> {
    k.core.load(Some(k.out_bf16))
}

fn peel_cos(tree: &Tree, mut t: T, head_ax: Option<u32>) -> Option<(T, usize, bool, bool)> {
    let mut slice_start: Option<(u64, usize)> = None;
    let mut expanded = false;
    while !tree.leaf(t) {
        let n = tree.node(t);
        match &n.term {
            Term::Op(Op::View(View::Reshape(_))) => t = n.args[0],
            Term::Op(Op::View(View::Expand { axis, .. })) => {
                let src = n.args[0];
                if head_ax == Some(*axis) && tree.node(src).shape.get(*axis as usize) == Some(&1) {
                    expanded = true;
                    t = src;
                } else {
                    break;
                }
            }
            Term::Op(Op::View(View::Slice { axis: 0, start, .. })) if slice_start.is_none() => {
                let Some(st) = tree.eval(start) else { break };
                let src = n.args[0];
                slice_start = Some((st, tree.node(src).shape[0]));
                t = src;
            }
            _ => break,
        }
    }
    let (row_off, sliced) = match slice_start {
        None => (0, false),
        Some((st, pre_d0)) => {
            let sh = &tree.node(t).shape;
            if sh.len() < 2 || sh[0] != pre_d0 || pre_d0 == 0 {
                return None;
            }
            let inner: usize = sh[1..sh.len() - 1].iter().product();
            (usize::try_from(st).ok()?.checked_mul(inner)?, true)
        }
    };
    Some((t, row_off, expanded, sliced))
}

fn peel_scale_mul(tree: &Tree, mut t: T) -> Option<(T, T, f32)> {
    let mut scale = 1.0f32;
    while let Term::Stage(Stage::Scale(v)) = tree.node(t).term {
        scale *= v;
        t = tree.node(t).args[0];
    }
    let n = tree.node(t);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 {
        return None;
    }
    Some((n.args[0], n.args[1], scale))
}

fn is_heads_back(order: &[u32], rank: usize) -> bool {
    if order.len() != rank || rank < 3 {
        return false;
    }
    let r = rank - 2;
    (0..r).all(|i| order[i] as usize == i + 1) && order[r] == 0 && order[r + 1] as usize == r + 1
}

fn is_heads_to(order: &[u32], rank: usize) -> bool {
    if order.len() != rank || rank < 3 {
        return false;
    }
    let r = rank - 2;
    order[0] as usize == r
        && (0..r).all(|i| order[i + 1] as usize == i)
        && order[r + 1] as usize == r + 1
}

pub(crate) fn lead_extent(extents: &[Extent]) -> Option<Extent> {
    if extents.is_empty() {
        return None;
    }
    let mut runtime: Option<Extent> = None;
    let mut fixed = 1usize;
    for &e in extents {
        if e.runtime() {
            if runtime.is_some() {
                return None;
            }
            runtime = Some(e);
        } else {
            fixed = fixed.checked_mul(e.most())?;
        }
    }
    Some(match runtime {
        Some(r) => r.times(fixed),
        None => Extent::Fixed(fixed),
    })
}

fn match_pair_slice(tree: &Tree, t: T, want_start: u64, last_ax: u32) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return None;
    };
    if axis != last_ax || tree.eval(start) != Some(want_start) || n.shape.last() != Some(&1) {
        return None;
    }
    Some(n.args[0])
}

/// Extracts `(cos_or_sin_arg, is_even_branch, scale)` from a `Mul`/`Scale` addend.
fn match_branch(tree: &Tree, t: T, even: T, odd: T) -> Option<(T, bool, f32)> {
    let (a, b, sc) = peel_scale_mul(tree, t)?;
    if a == even {
        Some((b, true, sc))
    } else if b == even {
        Some((a, true, sc))
    } else if a == odd {
        Some((b, false, sc))
    } else if b == odd {
        Some((a, false, sc))
    } else {
        None
    }
}

/// Extracts `(cos_view, sin_view, sign)` from `re = even*c + sign*odd*s`.
fn match_rot_add(tree: &Tree, add_t: T, primary: T, other: T) -> Option<(T, T, f32)> {
    let n = tree.node(add_t);
    if n.term != Term::Stage(Stage::Add) || n.args.len() != 2 {
        return None;
    }
    let b0 = match_branch(tree, n.args[0], primary, other)?;
    let b1 = match_branch(tree, n.args[1], primary, other)?;
    let ((c_v, c_sc), (s_v, s_sc)) = match (b0, b1) {
        ((c, true, cs), (s, false, ss)) => ((c, cs), (s, ss)),
        ((s, false, ss), (c, true, cs)) => ((c, cs), (s, ss)),
        _ => return None,
    };
    if (c_sc - 1.0).abs() > 1e-6 || (s_sc.abs() - 1.0).abs() > 1e-6 {
        return None;
    }
    Some((c_v, s_v, s_sc))
}

pub(crate) struct RopeTailMatch {
    pub(crate) x_t: T,
    pub(crate) base: T,
    pub(crate) base_unshared: bool,
    pub(crate) cos: T,
    pub(crate) sin: T,
    pub(crate) rows: Extent,
    pub(crate) heads: usize,
    pub(crate) nope: usize,
    pub(crate) half: usize,
    pub(crate) cos_off: usize,
    pub(crate) inv: bool,
    pub(crate) x_bf16: bool,
    pub(crate) c_bf16: bool,
    pub(crate) s_bf16: bool,
    pub(crate) out_bf16: bool,
}

pub(crate) fn match_rope_tail(tree: &Tree, at: T) -> Option<RopeTailMatch> {
    let end = tree.node(at);
    let rank = end.shape.len();
    let (cat_t, has_heads) = match &end.term {
        Term::Op(Op::View(View::Permute(order))) if is_heads_back(order, rank) => {
            (end.args[0], true)
        }
        Term::Op(Op::View(View::Concat)) if rank >= 2 => (at, false),
        _ => return None,
    };

    let cat_n = tree.node(cat_t);
    if cat_n.term != Term::Op(Op::View(View::Concat)) || cat_n.args.len() != 2 {
        return None;
    }
    let last_ax = (rank - 1) as u32;
    let (nope_sl, rot_flat) = (cat_n.args[0], cat_n.args[1]);
    let nope_n = tree.node(nope_sl);
    let Term::Op(Op::View(View::Slice {
        axis: n_ax,
        start: ref n_st,
        ..
    })) = nope_n.term
    else {
        return None;
    };
    if n_ax != last_ax || tree.eval(n_st) != Some(0) {
        return None;
    }
    let nope = *nope_n.shape.last()?;
    let x_in = nope_n.args[0];
    let has_heads = has_heads
        || (rank >= 3
            && end.shape[1..rank - 1].iter().all(|&d| d == 1)
            && matches!(
                &tree.node(x_in).term,
                Term::Op(Op::View(View::Permute(order))) if is_heads_to(order, rank)
            ));

    let rot_n = tree.node(rot_flat);
    if !matches!(rot_n.term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let rope = *rot_n.shape.last()?;
    if nope == 0 || rope == 0 || !nope.is_multiple_of(2) || !rope.is_multiple_of(2) {
        return None;
    }
    let half = rope / 2;
    let re_ro_t = rot_n.args[0];
    let re_ro_n = tree.node(re_ro_t);
    if re_ro_n.term != Term::Op(Op::View(View::Concat))
        || re_ro_n.args.len() != 2
        || re_ro_n.shape.last() != Some(&2)
    {
        return None;
    }
    let (re_t, ro_t) = (re_ro_n.args[0], re_ro_n.args[1]);

    // Locate `even` and `odd` slices of `pairs = x_in.slice(last_ax, nope, rope).reshape(...)`.
    let re_n = tree.node(re_t);
    if re_n.term != Term::Stage(Stage::Add) || re_n.args.len() != 2 {
        return None;
    }
    let pair_ax = rank as u32;
    let mut found_even_odd: Option<(T, T, T)> = None;
    for &arg in &re_n.args {
        let Some((a, b, _)) = peel_scale_mul(tree, arg) else {
            continue;
        };
        for cand in [a, b] {
            if let Some(pairs) = match_pair_slice(tree, cand, 0, pair_ax) {
                found_even_odd = Some((cand, pairs, T(0)));
                break;
            }
        }
        if found_even_odd.is_some() {
            break;
        }
    }
    let (even, pairs, _) = found_even_odd?;
    let mut odd_t: Option<T> = None;
    for &arg in &re_n.args {
        let Some((a, b, _)) = peel_scale_mul(tree, arg) else {
            continue;
        };
        for cand in [a, b] {
            if match_pair_slice(tree, cand, 1, pair_ax) == Some(pairs) {
                odd_t = Some(cand);
                break;
            }
        }
        if odd_t.is_some() {
            break;
        }
    }
    let odd = odd_t?;

    // Verify `pairs` comes from `x_in.slice(last_ax, nope, rope)`.
    let pairs_n = tree.node(pairs);
    if !matches!(pairs_n.term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let rope_sl = pairs_n.args[0];
    let rope_n = tree.node(rope_sl);
    let Term::Op(Op::View(View::Slice {
        axis: r_ax,
        start: ref r_st,
        ..
    })) = rope_n.term
    else {
        return None;
    };
    if r_ax != last_ax
        || tree.eval(r_st) != Some(nope as u64)
        || rope_n.shape.last() != Some(&rope)
        || rope_n.args[0] != x_in
    {
        return None;
    }

    // Match `re = even*c + sign*odd*s` and `ro = odd*c - sign*even*s`.
    let head_ax = (!has_heads && rank >= 3).then_some((rank - 2) as u32);
    let (cos_v, sin_v, sign) = match_rot_add(tree, re_t, even, odd)?;
    let (cos2_v, sin2_v, sign2) = match_rot_add(tree, ro_t, odd, even)?;
    let (cos, cos_off, c_exp, c_sl) = peel_cos(tree, cos_v, head_ax)?;
    let (sin, sin_off, s_exp, s_sl) = peel_cos(tree, sin_v, head_ax)?;
    let (cos2, cos_off2, c_exp2, _) = peel_cos(tree, cos2_v, head_ax)?;
    let (sin2, sin_off2, s_exp2, _) = peel_cos(tree, sin2_v, head_ax)?;
    if cos != cos2
        || sin != sin2
        || cos_off != cos_off2
        || sin_off != sin_off2
        || cos_off != sin_off
        || c_exp != c_exp2
        || s_exp != s_exp2
        || c_exp != s_exp
        || (sign + sign2).abs() > 1e-6
    {
        return None;
    }
    let inv = sign > 0.0;

    // Unwrap `Permute(to)` for `rope_heads` and resolve rows and heads.
    let (mut x_t, rows_ext, heads, internal_x_readers) = if has_heads {
        let xin = tree.node(x_in);
        let Term::Op(Op::View(View::Permute(order))) = &xin.term else {
            return None;
        };
        if !is_heads_to(order, rank) {
            return None;
        }
        let orig = xin.args[0];
        let on = tree.node(orig);
        let rows = lead_extent(&on.extents[..rank - 2])?;
        let heads = on.shape[rank - 2];
        (orig, rows, heads, 1usize)
    } else if c_exp {
        if end.extents[rank - 2].runtime() {
            return None;
        }
        let rows = lead_extent(&end.extents[..rank - 2])?;
        let heads = end.shape[rank - 2];
        (x_in, rows, heads, 2usize)
    } else {
        let rows = lead_extent(&end.extents[..rank - 1])?;
        (x_in, rows, 1usize, 2usize)
    };

    let dim = nope + rope;
    let cos_ok = |t: T, sliced: bool| {
        let el = tree.elements(t);
        if sliced {
            el.is_multiple_of(half) && (cos_off + rows_ext.most()) * half <= el
        } else {
            el == rows_ext.most() * half
        }
    };
    if heads == 0
        || end.shape[rank - 1] != dim
        || tree.elements(x_t) != rows_ext.most() * heads * dim
        || !cos_ok(cos, c_sl)
        || !cos_ok(sin, s_sl)
    {
        return None;
    }

    let is_out = |t: T| tree.outputs.iter().any(|&(o, _)| o == t);
    let mut base = x_t;
    let mut base_unshared = !is_out(base) && tree.readers_of(base).len() == internal_x_readers;
    if has_heads {
        base_unshared &= !is_out(x_in) && tree.readers_of(x_in).len() == 2;
    }
    while matches!(tree.node(base).term, Term::Op(Op::View(View::Reshape(_)))) {
        let next = tree.node(base).args[0];
        base_unshared &= !is_out(next) && tree.readers_of(next).len() == 1;
        if !tree.root(base) && base_unshared {
            x_t = next;
        }
        base = next;
    }

    let x_form = tree.node(x_t).form;
    let c_form = tree.node(cos).form;
    let s_form = tree.node(sin).form;
    let out_form = writable(end.form);
    if !plain_io(x_form) || !plain_io(c_form) || !plain_io(s_form) || !plain_io(out_form) {
        return None;
    }
    let x_bf16 = x_form.name() == "bf16";
    let c_bf16 = c_form.name() == "bf16";
    let s_bf16 = s_form.name() == "bf16";
    let out_bf16 = out_form.name() == "bf16";

    Some(RopeTailMatch {
        x_t,
        base,
        base_unshared,
        cos,
        sin,
        rows: rows_ext,
        heads,
        nope,
        half,
        cos_off,
        inv,
        x_bf16,
        c_bf16,
        s_bf16,
        out_bf16,
    })
}

fn check_rope_tail(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_rope_tail(tree, at)?;
    let reads = vec![Read::Node(m.x_t), Read::Node(m.cos), Read::Node(m.sin)];
    let out_elems = m.rows.most() * m.heads * (m.nope + m.half * 2);
    let core = RopeTailCore {
        rows: m.rows,
        heads: m.heads,
        nope: m.nope,
        half: m.half,
        cos_off: m.cos_off,
        inv: m.inv,
        x_bf16: m.x_bf16,
        c_bf16: m.c_bf16,
        s_bf16: m.s_bf16,
    };
    let can_inplace = m.base_unshared && !tree.leaf(m.base) && m.x_bf16 == m.out_bf16;
    if can_inplace {
        Some(Ok(vec![Draft::new(
            Ds41RopeTailInPlace(core),
            reads,
            out_elems,
        )]))
    } else {
        let k = Ds41RopeTailCopy {
            core,
            out_bf16: m.out_bf16,
        };
        Some(Ok(vec![Draft::new(k, reads, out_elems)]))
    }
}

cuda_rule!("fast_ds41_rope_tail", check = check_rope_tail);
