//! Parallel row-wise `memcpy` concat and strided view kernels on CPU.

use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Draft, GUESS, Home, Kernel, Launch, Shape, Step, T, Term, Tree, ZoneKind, source,
};

const TARGET_TASKS: usize = 48;

fn elem_bytes(form: &dyn Stored) -> Option<usize> {
    if form.block() != 1 {
        return None;
    }
    match form.dtype() {
        DType::F32 | DType::U32 => Some(4),
        DType::Bf16 | DType::F16 => Some(2),
        _ => None,
    }
}

/// One thread per row strip, copying each side with `memcpy`.
#[kernel]
fn cpu_join(
    #[form(form)] a: Buf<Dyn>,
    #[form(form)] b: Buf<Dyn>,
    #[form(form)] mut out: BufMut<Dyn>,
    rows: u32,
    left: u32,
    right: u32,
    elem_bytes: u32,
    strip: u32,
    #[build] form: &'static dyn Stored,
) {
    let row0 = gid() * strip;
    if row0 >= rows {
        return;
    }
    let count = if rows - row0 < strip {
        rows - row0
    } else {
        strip
    };
    out.copy_join(a, b, row0, count, left, right, elem_bytes);
}

/// Parallel row-wise CPU concat kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_join",
    sizes = [self.rows, self.left, self.right],
    work = self.rows * (self.left + self.right),
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == self.form.name(),
    emits = form.name() == self.form.name(),
    source = source("cpu_join", cpu_join_ir(self.form)),
    launches = join_launches,
)]
struct CpuJoin {
    rows: usize,
    left: usize,
    right: usize,
    elem_bytes: usize,
    form: &'static dyn Stored,
}

fn join_launches(k: &CpuJoin, step: &Step) -> Vec<Launch> {
    let total = k.rows * (k.left + k.right);
    let stripes = if total < 4096 {
        1
    } else {
        TARGET_TASKS.min(k.rows.div_ceil(64).max(1))
    };
    let strip = k.rows.div_ceil(stripes);
    let shape = Shape::Grid {
        across: stripes,
        down: 1,
        threads: 1,
    };
    vec![Launch::plain(
        step,
        &[k.rows, k.left, k.right, k.elem_bytes, strip],
        shape,
    )]
}

/// One thread per row strip, copying strided or contiguous slices.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_strided(
    #[form(form)] x: Buf<Dyn>,
    #[form(form)] mut out: BufMut<Dyn>,
    rows: u32,
    upper: u32,
    mid: u32,
    inner: u32,
    outer_step: u32,
    upper_step: u32,
    mid_step: u32,
    inner_step: u32,
    start: u32,
    elem_bytes: u32,
    strip: u32,
    #[build] form: &'static dyn Stored,
) {
    let row0 = gid() * strip;
    if row0 >= rows {
        return;
    }
    let count = if rows - row0 < strip {
        rows - row0
    } else {
        strip
    };
    out.copy_strided(
        x, row0, count, upper, mid, inner, outer_step, upper_step, mid_step, inner_step, start,
        elem_bytes,
    );
}

/// Parallel row-wise CPU strided view kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_strided",
    sizes = [self.rows, self.inner],
    work = self.rows * self.inner,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    accepts = form.name() == self.form.name(),
    emits = form.name() == self.form.name(),
    source = source("cpu_strided", cpu_strided_ir(self.form)),
    launches = strided_launches,
)]
struct CpuStrided {
    rows: usize,
    upper: usize,
    mid: usize,
    inner: usize,
    outer_step: usize,
    upper_step: usize,
    mid_step: usize,
    inner_step: usize,
    start: usize,
    elem_bytes: usize,
    form: &'static dyn Stored,
}

fn strided_launches(k: &CpuStrided, step: &Step) -> Vec<Launch> {
    let total = k.rows * k.inner;
    let stripes = if total < 4096 {
        1
    } else {
        TARGET_TASKS.min(k.rows.div_ceil(32).max(1))
    };
    let strip = k.rows.div_ceil(stripes);
    let shape = Shape::Grid {
        across: stripes,
        down: 1,
        threads: 1,
    };
    vec![Launch::plain(
        step,
        &[
            k.rows,
            k.upper,
            k.mid,
            k.inner,
            k.outer_step,
            k.upper_step,
            k.mid_step,
            k.inner_step,
            k.start,
            k.elem_bytes,
            strip,
        ],
        shape,
    )]
}

fn dense_steps(shape: &[usize]) -> Vec<usize> {
    (0..shape.len())
        .map(|a| shape[a + 1..].iter().product::<usize>())
        .collect()
}

fn permute_runs(order: &[u32], shape: &[usize], steps: &[usize]) -> Vec<(usize, usize)> {
    order
        .iter()
        .map(|&a| a as usize)
        .filter(|&a| shape[a] != 1)
        .fold(Vec::new(), |mut acc: Vec<(usize, usize, usize)>, a| {
            let (sz, st) = (shape[a], steps[a]);
            if let Some(prev) = acc.last_mut()
                && prev.0 + 1 == a
                && prev.2 == sz * st
            {
                prev.0 = a;
                prev.1 *= sz;
                prev.2 = st;
            } else {
                acc.push((a, sz, st));
            }
            acc
        })
        .into_iter()
        .map(|(_, sz, st)| (sz, st))
        .collect()
}

fn make_strided(
    runs: &[(usize, usize)],
    len: usize,
    start: usize,
    form: &'static dyn Stored,
) -> Option<CpuStrided> {
    if runs.len() > 4 || len == 0 {
        return None;
    }
    let eb = elem_bytes(form)?;
    let mut all = vec![(1, 0); 4 - runs.len()];
    all.extend_from_slice(runs);
    let [
        (_, outer_step),
        (upper, upper_step),
        (mid, mid_step),
        (inner, inner_step),
    ] = all[..]
    else {
        return None;
    };
    if inner == 0 || !len.is_multiple_of(inner) {
        return None;
    }
    let rows = len / inner;
    let dims = [
        rows, upper, mid, inner, outer_step, upper_step, mid_step, inner_step, start,
    ];
    if dims.iter().any(|&v| u32::try_from(v).is_err()) {
        return None;
    }
    Some(CpuStrided {
        rows,
        upper,
        mid,
        inner,
        outer_step,
        upper_step,
        mid_step,
        inner_step,
        start,
        elem_bytes: eb,
        form,
    })
}

fn view_runs(
    tree: &Tree,
    view: &View,
    shape: &[usize],
    len: usize,
) -> Option<(Vec<(usize, usize)>, usize)> {
    let prod = |s: &[usize]| s.iter().product::<usize>();
    match view {
        View::Slice { axis, start, .. } => {
            let a = *axis as usize;
            let inner = prod(&shape[a + 1..]);
            let off = tree.eval(start)? as usize;
            let mid = len / prod(&shape[..a]).max(1) / inner.max(1);
            Some((
                vec![(prod(&shape[..a]), shape[a] * inner), (mid * inner, 1)],
                off * inner,
            ))
        }
        View::Expand { axis, .. } => {
            let a = *axis as usize;
            let inner = prod(&shape[a + 1..]);
            let mid = len / prod(&shape[..a]).max(1) / inner.max(1);
            Some((vec![(prod(&shape[..a]), inner), (mid, 0), (inner, 1)], 0))
        }
        View::Permute(order) => {
            let steps = dense_steps(shape);
            Some((permute_runs(order, shape, &steps), 0))
        }
        View::Reshape(_) | View::Concat => None,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(view)) = &node.term else {
        return None;
    };
    let ours = |t: &T| {
        let n = tree.node(*t);
        n.form.dtype().is_float() && !matches!(n.term, Term::Leaf(Home::Weight(_) | Home::Part(..)))
    };
    if !node.args.iter().all(ours) {
        return None;
    }
    let out_form = writable(node.form);
    let eb = elem_bytes(out_form)?;
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    let x = node.args[0];
    if *view == View::Concat {
        let y = node.args[1];
        if matches!(tree.node(x).term, Term::Op(Op::Append(_)))
            || matches!(tree.node(y).term, Term::Op(Op::Append(_)))
        {
            return None;
        }
        let (af, bf) = (plain(tree.node(x).form), plain(tree.node(y).form));
        if af.name() != out_form.name() || bf.name() != out_form.name() {
            return None;
        }
        let left = *tree.node(x).shape.last().unwrap_or(&1);
        let right = *tree.node(y).shape.last().unwrap_or(&1);
        if left == 0 || right == 0 {
            return None;
        }
        let rows = tree.elements(x) / left;
        if rows == 0
            || u32::try_from(rows).is_err()
            || u32::try_from(left).is_err()
            || u32::try_from(right).is_err()
        {
            return None;
        }
        let k = CpuJoin {
            rows,
            left,
            right,
            elem_bytes: eb,
            form: out_form,
        };
        return Some(vec![Draft::new(k, [x, y], len)]);
    }
    if let View::Permute(order) = view
        && !tree.root(x)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(x).term
    {
        let parent = tree.node(x).args[0];
        if ours(&parent)
            && plain(tree.node(parent).form).name() == out_form.name()
            && let Some(off) = tree.eval(start)
        {
            let steps = dense_steps(&tree.node(parent).shape);
            let start = off as usize * steps[*axis as usize];
            let runs = permute_runs(order, &tree.node(x).shape, &steps);
            if let Some(k) = make_strided(&runs, len, start, out_form) {
                return Some(vec![Draft::new(k, [parent], len)]);
            }
        }
    }
    if plain(tree.node(x).form).name() != out_form.name() {
        return None;
    }
    let (runs, start) = view_runs(tree, view, &tree.node(x).shape, len)?;
    let k = make_strided(&runs, len, start, out_form)?;
    Some(vec![Draft::new(k, [x], len)])
}

tessera_lower::rule!("cpu_view", propose);
