//! Matmul sites and the elementwise epilogues fused into them.

use crate::Dense;
use tessera_device::epilogue::{
    EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_BIAS_SILU, EPI_COL_SCALE, EPI_GELU,
    EPI_GELU_TANH, EPI_MUL, EPI_RELU2, EPI_ROW_SCALE_ADD, EPI_SIGMOID, EPI_SIGMOID_MUL, EPI_SILU,
    EPI_SILU_MUL, EPI_TANH, EPI_TANH_MUL, code,
};
use tessera_graph::{Act, Op, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Compute, T, Term, Tree};

#[derive(Clone, Copy, Debug, Default)]
pub struct Epi {
    pub mode: u32,
    pub other: Option<T>,
    pub bias2: Option<T>,
    pub y_bf16: bool,
    pub o_bf16: bool,
    pub y_f16: bool,
    pub o_f16: bool,
    pub y_mx8: bool,
    pub o_mx8: bool,
}

#[derive(Clone, Copy)]
struct IoFlags {
    bf16: bool,
    f16: bool,
    mx8: bool,
}

impl IoFlags {
    const fn new(bf16: bool, f16: bool, mx8: bool) -> Self {
        Self { bf16, f16, mx8 }
    }

    const fn plain(bf16: bool, f16: bool) -> Self {
        Self::new(bf16, f16, false)
    }
}

pub trait MmDims {
    fn dims(&self) -> (usize, usize);
}

impl MmDims for Dense {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn is_io_flags(form: &dyn Stored, io: IoFlags) -> bool {
    form.name() == "f32"
        || (io.bf16 && form.name() == "bf16")
        || (io.f16 && form.name() == "f16")
        || (io.mx8 && form.name() == "mxfp8")
}

pub fn is_io(form: &dyn Stored, allow_bf16_io: bool) -> bool {
    is_io_flags(form, IoFlags::plain(allow_bf16_io, false))
}

pub struct MatmulBase {
    pub x: T,
    pub w: T,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub x_f16: bool,
    pub x_mx8: bool,
    pub form: &'static dyn Stored,
}

/// Row-prefix-safe weight forms. Planar forms excluded.
const ROW_PREFIX_SAFE_FORMS: &[&str] = &[
    "f32",
    "bf16",
    "f16",
    "mxfp8",
    "mxint8",
    "int4_g32",
    "q4_0",
    "rocmfp4",
    "rocmfp4_fast",
    "rocmfp2",
];

/// Peel zero-offset axis-0 slice. Return base leaf if safe.
pub fn peel_row_prefix_weight(tree: &Tree, w: T, n: usize, k: usize) -> Option<T> {
    if tree.leaf(w) {
        return Some(w);
    }
    let node = tree.node(w);
    let Term::Op(Op::View(View::Slice {
        axis: 0,
        start,
        len,
    })) = &node.term
    else {
        return None;
    };
    // Constant zero start only. Runtime offsets shift prefix.
    if start.value(&tree.g.dims, &|_| None) != Some(0) {
        return None;
    }
    // Runtime width bakes bucket max in as launch n.
    if node.extents.first().is_none_or(|e| e.runtime()) {
        return None;
    }
    if node.args.len() != 1 || n == 0 || tree.eval(len) != Some(n as u64) {
        return None;
    }
    let base = node.args[0];
    if !tree.leaf(base) {
        return None;
    }
    let base_node = tree.node(base);
    let [base_n, base_k] = base_node.shape[..] else {
        return None;
    };
    if base_k != k || n > base_n {
        return None;
    }
    if !ROW_PREFIX_SAFE_FORMS.contains(&base_node.form.name()) {
        return None;
    }
    Some(base)
}

/// Checks common 2D multi-row matmul preconditions.
pub fn check_mm_base(
    tree: &Tree,
    mat: T,
    allow_bf16_io: bool,
) -> Option<Result<MatmulBase, String>> {
    check_mm_base_with(tree, mat, allow_bf16_io, false)
}

/// Checks common 2D multi-row matmul preconditions with optional mxfp8 edges.
pub fn check_mm_base_with(
    tree: &Tree,
    mat: T,
    allow_bf16_io: bool,
    allow_mx8: bool,
) -> Option<Result<MatmulBase, String>> {
    check_mm_base_io(tree, mat, IoFlags::new(allow_bf16_io, false, allow_mx8), 2)
}

/// Checks 2D matmul preconditions allowing f32, bf16, and f16 IO.
pub fn check_mm_base_f16(
    tree: &Tree,
    mat: T,
    allow_mx8: bool,
    min_m: usize,
) -> Option<Result<MatmulBase, String>> {
    check_mm_base_io(tree, mat, IoFlags::new(true, true, allow_mx8), min_m)
}

fn check_mm_base_io(
    tree: &Tree,
    mat: T,
    io: IoFlags,
    min_m: usize,
) -> Option<Result<MatmulBase, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    if m < min_m {
        return None;
    }
    let y_name = node.form.name();
    let y_io = IoFlags {
        mx8: io.mx8 && n.is_multiple_of(32),
        ..io
    };
    if !is_io_flags(node.form, y_io) {
        let req = if io.bf16 { "f32 or bf16" } else { "f32" };
        return Some(Err(format!("output form {y_name} (requires {req})")));
    }
    let Some(w_leaf) = peel_row_prefix_weight(tree, w, n, k) else {
        return Some(Err(
            "weight is not a direct leaf or safe row-prefix slice".into()
        ));
    };
    let x_name = tree.node(x).form.name();
    let (x_bf16, x_f16, x_mx8) = match x_name {
        "f32" => (false, false, false),
        "bf16" if io.bf16 => (true, false, false),
        "f16" if io.f16 => (false, true, false),
        "mxfp8" if io.mx8 => (false, false, true),
        _ => {
            let req = if io.bf16 { "f32 or bf16" } else { "f32" };
            return Some(Err(format!("input form {x_name} (requires {req})")));
        }
    };
    Some(Ok(MatmulBase {
        x,
        w: w_leaf,
        m,
        n,
        k,
        x_bf16,
        x_f16,
        x_mx8,
        form: tree.node(w_leaf).form,
    }))
}

fn match_mm_add_with<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
    io: IoFlags,
    bf16_bias_bit: bool,
) -> Option<(S, Epi)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || !is_io_flags(node.form, io) {
        return None;
    }
    let y_bf16 = node.form.name() == "bf16";
    let y_f16 = node.form.name() == "f16";
    let y_mx8 = node.form.name() == "mxfp8";
    let (a, b) = (node.args[0], *node.args.get(1)?);
    for (mat, add) in [(a, b), (b, a)] {
        if mat == add || tree.root(mat) {
            continue;
        }
        let Some(site) = pick(tree, mat) else {
            continue;
        };
        let (m, n) = site.dims();
        if y_mx8 && !n.is_multiple_of(32) {
            continue;
        }
        let add_node = tree.node(add);
        let add_elems = tree.elements(add);
        let add_bf16 = add_node.form.name() == "bf16";
        let add_f16 = add_node.form.name() == "f16";
        let add_mx8 = add_node.form.name() == "mxfp8";
        let mode = if add_elems == m * n
            && add_node.shape == node.shape
            && is_io_flags(add_node.form, io)
        {
            EPI_ADD
        } else if add_elems == n
            && add_node.shape.last() == Some(&n)
            && is_io_flags(add_node.form, io)
        {
            EPI_BIAS
        } else if bf16_bias_bit && add_elems == n && add_node.shape.last() == Some(&n) && add_bf16 {
            EPI_BIAS | EPI_BIAS_BF16
        } else {
            continue;
        };
        let epi = Epi {
            mode,
            other: Some(add),
            bias2: None,
            y_bf16,
            o_bf16: add_bf16,
            y_f16,
            o_f16: add_f16,
            y_mx8,
            o_mx8: add_mx8,
        };
        return Some((site, epi));
    }
    None
}

fn match_mm_mul_with<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
    io: IoFlags,
    extra_acts: bool,
) -> Option<(S, Epi)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || !is_io_flags(node.form, io) {
        return None;
    }
    let y_bf16 = node.form.name() == "bf16";
    let y_f16 = node.form.name() == "f16";
    let y_mx8 = node.form.name() == "mxfp8";
    let (a, b) = (node.args[0], *node.args.get(1)?);
    if extra_acts
        && a == b
        && tree.joins_square(a)
        && tree.node(a).term == Term::Stage(Stage::Act(Act::Relu))
        && is_io_flags(tree.node(a).form, io)
    {
        let mat = tree.node(a).args[0];
        if !tree.root(mat)
            && let Some(site) = pick(tree, mat)
            && (!y_mx8 || site.dims().1.is_multiple_of(32))
        {
            let epi = Epi {
                mode: EPI_RELU2,
                y_bf16,
                y_f16,
                y_mx8,
                ..Epi::default()
            };
            return Some((site, epi));
        }
    }
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other || tree.root(cand) || !is_io_flags(tree.node(other).form, io) {
            continue;
        }
        let cnode = tree.node(cand);
        let act_mode = match cnode.term {
            Term::Stage(Stage::Act(Act::Silu)) => EPI_SILU_MUL,
            Term::Stage(Stage::Act(Act::Sigmoid)) if extra_acts => EPI_SIGMOID_MUL,
            Term::Stage(Stage::Act(Act::Tanh)) if extra_acts => EPI_TANH_MUL,
            _ => continue,
        };
        if !is_io_flags(cnode.form, io) {
            continue;
        }
        let mat = cnode.args[0];
        if mat == other || tree.root(mat) {
            continue;
        }
        let Some(site) = pick(tree, mat) else {
            continue;
        };
        let (m, n) = site.dims();
        if y_mx8 && !n.is_multiple_of(32) {
            continue;
        }
        if tree.elements(other) == m * n && tree.node(other).shape == node.shape {
            let on = tree.node(other).form.name();
            let epi = Epi {
                mode: act_mode,
                other: Some(other),
                bias2: None,
                y_bf16,
                o_bf16: on == "bf16",
                y_f16,
                o_f16: on == "f16",
                y_mx8,
                o_mx8: on == "mxfp8",
            };
            return Some((site, epi));
        }
    }
    for (mat, other) in [(a, b), (b, a)] {
        if mat == other || tree.root(mat) || !is_io_flags(tree.node(other).form, io) {
            continue;
        }
        let Some(site) = pick(tree, mat) else {
            continue;
        };
        let (m, n) = site.dims();
        if y_mx8 && !n.is_multiple_of(32) {
            continue;
        }
        if tree.elements(other) == m * n && tree.node(other).shape == node.shape {
            let on = tree.node(other).form.name();
            let epi = Epi {
                mode: EPI_MUL,
                other: Some(other),
                bias2: None,
                y_bf16,
                o_bf16: on == "bf16",
                y_f16,
                o_f16: on == "f16",
                y_mx8,
                o_mx8: on == "mxfp8",
            };
            return Some((site, epi));
        }
    }
    None
}

fn match_mm_site_with<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
    io: IoFlags,
    bf16_bias_bit: bool,
    extra_acts: bool,
) -> Option<(S, Epi)> {
    if let Some(hit) = match_mm_add_with(tree, at, pick, io, bf16_bias_bit) {
        return Some(hit);
    }
    if let Some(hit) = match_mm_mul_with(tree, at, pick, io, extra_acts) {
        return Some(hit);
    }
    let node = tree.node(at);
    let unary_mode = match node.term {
        Term::Stage(Stage::Act(Act::Silu)) => Some(EPI_SILU),
        Term::Stage(Stage::Act(Act::Sigmoid)) if extra_acts => Some(EPI_SIGMOID),
        Term::Stage(Stage::Act(Act::Tanh)) if extra_acts => Some(EPI_TANH),
        _ => None,
    };
    if let Some(mode) = unary_mode
        && is_io_flags(node.form, io)
    {
        let mat = node.args[0];
        let y_mx8 = node.form.name() == "mxfp8";
        if !tree.root(mat)
            && let Some(site) = pick(tree, mat)
            && (!y_mx8 || site.dims().1.is_multiple_of(32))
        {
            let epi = Epi {
                mode,
                y_bf16: node.form.name() == "bf16",
                y_f16: node.form.name() == "f16",
                y_mx8,
                ..Epi::default()
            };
            return Some((site, epi));
        }
    }
    let site = pick(tree, at)?;
    let form_name = tree.node(at).form.name();
    let y_mx8 = io.mx8 && form_name == "mxfp8";
    if y_mx8 && !site.dims().1.is_multiple_of(32) {
        return None;
    }
    let epi = Epi {
        y_bf16: io.bf16 && form_name == "bf16",
        y_f16: io.f16 && form_name == "f16",
        y_mx8,
        ..Epi::default()
    };
    Some((site, epi))
}

fn peel_row_scale(
    tree: &Tree,
    exp_t: T,
    target_shape: &[usize],
    m: usize,
    n: usize,
    allow_bf16_io: bool,
) -> Option<T> {
    if tree.root(exp_t) {
        return None;
    }
    let exp = tree.node(exp_t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = exp.term else {
        return None;
    };
    let rank = exp.shape.len();
    if rank < 2
        || axis as usize + 1 != rank
        || exp.shape != target_shape
        || exp.shape[rank - 1] != n
        || tree.elements(exp_t) != m * n
        || !is_io(exp.form, allow_bf16_io)
    {
        return None;
    }
    let scale = *exp.args.first()?;
    let snode = tree.node(scale);
    if snode.shape.len() == rank
        && snode.shape[..rank - 1] == target_shape[..rank - 1]
        && snode.shape[rank - 1] == 1
        && tree.elements(scale) == m
        && is_io(snode.form, allow_bf16_io)
    {
        Some(scale)
    } else {
        None
    }
}

/// Peels leading-axis broadcasts down to a per-column scale vector.
fn peel_col_scale(tree: &Tree, mut cur: T, n: usize, allow_bf16_io: bool) -> Option<T> {
    loop {
        let node = tree.node(cur);
        if !is_io(node.form, allow_bf16_io) {
            return None;
        }
        if tree.elements(cur) == n && node.shape.last() == Some(&n) {
            return Some(cur);
        }
        if tree.root(cur) {
            return None;
        }
        let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
            return None;
        };
        if (axis as usize) + 1 >= node.shape.len() {
            return None;
        }
        cur = *node.args.first()?;
    }
}

fn match_scale_add<S: MmDims>(
    tree: &Tree,
    at: T,
    inner_t: T,
    resid: T,
    pick: fn(&Tree, T) -> Option<S>,
    allow_bf16_io: bool,
    per_col: bool,
) -> Option<(S, Epi)> {
    let target = tree.node(at);
    let target_shape = target.shape.as_slice();
    let y_bf16 = target.form.name() == "bf16";
    let mul = tree.node(inner_t);
    if mul.term != Term::Stage(Stage::Mul) || !is_io(mul.form, allow_bf16_io) {
        return None;
    }
    let [ma, mb] = mul.args[..] else {
        return None;
    };
    for (mat, scale_in) in [(ma, mb), (mb, ma)] {
        if mat == scale_in || mat == resid || tree.root(mat) {
            continue;
        }
        let Some(site) = pick(tree, mat) else {
            continue;
        };
        if !per_col {
            let x = tree.node(mat).args[0];
            if tree.node(x).form.name() != "bf16" && tree.compute_at(mat) != Compute::Bf16 {
                continue;
            }
        }
        let (m, n) = site.dims();
        if tree.elements(resid) != m * n || tree.node(resid).shape != target_shape {
            continue;
        }
        let scale = if per_col {
            peel_col_scale(tree, scale_in, n, allow_bf16_io)
        } else {
            peel_row_scale(tree, scale_in, target_shape, m, n, allow_bf16_io)
        };
        let Some(scale) = scale else {
            continue;
        };
        if scale == mat {
            continue;
        }
        let base_mode = if per_col {
            EPI_BIAS_ADD | EPI_COL_SCALE
        } else {
            EPI_ROW_SCALE_ADD
        };
        let scale_bf16 = tree.node(scale).form.name() == "bf16";
        let epi = Epi {
            mode: base_mode | if scale_bf16 { EPI_BIAS_BF16 } else { 0 },
            other: Some(resid),
            bias2: Some(scale),
            y_bf16,
            o_bf16: tree.node(resid).form.name() == "bf16",
            ..Epi::default()
        };
        return Some((site, epi));
    }
    None
}

fn match_epi_with<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
    io: IoFlags,
    extra_acts: bool,
    row_scale: bool,
    col_scale: bool,
) -> Option<(S, Epi)> {
    let bf16_bias_bit = !io.bf16;
    let node = tree.node(at);
    if is_io_flags(node.form, io) {
        let y_bf16 = node.form.name() == "bf16";
        let y_f16 = node.form.name() == "f16";
        if let Term::Stage(Stage::Act(act @ (Act::GeluTanh | Act::Gelu | Act::Silu))) = node.term {
            let add = node.args[0];
            if !tree.root(add)
                && let Some((site, inner)) = match_mm_add_with(tree, add, pick, io, bf16_bias_bit)
                && code(inner.mode) == EPI_BIAS
            {
                let base = match act {
                    Act::GeluTanh => EPI_GELU_TANH,
                    Act::Gelu => EPI_GELU,
                    _ => EPI_BIAS_SILU,
                };
                let epi = Epi {
                    mode: base | (inner.mode & EPI_BIAS_BF16),
                    other: inner.other,
                    bias2: None,
                    y_bf16,
                    o_bf16: inner.o_bf16,
                    y_f16,
                    o_f16: inner.o_f16,
                    ..Epi::default()
                };
                return Some((site, epi));
            }
        }
        if node.term == Term::Stage(Stage::Add)
            && let Some(&b) = node.args.get(1)
        {
            let a = node.args[0];
            for (inner_t, resid) in [(a, b), (b, a)] {
                if inner_t == resid || tree.root(inner_t) || !is_io_flags(tree.node(resid).form, io)
                {
                    continue;
                }
                if let Some((site, inner)) =
                    match_mm_add_with(tree, inner_t, pick, io, bf16_bias_bit)
                    && code(inner.mode) == EPI_BIAS
                    && !inner.o_f16
                {
                    let (m, n) = site.dims();
                    if tree.elements(resid) == m * n && tree.node(resid).shape == node.shape {
                        let rname = tree.node(resid).form.name();
                        let epi = Epi {
                            mode: EPI_BIAS_ADD | if inner.o_bf16 { EPI_BIAS_BF16 } else { 0 },
                            other: Some(resid),
                            bias2: inner.other,
                            y_bf16,
                            o_bf16: rname == "bf16",
                            y_f16,
                            o_f16: rname == "f16",
                            ..Epi::default()
                        };
                        return Some((site, epi));
                    }
                }
                if !y_f16 && tree.node(resid).form.name() != "f16" {
                    for (enabled, per_col) in [(row_scale, false), (col_scale, true)] {
                        if enabled
                            && let Some(hit) =
                                match_scale_add(tree, at, inner_t, resid, pick, io.bf16, per_col)
                        {
                            return Some(hit);
                        }
                    }
                }
            }
        }
    }
    match_mm_site_with(tree, at, pick, io, bf16_bias_bit, extra_acts)
}

pub fn match_mm_site<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
) -> Option<(S, Epi)> {
    let io = IoFlags {
        bf16: true,
        f16: false,
        mx8: true,
    };
    match_mm_site_with(tree, at, pick, io, false, true)
}

pub fn match_cuda_site<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
) -> Option<(S, Epi)> {
    match_epi_with(
        tree,
        at,
        pick,
        IoFlags::plain(true, false),
        true,
        false,
        false,
    )
}

/// Matches a CUDA/ROCm trellis epilogue including column-scaled residual add.
pub fn match_trellis_site<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
) -> Option<(S, Epi)> {
    match_epi_with(
        tree,
        at,
        pick,
        IoFlags::plain(true, false),
        true,
        false,
        true,
    )
}

/// Matches a matmul epilogue allowing f32, bf16, and f16 IO.
pub fn match_f16_site<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
    row_scale: bool,
) -> Option<(S, Epi)> {
    match_epi_with(
        tree,
        at,
        pick,
        IoFlags::plain(true, true),
        true,
        row_scale,
        false,
    )
}

pub fn match_epi_site<S: MmDims>(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<S>,
) -> Option<(S, Epi)> {
    match_epi_with(
        tree,
        at,
        pick,
        IoFlags::plain(false, false),
        true,
        false,
        false,
    )
}

pub fn gemv_epilogue(tree: &Tree, mut at: T) -> Option<(T, u32, f32, f32)> {
    let (mut mode, mut a, mut b) = (0u32, 1.0f32, 1.0f32);
    if let Term::Stage(Stage::Scale(s)) = tree.node(at).term {
        let prev = tree.node(at).args[0];
        if !tree.root(prev) && tree.node(prev).term == Term::Stage(Stage::Act(Act::Sigmoid)) {
            b = s;
            at = prev;
        }
    }
    match tree.node(at).term {
        Term::Stage(Stage::Act(Act::Silu)) if b == 1.0 => (mode, at) = (1, tree.node(at).args[0]),
        Term::Stage(Stage::Act(Act::Sigmoid)) => (mode, at) = (2, tree.node(at).args[0]),
        _ if b != 1.0 => return None,
        _ => {}
    }
    if mode != 0
        && !tree.root(at)
        && let Term::Stage(Stage::Scale(s)) = tree.node(at).term
    {
        (a, at) = (s, tree.node(at).args[0]);
    }
    (mode == 0 || !tree.root(at)).then_some((at, mode, a, b))
}

/// Checks whether a fused epilogue rounds its matmul to BF16.
pub fn epi_mid_bf16(tree: &Tree, at: T, skip: [Option<T>; 3]) -> Option<bool> {
    let keep = |a: &T| !skip.contains(&Some(*a));
    let mut mid = false;
    let mut stack: Vec<T> = tree.node(at).args.iter().copied().filter(keep).collect();
    while let Some(u) = stack.pop() {
        let n = tree.node(u);
        match (n.term == Term::Op(Op::Matmul), n.form.name()) {
            (true, "f32") => {}
            (true, "bf16") => mid = true,
            (false, "f32") => stack.extend(n.args.iter().copied().filter(keep)),
            _ => return None,
        }
    }
    Some(mid)
}

/// Matched batched matmul site with resolved row and broadcast dimensions.
pub struct BatchedSite {
    pub x: T,
    pub w: T,
    pub len: usize,
    pub batches: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub x_div: usize,
}

/// Matches a batched float matmul and resolves rows per batch.
pub fn match_batched(tree: &Tree, at: T) -> Option<BatchedSite> {
    let (b, [x, w]) = tessera_kernels::batched::site(tree, at)?;
    let (m, x_div) = b.dims()?;
    Some(BatchedSite {
        x,
        w,
        len: b.len,
        batches: b.batches,
        m,
        n: b.n,
        k: b.k,
        x_div,
    })
}

/// A Mix over the top-k axis of down rows.
pub struct MixSite {
    pub down_at: T,
    pub w_t: T,
    pub rows: usize,
    pub k_top: usize,
    pub out_dim: usize,
    pub w_bf16: bool,
    pub out_bf16: bool,
}

pub fn match_mix(tree: &Tree, at: T) -> Option<MixSite> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    if !matches!(node.form.name(), "f32" | "bf16") {
        return None;
    }
    let &[down_at, w_t] = node.args.as_slice() else {
        return None;
    };
    if tree.root(down_at) || !matches!(tree.node(w_t).form.name(), "f32" | "bf16") {
        return None;
    }
    let ax = axis as usize;
    let xs = &tree.node(down_at).shape;
    if xs.len() < 2 || ax + 2 != xs.len() {
        return None;
    }
    let k_top = xs[ax];
    let rows: usize = xs[..ax].iter().product();
    let out_dim = xs[ax + 1];
    if rows == 0
        || k_top <= 1
        || u16::try_from(k_top).is_err()
        || tree.elements(w_t) != rows * k_top
        || tree.elements(at) != rows * out_dim
    {
        return None;
    }
    Some(MixSite {
        down_at,
        w_t,
        rows,
        k_top,
        out_dim,
        w_bf16: tree.node(w_t).form.name() == "bf16",
        out_bf16: node.form.name() == "bf16",
    })
}
