//! Fused sliced GLU (`act(slice(x)) * slice(x)`) along the last axis.

use tessera_codegen::prelude::*;
use tessera_graph::{Act, DType, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
use tessera_lower::{Draft, Extent, Kernel, Load, Source, T, Term, Tree};

const WIDE: usize = 4;

/// Gate activation: SiLU when `silu`, else Sigmoid.
#[kernel]
fn gate_act(g: f32, #[build] silu: bool) -> f32 {
    if silu {
        g / (1.0f32 + exp(-g))
    } else {
        1.0f32 / (1.0f32 + exp(-g))
    }
}

/// One thread per output element or quad.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn split_glu(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    src_width: u32,
    out_width: u32,
    gate_off: u32,
    val_off: u32,
    #[build] silu: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
) {
    if wide {
        let width4 = out_width / 4;
        if width4 == 0 {
            return;
        }
        let row = gid() / width4;
        let col4 = gid() % width4;
        if row >= rows {
            return;
        }
        let row_base = row as u64 * src_width as u64;
        let col = col4 as u64 * 4u64;
        let g = x.load4(row_base + gate_off as u64 + col);
        let v = x.load4(row_base + val_off as u64 + col);
        out.store4(
            gid() as u64 * 4u64,
            F32x4::new(
                gate_act(g.x, silu) * v.x,
                gate_act(g.y, silu) * v.y,
                gate_act(g.z, silu) * v.z,
                gate_act(g.w, silu) * v.w,
            ),
        );
    } else {
        let width = out_width as u64;
        if width == 0 {
            return;
        }
        let row = gid() as u64 / width;
        let col = gid() as u64 % width;
        if row >= rows as u64 {
            return;
        }
        let row_base = row * src_width as u64;
        let g = x[row_base + gate_off as u64 + col];
        let v = x[row_base + val_off as u64 + col];
        out[gid() as u64] = gate_act(g, silu) * v;
    }
}

/// Fused last-axis sliced GLU from one buffer.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    split_glu(self.silu, self.x_form, self.out_form, self.wide()),
    name = if self.silu { "split_silu" } else { "split_sigmoid" },
    threads = self.rows.times(self.thread_stride()),
    sizes = [self.rows.most(), self.src_width, self.out_width],
    work = self.rows.most() * self.out_width * 4,
    accepts = glu_accepts,
    emits = glu_emits,
    source = glu_source,
    source_key = tessera_lower::source_key((
        self.silu,
        self.x_form.name(),
        self.out_form.name(),
        self.wide(),
    )),
    load = glu_load,
    load_key = tessera_lower::load_key((
        self.silu,
        self.rows.most(),
        self.src_width,
        self.out_width,
        self.gate_off,
        self.val_off,
        self.x_form.name(),
        self.out_form.name(),
    )),
)]
struct SplitGlu {
    rows: Extent,
    src_width: usize,
    out_width: usize,
    gate_off: usize,
    val_off: usize,
    silu: bool,
    x_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl SplitGlu {
    fn wide(&self) -> bool {
        float_form(self.x_form)
            && float_form(self.out_form)
            && self.src_width.is_multiple_of(WIDE)
            && self.out_width.is_multiple_of(WIDE)
            && self.gate_off.is_multiple_of(WIDE)
            && self.val_off.is_multiple_of(WIDE)
    }

    fn thread_stride(&self) -> usize {
        if self.wide() {
            self.out_width / WIDE
        } else {
            self.out_width
        }
    }

    fn fits(&self) -> bool {
        let max = u32::MAX as usize;
        if self.src_width == 0
            || self.out_width == 0
            || self.rows.most() == 0
            || self.src_width > max
            || self.out_width > max
            || self.rows.most() > max
        {
            return false;
        }
        let g_end = self.gate_off.checked_add(self.out_width);
        let v_end = self.val_off.checked_add(self.out_width);
        if !g_end.is_some_and(|e| e <= self.src_width)
            || !v_end.is_some_and(|e| e <= self.src_width)
        {
            return false;
        }
        self.rows.most().checked_mul(self.out_width).is_some()
            && self
                .rows
                .most()
                .checked_mul(self.thread_stride())
                .is_some_and(|t| t > 0 && t <= max)
    }
}

pub(crate) fn float_form(f: &dyn Stored) -> bool {
    matches!(
        f.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    ) && f.block() == 1
}

fn glu_accepts(k: &SplitGlu, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form.name() == k.x_form.name()
}

fn glu_emits(k: &SplitGlu, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn glu_source(k: &SplitGlu) -> Source {
    let wide = k.wide();
    let stem = match (k.silu, wide) {
        (true, true) => "split_silu_x4",
        (true, false) => "split_silu",
        (false, true) => "split_sigmoid_x4",
        (false, false) => "split_sigmoid",
    };
    let entry = plan_entry(stem, &[k.x_form.name(), k.out_form.name()]);
    Source::named(split_glu_ir(k.silu, k.x_form, k.out_form, wide), entry)
}

fn glu_load(k: &SplitGlu, len: usize) -> Option<Load> {
    let wide = k.wide();
    let elem = if wide { WIDE } else { 1 };
    let body = split_glu_ir(k.silu, k.x_form, k.out_form, wide);
    Some(Load {
        threads: len / elem,
        group: 256,
        trips: 1.0,
        trip: body.trip(),
        reads: vec![k.x_form.bytes(len * 2) as f64],
        written: k.out_form.bytes(len) as f64,
        flight: k.x_form.element_bytes() * (elem * 2) as f64,
        ..Load::default()
    })
}

/// Leading extents as one row count.
pub(crate) fn leading_rows(extents: &[Extent]) -> Option<Extent> {
    let mut fixed = 1usize;
    let mut runtime = None;
    for &e in extents {
        match e {
            Extent::Fixed(n) => fixed = fixed.checked_mul(n)?,
            Extent::Dim { .. } => {
                if runtime.is_some() {
                    return None;
                }
                runtime = Some(e);
            }
        }
    }
    Some(match runtime {
        Some(e) => e.times(fixed),
        None => Extent::Fixed(fixed),
    })
}

/// Walks consecutive last-axis slices with fixed offsets and matching form.
fn peel_last_slices(tree: &Tree, start_node: T, last: usize, has_runtime: bool) -> Vec<(T, usize)> {
    let mut chain = Vec::new();
    let mut cur = start_node;
    let mut offset = 0usize;
    while let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term {
        if *axis as usize != last {
            break;
        }
        let st = if has_runtime {
            start.value(&tree.g.dims, &|_| None)
        } else {
            tree.eval(start)
        };
        let Some(st) = st.and_then(|v| usize::try_from(v).ok()) else {
            break;
        };
        let parent = tree.node(cur).args[0];
        let (cn, pn) = (tree.node(cur), tree.node(parent));
        if !float_form(pn.form)
            || !float_form(cn.form)
            || pn.shape.len() != cn.shape.len()
            || pn.shape[..last] != cn.shape[..last]
            || pn.extents[..last] != cn.extents[..last]
            || !matches!(pn.extents[last], Extent::Fixed(_))
        {
            break;
        }
        let Some(next_off) = offset.checked_add(st) else {
            break;
        };
        offset = next_off;
        cur = parent;
        chain.push((cur, offset));
    }
    chain
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    let rank = node.shape.len();
    if rank == 0 {
        return None;
    }
    let last = rank - 1;
    let Extent::Fixed(out_width) = node.extents[last] else {
        return None;
    };
    let rows = leading_rows(&node.extents[..last])?;
    let has_runtime = rows.runtime();
    let out_form = writable(node.form);
    if !float_form(out_form) {
        return None;
    }
    let len = rows.most().checked_mul(out_width)?;
    if len == 0 || tree.elements(at) != len {
        return None;
    }
    let mut drafts = Vec::new();
    for (cand, val_slice) in [(a, b), (b, a)] {
        if cand == val_slice || tree.root(cand) || tree.root(val_slice) {
            continue;
        }
        let silu = match tree.node(cand).term {
            Term::Stage(Stage::Act(Act::Silu)) => true,
            Term::Stage(Stage::Act(Act::Sigmoid)) => false,
            _ => continue,
        };
        let &[gate_slice] = tree.node(cand).args.as_slice() else {
            continue;
        };
        if tree.root(gate_slice) {
            continue;
        }
        let gate_chain = peel_last_slices(tree, gate_slice, last, has_runtime);
        let val_chain = peel_last_slices(tree, val_slice, last, has_runtime);
        // Deepest common ancestor first peels outer slices.
        for &(src, gate_off) in gate_chain.iter().rev() {
            let Some(&(_, val_off)) = val_chain.iter().find(|&&(s, _)| s == src) else {
                continue;
            };
            let src_node = tree.node(src);
            let x_form = plain(src_node.form);
            if x_form.name() != src_node.form.name() || !float_form(x_form) {
                continue;
            }
            let kernel = SplitGlu {
                rows,
                src_width: src_node.shape[last],
                out_width,
                gate_off,
                val_off,
                silu,
                x_form,
                out_form,
            };
            if kernel.fits() {
                drafts.push(Draft::new(kernel, [src], len).choice(drafts.len()));
            }
        }
    }
    (!drafts.is_empty()).then_some(drafts)
}

tessera_lower::rule!("split_glu", propose);
