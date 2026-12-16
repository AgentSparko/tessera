//! A matmul with one thread per output column.

use crate::lanes;
use crate::product::{Product, Rows, Variant, untiled};
use tessera_codegen::ir::{Body, Expr, Intrinsic};
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::finish;
use tessera_lower::{Backend, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

/// Rows a thread sums: each row keeps one sum.
pub(crate) const THIN_ROWS: usize = 32;

tessera_kernel_registry::knob_table! {
    kernel "thin";
    max_rows = THIN_ROWS, knob 1..=64;
    split, knob 0..=1, unset;
}

/// Kernel names: rows whole, then rows split.
const KINDS: [&str; 2] = ["thin", "thin_split"];

/// The same product as `Matmul`, its rows split when many.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed(self.kind()),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    order = Order::PerConfig,
    // The text holds the stages. The name hashes the text.
    source = self.product.source(self.tree(), self.kind()),
    source_key = self.product.source_key(
        self.variant(),
        self.kind(),
        (
            self.rows.split,
            self.rows.cap,
            self.rows.cols,
            self.product.fixed_rows(self.rows),
        ),
    ),
    launches = thin_launches,
    shape = Shape::Line(self.product.n * self.chunks()),
    load = thin_load,
    load_key = self.product.rows_key(self.rows, self.rows.cap),
    unproven,
)]
pub(crate) struct Thin {
    pub product: Product,
    pub rows: Rows,
}

/// One thread per column with one sum per row.
#[kernel]
fn thin(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] m: usize,
    #[build] rows_cap: usize,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= n {
        return;
    }
    let mut sums = local::<f32>(rows_cap);
    for row in 0..m as u32 {
        sums[row as usize] = 0.0;
    }
    for i in 0..k {
        let c = w[gid() as u64 * k as u64 + i as u64];
        for row in 0..m as u32 {
            sums[row as usize] += x[(row * k + i) as u64] * c;
        }
    }
}

/// `thin` for many rows: each thread sums `rows` rows.
#[kernel]
fn thin_split(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    m: u32,
    n: u32,
    k: u32,
    #[build] rows: usize,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let col = gid() % n;
    let start = gid() / n * rows as u32;
    if start >= m {
        return;
    }
    // The last chunk moves back to end at `m`.
    let mut base = start;
    if start + rows as u32 > m {
        base = m - rows as u32;
    }
    let from = base as u64 * k as u64;
    let mut sums = local::<f32>(rows);
    for r in 0..rows as u32 {
        sums[r as usize] = 0.0;
    }
    for i in 0..k {
        let c = w[col as u64 * k as u64 + i as u64];
        for r in 0..rows as u32 {
            sums[r as usize] += x[from + r as u64 * k as u64 + i as u64] * c;
        }
    }
}

impl Thin {
    fn kind(&self) -> &'static str {
        self.rows.kind(KINDS)
    }

    fn chunks(&self) -> usize {
        self.product.chunks(self.rows)
    }

    /// Variant key shared by IR and loop-trip caches.
    fn variant(&self) -> Variant {
        let rows = self.product.fixed_rows(self.rows);
        self.product.variant(self.kind(), rows, 0, self.rows.cap)
    }

    /// The kernel with the chain's operands and its stores added.
    fn tree(&self) -> Body {
        let Product {
            m,
            x_form,
            form,
            out_form,
            ..
        } = self.product;
        let cap = self.rows.cap;
        if self.rows.split {
            let build = || thin_split_ir(cap, x_form, form, out_form);
            let mut body = self.product.tree(self.variant(), build);
            body.stmts.push(self.product.split_rows(self.rows, "sums"));
            return body;
        }
        let build = || thin_ir(m, cap, x_form, form, out_form);
        let mut body = self.product.tree(self.variant(), build);
        let gid = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.push(self.product.rows("row", "sums", gid));
        body
    }
}

/// One thread per column loops over all of `k`.
fn thin_load(k: &Thin, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        out_form,
        ..
    } = k.product;
    Some(Load {
        threads: n * k.chunks(),
        group: 256,
        trips: depth as f64,
        trip: k.product.trip(k.variant(), || k.tree()),
        reads: k.product.chunk_reads(k.chunks()),
        written: out_form.bytes(m * n) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn thin_launches(k: &Thin, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a line");
    k.product.rows_launch(step, k.rows, shape)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut fallback = false;
    let (product, reads) = Product::find_if(tree, at, |m| {
        if m.picked.is_some() {
            return false;
        }
        // `lanes` splits rows faster where it fits.
        fallback = untiled(tree) && !lanes::fits(tree, m);
        true
    })?;
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, product.m));
    let max_rows = tune.max_rows();
    let splits = tune.split().map_or(fallback, |v| v != 0);
    if !splits && product.m > max_rows {
        return None;
    }
    let len = product.outputs();
    let rows = Rows::of(product.m, max_rows, THIN_ROWS);
    if !product.indexed(rows, 1) {
        return None;
    }
    Some(vec![Draft::new(Thin { product, rows }, reads, len)])
}

tessera_lower::rule!("thin", propose);

/// A dot product per output on devices without tile kernels.
#[kernel]
fn row_dot(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    len: u32,
    n: u32,
    k: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let row = (gid() / n) as u64 * k as u64;
    let col = (gid() % n) as u64 * k as u64;
    let mut sum = 0.0f32;
    for i in 0..k as u64 {
        sum += x[row + i] * w[col + i];
    }
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.0.form.suffixed("row_dot"),
    sizes = self.0.sizes(),
    work = self.0.work(),
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    needs = Needs::text(),
    source = self.0.source(self.tree(), "row_dot"),
    source_key = self.0.source_key(self.variant(), "row_dot", ()),
    launches = row_dot_launches,
    shape = Shape::Line(self.0.outputs()),
    load = row_dot_load,
    load_key = self.0.load_key(),
    unproven,
)]
struct RowDot(Product);

impl RowDot {
    fn variant(&self) -> Variant {
        self.0.variant("row_dot", 0, 0, 0)
    }

    fn tree(&self) -> Body {
        let p = &self.0;
        let mut body = p.tree(self.variant(), || row_dot_ir(p.x_form, p.form, p.out_form));
        let at = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.extend(finish(&p.after, Expr::var("sum"), at));
        body
    }
}

fn row_dot_launches(k: &RowDot, step: &Step) -> Vec<Launch> {
    let p = &k.0;
    p.launch(step, &[p.outputs(), p.n, p.k], k.shape().expect("a line"))
}

fn row_dot_load(k: &RowDot, _: usize) -> Option<Load> {
    let p = &k.0;
    Some(Load {
        threads: p.outputs(),
        group: 256,
        trips: p.k as f64,
        trip: p.trip(k.variant(), || k.tree()),
        reads: p.read_bytes(),
        written: p.out_form.bytes(p.outputs()) as f64,
        ..Load::default()
    })
}

fn propose_row_dot(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find_if(tree, at, |p| {
        p.picked.is_none()
            && p.m
                .checked_mul(p.n)
                .is_some_and(|n| u32::try_from(n).is_ok())
    })?;
    if product.near.is_some() {
        return None;
    }
    let len = product.outputs();
    Some(vec![Draft::new(RowDot(product), reads, len)])
}

const ROW_DOT_LACKS: &[Backend] = Backend::Intel.others();

tessera_device::device_rule!(ROW_DOT_LACKS, "row_dot", propose_row_dot);
