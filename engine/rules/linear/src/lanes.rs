//! A matmul for few rows, a SIMD group per column.

use crate::product::{Product, Rows, Variant, untiled};
use tessera_codegen::ir::{Body, Expr};
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Matmul;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

/// Elements one wide load brings a lane.
const WIDE: u32 = 4;

/// Trips unrolled, so a lane keeps several loads in flight.
const AHEAD: u32 = 4;

/// Rows a SIMD group sums: each row keeps one sum.
const ROWS: usize = 32;

/// Rows of one chunk when the rows split.
const SPLIT_ROWS: usize = 16;

/// Columns one SIMD group sums when the rows split.
const COLS: usize = 4;

tessera_lower::knob_table! {
    kernel "lanes";
    max_rows = ROWS, knob 1..=64;
    split, knob 0..=1, unset;
    split_rows = SPLIT_ROWS, knob 1..=64;
    cols = COLS, knob 1..=8;
    ahead, knob 1..=16, dynamic;
}

/// Kernel names: rows whole, then rows split.
const KINDS: [&str; 2] = ["lanes", "lanes_split"];

/// Entry names, in the order of `KINDS`.
const ENTRIES: [&str; 2] = ["linear", "linear_split"];

/// Lanes sum parts of every row, then the group reduces.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn linear<const WIDE: u32>(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] lanes: u32,
    #[build] m: usize,
    #[build] rows_cap: usize,
    #[build] ahead: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] gap: u32,
    #[build] per: u32,
    #[build] span: u32,
) {
    let col = gid() / lanes;
    if col >= n {
        return;
    }
    let at = col as u64 * k as u64;
    let mut s = local::<f32>(rows_cap);
    for r in 0..m as u32 {
        s[r as usize] = 0.0;
    }
    // `per` lanes share a `span`, their loads `gap` apart.
    for i in ((lane() / per) * span + (lane() % per) * WIDE..k)
        .by(lanes / per * span)
        .unroll(ahead)
    {
        for h in 0..span / (WIDE * per) {
            let o = i + h * gap;
            let c = w.load4(at + o as u64);
            for r in 0..m as u32 {
                let v = x.load4(r as u64 * k as u64 + o as u64);
                s[r as usize] += v.x * c.x;
                s[r as usize] += v.y * c.y;
                s[r as usize] += v.z * c.z;
                s[r as usize] += v.w * c.w;
            }
        }
    }
    for r in 0..m as u32 {
        s[r as usize] = sum32(s[r as usize]);
    }
    if lane() != 0 {
        return;
    }
}

/// `linear` for many rows: `rows` by `cols` per SIMD group.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn linear_split<const WIDE: u32>(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    m: u32,
    n: u32,
    k: u32,
    #[build] lanes: u32,
    #[build] rows: usize,
    #[build] cols: usize,
    #[build] ahead: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] gap: u32,
    #[build] per: u32,
    #[build] span: u32,
) {
    let group = gid() / lanes;
    let sets = (n + cols as u32 - 1) / cols as u32;
    let col = group % sets * cols as u32;
    let start = group / sets * rows as u32;
    if start >= m {
        return;
    }
    // The last chunk moves back to end at `m`.
    let mut base = start;
    if start + rows as u32 > m {
        base = m - rows as u32;
    }
    let from = base as u64 * k as u64;
    let mut s = local::<f32>(rows * cols);
    for j in 0..(rows * cols) as u32 {
        s[j as usize] = 0.0;
    }
    // Each row's four loaded elements, one array per element.
    let mut vx = local::<f32>(rows);
    let mut vy = local::<f32>(rows);
    let mut vz = local::<f32>(rows);
    let mut vw = local::<f32>(rows);
    // The same for each column's weights.
    let mut bx = local::<f32>(cols);
    let mut by = local::<f32>(cols);
    let mut bz = local::<f32>(cols);
    let mut bw = local::<f32>(cols);
    for i in ((lane() / per) * span + (lane() % per) * WIDE..k)
        .by(lanes / per * span)
        .unroll(ahead)
    {
        for h in 0..span / (WIDE * per) {
            let o = i + h * gap;
            // All loads go out before any sum, so they overlap.
            for c in 0..cols as u32 {
                // Columns past `n` read the last row of `w`.
                let mut wc = col + c;
                if wc >= n {
                    wc = n - 1;
                }
                let b = w.load4(wc as u64 * k as u64 + o as u64);
                bx[c as usize] = b.x;
                by[c as usize] = b.y;
                bz[c as usize] = b.z;
                bw[c as usize] = b.w;
            }
            for r in 0..rows as u32 {
                let a = x.load4(from + r as u64 * k as u64 + o as u64);
                vx[r as usize] = a.x;
                vy[r as usize] = a.y;
                vz[r as usize] = a.z;
                vw[r as usize] = a.w;
            }
            // Each row's values die after its row.
            for r in 0..rows as u32 {
                for c in 0..cols as u32 {
                    let j = (r * cols as u32 + c) as usize;
                    s[j] += vx[r as usize] * bx[c as usize];
                    s[j] += vy[r as usize] * by[c as usize];
                    s[j] += vz[r as usize] * bz[c as usize];
                    s[j] += vw[r as usize] * bw[c as usize];
                }
            }
        }
    }
    for j in 0..(rows * cols) as u32 {
        s[j as usize] = sum32(s[j as usize]);
    }
    if lane() != 0 {
        return;
    }
}

/// `x[m, k]` times `w[n, k]` transposed, per SIMD group.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed(self.kind()),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = Needs::lanes(self.lanes),
    // The lanes sum in one fixed tree on every device.
    order = Order::PerConfig,
    source = self.product.source(self.tree(), self.rows.kind(ENTRIES)),
    source_key = self.product.source_key(
        self.variant(),
        self.rows.kind(ENTRIES),
        (
            self.rows.split,
            self.rows.cap,
            self.rows.cols,
            self.product.fixed_rows(self.rows),
        ),
    ),
    launches = lanes_launches,
    shape = Shape::Line(self.groups() * self.lanes),
    load = lanes_load,
    load_key = self.key(),
    unproven,
)]
pub(crate) struct Lanes {
    pub product: Product,
    pub rows: Rows,
    pub ahead: u32,
    pub lanes: usize,
}

impl Lanes {
    fn kind(&self) -> &'static str {
        self.rows.kind(KINDS)
    }

    /// SIMD groups in the launch.
    fn groups(&self) -> usize {
        self.product.sets(self.rows) * self.product.chunks(self.rows)
    }

    fn key(&self) -> u64 {
        let key = (self.rows.cap, self.ahead, self.lanes);
        match self.rows.split {
            true => self.product.rows_key(self.rows, (key, self.rows.cols)),
            false => self.product.rows_key(self.rows, key),
        }
    }

    /// Variant key shared by IR and loop-trip caches.
    fn variant(&self) -> Variant {
        // A split text fixes its columns, not its rows.
        let fixed = match self.rows.split {
            true => self.rows.cols,
            false => self.product.m,
        };
        let (cap, ahead) = (self.rows.cap as u8, self.ahead as usize);
        let mut key = self.product.variant(self.kind(), fixed, cap, ahead);
        key.7 = self.lanes;
        key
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
        let gap = form.pairs() as u32;
        let (per, span) = ((gap / WIDE).max(1), (2 * gap).max(WIDE));
        let (cap, ahead, lanes) = (self.rows.cap, self.ahead, self.lanes as u32);
        if self.rows.split {
            let cols = self.rows.cols;
            let build = || {
                linear_split_ir::<WIDE>(
                    lanes, cap, cols, ahead, x_form, form, out_form, gap, per, span,
                )
            };
            let mut body = self.product.tree(self.variant(), build);
            body.stmts.push(self.product.split_rows(self.rows, "s"));
            return body;
        }
        let build =
            || linear_ir::<WIDE>(lanes, m, cap, ahead, x_form, form, out_form, gap, per, span);
        let mut body = self.product.tree(self.variant(), build);
        body.stmts
            .push(self.product.rows("r", "s", Expr::var("col")));
        body
    }
}

fn lanes_load(k: &Lanes, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        form,
        out_form,
        ..
    } = k.product;
    let loads = 1 + usize::from(form.pairs() > 0);
    let bytes = form.bytes(WIDE as usize) * loads;
    let chunks = k.product.chunks(k.rows);
    let mut trip = k.product.trip(k.variant(), || k.tree());
    if crate::io::mx8_weight(form) {
        // Each mx8 load4 issues 5 strided byte loads.
        let w_loads = if k.rows.split { k.rows.cols } else { 1 } as f64;
        let total = trip.loads + 4.0 * w_loads;
        trip.fresh = trip.fresh * (trip.loads - w_loads).max(0.0) / total;
        trip.width = (trip.width * trip.loads + 0.875 * w_loads) / total;
        trip.loads = total;
        if form.name() == "mxfp8" {
            trip.decode += 28.0 * w_loads;
        }
    }
    Some(Load {
        threads: k.groups() * k.lanes,
        group: 256,
        trips: depth.div_ceil(k.lanes * WIDE as usize * loads) as f64,
        trip,
        reads: k.product.chunk_reads(chunks),
        written: out_form.bytes(m * n) as f64,
        flight: (bytes * k.ahead as usize) as f64,
        ..Load::default()
    })
}

fn lanes_launches(k: &Lanes, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a line");
    k.product.rows_launch(step, k.rows, shape)
}

/// Whether the wide loads and lane spans fit `m`.
pub(crate) fn fits(tree: &Tree, m: &Matmul) -> bool {
    let gap = m.form.pairs();
    // Wide loads need whole groups of four, pairs whole spans.
    let span = (2 * gap).max(WIDE as usize);
    // Lanes sharing a span split the group evenly.
    let per = (gap / WIDE as usize).max(1);
    m.picked.is_none() && m.k.is_multiple_of(span) && tree.lanes.is_multiple_of(per)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find_if(tree, at, |m| fits(tree, m))?;
    let tune = Tune::at(&tree.knobs, crate::plan_target(tree, product.m));
    let max_rows = tune.max_rows();
    let splits = tune.split().map_or(untiled(tree), |v| v != 0);
    if !splits && product.m > max_rows {
        return None;
    }
    let gap = product.form.pairs() as u32;
    let default_ahead = match (gap, product.form.heavy()) {
        (0, true) => 1,
        (0, false) => AHEAD,
        _ => 2,
    };
    let ahead = tune.ahead(|| default_ahead as usize) as u32;
    let len = product.outputs();
    let split_rows = tune.split_rows();
    let cols = tune.cols();
    let rows = Rows::of(product.m, max_rows, ROWS).chunked(product.m, split_rows, cols);
    if !product.indexed(rows, tree.lanes) {
        return None;
    }
    let lanes = Lanes {
        product,
        rows,
        ahead,
        lanes: tree.lanes,
    };
    Some(vec![Draft::new(lanes, reads, len)])
}

tessera_lower::rule!("lanes", propose);
