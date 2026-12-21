//! RMS norm over rows, generated, plus fused pair RMS concat.

use super::lane_norm::{
    block_sum, block_sum_inline, block_threads, cache_trips, exact_trips, row_needs, row_shape,
    row_tag,
};
use super::{MAX_WARPS, RowCfg, peel_row_slice};
use crate::{WIDE, per_row};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::{Draft, Kernel, Launch, Load, Source, Step, T, Term, ToArg, Tree, sites};

/// One thread per row. Summing in order keeps batches alike.
#[kernel]
fn rms_norm<const WEIGHTED: bool>(
    x: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    mut out: BufMut<F32>,
    rows: u32,
    width: u32,
    eps: f32,
    #[build] w_form: &'static dyn Stored,
) {
    if gid() >= rows {
        return;
    }
    let at = gid() as u64 * width as u64;
    let mut sum = 0.0f32;
    for i in 0..width {
        sum += x[at + i as u64] * x[at + i as u64];
    }
    let inv = rsqrt(sum / width as f32 + eps);
    for i in 0..width {
        let gain = if WEIGHTED { w[i as u64] } else { 1.0 };
        out[at + i as u64] = x[at + i as u64] * inv * gain;
    }
}

/// One thread scales each row by its root mean square.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    rms_norm(self.w_form),
    variant = self.weighted,
    name = self.w_form.suffixed(match self.weighted {
        true => "rms_norm",
        false => "rms",
    }),
    threads = self.rows,
    accepts = rms_accepts,
    // The gains are read once per row.
    load = Some(per_row(
        self.rows,
        self.width,
        body.trip(),
        self.w_form.bytes(self.width) as f64 * f64::from(self.weighted),
    )),
    load_key = tessera_lower::load_key((self.rows, self.width, self.eps.to_bits(), self.weighted)),
)]
pub struct RmsNorm {
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub weighted: bool,
    pub w_form: &'static dyn Stored,
}

fn rms_accepts(k: &RmsNorm, input: usize, form: &dyn Stored) -> bool {
    if k.weighted {
        k.w_form.taken(input, 1, form)
    } else {
        !form.narrow()
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    let w_form = site
        .operand
        .map_or(F32_FORM, |(o, _)| plain(tree.node(o).form));
    let kernel = RmsNorm {
        rows: site.len.checked_div(site.width)?,
        width: site.width,
        eps,
        weighted,
        w_form,
    };
    Some(vec![Draft::new(kernel, site.padded(), site.len)])
}

tessera_lower::rule!("rms_norm", propose);

/// Loads four values from the chosen branch.
#[kernel]
fn pair_load4(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    side: u32,
    off: u64,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
) -> F32x4 {
    if side == 0 {
        a.load4(off)
    } else {
        b.load4(off)
    }
}

/// Computes `concat(rms(a, eps_a), rms(b, eps_b))`, two units per row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn pair_rms_lanes<const WIDE: u32>(
    #[form(a_form)] a: Buf<Dyn>,
    #[form(b_form)] b: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    eps_a: f32,
    eps_b: f32,
    a_stride: u32,
    a_off: u32,
    b_stride: u32,
    b_off: u32,
    #[build] lanes: u32,
    #[build] a_form: &'static dyn Stored,
    #[build] b_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] strided: bool,
    #[build] block: bool,
    #[build] warps: u32,
    #[build] shared_cap: u32,
    #[build] use_cache: bool,
    #[build] cached: u32,
    #[build] cache_cap: u32,
    #[build] cache_slots: usize,
    #[build] ahead: u32,
    #[build] exact: bool,
) {
    let unit_threads = if block { warps * lanes } else { lanes };
    let unit = gid() / unit_threads;
    let row = unit >> 1;
    let side = unit & 1;
    if row >= rows {
        return;
    }
    let mut src_base = row as u64 * width as u64;
    if strided {
        let stride = if side == 0 { a_stride } else { b_stride };
        let off = if side == 0 { a_off } else { b_off };
        src_base = row as u64 * stride as u64 + off as u64;
    }
    let dst_base = (row as u64 * 2 + side as u64) * width as u64;
    let eps = if side == 0 { eps_a } else { eps_b };
    let tid = if block { lid() } else { lane() };
    let step = unit_threads * WIDE;
    let mut reg = local::<f32>(cache_slots);
    let mut sum_sq = 0.0f32;
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let col = tid * WIDE + t * step;
            if exact || col < width {
                let v = pair_load4(a, b, side, src_base + col as u64, a_form, b_form);
                let base = (t * WIDE) as usize;
                reg[base] = v.x;
                reg[base + 1] = v.y;
                reg[base + 2] = v.z;
                reg[base + 3] = v.w;
                sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
    } else {
        for col in (tid * WIDE..width).by(step).unroll(ahead) {
            let v = pair_load4(a, b, side, src_base + col as u64, a_form, b_form);
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sum_sq = sum32(sum_sq);
    let total = if block {
        block_sum(sum_sq, lanes, warps, shared_cap)
    } else {
        sum_sq
    };
    let scale = rsqrt(total / width as f32 + eps);
    if use_cache {
        for t in (0..cached).unroll(cache_cap) {
            let col = tid * WIDE + t * step;
            if exact || col < width {
                let base = (t * WIDE) as usize;
                let y = F32x4::new(
                    reg[base] * scale,
                    reg[base + 1] * scale,
                    reg[base + 2] * scale,
                    reg[base + 3] * scale,
                );
                out.store4(dst_base + col as u64, y);
            }
        }
    } else {
        for col in (tid * WIDE..width).by(step).unroll(ahead) {
            let v = pair_load4(a, b, side, src_base + col as u64, a_form, b_form);
            let y = F32x4::new(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            out.store4(dst_base + col as u64, y);
        }
    }
}

/// Fused pair of RMS norms concatenated along the last axis.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.block { "pair_block_rms" } else { "pair_lane_rms" },
    launches = pair_launches,
    shape = row_shape(self.rows * 2, self.block, self.warps, self.lanes),
    work = self.rows * self.width * 2,
    needs = row_needs(self.block, self.warps, self.lanes),
    order = Order::PerConfig,
    accepts = pair_accepts,
    emits = form.name() == self.out_form.name(),
    source = pair_source,
    load = pair_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.width,
        self.eps_a.to_bits(),
        self.eps_b.to_bits(),
        (self.block, self.strided()),
        self.warps,
        self.cache_trips,
        self.ahead,
        (self.a_form.name(), self.b_form.name(), self.out_form.name()),
    )),
    unproven,
)]
pub(crate) struct PairRmsConcat {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps_a: f32,
    pub eps_b: f32,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub a_stride: usize,
    pub a_off: usize,
    pub b_stride: usize,
    pub b_off: usize,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl PairRmsConcat {
    fn strided(&self) -> bool {
        self.a_stride != self.width
            || self.a_off != 0
            || self.b_stride != self.width
            || self.b_off != 0
    }
}

fn pair_accepts(k: &PairRmsConcat, input: usize, form: &dyn Stored) -> bool {
    let want = [k.a_form, k.b_form];
    want.get(input)
        .map_or(!form.narrow(), |f| form.name() == f.name())
}

fn pair_body(k: &PairRmsConcat) -> tessera_codegen::ir::Body {
    let cached = cache_trips(k.width, k.block, k.warps, k.cache_trips, k.lanes);
    let exact = exact_trips(k.width, k.block, k.warps, k.lanes);
    let shared_cap = k.warps.max(MAX_WARPS);
    let cache_cap = cached.max(1);
    let cache_slots = (cache_cap * WIDE) as usize;
    let mut body = pair_rms_lanes_ir::<WIDE>(
        k.lanes as u32,
        k.a_form,
        k.b_form,
        k.out_form,
        k.strided(),
        k.block,
        k.warps,
        shared_cap,
        cached > 0,
        cached,
        cache_cap,
        cache_slots,
        k.ahead,
        exact,
    );
    if !k.strided() {
        body.params
            .retain(|p| !matches!(p.name(), "a_stride" | "a_off" | "b_stride" | "b_off"));
    }
    body
}

fn pair_source(k: &PairRmsConcat) -> Source {
    let body = pair_body(k);
    let base = k.name();
    let tag = row_tag(k.width, k.block, k.warps, k.cache_trips, k.ahead, k.lanes);
    let st = if k.strided() { "_strided" } else { "" };
    let entry = plan_entry(
        &format!("{base}{tag}{st}"),
        &[k.a_form.name(), k.b_form.name(), k.out_form.name()],
    );
    Source::named(body, entry)
}

fn pair_launches(k: &PairRmsConcat, step: &Step) -> Vec<Launch> {
    let body = pair_body(k);
    let shape = row_shape(k.rows * 2, k.block, k.warps, k.lanes);
    let args = [
        ("rows", k.rows.arg()),
        ("width", k.width.arg()),
        ("eps_a", k.eps_a.arg()),
        ("eps_b", k.eps_b.arg()),
        ("a_stride", k.a_stride.arg()),
        ("a_off", k.a_off.arg()),
        ("b_stride", k.b_stride.arg()),
        ("b_off", k.b_off.arg()),
    ];
    let scalar = |name: &str| {
        args.iter()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| panic!("pair_rms_concat has no field `{name}`"))
    };
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

fn pair_load(k: &PairRmsConcat, _: usize) -> Option<Load> {
    let body = pair_body(k);
    let side_elems = k.rows * k.width;
    let cached = cache_trips(k.width, k.block, k.warps, k.cache_trips, k.lanes) > 0;
    let passes = if cached { 1 } else { 2 };
    let mut reads = Vec::new();
    for _ in 0..passes {
        reads.push(k.a_form.bytes(side_elems) as f64);
        reads.push(k.b_form.bytes(side_elems) as f64);
    }
    let written = k.out_form.bytes(2 * side_elems) as f64;
    let span = (WIDE * k.ahead) as usize;
    let flight = k.a_form.bytes(span).max(k.b_form.bytes(span)) as f64;
    let threads = block_threads(k.warps, k.lanes) as usize;
    let per_unit = if k.block { threads } else { k.lanes };
    let trips = if cached {
        1.0
    } else {
        (k.width as f64 / (per_unit * WIDE as usize) as f64).ceil()
    };
    Some(Load {
        threads: k.rows * 2 * per_unit,
        group: threads,
        trips,
        trip: body.trip(),
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn propose_pair(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Concat)) = &node.term else {
        return None;
    };
    let [left, right] = node.args.as_slice() else {
        return None;
    };
    if tree.root(*left) || tree.root(*right) {
        return None;
    }
    let l_node = tree.node(*left);
    let r_node = tree.node(*right);
    let Term::Stage(Stage::Rms { eps: eps_a }) = &l_node.term else {
        return None;
    };
    let Term::Stage(Stage::Rms { eps: eps_b }) = &r_node.term else {
        return None;
    };
    let [a_raw] = l_node.args.as_slice() else {
        return None;
    };
    let [b_raw] = r_node.args.as_slice() else {
        return None;
    };
    let width = *l_node.shape.last()?;
    if *r_node.shape.last()? != width || width == 0 || !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let side_len = tree.elements(*left);
    let len = tree.elements(at);
    if tree.elements(*right) != side_len || len != 2 * side_len || side_len == 0 {
        return None;
    }
    let rows = side_len / width;
    let a_form = plain(tree.node(*a_raw).form);
    let b_form = plain(tree.node(*b_raw).form);
    let out_form = writable(node.form);
    let cfg = RowCfg::at(
        &tree.knobs,
        "pair_rms_concat",
        crate::plan_target(tree, rows),
    );
    let block = cfg.use_block(rows * 2, width);
    let base = PairRmsConcat {
        lanes: tree.lanes,
        rows,
        width,
        eps_a: *eps_a,
        eps_b: *eps_b,
        block,
        warps: cfg.warps(width),
        cache_trips: cfg.cache_trips,
        ahead: cfg.ahead,
        a_stride: width,
        a_off: 0,
        b_stride: width,
        b_off: 0,
        a_form,
        b_form,
        out_form,
    };
    let mut drafts = vec![Draft::new(base, [*a_raw, *b_raw], len).choice(0)];
    let peel_a = peel_row_slice(tree, *a_raw, rows, width, a_form);
    let peel_b = peel_row_slice(tree, *b_raw, rows, width, b_form);
    if peel_a.is_some() || peel_b.is_some() {
        let (src_a, a_stride, a_off) = peel_a.unwrap_or((*a_raw, width, 0));
        let (src_b, b_stride, b_off) = peel_b.unwrap_or((*b_raw, width, 0));
        let strided = PairRmsConcat {
            a_stride,
            a_off,
            b_stride,
            b_off,
            ..base
        };
        drafts.push(Draft::new(strided, [src_a, src_b], len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("pair_rms_concat", propose_pair);
