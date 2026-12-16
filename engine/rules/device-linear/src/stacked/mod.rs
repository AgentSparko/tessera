//! Stacked BF16 matmul and optional RoPE tail fusion.

mod fused;
#[cfg(test)]
mod test;

use crate::{WARPS, WIDE_COLS, WIDE_THREADS, cuda_rule, io_defs, one_launch, trip};
use tessera_graph::{DType, DimExpr, Op, Order, Pairs, Stage, View};
use tessera_linear::io::{THREADS, cuda_needs, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
};

const STACKED: &str = include_str!("stacked.cu");
const LANES: &str = include_str!("lanes.cu");

tessera_kernel_registry::knob_table! {
    kernel "fast_stacked_wide" as WideTune;
    tiled64_min_rows = 17, knob 1..=4096;
    tiled128_min_rows = 128, knob 64..=usize::MAX as u64;
    i8g64_min_rows, knob 1..=4096, unset;
    wide512_min_groups, knob 1..=1024, unset;
    min_blocks, knob 1..=16, unset;
    w64_min_blocks, knob 1..=16, unset;
    i8g64_min_rows = 12, chip "sm_121";
    wide512_min_groups = 48, chip "sm_121";
    tiled128_min_rows = usize::MAX, rows 256..=u64::MAX, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "fast_stacked_lanes" as LanesTune;
    tiled64_min_rows = 32, knob 1..=4096;
    tiled128_min_rows = 128, knob 64..=usize::MAX as u64;
    lanes16_min_rows = 5, knob 1..=64;
    i8g64_min_rows, knob 1..=4096, unset;
    min_blocks, knob 1..=16, unset;
    tc_min_blocks, knob 1..=16, unset;
    l64_min_blocks, knob 1..=16, unset;
    i8g64_min_rows = 5, chip "sm_121";
    tiled128_min_rows = usize::MAX, rows 2048..=4096, chip "sm_121";
}

tessera_device::device_module!(pub(crate) stacked_source, stacked_source_with = Cuda("stacked.kernel", STACKED, crate::LOCAL));
tessera_device::device_module!(pub(crate) lanes_source, lanes_source_with = Cuda("lanes.kernel", LANES, crate::LOCAL));

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RopeTail {
    width: usize,
    rot_stride: usize,
    rot_off: usize,
    turned: usize,
    adjacent: bool,
    rope_first: bool,
    theta: f32,
}

/// Fast CUDA stacked BF16 matmul, transposed or row-major.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.wide { "fast_stacked_wide" } else { "fast_stacked_lanes" },
    sizes = [
        self.batches, self.rows, self.n, self.k,
        self.x_stride[0], self.x_stride[1], self.o_stride[0], self.o_stride[1],
    ],
    work = self.len * self.k,
    accepts = stacked_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = stacked_needs(self),
    order = Order::PerConfig,
    source = stacked_source_for(self),
    launches = stacked_launches,
    load = stacked_load,
    load_key = tessera_lower::load_key((
        (self.len, self.batches, self.rows, self.n, self.k, self.block, self.first, self.step),
        (self.x_stride, self.o_stride, self.wide, self.tiled64_min_rows, self.lanes16_min_rows, self.min_blocks),
        (
            self.rope.map(|r| (
                r.width, r.rot_stride, r.rot_off, r.turned, r.adjacent,
                r.rope_first, r.theta.to_bits(),
            )),
            self.form.name(),
            self.i8g,
            self.i8g64_bn,
            self.wide512,
            (self.x_bf16, self.y_bf16, self.o_bf16),
        ),
    )),
    unproven,
)]
pub(crate) struct FastStacked {
    pub len: usize,
    pub batches: usize,
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub block: usize,
    pub first: usize,
    pub step: usize,
    pub x_stride: [usize; 2],
    pub o_stride: [usize; 2],
    pub wide: bool,
    pub tiled64_min_rows: usize,
    pub lanes16_min_rows: usize,
    pub wide512: bool,
    pub min_blocks: Option<u32>,
    pub rope: Option<RopeTail>,
    pub x_bf16: bool,
    pub y_bf16: bool,
    pub o_bf16: bool,
    pub i8g: usize,
    pub i8g64_bn: usize,
    pub form: &'static dyn Stored,
}

impl FastStacked {
    pub(crate) fn tiled_64(&self) -> bool {
        self.rows >= self.tiled64_min_rows && self.n.is_multiple_of(64) && self.k.is_multiple_of(32)
    }

    pub(crate) fn wide_64(&self) -> bool {
        self.wide && self.tiled_64()
    }

    pub(crate) fn lanes_64(&self) -> bool {
        !self.wide && self.tiled_64()
    }

    fn lanes_tc(&self) -> bool {
        self.i8g == 0 && !self.wide && self.n.is_multiple_of(16) && self.k.is_multiple_of(128)
    }

    fn lanes_16(&self) -> bool {
        self.i8g > 0
            && !self.wide
            && !self.lanes_64()
            && self.rows >= self.lanes16_min_rows
            && self.n.is_multiple_of(WIDE_COLS)
            && self.k.is_multiple_of(32)
    }
}

fn stacked_accepts(k: &FastStacked, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => x_accepts(k.o_bf16, form),
        3 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

pub(crate) fn stacked_needs(k: &FastStacked) -> Needs {
    let xp = if k.x_bf16 { 1 } else { 2 };
    let tiled_bytes = |bm: usize, bn: usize, sw: usize| {
        let base = bm * 18 * 4 * xp + bn * sw * 2;
        if k.x_bf16 { 2 * base } else { base }
    };
    if k.tiled_64() {
        let bytes = match k.i8g64_bn {
            128 => 24 * 1024,
            64 => 16 * 1024,
            _ => tiled_bytes(64, 64, 40),
        };
        return Needs {
            fp16_tile: true,
            ..cuda_needs(bytes)
        };
    }
    if k.wide512 {
        return cuda_needs(if k.rows > 4 { 4 * 512 * 4 } else { 8 * 512 * 4 });
    }
    if !(k.wide || k.lanes_tc() || k.lanes_16()) {
        return cuda_needs(if k.i8g == 64 { WARPS * 544 } else { 0 });
    }
    let group_bytes = if k.wide {
        tiled_bytes(16, 32, 34)
    } else if k.lanes_16() {
        tiled_bytes(16, 32, 40)
    } else {
        (xp * 2 * 16 * 36 + 4 * 8 * 36) * 4
    };
    Needs {
        group_threads: WIDE_THREADS,
        fp16_tile: true,
        ..cuda_needs(group_bytes)
    }
}

pub(crate) fn stacked_source_for(k: &FastStacked) -> Source {
    let extra = |blk_name: &'static str| {
        let i8g = [("ST_I8G", k.i8g), ("ST_I8G64_BN", k.i8g64_bn)];
        let blk = k.min_blocks.map(|v| (blk_name, v as usize));
        blk.into_iter().chain(i8g.into_iter().filter(|d| d.1 > 0))
    };
    let (entry, blk, o_bf16, src) = match (k.wide, k.tiled_64(), k.lanes_tc(), k.lanes_16()) {
        (true, true, _, _) => ("tessera_stacked_wide_64", "ST_WIDE64_BLK", k.o_bf16, true),
        (false, true, _, _) => ("tessera_stacked_lanes_64", "ST_LANES64_BLK", false, true),
        (true, false, _, _) if k.wide512 => {
            const W512: [&str; 4] = [
                "tessera_stacked_wide_i8_r1",
                "tessera_stacked_wide_i8_r2",
                "tessera_stacked_wide_i8_r4",
                "tessera_stacked_wide_i8_r8",
            ];
            let i = k.rows.next_power_of_two().trailing_zeros() as usize;
            (W512[i], "ST_WDEC_BLK", k.o_bf16, true)
        }
        (true, false, _, _) => ("tessera_stacked_wide", "ST_WIDE_BLK", k.o_bf16, true),
        (false, false, _, true) => ("tessera_stacked_lanes_16", "ST_WIDE_BLK", false, true),
        (false, false, true, false) => ("tessera_stacked_lanes_tc", "ST_TC_BLK", false, false),
        (false, false, false, false) => {
            let e = match (k.i8g > 0, k.rows) {
                (true, 1) => "tessera_stacked_lanes_r1",
                (true, 2) => "tessera_stacked_lanes_r2",
                (true, 3..=4) => "tessera_stacked_lanes_r4",
                _ => "tessera_stacked_lanes",
            };
            (e, "ST_LANES_BLK", false, false)
        }
    };
    let defs = io_defs(extra(blk), k.x_bf16, k.y_bf16, o_bf16);
    if src {
        stacked_source_with(entry, defs)
    } else {
        lanes_source_with(entry, defs)
    }
}

fn stacked_load(k: &FastStacked, _: usize) -> Option<Load> {
    let (tiled, tc, l16) = (k.tiled_64(), k.lanes_tc(), k.lanes_16());
    let rtiles = k.rows.div_ceil(if tiled {
        64
    } else if k.wide512 {
        k.rows.next_power_of_two()
    } else if k.wide || tc || l16 {
        16
    } else {
        8
    });
    let r = k.rows.min(8);
    let (groups, group, trips, mut trip_ops, flight) = if tiled {
        let (bn, bk) = if k.i8g64_bn > 0 {
            (k.i8g64_bn, 64.0)
        } else {
            (64, 32.0)
        };
        (
            (k.n / bn) * k.batches * rtiles,
            THREADS,
            k.k as f64 / bk,
            Ops::default(),
            1024.0,
        )
    } else if k.wide512 {
        let kg = if k.rows > 4 { 4.0 } else { 8.0 };
        (
            (k.n / 512) * k.batches * rtiles,
            THREADS,
            k.k as f64 / kg,
            Ops::default(),
            512.0,
        )
    } else if tc {
        (
            (k.n / 16) * k.batches * rtiles,
            128,
            k.k as f64 / 128.0,
            Ops::default(),
            1024.0,
        )
    } else if k.wide || l16 {
        (
            (k.n / WIDE_COLS) * k.batches * rtiles,
            WIDE_THREADS,
            k.k as f64 / 32.0,
            Ops::default(),
            512.0,
        )
    } else {
        let (wb, xl, xb) = match 16usize.checked_div(k.i8g) {
            Some(sc) => {
                if k.x_bf16 {
                    (8 + sc, 1, 16)
                } else {
                    (8 + sc, 2, 32)
                }
            }
            None => (16, 2, 32),
        };
        (
            (k.batches * k.n).div_ceil(WARPS) * rtiles,
            THREADS,
            k.k as f64 / 256.0,
            trip(8 * r, 8, 1 + xl * r, wb + xb * r),
            512.0,
        )
    };
    trip_ops.fresh = f64::from(u8::from(tiled || tc || k.i8g > 0));
    let elem = |bf16| if bf16 { 2 } else { 4 };
    let mut reads = vec![
        k.form.bytes(k.batches * rtiles * k.n * k.k) as f64,
        (elem(k.x_bf16) * k.batches * k.rows * k.k) as f64,
    ];
    if let Some(r) = k.rope {
        reads.extend([
            (elem(k.o_bf16) * k.batches * k.rows * r.width) as f64,
            (4 * k.rows) as f64,
        ]);
    }
    Some(Load {
        threads: groups * group,
        group,
        trips,
        trip: trip_ops,
        reads,
        written: (elem(k.y_bf16) * k.len) as f64,
        flight,
        ..Load::default()
    })
}

fn stacked_launches(k: &FastStacked, step: &Step) -> Vec<Launch> {
    let ([xb, xr], [ob, or]) = (k.x_stride, k.o_stride);
    let dims = [k.rows, k.n, k.k, k.block, k.first, k.step, xb, xr, ob, or];
    let tile_n = if k.i8g64_bn > 0 { k.i8g64_bn } else { 64 };
    if k.wide {
        let (across, down, threads) = if k.wide_64() {
            (k.n / tile_n, k.batches * k.rows.div_ceil(64), THREADS)
        } else if k.wide512 {
            (
                k.n / 512,
                k.batches * k.rows.div_ceil(k.rows.next_power_of_two()),
                THREADS,
            )
        } else {
            (
                k.n / WIDE_COLS,
                k.batches * k.rows.div_ceil(16),
                WIDE_THREADS,
            )
        };
        let (rot, pos, mat_off, rope_out_off, r) = match k.rope {
            Some(r) => {
                let (m_off, r_off) = if r.rope_first { (r.width, 0) } else { (0, k.n) };
                (step.read(2), step.read(3), m_off, r_off, r)
            }
            None => (
                step.read(0),
                step.read(0),
                0,
                0,
                RopeTail {
                    theta: 1.0,
                    ..RopeTail::default()
                },
            ),
        };
        let mut args = vec![
            step.read(0),
            step.read(1),
            rot,
            pos,
            step.out(),
            Arg::count(k.batches),
        ];
        args.extend(dims.map(Arg::count));
        args.extend([
            Arg::count(mat_off),
            Arg::count(r.width),
            Arg::count(r.rot_stride),
            Arg::count(r.rot_off),
            Arg::count(rope_out_off),
            Arg::count(r.turned),
            Arg::count(usize::from(r.adjacent)),
            Arg::value(&r.theta),
        ]);
        return one_launch(args, Shape::grid((across, down), threads));
    }
    let tc = k.lanes_tc() || k.lanes_64() || k.lanes_16();
    let bn = k.batches * k.n;
    let (across, down, threads) = if k.lanes_64() {
        (k.n / tile_n, k.batches * k.rows.div_ceil(64), THREADS)
    } else if k.lanes_16() {
        (
            k.n / WIDE_COLS,
            k.batches * k.rows.div_ceil(16),
            WIDE_THREADS,
        )
    } else if k.lanes_tc() {
        (k.n / 16, k.batches * k.rows.div_ceil(16), WIDE_THREADS)
    } else {
        (bn.div_ceil(WARPS), k.rows.div_ceil(8), THREADS)
    };
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend((!tc).then(|| Arg::count(bn)));
    args.extend(k.lanes_64().then(|| Arg::count(k.batches)));
    args.extend(dims.map(Arg::count));
    one_launch(args, Shape::grid((across, down), threads))
}

fn peel_input(tree: &Tree, x: T, batches: usize, rows: usize, k: usize) -> (T, [usize; 2]) {
    let want = tree.node(x).form.name();
    let is_swap = |t: T| matches!(&tree.node(t).term, Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2]);
    if !is_swap(x) || tree.root(x) || tree.node(tree.node(x).args[0]).form.name() != want {
        return (x, [rows * k, k]);
    }
    let inner = tree.node(x).args[0];
    let slice = matches!(
        &tree.node(inner).term,
        Term::Op(Op::View(View::Slice {
            axis: 2,
            start: DimExpr::Const(0),
            ..
        }))
    );
    if slice && !tree.root(inner) {
        let base = tree.node(inner).args[0];
        let base_node = tree.node(base);
        let mla_fused = matches!(&base_node.term, Term::Op(Op::Attend(a)) if a.ragged && !a.rel_bias && !a.tree && !a.slot_bias)
            && base_node.args[1] == base_node.args[2]
            && base_node.shape.as_slice() == [rows, batches, 576]
            && k == 512
            && batches >= 16
            && batches.is_multiple_of(16)
            && want == "f32"
            && tree.node(base_node.args[1]).shape.get(2) == Some(&1)
            && matches!(
                tree.node(base_node.args[1]).form.name(),
                "fp8" | "bf16" | "f32" | "int4"
            );
        if !mla_fused
            && let &[r, b, fk] = base_node.shape.as_slice()
            && (r, b) == (rows, batches)
            && fk.is_multiple_of(4)
            && base_node.form.name() == want
            && !(fk == 576 && k == 512 && matches!(base_node.term, Term::Op(Op::Attend(_))))
        {
            return (base, [fk, batches * fk]);
        }
    }
    (inner, [k, batches * k])
}

/// Peels an optional single-reader last-axis slice from `t`.
fn peel_rot_slice(tree: &Tree, t: T) -> Option<(T, usize, usize)> {
    let n = (!tree.root(t)).then(|| tree.node(t))?;
    let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &n.term else {
        return None;
    };
    let parent = n.args[0];
    (tree.node(parent).form.name() == n.form.name()).then(|| {
        let off = start.value(&tree.g.dims, &|d| tree.size(d))? as usize;
        Some((parent, off, *tree.node(parent).shape.last()?))
    })?
}

/// Matches `concat(permute(matmul), rope)` or `concat(rope, permute(matmul))`.
fn match_rope_concat(tree: &Tree, at: T) -> Option<(T, RopeTail, T, T)> {
    let plain = |f: &dyn Stored| matches!(f.name(), "f32" | "bf16");
    let outer = tree.node(at);
    if outer.term != Term::Op(Op::View(View::Concat)) || !plain(outer.form) {
        return None;
    }
    let [a, b] = outer.args[..] else { return None };
    let is_rope = |t: T| matches!(tree.node(t).term, Term::Stage(Stage::Rope { .. }));
    let (plain_t, rope_t, rope_first) = match (is_rope(a), is_rope(b)) {
        (false, true) => (a, b, false),
        (true, false) => (b, a, true),
        _ => return None,
    };
    let perm = (!tree.root(plain_t) && !tree.root(rope_t)).then(|| tree.node(plain_t))?;
    if !matches!(&perm.term, Term::Op(Op::View(View::Permute(o))) if o[..] == [1, 0, 2])
        || !plain(perm.form)
    {
        return None;
    }
    let mat = perm.args[0];
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let rope = tree.node(rope_t);
    let (
        &Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }),
        &[rot_in, pos_t],
        &[rr, rh, rw],
    ) = (&rope.term, rope.args.as_slice(), rope.shape.as_slice())
    else {
        return None;
    };
    let ok = plain(rope.form)
        && plain(tree.node(rot_in).form)
        && tree.node(pos_t).form.dtype() == DType::U32
        && rw > 0
        && rw.is_multiple_of(2)
        && tree.elements(pos_t) == rr
        && perm.shape[..2] == [rr, rh];
    if !ok {
        return None;
    }
    let (rot_src, rot_off, rot_stride) = peel_rot_slice(tree, rot_in).unwrap_or((rot_in, 0, rw));
    let tail = RopeTail {
        width: rw,
        rot_stride,
        rot_off,
        turned: turned.map_or(rw / 2, |t| t as usize),
        adjacent: pairs == Pairs::Adjacent,
        rope_first,
        theta,
    };
    Some((mat, tail, rot_src, pos_t))
}

pub(crate) fn check_stacked(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let outer = tree.node(at);
    let (node, out_swap, rope_match) =
        if let Some((mat, tail, rot, pos)) = match_rope_concat(tree, at) {
            (tree.node(mat), true, Some((tail, rot, pos)))
        } else {
            match &outer.term {
                Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2] => {
                    let inner = outer.args[0];
                    if tree.root(inner) || tree.node(inner).term != Term::Op(Op::Matmul) {
                        return None;
                    }
                    (tree.node(inner), true, None)
                }
                Term::Op(Op::Matmul) => (outer, false, None),
                _ => return None,
            }
        };
    let (x, mut w) = (node.args[0], node.args[1]);
    let (&[batches, n, k], &[xb, rows, xk]) =
        (tree.node(w).shape.as_slice(), tree.node(x).shape.as_slice())
    else {
        return None;
    };
    if xb != batches || xk != k || rows == 0 {
        return None;
    }
    if !matches!(outer.form.name(), "f32" | "bf16") || !matches!(node.form.name(), "f32" | "bf16") {
        return Some(Err("stacked requires f32 or bf16 output".into()));
    }
    let y_bf16 = outer.form.name() == "bf16";
    let x_name = tree.node(x).form.name();
    let Some(x_bf16) = tessera_device::form_bf16(tree.node(x).form) else {
        return Some(Err(format!(
            "stacked input form {x_name} (requires f32 or bf16)"
        )));
    };
    let wide =
        matches!(&tree.node(w).term, Term::Op(Op::View(View::Permute(p))) if p[..] == [0, 2, 1]);
    if rope_match.is_some() && !wide {
        return None;
    }
    let (x, x_stride) = peel_input(tree, x, batches, rows, k);
    let out_w = n + rope_match.map_or(0, |(r, _, _)| r.width);
    let o_stride = if out_swap {
        [out_w, batches * out_w]
    } else {
        [rows * out_w, out_w]
    };
    w = if wide { tree.node(w).args[0] } else { w };
    let mut first_row = 0usize;
    if let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &tree.node(w).term {
        let Some(offset) = start.value(&tree.g.dims, &|d| tree.size(d)) else {
            return Some(Err("slice start is dynamic".into()));
        };
        (first_row, w) = (offset as usize, tree.node(w).args[0]);
    }
    if !matches!(&tree.node(w).term, Term::Op(Op::View(View::Reshape(_)))) {
        return Some(Err("weight is not a reshaped 2D leaf".into()));
    }
    let leaf = tree.node(w).args[0];
    let (&[_, block_rows, width], &[_, stored_w]) = (
        tree.node(w).shape.as_slice(),
        tree.node(leaf).shape.as_slice(),
    ) else {
        return Some(Err("reshaped weight is not 3D over 2D leaf".into()));
    };
    let form = tree.node(leaf).form;
    let leaf_err = "stacked requires direct bf16 or int8_g leaf with matching width";
    let i8g = match form.name() {
        "bf16" => 0,
        "int8_g16" => 16,
        "q8_0" => 32,
        "int8_g64" => 64,
        "int8_g128" => 128,
        _ => return Some(Err(leaf_err.into())),
    };
    if !tree.leaf(leaf) || stored_w != width {
        return Some(Err(leaf_err.into()));
    }
    let (block, first, step) = if i8g > 0 {
        if !width.is_multiple_of(i8g) {
            return Some(Err(format!("width {width} not multiple of int8_g {i8g}")));
        }
        let rb = (width / i8g) * (i8g + 2);
        (block_rows * rb, first_row * rb, rb)
    } else {
        let (b, f) = (block_rows * width, first_row * width);
        if ![b, f, width].iter().all(|v| v.is_multiple_of(8)) {
            return Some(Err(format!(
                "strides ({width}, {b}, {f}) not multiple of 8"
            )));
        }
        (b, f, width)
    };
    let ok = n > 0
        && k > 0
        && if wide {
            n.is_multiple_of(WIDE_COLS) && k.is_multiple_of(32)
        } else {
            k.is_multiple_of(8)
        };
    if !ok {
        return Some(Err(format!(
            "stacked shape n={n} k={k} wide={wide} unsupported"
        )));
    }
    let (rope, o_bf16, reads) = match rope_match {
        Some((t, r, p)) => (
            Some(t),
            tree.node(r).form.name() == "bf16",
            vec![x, leaf, r, p],
        ),
        None => (None, false, vec![x, leaf]),
    };
    let len = batches * rows * out_w;
    let target = crate::plan_target(tree, rows);
    let (w, l) = (
        WideTune::at(&tree.knobs, target),
        LanesTune::at(&tree.knobs, target),
    );
    let sm80 = tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80);
    let i8g64_fast = i8g == 64 && x_bf16 && k.is_multiple_of(64) && n.is_multiple_of(64) && sm80;
    let (tiled64_min_rows, tiled128_min_rows) = if wide {
        let t64 = i8g64_fast
            .then(|| w.i8g64_min_rows())
            .flatten()
            .unwrap_or_else(|| w.tiled64_min_rows());
        (t64, w.tiled128_min_rows())
    } else {
        let t64 = i8g64_fast
            .then(|| l.i8g64_min_rows())
            .flatten()
            .unwrap_or_else(|| l.tiled64_min_rows());
        (t64, l.tiled128_min_rows())
    };
    let mut k = FastStacked {
        len,
        batches,
        rows,
        n,
        k,
        block,
        first,
        step,
        x_stride,
        o_stride,
        wide,
        tiled64_min_rows,
        lanes16_min_rows: l.lanes16_min_rows(),
        wide512: false,
        min_blocks: None,
        rope,
        x_bf16,
        y_bf16,
        o_bf16,
        i8g,
        i8g64_bn: 0,
        form,
    };
    k.wide512 = wide
        && i8g == 64
        && !k.wide_64()
        && rows <= 8
        && n.is_multiple_of(512)
        && (step | block | first).is_multiple_of(16)
        && w.wide512_min_groups()
            .is_some_and(|mg| batches * (n / 512) >= mg);
    if k.tiled_64() && i8g64_fast {
        k.i8g64_bn = if k.n.is_multiple_of(128) && rows >= tiled128_min_rows {
            128
        } else {
            64
        };
    }
    k.min_blocks = match (wide, k.tiled_64(), k.lanes_tc() || k.lanes_16()) {
        (true, true, _) => w.w64_min_blocks().or_else(|| w.min_blocks()),
        (true, false, _) => w.min_blocks(),
        (false, true, _) => l.l64_min_blocks().or_else(|| l.min_blocks()),
        (false, false, true) => l.tc_min_blocks().or_else(|| l.min_blocks()),
        (false, false, false) => l.min_blocks(),
    }
    .map(|v| v as u32);
    Some(Ok(vec![Draft::new(k, reads, len)]))
}

cuda_rule!("fast_stacked", check = check_stacked);
