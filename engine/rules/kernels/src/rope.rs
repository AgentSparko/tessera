//! Rotary positions: a table of angles, then the rotation.

use crate::io_name;
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::module::LANES;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, ToArg, Tree,
    load_key, sites,
};

mod slice;

use slice::{SliceRope, fused_slice};

tessera_lower::knob_table! {
    kernel "rope" as RopeTune;
    threads, knob 1..=1024, unset;
}

fn line_or_grid(len: usize, threads: usize) -> Shape {
    match threads {
        0 => Shape::Line(len),
        t => Shape::grid((len.div_ceil(t), 1), t),
    }
}

/// Maximum pairs per lane cached in registers for fused norm-rope.
const ROPE_CACHE: u32 = 8;

/// Per-lane register slots for cached norm-rope pairs.
const ROPE_SLOTS: usize = (ROPE_CACHE * 2) as usize;

/// Trip count cached in registers, or zero when too wide.
fn rope_trips(width: usize, lanes: usize) -> u32 {
    let trips = (width / 2).div_ceil(lanes) as u32;
    if trips <= ROPE_CACHE { trips } else { 0 }
}

/// One thread per position, head and pair, rotating in place.
#[kernel]
fn rope<const ADJACENT: bool>(
    #[form(form)] mut x: BufMut<Dyn>,
    freqs: Buf<F32>,
    positions: u32,
    heads: u32,
    width: u32,
    #[build] form: &'static dyn Stored,
) {
    let pairs = width / 2;
    if gid() >= positions * heads * pairs {
        return;
    }
    let pair = gid() % pairs;
    let h = (gid() / pairs) % heads;
    let s = gid() / pairs / heads;
    let at = ((s * heads + h) * width) as u64;
    let c = freqs[(s * width + 2 * pair) as u64];
    let sn = freqs[(s * width + 2 * pair + 1) as u64];
    // Pairs lie side by side, or one in each half.
    let a = if ADJACENT { 2 * pair } else { pair };
    let b = if ADJACENT { a + 1 } else { pairs + pair };
    let x0 = x[at + a as u64];
    let x1 = x[at + b as u64];
    x[at + a as u64] = x0 * c - x1 * sn;
    x[at + b as u64] = x0 * sn + x1 * c;
}

/// Cody-Waite phase mod 2pi for positions under 2^24.
#[kernel]
fn rope_phase(pos: u32, pair: u32, width: u32, theta: f32) -> f32 {
    let turn = 1.0f32 / pow(theta, (2 * pair) as f32 / width as f32);
    let pf = pos as f32;
    let ph = f32::from_bits(pf.to_bits() & 0xffff_f000);
    let th = f32::from_bits(turn.to_bits() & 0xffff_f000);
    let p_hi = pf * turn;
    let p_lo = (((ph * th - p_hi) + ph * (turn - th)) + (pf - ph) * th) + (pf - ph) * (turn - th);
    let k = ((p_hi * 0.159_154_94_f32 + 0.5f32) as u32) as f32;
    let kh = f32::from_bits(k.to_bits() & 0xffff_f000);
    let r = (p_hi - kh * 6.283_203_125_f32) - (k - kh) * 6.283_203_125_f32 + p_lo;
    (r + kh * 1.781_433_8e-5_f32) + (k - kh) * 1.781_433_8e-5_f32 + k * 3.482_206_5e-9_f32
}

/// One thread per position and pair: its cosine and sine.
#[kernel]
fn angles(
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    count: u32,
    width: u32,
    theta: f32,
    turned: u32,
) {
    let pairs = width / 2;
    let at = gid() / pairs;
    let pair = gid() % pairs;
    if at >= count {
        return;
    }
    let phase = rope_phase(positions[at as u64], pair, width, theta);
    let angle = if pair < turned { phase } else { 0.0 };
    out[(at * width + 2 * pair) as u64] = cos(angle);
    out[(at * width + 2 * pair + 1) as u64] = sin(angle);
}

/// Each position's cosine and sine, per pair.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    angles,
    threads = line_or_grid(self.count * self.width / 2, self.threads),
    shared,
)]
pub(crate) struct Angles {
    pub count: usize,
    pub width: usize,
    pub theta: f32,
    pub turned: usize,
    pub threads: usize,
}

/// One thread per position and pair: multi-axis cosine and sine.
#[kernel]
fn mrope_angles<const INTERLEAVED: bool>(
    coords: Buf<U32>,
    mut out: BufMut<F32>,
    count: u32,
    width: u32,
    axes: u32,
    theta: f32,
    s0: u32,
    s1: u32,
    s2: u32,
) {
    let pairs = width / 2;
    let at = gid() / pairs;
    let pair = gid() % pairs;
    if at >= count {
        return;
    }
    let mut axis = 0u32;
    let mut section_pair = pair;
    let mut denom = width;
    if INTERLEAVED {
        let rem = pair % 3;
        if rem == 1 && pair < s1 * 3 {
            axis = 1;
        } else if rem == 2 && pair < s2 * 3 {
            axis = 2;
        }
    } else {
        if pair < s0 {
            denom = 2 * s0;
        } else if pair < s0 + s1 {
            axis = 1;
            section_pair = pair - s0;
            denom = 2 * s1;
        } else {
            axis = 2;
            section_pair = pair - s0 - s1;
            denom = 2 * s2;
        }
    }
    let pos = coords[(at * axes + axis) as u64];
    let angle = rope_phase(pos, section_pair, denom, theta);
    out[(at * width + 2 * pair) as u64] = cos(angle);
    out[(at * width + 2 * pair + 1) as u64] = sin(angle);
}

/// Multi-axis cosine and sine per position and pair.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    mrope_angles,
    variant = self.interleaved,
    name = if self.interleaved { "mrope_interleaved_angles" } else { "mrope_angles" },
    threads = self.count * self.width / 2,
    shared,
)]
pub(crate) struct MropeAngles {
    pub count: usize,
    pub width: usize,
    pub axes: usize,
    pub theta: f32,
    pub s0: usize,
    pub s1: usize,
    pub s2: usize,
    pub interleaved: bool,
}

/// Rotates pairs in place, by the second input's angles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    rope(self.form),
    variant = self.adjacent,
    name = if self.adjacent { "rope_adjacent" } else { "rope" },
    threads = line_or_grid(self.positions * self.heads * self.width / 2, self.threads),
    accepts = rope_accepts,
    emits = form.name() == self.form.name(),
    source = rope_source,
    overwrites,
)]
pub struct Rope {
    pub positions: usize,
    pub heads: usize,
    pub width: usize,
    pub adjacent: bool,
    pub threads: usize,
    pub form: &'static dyn Stored,
}

fn rope_accepts(k: &Rope, input: usize, form: &dyn Stored) -> bool {
    form.name() == if input == 0 { k.form.name() } else { "f32" }
}

fn rope_source(k: &Rope) -> Source {
    let base = if k.adjacent { "rope_adjacent" } else { "rope" };
    let body = if k.adjacent {
        rope_ir::<true>(k.form)
    } else {
        rope_ir::<false>(k.form)
    };
    Source::named(body, io_name(base, k.form, k.form))
}

/// One warp per head: RMS norm followed by rotary embedding.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn norm_rope<const ADJACENT: bool>(
    #[form(x_form)] x: Buf<Dyn>,
    freqs: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    positions: u32,
    heads: u32,
    width: u32,
    eps: f32,
    scale: f32,
    src_stride: u32,
    col_off: u32,
    #[build] lanes: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] weighted: bool,
    #[build] use_cache: bool,
    #[build] cached: u32,
    #[build] exact: bool,
) {
    let row = gid() / lanes;
    if row >= positions * heads {
        return;
    }
    let s = row / heads;
    let pairs = width / 2;
    let at = row as u64 * width as u64;
    // A sliced source keeps its row stride.
    let head = (row - s * heads) as u64 * width as u64;
    let x_at = s as u64 * src_stride as u64 + col_off as u64 + head;
    let f_at = s as u64 * width as u64;
    let mut vals = [0.0f32; ROPE_SLOTS];
    let mut acc = 0.0f32;
    if use_cache {
        for t in (0..cached).unroll(ROPE_CACHE) {
            let p = lane() + t * lanes;
            if exact || p < pairs {
                let a = if ADJACENT { 2 * p } else { p };
                let b = if ADJACENT { a + 1 } else { pairs + p };
                let x0 = x[x_at + a as u64];
                let x1 = x[x_at + b as u64];
                let idx = (t * 2) as usize;
                vals[idx] = x0;
                vals[idx + 1] = x1;
                acc += x0 * x0 + x1 * x1;
            }
        }
    } else {
        for p in (lane()..pairs).by(lanes) {
            let a = if ADJACENT { 2 * p } else { p };
            let b = if ADJACENT { a + 1 } else { pairs + p };
            let x0 = x[x_at + a as u64];
            let x1 = x[x_at + b as u64];
            acc += x0 * x0 + x1 * x1;
        }
    }
    acc = sum32(acc);
    let inv = rsqrt(acc / width as f32 + eps);
    if use_cache {
        for t in (0..cached).unroll(ROPE_CACHE) {
            let p = lane() + t * lanes;
            if exact || p < pairs {
                let a = if ADJACENT { 2 * p } else { p };
                let b = if ADJACENT { a + 1 } else { pairs + p };
                let idx = (t * 2) as usize;
                let mut y0 = vals[idx] * inv;
                let mut y1 = vals[idx + 1] * inv;
                if weighted {
                    y0 = y0 * w[a as u64];
                    y1 = y1 * w[b as u64];
                }
                y0 = y0 * scale;
                y1 = y1 * scale;
                let c = freqs[f_at + (2 * p) as u64];
                let sn = freqs[f_at + (2 * p + 1) as u64];
                out[at + a as u64] = y0 * c - y1 * sn;
                out[at + b as u64] = y0 * sn + y1 * c;
            }
        }
    } else {
        for p in (lane()..pairs).by(lanes) {
            let a = if ADJACENT { 2 * p } else { p };
            let b = if ADJACENT { a + 1 } else { pairs + p };
            let mut y0 = x[x_at + a as u64] * inv;
            let mut y1 = x[x_at + b as u64] * inv;
            if weighted {
                y0 = y0 * w[a as u64];
                y1 = y1 * w[b as u64];
            }
            y0 = y0 * scale;
            y1 = y1 * scale;
            let c = freqs[f_at + (2 * p) as u64];
            let sn = freqs[f_at + (2 * p + 1) as u64];
            out[at + a as u64] = y0 * c - y1 * sn;
            out[at + b as u64] = y0 * sn + y1 * c;
        }
    }
}

/// Fused RMS norm and rotary embedding per head.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = norm_rope_name(self),
    launches = norm_rope_launch,
    shape = Shape::Line(self.positions * self.heads * self.lanes),
    work = self.positions * self.heads * self.width,
    needs = Needs::lanes(self.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = norm_accepts([self.x_form, self.w_form], self.weighted, input, form),
    emits = form.name() == self.out_form.name(),
    source = norm_rope_source,
    load = norm_rope_load, load_key = load_key((self.positions, self.heads, self.width, self.adjacent, self.weighted, self.src_stride, self.x_form.name(), self.w_form.name(), self.out_form.name())),
    unproven,
)]
pub(crate) struct NormRope {
    pub lanes: usize,
    pub positions: usize,
    pub heads: usize,
    pub width: usize,
    pub eps: f32,
    pub scale: f32,
    pub adjacent: bool,
    pub weighted: bool,
    /// Source row stride and column offset, in elements.
    pub src_stride: usize,
    pub col_off: usize,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn norm_rope_name(k: &NormRope) -> &'static str {
    match (k.adjacent, k.weighted) {
        (false, true) => "norm_rope",
        (false, false) => "rms_rope",
        (true, true) => "norm_rope_adj",
        (true, false) => "rms_rope_adj",
    }
}

/// Inputs: x, f32 angles, then the weight if weighted.
fn norm_accepts(x_w: [&dyn Stored; 2], weighted: bool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == x_w[0].name(),
        1 => form.name() == F32_FORM.name(),
        2 if weighted => form.name() == x_w[1].name(),
        _ => !form.narrow(),
    }
}

fn norm_rope_body(k: &NormRope) -> tessera_codegen::ir::Body {
    let cached = rope_trips(k.width, k.lanes);
    let exact = (k.width / 2).is_multiple_of(k.lanes);
    let ir = if k.adjacent {
        norm_rope_ir::<true>
    } else {
        norm_rope_ir::<false>
    };
    let mut body = ir(
        k.lanes as u32,
        k.x_form,
        k.w_form,
        k.out_form,
        k.weighted,
        cached > 0,
        cached,
        exact,
    );
    if !k.weighted {
        body.params.retain(|p| p.name() != "w");
    }
    body
}

/// One launch of a fused body, a group per row.
fn fused_launch(
    body: &tessera_codegen::ir::Body,
    step: &Step,
    wide: bool,
    [positions, heads, width, lanes, src_stride, col_off]: [usize; 6],
    eps: f32,
    scale: f32,
) -> Vec<Launch> {
    let scalar = |name: &str| match name {
        "positions" => positions.arg(),
        "heads" => heads.arg(),
        "width" => width.arg(),
        "eps" => eps.arg(),
        "scale" => scale.arg(),
        "src_stride" => src_stride.arg(),
        "col_off" => col_off.arg(),
        other => panic!("norm_rope has no field `{other}`"),
    };
    let shape = Shape::Line(positions * heads * lanes);
    vec![Launch::of(body, step, wide, &scalar, shape)]
}

fn norm_rope_launch(k: &NormRope, step: &Step) -> Vec<Launch> {
    let (h, w) = (k.heads, k.width);
    let sizes = [k.positions, h, w, k.lanes, k.src_stride, k.col_off];
    fused_launch(&norm_rope_body(k), step, false, sizes, k.eps, k.scale)
}

fn norm_rope_source(k: &NormRope) -> Source {
    let body = norm_rope_body(k);
    let base = k.name();
    let cached = rope_trips(k.width, k.lanes);
    let mut tag = String::new();
    if cached > 0 {
        tag.push_str(&format!("_c{cached}"));
        if (k.width / 2).is_multiple_of(k.lanes) {
            tag.push('x');
        }
    }
    let mut forms = vec![k.x_form.name()];
    if k.weighted {
        forms.push(k.w_form.name());
    }
    forms.push(k.out_form.name());
    let entry = plan_entry(&format!("{base}{tag}_v2"), &forms);
    Source::named(body, entry)
}

fn norm_rope_load(k: &NormRope, _: usize) -> Option<Load> {
    let body = norm_rope_body(k);
    let elems = k.positions * k.heads * k.width;
    let x_bytes = k.x_form.bytes(elems) as f64;
    let cached = rope_trips(k.width, k.lanes) > 0;
    // A cached row is read once, else twice.
    let mut reads = vec![x_bytes; 2 - usize::from(cached)];
    reads.push(4.0 * (k.positions * k.width) as f64);
    if k.weighted {
        reads.push(k.w_form.bytes(k.width) as f64);
    }
    let trips = if cached {
        1.0
    } else {
        (k.width / 2).div_ceil(k.lanes) as f64
    };
    Some(Load {
        threads: k.positions * k.heads * k.lanes,
        group: 256,
        trips,
        trip: body.trip(),
        reads,
        written: k.out_form.bytes(elems) as f64,
        flight: k.x_form.bytes(2) as f64 + 8.0,
        ..Load::default()
    })
}

/// Whether `form` supports four-wide float vector loads and stores.
fn float_wide(form: &dyn Stored) -> bool {
    matches!(
        form.dtype(),
        DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8
    )
}

/// One warp per 128-wide head: vectorized in-place norm and RoPE.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn norm_rope4(
    #[form(x_form)] mut x: BufMut<Dyn>,
    freqs: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    positions: u32,
    heads: u32,
    eps: f32,
    scale: f32,
    #[build] lanes: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] weighted: bool,
) {
    let row = gid() / lanes;
    if row >= positions * heads {
        return;
    }
    let s = row / heads;
    let l = lane();
    let col = l * 4;
    let at = row as u64 * 128;
    let v = x.load4(at + col as u64);
    let mut acc = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    acc = sum32(acc);
    let inv = rsqrt(acc / 128.0f32 + eps);
    let mut y0 = v.x * inv;
    let mut y1 = v.y * inv;
    let mut y2 = v.z * inv;
    let mut y3 = v.w * inv;
    if weighted {
        let g = w.load4(col as u64);
        y0 *= g.x;
        y1 *= g.y;
        y2 *= g.z;
        y3 *= g.w;
    }
    y0 *= scale;
    y1 *= scale;
    y2 *= scale;
    y3 *= scale;
    let p0 = shfl_xor(y0, 16);
    let p1 = shfl_xor(y1, 16);
    let p2 = shfl_xor(y2, 16);
    let p3 = shfl_xor(y3, 16);
    let p4 = (l % 16) * 4;
    let f_at = s as u64 * 128 + (2 * p4) as u64;
    let f01 = freqs.load4(f_at);
    let f23 = freqs.load4(f_at + 4);
    let sgn = if l < 16 { -1.0f32 } else { 1.0f32 };
    let mut o = F32x4::zero();
    o.x = y0 * f01.x + sgn * p0 * f01.y;
    o.y = y1 * f01.z + sgn * p1 * f01.w;
    o.z = y2 * f23.x + sgn * p2 * f23.y;
    o.w = y3 * f23.z + sgn * p3 * f23.w;
    x.store4(at + col as u64, o);
}

/// Vectorized in-place RMS norm and half-split RoPE for `width == 128`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.weighted { "norm_rope4" } else { "rms_rope4" },
    launches = norm_rope4_launch,
    shape = Shape::Line(self.positions * self.heads * LANES),
    work = self.positions * self.heads * 128,
    needs = Needs::lanes(LANES),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = norm_accepts([self.x_form, self.w_form], self.weighted, input, form),
    emits = form.name() == self.x_form.name(),
    source = norm_rope4_source,
    load = norm_rope4_load, load_key = load_key((self.positions, self.heads, self.weighted, self.x_form.name(), self.w_form.name())),
    overwrites,
    unproven,
)]
pub(crate) struct NormRope4 {
    pub positions: usize,
    pub heads: usize,
    pub eps: f32,
    pub scale: f32,
    pub weighted: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
}

fn norm_rope4_body(k: &NormRope4) -> tessera_codegen::ir::Body {
    let mut body = norm_rope4_ir(LANES as u32, k.x_form, k.w_form, k.weighted);
    if !k.weighted {
        body.params.retain(|p| p.name() != "w");
    }
    body
}

fn norm_rope4_launch(k: &NormRope4, step: &Step) -> Vec<Launch> {
    let sizes = [k.positions, k.heads, 128, LANES, k.heads * 128, 0];
    fused_launch(&norm_rope4_body(k), step, true, sizes, k.eps, k.scale)
}

fn norm_rope4_source(k: &NormRope4) -> Source {
    let body = norm_rope4_body(k);
    let base = k.name();
    let mut forms = vec![k.x_form.name()];
    if k.weighted {
        forms.push(k.w_form.name());
    }
    let entry = plan_entry(&format!("{base}_v2"), &forms);
    Source::named(body, entry)
}

fn norm_rope4_load(k: &NormRope4, _: usize) -> Option<Load> {
    let body = norm_rope4_body(k);
    let elems = k.positions * k.heads * 128;
    let x_bytes = k.x_form.bytes(elems) as f64;
    let mut reads = vec![x_bytes, 4.0 * (k.positions * 128) as f64];
    if k.weighted {
        reads.push(k.w_form.bytes(128) as f64);
    }
    Some(Load {
        threads: k.positions * k.heads * LANES,
        group: 256,
        trips: 1.0,
        trip: body.trip(),
        reads,
        written: x_bytes,
        flight: k.x_form.bytes(4) as f64 + 32.0,
        ..Load::default()
    })
}

/// Unshared RMS norm feeding `x`, with optional finite scale.
fn fused_norm_scaled(tree: &Tree, x: T, width: usize) -> Option<(T, Option<T>, f32, f32)> {
    if tree.root(x) {
        return None;
    }
    let (inner, scale) = match tree.node(x).term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => (tree.node(x).args[0], s),
        _ => (x, 1.0),
    };
    let (src, weight, eps) = fused_norm(tree, inner, width)?;
    Some((src, weight, eps, scale))
}

/// Unshared RMS norm feeding `x`, if its row width matches.
pub fn fused_norm(tree: &Tree, x: T, width: usize) -> Option<(T, Option<T>, f32)> {
    if tree.root(x) || !width.is_multiple_of(2) || width == 0 {
        return None;
    }
    let node = tree.node(x);
    if node.shape.last() != Some(&width) {
        return None;
    }
    match node.term {
        Term::Stage(Stage::RmsNorm { eps }) => Some((node.args[0], Some(node.args[1]), eps)),
        Term::Stage(Stage::Rms { eps }) => Some((node.args[0], None, eps)),
        _ => None,
    }
}

/// Whether `src` may be overwritten in place as `out_form`.
pub fn norm_inplace(tree: &Tree, mut base: T, x_form: &dyn Stored, out_form: &dyn Stored) -> bool {
    if x_form.name() != out_form.name() || tree.root(base) {
        return false;
    }
    while !tree.root(base) && matches!(tree.node(base).term, Term::Op(Op::View(View::Reshape(_)))) {
        base = tree.node(base).args[0];
    }
    !tree.root(base) && !matches!(tree.node(base).term, Term::Leaf(_))
}

/// Appends fused norm-rope or slice-rope drafts when patterns match.
fn push_fused(
    tree: &Tree,
    at: T,
    x: T,
    angles: Draft,
    rope: Rope,
    len: usize,
    drafts: &mut Vec<Draft>,
) {
    if let Some((normed, weight, eps, scale)) = fused_norm_scaled(tree, x, rope.width) {
        let w_form = weight.map_or(F32_FORM, |w| plain(tree.node(w).form));
        let out_form = writable(tree.node(at).form);
        let normed_form = plain(tree.node(normed).form);
        let fast4 = !rope.adjacent
            && rope.width == 128
            && tree.lanes == LANES
            && float_wide(normed_form)
            && float_wide(w_form)
            && norm_inplace(tree, normed, normed_form, out_form);
        // Off the fast path, read a row-aligned slice in place.
        let sliced = if fast4 {
            None
        } else {
            fused_slice(tree, normed, rope.positions, rope.heads, rope.width)
        };
        let row = rope.heads * rope.width;
        let (src, src_stride, col_off) = sliced.unwrap_or((normed, row, 0));
        let x_form = plain(tree.node(src).form);
        let mut reads = vec![Read::Node(src), Read::Draft(0)];
        reads.extend(weight.map(Read::Node));
        drafts.push(angles.clone().choice(1));
        if fast4 {
            let kernel = NormRope4 {
                positions: rope.positions,
                heads: rope.heads,
                eps,
                scale,
                weighted: weight.is_some(),
                x_form,
                w_form,
            };
            drafts.push(Draft::new(kernel, reads, len).choice(1));
        } else {
            let kernel = NormRope {
                lanes: tree.lanes,
                positions: rope.positions,
                heads: rope.heads,
                width: rope.width,
                eps,
                scale,
                adjacent: rope.adjacent,
                weighted: weight.is_some(),
                src_stride,
                col_off,
                x_form,
                w_form,
                out_form,
            };
            drafts.push(Draft::new(kernel, reads, len).choice(1));
        }
    }
    if !rope.adjacent
        && let Some((src, src_stride, col_off)) =
            fused_slice(tree, x, rope.positions, rope.heads, rope.width)
    {
        let in_form = plain(tree.node(src).form);
        let out_form = writable(tree.node(at).form);
        let wide = float_wide(in_form)
            && float_wide(out_form)
            && rope.width.is_multiple_of(8)
            && src_stride.is_multiple_of(4)
            && col_off.is_multiple_of(4);
        let kernel = SliceRope {
            positions: rope.positions,
            heads: rope.heads,
            width: rope.width,
            src_stride,
            col_off,
            in_form,
            out_form,
            wide,
        };
        drafts.push(angles.choice(2));
        drafts.push(Draft::new(kernel, [Read::Node(src), Read::Draft(0)], len).choice(2));
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sites::Stage {
        stage,
        x,
        operand: Some((op, op_len)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    let xf = plain(tree.node(x).form);
    let of = writable(tree.node(at).form);
    let form = if xf.name() == of.name() { of } else { F32_FORM };
    let (a_draft, positions, adjacent, threads) = match stage {
        Stage::Rope {
            theta,
            pairs,
            turned,
        } => {
            let threads = RopeTune::at(&tree.knobs, crate::plan_target(tree, op_len))
                .threads()
                .unwrap_or(0);
            let angles = Angles {
                count: op_len,
                width,
                theta,
                turned: turned.map_or(width / 2, |t| t as usize),
                threads,
            };
            (
                Draft::new(angles, [op], op_len * width),
                op_len,
                pairs == Pairs::Adjacent,
                threads,
            )
        }
        Stage::Mrope {
            theta,
            sections,
            interleaved,
            pairs,
        } => {
            let axes = *tree.node(op).shape.last()?;
            let positions = op_len / axes.max(1);
            let threads = RopeTune::at(&tree.knobs, crate::plan_target(tree, positions))
                .threads()
                .unwrap_or(0);
            let angles = MropeAngles {
                count: positions,
                width,
                axes,
                theta,
                s0: sections[0] as usize,
                s1: sections[1] as usize,
                s2: sections[2] as usize,
                interleaved,
            };
            (
                Draft::new(angles, [op], positions * width),
                positions,
                pairs == Pairs::Adjacent,
                threads,
            )
        }
        _ => return None,
    };
    let rope = Rope {
        positions,
        heads: len / (positions * width),
        width,
        adjacent,
        threads,
        form,
    };
    let mut drafts = vec![
        a_draft.clone(),
        Draft::new(rope, [Read::Node(x), Read::Draft(0)], len),
    ];
    push_fused(tree, at, x, a_draft, rope, len, &mut drafts);
    Some(drafts)
}

tessera_lower::rule!("rope", propose);

tessera_lower::kernel_base! {
    kernel "rope";
    abstract {
        // Kernel names: halves, then adjacent pairs.
        names: [&'static str; 2],
        // The text's code for a form.
        code: fn(&dyn Stored, bool) -> Option<usize>,
        // Entries by form code, then by pair layout.
        entries: [[&'static str; 2]; 3],
    }
    concrete {
        group: ROPE_GROUP = 128;
    }
}

/// Launch shapes and loads read the group size.
const fn required(_: &Port) -> &'static [&'static str] {
    &["group"]
}

/// Heads per group, so short runs still fill the device.
fn heads_per_group(positions: usize, heads: usize) -> usize {
    if positions >= 16 {
        heads.max(1)
    } else {
        let target_groups = 16usize.div_ceil(positions.max(1));
        heads.div_ceil(target_groups).max(1)
    }
}

/// In-place rotation in one backend's file, angles per position.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(self.port.names[usize::from(self.adjacent)]),
    sizes = [self.positions, self.heads, self.width, self.turned],
    work = self.positions * self.heads * self.turned.max(1),
    needs = self.port.module.needs(0, self.group()),
    accepts = ported_accepts,
    emits = ported_emits,
    source = self.port.source(self.tune, self.entry()),
    launches = ported_launches,
    load = ported_load,
    load_key = load_key((self.positions, self.heads, self.turned, self.form.name())),
    overwrites,
    unproven,
)]
struct Ported {
    port: &'static Port,
    tune: Tune,
    positions: usize,
    heads: usize,
    width: usize,
    turned: usize,
    theta: f32,
    adjacent: bool,
    form: &'static dyn Stored,
}

impl Ported {
    fn group(&self) -> usize {
        self.tune.group()
    }

    fn entry(&self) -> &'static str {
        let code = (self.port.code)(self.form, false).expect("verified form");
        self.port.entries[code][usize::from(self.adjacent)]
    }
}

fn ported_accepts(k: &Ported, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.form.name(),
        1 => form.dtype() == DType::U32,
        _ => false,
    }
}

fn ported_emits(k: &Ported, form: &dyn Stored) -> bool {
    form.name() == k.form.name()
}

fn ported_load(k: &Ported, _: usize) -> Option<Load> {
    let hpg = heads_per_group(k.positions, k.heads);
    let across = k.heads.div_ceil(hpg);
    let active = k.positions * k.heads * (2 * k.turned);
    let bytes = k.form.bytes(active) as f64;
    let group = k.group();
    Some(Load {
        threads: across * k.positions * group,
        group,
        trips: (hpg * k.turned).div_ceil(group) as f64,
        reads: vec![bytes, (4 * k.positions) as f64],
        written: bytes,
        flight: 128.0,
        ..Load::default()
    })
}

fn ported_launches(k: &Ported, step: &Step) -> Vec<Launch> {
    let hpg = heads_per_group(k.positions, k.heads);
    let shape = Shape::grid((k.heads.div_ceil(hpg), k.positions), k.group());
    let args = vec![
        step.out(),
        step.read(1),
        Arg::count(k.positions),
        Arg::count(k.heads),
        Arg::count(k.width),
        Arg::count(k.turned),
        Arg::count(hpg),
        Arg::value(&k.theta),
    ];
    vec![Launch { args, shape }]
}

/// Drafts `port`'s in-place rotation at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let sites::Stage {
        stage: Stage::Rope {
            theta,
            pairs,
            turned,
        },
        x,
        operand: Some((pos, positions)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    if positions == 0 || width == 0 || !width.is_multiple_of(2) {
        return None;
    }
    let form = writable(tree.node(at).form);
    (port.code)(form, false)?;
    if tree.node(x).form.name() != form.name() {
        return None;
    }
    let heads = len / (positions * width);
    if heads == 0 {
        return None;
    }
    let target = crate::plan_target(tree, positions);
    let kernel = Ported {
        port,
        tune: port.tune(&tree.knobs, &target),
        positions,
        heads,
        width,
        turned: turned.map_or(width / 2, |t| (t as usize).min(width / 2)),
        theta,
        adjacent: pairs == Pairs::Adjacent,
        form,
    };
    Some(Ok(vec![Draft::new(kernel, [x, pos], len)]))
}
