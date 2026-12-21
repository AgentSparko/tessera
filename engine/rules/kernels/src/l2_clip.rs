//! Rows longer than a threshold, shrunk to it. Generated.

use crate::{AHEAD, WIDE, per_row};
use tessera_codegen::ir::Body;
use tessera_codegen::prelude::*;
use tessera_graph::{Order, Stage};
use tessera_lower::form::{F32_FORM, Load as Stored, plain};
use tessera_lower::{
    Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, ToArg, Tree, sites,
    stage_rule,
};

tessera_lower::knob_table! {
    kernel "l2_clip";
    // Narrowest row for lane or vec16 clipping.
    lane_min = 16, knob 4..=128;
}

/// One thread per row. Summing in order keeps batches alike.
#[kernel]
fn l2_clip(x: Buf<F32>, mut out: BufMut<F32>, rows: u32, width: u32, threshold: f32, eps: f32) {
    if gid() >= rows {
        return;
    }
    let at = gid() as u64 * width as u64;
    let mut sum = 0.0f32;
    for i in 0..width {
        sum += x[at + i as u64] * x[at + i as u64];
    }
    // The epsilon is added to the root, not under it.
    let by = clip_by(sum, threshold, eps);
    for i in 0..width {
        out[at + i as u64] = x[at + i as u64] * by;
    }
}

/// One thread clips each row's length to `threshold`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    l2_clip,
    threads = self.rows,
    load = Some(per_row(self.rows, self.width, body.trip(), 0.0)),
    load_key = tessera_lower::load_key((self.rows, self.width)),
)]
struct L2Clip {
    rows: usize,
    width: usize,
    threshold: f32,
    eps: f32,
}

/// The scale that clips a row of squared length `sum`.
#[kernel]
fn clip_by(sum: f32, threshold: f32, eps: f32) -> f32 {
    // A zero row is kept, its root never taken.
    let mut by = 1.0f32;
    if sum > 0.0 {
        by = threshold / (1.0 / rsqrt(sum) + eps);
        if by > 1.0 {
            by = 1.0;
        }
    }
    by
}

/// One thread per 16-wide row via four `float4` loads/stores.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn l2_clip_vec16(
    x: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    period: u32,
    per: u32,
    threshold: f32,
    eps: f32,
    floor: f32,
    alpha: f32,
    #[build] w_form: &'static dyn Stored,
    #[build] scaled: bool,
    #[build] log_scaled: bool,
) {
    let row = gid();
    if row >= rows {
        return;
    }
    let at = row as u64 * 16u64;
    let mut wat = 0u64;
    if scaled {
        wat = (row % period) as u64 * 16u64;
    }
    let mut v0 = x.load4(at);
    let mut v1 = x.load4(at + 4u64);
    let mut v2 = x.load4(at + 8u64);
    let mut v3 = x.load4(at + 12u64);
    if scaled {
        let s0 = w.load4(wat);
        let s1 = w.load4(wat + 4u64);
        let s2 = w.load4(wat + 8u64);
        let s3 = w.load4(wat + 12u64);
        v0 = F32x4::new(v0.x * s0.x, v0.y * s0.y, v0.z * s0.z, v0.w * s0.w);
        v1 = F32x4::new(v1.x * s1.x, v1.y * s1.y, v1.z * s1.z, v1.w * s1.w);
        v2 = F32x4::new(v2.x * s2.x, v2.y * s2.y, v2.z * s2.z, v2.w * s2.w);
        v3 = F32x4::new(v3.x * s3.x, v3.y * s3.y, v3.z * s3.z, v3.w * s3.w);
    }
    let acc = ((v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w))
        + ((v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w))
        + ((v2.x * v2.x + v2.y * v2.y) + (v2.z * v2.z + v2.w * v2.w))
        + ((v3.x * v3.x + v3.y * v3.y) + (v3.z * v3.z + v3.w * v3.w));
    let mut by = clip_by(acc, threshold, eps);
    if log_scaled {
        let count = (positions[(row / per) as u64] + 1) as f32;
        by *= 1.0 + alpha * log(max(1.0, count / floor));
    }
    out.store4(at, F32x4::new(v0.x * by, v0.y * by, v0.z * by, v0.w * by));
    out.store4(
        at + 4u64,
        F32x4::new(v1.x * by, v1.y * by, v1.z * by, v1.w * by),
    );
    out.store4(
        at + 8u64,
        F32x4::new(v2.x * by, v2.y * by, v2.z * by, v2.w * by),
    );
    out.store4(
        at + 12u64,
        F32x4::new(v3.x * by, v3.y * by, v3.z * by, v3.w * by),
    );
}

/// Vectorized 16-wide `L2Clip` with optional scale and `log_scale`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "vec16_l2_clip",
    launches = vec16_launches,
    shape = Shape::Line(self.rows),
    work = self.rows * 16,
    order = Order::PerConfig,
    accepts = clip_accepts(self.scaled, self.w_form, input, form),
    source = vec16_source,
    load = Some(vec16_load(self)),
    load_key = tessera_lower::load_key((
        self.rows, self.period, self.per, self.threshold.to_bits(), self.eps.to_bits(),
        self.floor.to_bits(), self.alpha.to_bits(), self.scaled, self.log_scaled,
        self.w_form.name(),
    )),
    unproven,
)]
struct Vec16L2Clip {
    rows: usize,
    period: usize,
    per: usize,
    threshold: f32,
    eps: f32,
    floor: f32,
    alpha: f32,
    scaled: bool,
    log_scaled: bool,
    w_form: &'static dyn Stored,
}

/// The scale, when fused, is the second input.
fn clip_accepts(scaled: bool, w_form: &dyn Stored, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if scaled => form.name() == w_form.name(),
        _ => !form.narrow(),
    }
}

/// Drops the parameters of an unfused scale or `log_scale`.
fn clip_params(mut body: Body, scaled: bool, log_scaled: bool) -> Body {
    let unused: &[&str] = match (scaled, log_scaled) {
        (true, true) => &[],
        (false, true) => &["w", "period"],
        (true, false) => &["positions", "per", "floor", "alpha"],
        (false, false) => &["w", "period", "positions", "per", "floor", "alpha"],
    };
    body.params.retain(|p| !unused.contains(&p.name()));
    body
}

/// Reads of the fused scale and positions.
fn clip_reads(reads: &mut Vec<f64>, scale: Option<usize>, positions: Option<usize>) {
    reads.extend(scale.map(|bytes| bytes as f64));
    reads.extend(positions.map(|n| (4 * n) as f64));
}

fn vec16_body(k: &Vec16L2Clip) -> Body {
    let body = l2_clip_vec16_ir(k.w_form, k.scaled, k.log_scaled);
    clip_params(body, k.scaled, k.log_scaled)
}

fn clip_source(
    base: &str,
    body: Body,
    scaled: bool,
    log_scaled: bool,
    w_form: &dyn Stored,
) -> Source {
    let mut entry = base.to_string();
    if scaled {
        entry.push_str(&format!("_mul_{}", w_form.name()));
    }
    if log_scaled {
        entry.push_str("_log");
    }
    Source::named(body, entry)
}

fn vec16_source(k: &Vec16L2Clip) -> Source {
    clip_source(
        "plan_vec16_l2_clip",
        vec16_body(k),
        k.scaled,
        k.log_scaled,
        k.w_form,
    )
}

fn vec16_launches(k: &Vec16L2Clip, step: &Step) -> Vec<Launch> {
    let body = vec16_body(k);
    let scalar = |name: &str| match name {
        "rows" => k.rows.arg(),
        "period" => k.period.arg(),
        "per" => k.per.arg(),
        "threshold" => k.threshold.arg(),
        "eps" => k.eps.arg(),
        "floor" => k.floor.arg(),
        "alpha" => k.alpha.arg(),
        other => panic!("vec16_l2_clip has no field `{other}`"),
    };
    vec![Launch::of(&body, step, false, &scalar, Shape::Line(k.rows))]
}

fn vec16_load(k: &Vec16L2Clip) -> Load {
    let body = vec16_body(k);
    let all = 4.0 * (k.rows * 16) as f64;
    let mut reads = vec![all];
    let scale = k.scaled.then(|| k.w_form.bytes(k.period * 16));
    let positions = k.log_scaled.then(|| k.rows.div_ceil(k.per.max(1)));
    clip_reads(&mut reads, scale, positions);
    Load {
        threads: k.rows,
        group: 256,
        trips: 1.0,
        trip: body.trip(),
        reads,
        written: all,
        flight: 64.0,
        ..Load::default()
    }
}

/// SIMD group per row with optional scale and `log_scale`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn l2_clip_lanes<const WIDE: u32, const CACHED: bool>(
    x: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    width: u32,
    period: u32,
    per: u32,
    threshold: f32,
    eps: f32,
    floor: f32,
    alpha: f32,
    #[build] lanes: u32,
    #[build] w_form: &'static dyn Stored,
    #[build] scaled: bool,
    #[build] log_scaled: bool,
    #[build] ahead: u32,
) {
    let row = gid() / lanes;
    if row >= rows {
        return;
    }
    let at = row as u64 * width as u64;
    let col = lane() * WIDE;
    let mut wat = 0u64;
    if scaled {
        wat = (row % period) as u64 * width as u64;
    }
    // A short row stays in registers between passes.
    let mut v = F32x4::new(0.0, 0.0, 0.0, 0.0);
    let mut acc = 0.0f32;
    if CACHED {
        if col < width {
            v = x.load4(at + col as u64);
            if scaled {
                let sc = w.load4(wat + col as u64);
                v = F32x4::new(v.x * sc.x, v.y * sc.y, v.z * sc.z, v.w * sc.w);
            }
        }
        acc = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    } else {
        for i in (col..width).by(lanes * WIDE).unroll(ahead) {
            let mut s = x.load4(at + i as u64);
            if scaled {
                let sc = w.load4(wat + i as u64);
                s = F32x4::new(s.x * sc.x, s.y * sc.y, s.z * sc.z, s.w * sc.w);
            }
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    }
    acc = sum32(acc);
    let mut by = clip_by(acc, threshold, eps);
    if log_scaled {
        let count = (positions[(row / per) as u64] + 1) as f32;
        by *= 1.0 + alpha * log(max(1.0, count / floor));
    }
    if CACHED {
        if col < width {
            out.store4(
                at + col as u64,
                F32x4::new(v.x * by, v.y * by, v.z * by, v.w * by),
            );
        }
    } else {
        for i in (col..width).by(lanes * WIDE).unroll(ahead) {
            let mut s = x.load4(at + i as u64);
            if scaled {
                let sc = w.load4(wat + i as u64);
                s = F32x4::new(s.x * sc.x, s.y * sc.y, s.z * sc.z, s.w * sc.w);
            }
            out.store4(
                at + i as u64,
                F32x4::new(s.x * by, s.y * by, s.z * by, s.w * by),
            );
        }
    }
}

/// Lane `L2Clip` with optional scale multiply and `log_scale`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "lane_l2_clip",
    launches = lane_launches,
    shape = Shape::Line(self.rows * self.lanes),
    work = self.rows * self.width,
    needs = Needs::lanes(self.lanes),
    // Rows sum alike at any count. Other kernels differ.
    order = Order::PerConfig,
    accepts = clip_accepts(self.scaled, self.w_form, input, form),
    source = lane_source,
    load = Some(lane_load(self)),
    load_key = tessera_lower::load_key((
        self.rows, self.width, self.period, self.per, self.threshold.to_bits(), self.eps.to_bits(),
        self.floor.to_bits(), self.alpha.to_bits(), self.scaled, self.log_scaled,
        self.w_form.name(),
    )),
    unproven,
)]
struct LaneL2Clip {
    lanes: usize,
    rows: usize,
    width: usize,
    period: usize,
    per: usize,
    threshold: f32,
    eps: f32,
    floor: f32,
    alpha: f32,
    scaled: bool,
    log_scaled: bool,
    w_form: &'static dyn Stored,
}

impl LaneL2Clip {
    /// Whether one load per lane covers a row.
    fn cached(&self) -> bool {
        self.width <= self.lanes * WIDE as usize
    }
}

fn lane_body(k: &LaneL2Clip) -> Body {
    let lanes = k.lanes as u32;
    let body = match k.cached() {
        true => l2_clip_lanes_ir::<WIDE, true>(lanes, k.w_form, k.scaled, k.log_scaled, AHEAD),
        false => l2_clip_lanes_ir::<WIDE, false>(lanes, k.w_form, k.scaled, k.log_scaled, AHEAD),
    };
    clip_params(body, k.scaled, k.log_scaled)
}

fn lane_source(k: &LaneL2Clip) -> Source {
    clip_source(
        "plan_lane_l2_clip",
        lane_body(k),
        k.scaled,
        k.log_scaled,
        k.w_form,
    )
}

fn lane_launches(k: &LaneL2Clip, step: &Step) -> Vec<Launch> {
    let body = lane_body(k);
    let shape = Shape::Line(k.rows * k.lanes);
    let scalar = |name: &str| match name {
        "rows" => k.rows.arg(),
        "width" => k.width.arg(),
        "period" => k.period.arg(),
        "per" => k.per.arg(),
        "threshold" => k.threshold.arg(),
        "eps" => k.eps.arg(),
        "floor" => k.floor.arg(),
        "alpha" => k.alpha.arg(),
        other => panic!("lane_l2_clip has no field `{other}`"),
    };
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

fn lane_load(k: &LaneL2Clip) -> Load {
    let body = lane_body(k);
    let all = 4.0 * (k.rows * k.width) as f64;
    let mut reads = match k.cached() {
        true => vec![all],
        false => vec![all, all],
    };
    let scale = k.scaled.then(|| k.w_form.bytes(k.period * k.width));
    let positions = k.log_scaled.then(|| k.rows.div_ceil(k.per.max(1)));
    clip_reads(&mut reads, scale, positions);
    Load {
        threads: k.rows * k.lanes,
        group: 256,
        trips: k.width.div_ceil(k.lanes * WIDE as usize) as f64,
        trip: body.trip(),
        reads,
        written: all,
        flight: (4 * WIDE * AHEAD) as f64,
        ..Load::default()
    }
}

/// The clip `site` names, one thread per row.
fn clip(site: &sites::Stage) -> Option<L2Clip> {
    let Stage::L2Clip { threshold, eps } = site.stage else {
        return None;
    };
    Some(L2Clip {
        rows: site.len.checked_div(site.width)?,
        width: site.width,
        threshold,
        eps,
    })
}

stage_rule!("l2_clip", clip);

/// Peels unshared broadcast `Mul(raw, w)` feeding `l2_clip`.
fn peel_scale_mul(tree: &Tree, x: T, len: usize, width: usize) -> Option<(T, T, usize)> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let x_shape = &tree.node(x).shape;
    for (raw, w) in [(a, b), (b, a)] {
        if tree.elements(raw) != len || tree.node(raw).form.name() != "f32" {
            continue;
        }
        let w_node = tree.node(w);
        let w_len = tree.elements(w);
        if w_len >= width
            && (w_len < len || (w_len == len && w_node.shape.len() < x_shape.len()))
            && w_len.is_multiple_of(width)
            && x_shape.ends_with(&w_node.shape)
        {
            let period = w_len / width;
            if (len / width).is_multiple_of(period) {
                return Some((raw, w, period));
            }
        }
    }
    None
}

/// Builds plain and scale-fused `L2Clip` drafts.
#[allow(clippy::too_many_arguments)]
fn build_clip_drafts(
    tree: &Tree,
    x: T,
    len: usize,
    rows: usize,
    width: usize,
    threshold: f32,
    eps: f32,
    log: Option<(T, usize, f32, f32)>,
) -> Option<Vec<Draft>> {
    let target = crate::plan_target(tree, rows);
    let min = Tune::at(&tree.knobs, target).lane_min();
    if width < min || !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let (log_scaled, pos, per, floor, alpha) = match log {
        Some((p, per, floor, alpha)) => (true, Some(p), per, floor, alpha),
        None => (false, None, 1, 1.0, 0.0),
    };
    let make_reads = |raw: T, w: Option<T>| {
        let mut r = vec![raw];
        if let Some(wt) = w {
            r.push(wt);
        }
        if let Some(pt) = pos {
            r.push(pt);
        }
        r
    };
    let scaled_opt = peel_scale_mul(tree, x, len, width);
    let mut drafts = Vec::new();
    for (choice, item) in [(0, None), (1, scaled_opt)] {
        if choice == 1 && item.is_none() {
            continue;
        }
        let (raw, w_opt, period, scaled, w_form) = match item {
            Some((raw, w, period)) => (raw, Some(w), period, true, plain(tree.node(w).form)),
            None => (x, None, 1, false, F32_FORM),
        };
        let reads = make_reads(raw, w_opt);
        let draft = if width == 16 {
            Draft::new(
                Vec16L2Clip {
                    rows,
                    period,
                    per,
                    threshold,
                    eps,
                    floor,
                    alpha,
                    scaled,
                    log_scaled,
                    w_form,
                },
                reads,
                len,
            )
        } else {
            Draft::new(
                LaneL2Clip {
                    lanes: tree.lanes,
                    rows,
                    width,
                    period,
                    per,
                    threshold,
                    eps,
                    floor,
                    alpha,
                    scaled,
                    log_scaled,
                    w_form,
                },
                reads,
                len,
            )
        };
        drafts.push(draft.choice(choice));
    }
    Some(drafts)
}

mod lanes {
    use super::*;

    fn propose_log_fused(tree: &Tree, at: T, site: &sites::Stage) -> Option<Vec<Draft>> {
        let (Stage::LogScale { floor, alpha }, Some((positions, pos_len))) =
            (&site.stage, site.operand)
        else {
            return None;
        };
        if tree.root(site.x) {
            return None;
        }
        let inner = tree.node(site.x);
        let Term::Stage(Stage::L2Clip { threshold, eps }) = inner.term else {
            return None;
        };
        if inner.form.name() != "f32" || inner.shape != tree.node(at).shape {
            return None;
        }
        let rows = site.len.checked_div(site.width)?;
        let per = rows / pos_len.max(1);
        if per == 0 {
            return None;
        }
        build_clip_drafts(
            tree,
            inner.args[0],
            site.len,
            rows,
            site.width,
            threshold,
            eps,
            Some((positions, per, *floor, *alpha)),
        )
    }

    fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let site: sites::Stage = tree.site(at)?;
        if let Some(drafts) = propose_log_fused(tree, at, &site) {
            return Some(drafts);
        }
        let L2Clip {
            rows,
            width,
            threshold,
            eps,
        } = clip(&site)?;
        build_clip_drafts(tree, site.x, site.len, rows, width, threshold, eps, None)
    }

    tessera_lower::rule!("lane_l2_clip", propose);
}
