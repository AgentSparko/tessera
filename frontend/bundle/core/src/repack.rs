//! Generic Pins-driven load-time weight repacking for streamed bundles.

mod source;

use crate::names::Rule;
use crate::{Bundle, Failure, Stream, apply_overlays, numbered};
use source::Source;
use tessera_checkpoint::Offer;
use tessera_engine::form::{Load, named};
use tessera_engine::mxfp8::to_planar;
use tessera_engine::{
    DimExpr, EpPart, Graph, MoeShard, Outer, Parts, PathSeg, Pins, Placement, Reads, Weight,
    shard_mode,
};

/// Target form and 2D matrix alignment for load-time repacking.
#[derive(Clone, Copy)]
pub struct Repack {
    pub form: &'static dyn Load,
    /// Required `[rows, cols]` divisibility for 2D weights.
    pub align: [usize; 2],
    /// Minimum column count for 2D weights.
    pub min_cols: usize,
    /// Whether 3D expert sets may take this policy (MXFP8 only).
    pub sets: bool,
}

impl Repack {
    fn named(name: &str, align: [usize; 2], min_cols: usize) -> Option<Self> {
        Some(Self {
            form: named(name)?,
            align,
            min_cols,
            sets: false,
        })
    }

    /// Repack into MXFP8 with `fast_mm` tile alignment.
    pub fn mxfp8() -> Option<Self> {
        Self::named("mxfp8", [16, 256], 0)
    }

    /// Repack body weights into MX `form` with 32-wide blocks.
    pub fn body(form: &str) -> Option<Self> {
        Self::named(form, [16, 32], 256)
    }

    /// Repack 2D weights into `ec_mxfp8` or planar `mxfp8p`.
    pub fn chunked(form: &str) -> Option<Self> {
        let k = if form == "mxfp8p" { 256 } else { 512 };
        Self::named(form, [16, k], k)
    }

    /// Repack into INT4_G32 with `fast_mm` and `fast_gemv` alignment.
    pub fn int4_g32() -> Option<Self> {
        Self::named("int4_g32", [16, 256], 0)
    }

    /// Repack into Q4_0 with its native 32-element block alignment.
    pub fn q4_0() -> Option<Self> {
        Self::named("q4_0", [1, named("q4_0")?.align().max(1)], 0)
    }

    /// First candidate policy whose alignment fits `dims`.
    pub fn first_fit(candidates: &[Option<Self>], dims: [usize; 2]) -> Option<Self> {
        candidates.iter().flatten().copied().find(|t| t.fits(dims))
    }

    /// This policy, also for 3D expert sets.
    pub fn with_sets(self) -> Self {
        Self { sets: true, ..self }
    }

    /// Whether a 2D `[rows, cols]` matrix satisfies this policy.
    pub(crate) fn fits(self, [rows, cols]: [usize; 2]) -> bool {
        can_repack_into(self.form)
            && cols >= self.min_cols
            && rows.is_multiple_of(self.align[0].max(1))
            && cols.is_multiple_of(self.align[1].max(1))
    }
}

fn can_repack_into(form: &dyn Load) -> bool {
    form.packs() || matches!(form.name(), "ec_mxfp8" | "mxfp4p")
}

/// Fixed 2D or 3D expert matrix shape.
pub(crate) type MatrixDims = (Option<usize>, [usize; 2]);

fn fixed_shape(graph: &Graph, shape: &[DimExpr]) -> Option<MatrixDims> {
    let val = |d: &DimExpr| d.value(&graph.dims, &|_| None).map(|n| n as usize);
    match shape {
        [r, c] => Some((None, [val(r)?, val(c)?])),
        [e, r, c] => Some((Some(val(e)?), [val(r)?, val(c)?])),
        _ => None,
    }
}

/// Whether weights stored in `name` may be repacked into `target`.
fn is_repackable_into(name: &str, target: &str) -> bool {
    if target == "mxfp4p" {
        return name == "mxfp4";
    }
    matches!(name, "bf16" | "f32" | "f16" | "fp8_g128")
        || (name == "mxfp8" && matches!(target, "ec_mxfp8" | "mxfp8p"))
        || (name == "mxint8" && target == "mxint8_soa")
}

/// Resolves checkpoint pins, upgrading selected float weights.
pub fn pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    pick: impl Fn(&[PathSeg], [usize; 2]) -> Option<Repack>,
) -> Result<Pins, Failure> {
    let slices = offer.slices();
    let claims = crate::names::resolve_offer(graph, offer, &slices, rules)?;
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(claims.len());
    for (c, w) in claims.iter().zip(&graph.weights) {
        let slice = slices.iter().find(|s| s.name == c.name).expect("resolved");
        let name = slice.stored.name();
        let upgrade = (c.parts.is_empty() && c.rows.is_none())
            .then(|| fixed_shape(graph, &w.ty.shape.0))
            .flatten()
            .and_then(|(e, d)| {
                pick(&w.path, d)
                    .filter(|t| is_repackable_into(name, t.form.name()) && name != t.form.name())
                    .filter(|t| t.fits(d) && (e.is_none() || (t.sets && t.form.name() == "mxfp8")))
            });
        match upgrade {
            Some(t) => forms.push(t.form),
            None => forms.push(crate::form(slice.stored, !c.parts.is_empty())?),
        }
    }
    let pins = crate::names::pins(graph, &forms, layers);
    Ok(crate::names::attach_mixed(pins, graph, offer, &claims))
}

/// Streamed weights from any `Offer`, repacking weights to match `pins`.
pub struct Streamed {
    base: crate::arch::Streamed,
    pins: Pins,
}

impl Streamed {
    pub fn new(graph: Graph, offer: Box<dyn Offer>, rules: Vec<Rule>, pins: Pins) -> Self {
        Self {
            base: crate::arch::Streamed {
                graph,
                offer,
                rules,
            },
            pins,
        }
    }
}

impl Stream for Streamed {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        stream(
            &self.base.graph,
            &*self.base.offer,
            &self.base.rules,
            &self.pins,
            shares,
            take,
        )
    }

    fn offer(&self) -> Option<&dyn Offer> {
        self.base.offer()
    }

    fn decoded_float(&self) -> Vec<bool> {
        self.base.decoded_float()
    }
}

fn repack_at(
    graph: &Graph,
    pins: &Pins,
    at: usize,
    w: Weight,
    share: Option<tessera_engine::WeightShare>,
) -> Result<Weight, Failure> {
    let weight = &graph.weights[at];
    let dims = fixed_shape(graph, &weight.ty.shape.0);
    repack_weight(w, dims, share, pins.form(&weight.path))
}

/// Streams weights from `offer`, repacking any weight whose pin differs.
pub fn stream(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[Rule],
    pins: &Pins,
    shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    numbered(graph, offer, &[rules], shares, &mut |at, w| {
        take(at, repack_at(graph, pins, at as usize, w, shares(at))?)
    })
}

/// Wraps any weight stream, repacking weights to match `pins`.
struct RepackStream {
    inner: Box<dyn Stream>,
    graph: Graph,
    pins: Pins,
}

impl Stream for RepackStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        self.inner.stream(shares, &mut |at, w| {
            take(
                at,
                repack_at(&self.graph, &self.pins, at as usize, w, shares(at))?,
            )
        })
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }

    fn offer(&self) -> Option<&dyn Offer> {
        self.inner.offer()
    }

    fn decoded_float(&self) -> Vec<bool> {
        self.inner.decoded_float()
    }
}

fn is_router(path: &[PathSeg]) -> bool {
    matches!(path.last(), Some(PathSeg::Field(f)) if f == "router")
}

fn is_overlay(path: &[PathSeg]) -> bool {
    path.iter()
        .any(|s| matches!(s, PathSeg::Field(f) if f == "overlay"))
}

pub fn is_head(path: &[PathSeg]) -> bool {
    matches!(path, [PathSeg::Field(f)] if f == "head")
}

fn weight_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "mxfp8" | "mxint8" | "q8_0" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2" => {
            Repack::body(form).ok_or(format!("{form} form unavailable").into())
        }
        "mxint8_soa" => Repack::named("mxint8_soa", [16, 64], 64)
            .ok_or("mxint8_soa form unavailable".into()),
        "ec_mxfp8" | "mxfp8p" => {
            Repack::chunked(form).ok_or(format!("{form} weight form unavailable").into())
        }
        "int4_g32" => Repack::int4_g32().ok_or("int4_g32 weight form unavailable".into()),
        "mxfp4p" => {
            Repack::named("mxfp4p", [96, 512], 512).ok_or("mxfp4p weight form unavailable".into())
        }
        other => Err(format!(
            "unsupported --weight-dtype `{other}` (use mxfp8, mxfp8p, mxint8, mxint8_soa, q8_0, ec_mxfp8, int4_g32, mxfp4p, rocmfp4, rocmfp4_fast, or rocmfp2)"
        )
        .into()),
    }
}

fn router_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "mxfp8" | "mxint8" => Repack::named(form, [1, 32], 32),
        "mxint8_soa" => Repack::named("mxint8_soa", [1, 64], 64),
        other => named(other)
            .filter(|f| f.packs())
            .and_then(|f| Repack::named(other, [1, f.align().max(1)], 0)),
    }
    .ok_or_else(|| format!("unsupported router dtype `{form}`").into())
}

/// Head repack policy for a named weight form.
pub fn head_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "int4_g32" => Repack::int4_g32().ok_or("int4_g32 weight form unavailable".into()),
        "mxfp8" => Repack::body("mxfp8").ok_or("mxfp8 weight form unavailable".into()),
        "ec_mxfp8" | "mxfp8p" => {
            Repack::chunked(form).ok_or(format!("{form} weight form unavailable").into())
        }
        other => named(other)
            .filter(|f| f.packs() && f.name() != "int4")
            .and_then(|f| Repack::named(other, [1, f.align().max(1)], 0))
            .ok_or_else(|| format!("unsupported head dtype `{other}`").into()),
    }
}

/// Checks one sharded axis of `dims` against `target`.
fn axis_fits(
    target: Repack,
    dims: MatrixDims,
    (axis, groups): (usize, u32),
    parts: &Parts,
) -> bool {
    let (outer, [r, c]) = dims;
    let shape: &[usize] = match outer {
        Some(e) => &[e, r, c],
        None => &[r, c],
    };
    let Some(&whole) = shape.get(axis) else {
        return false;
    };
    let Some(counts) = parts.split_counts(whole, groups) else {
        return false;
    };
    let align = match axis.checked_sub(usize::from(outer.is_some())) {
        Some(0) => target.align[0].max(1),
        Some(1) => target.align[1].max(1),
        None => 1,
        _ => return false,
    };
    let cap = if target.form.name() == "mxfp4p" && target.align[1] == 64 && axis == 2 {
        576
    } else {
        usize::MAX
    };
    counts
        .into_iter()
        .all(|n| n > 0 && n <= cap && n.is_multiple_of(align) && target.form.shares(shape, axis, n))
}

const REPACK_3D: &[&str] = &["mxfp8", "mxfp4p", "rocmfp4", "rocmfp4_fast", "rocmfp2"];

/// Whether EP outer slices fit `target` alignment and shares.
fn ep_ok(
    target: Repack,
    parts: &Parts,
    tp: u32,
    extra: Option<u32>,
    (n0, align, shape): (usize, usize, &[usize]),
) -> bool {
    let ok = |x: usize| x.is_multiple_of(align) && target.form.shares(shape, 0, x);
    match extra {
        None => parts.outer_counts(n0, tp).is_some_and(|cs| cs.into_iter().all(|n| n > 0 && ok(n))),
        Some(ex) => (0..parts.ranks()).all(|rk| {
            let got = if tp > 0 {
                parts.group_overlap(n0, tp, ex, rk)
            } else {
                parts.overlap_part(n0, ex, rk)
            };
            got.is_some_and(|(f, n)| n > 0 && ok(f) && ok(n))
        }),
    }
}

/// Whether `target` fits `dims` under its sharded `placement`.
fn fits_placement(target: Repack, dims: MatrixDims, placement: Placement, parts: &Parts) -> bool {
    let (outer, [r, c]) = dims;
    if (outer.is_some() && !REPACK_3D.contains(&target.form.name())) || !target.fits([r, c]) {
        return false;
    }
    let dn = target.form.name() == "mxfp4p" && target.align[1] == 64;
    if parts.ranks() <= 1 {
        return !dn || c <= 576;
    }
    if dn && c > 576 && !matches!(placement, Placement::Split { axis: 2, .. }) {
        return false;
    }
    match placement {
        Placement::Replicated => true,
        Placement::Split { axis, groups } => {
            axis_fits(target, dims, (axis as usize, groups), parts)
        }
        Placement::Group {
            axis,
            tp,
            outer: outer_mode,
            groups,
        } => {
            if parts.group(tp, 0).is_none()
                || !axis_fits(target, dims, (axis as usize, groups), &Parts::even(tp as usize))
            {
                return false;
            }
            match outer_mode {
                Outer::Split => outer.is_some_and(|e| ep_ok(target, parts, tp, None, (e, 1, &[e, r, c]))),
                Outer::Overlap { extra } => {
                    outer.is_some_and(|e| ep_ok(target, parts, tp, Some(extra), (e, 1, &[e, r, c])))
                }
                _ => true,
            }
        }
        Placement::GroupEp { .. } | Placement::Overlap { .. } => {
            let (tp, extra) = match placement {
                Placement::GroupEp { tp, kind: EpPart::Split } => (tp, None),
                Placement::GroupEp { tp, kind: EpPart::Overlap { extra } } => (tp, Some(extra)),
                Placement::Overlap { extra } => (0, Some(extra)),
                _ => return false,
            };
            let (n0, align, shape): (usize, usize, &[usize]) = match outer {
                Some(e) => (e, 1, &[e, r, c]),
                None => (r, target.align[0].max(1), &[r, c]),
            };
            ep_ok(target, parts, tp, extra, (n0, align, shape))
        }
        _ => false,
    }
}

type Upgrade = (Repack, Option<Repack>, MatrixDims, &'static dyn Load);

fn is_ragged(placement: Placement) -> bool {
    matches!(
        placement,
        Placement::Split { groups, .. } | Placement::Group { groups, .. } if groups > 0
    )
}

fn degraded_split(before: Placement, after: Placement) -> bool {
    match (before, after) {
        (Placement::Replicated, _) => false,
        (_, Placement::Replicated) => true,
        (
            Placement::Split {
                axis: a0,
                groups: g0,
            },
            Placement::Split {
                axis: a1,
                groups: g1,
            },
        ) => a0 != a1 || (g0 == 0 && g1 > 0),
        (
            Placement::Group {
                axis: a0,
                tp: t0,
                outer: o0,
                groups: g0,
            },
            Placement::Group {
                axis: a1,
                tp: t1,
                outer: o1,
                groups: g1,
            },
        ) => a0 != a1 || t0 != t1 || o0 != o1 || (g0 == 0 && g1 > 0),
        (
            Placement::Group { .. } | Placement::Overlap { .. } | Placement::GroupEp { .. },
            Placement::Split { .. },
        ) => true,
        (Placement::GroupEp { tp: t0, kind: k0 }, Placement::GroupEp { tp: t1, kind: k1 }) => {
            t0 != t1 || k0 != k1
        }
        _ => false,
    }
}

/// Reverts upgrades that degrade sharding or violate final alignment.
fn settle_upgrades(
    graph: &Graph,
    base: &Graph,
    (pins, layers): (&Pins, u64),
    (parts, moe): (&Parts, MoeShard),
    (forms, upgrades): (&mut [&'static dyn Load], &mut [Option<Upgrade>]),
) {
    let needs_check = upgrades
        .iter()
        .enumerate()
        .any(|(i, u)| u.is_some() && is_ragged(base.weights[i].ty.placement));
    if !needs_check {
        return;
    }
    let revert_all = |forms: &mut [&'static dyn Load], upgrades: &mut [Option<Upgrade>]| {
        for (i, slot) in upgrades.iter_mut().enumerate() {
            if let Some((_, _, _, src)) = slot.take() {
                forms[i] = src;
            }
        }
    };
    let step_down = |forms: &mut [&'static dyn Load], i: usize, slot: &mut Option<Upgrade>| {
        let Some((_, fallback, dims, src)) = *slot else {
            return;
        };
        if let Some(fb) = fallback {
            forms[i] = fb.form;
            *slot = Some((fb, None, dims, src));
        } else {
            forms[i] = src;
            *slot = None;
        }
    };
    loop {
        let rebuilt = crate::names::pins(graph, forms, layers);
        let mut cand = pins.clone();
        cand.weights = rebuilt.weights;
        cand.named = rebuilt.named;
        let Ok(after) = shard_mode(graph, parts, &cand.shares(graph), moe) else {
            revert_all(forms, upgrades);
            return;
        };
        let any_degraded = base
            .weights
            .iter()
            .zip(&after.graph.weights)
            .any(|(b, a)| degraded_split(b.ty.placement, a.ty.placement));
        let bad = |i: usize, target: Repack, dims: MatrixDims| {
            let before_p = base.weights[i].ty.placement;
            let after_p = after.graph.weights[i].ty.placement;
            degraded_split(before_p, after_p) || !fits_placement(target, dims, after_p, parts)
        };
        let bad_ragged = upgrades.iter().enumerate().any(|(i, u)| {
            u.is_some_and(|(t, _, d, _)| is_ragged(base.weights[i].ty.placement) && bad(i, t, d))
        });
        let mut reverted = false;
        for (i, slot) in upgrades.iter_mut().enumerate() {
            let Some((target, _, dims, _)) = *slot else {
                continue;
            };
            if bad(i, target, dims) && (!bad_ragged || is_ragged(base.weights[i].ty.placement)) {
                step_down(forms, i, slot);
                reverted = true;
            }
        }
        if !reverted {
            if !any_degraded {
                return;
            }
            for (i, slot) in upgrades.iter_mut().enumerate() {
                if slot.is_some()
                    && after.graph.weights[i].ty.placement != base.weights[i].ty.placement
                {
                    step_down(forms, i, slot);
                    reverted = true;
                }
            }
            if !reverted {
                revert_all(forms, upgrades);
                return;
            }
        }
    }
}

/// Repacks matching float 2D weights using `pick`.
fn repack_matching(
    graph: &Graph,
    weights: crate::Weights,
    pins: Option<Pins>,
    parts: &Parts,
    moe: MoeShard,
    pick: impl Fn(usize, &[PathSeg]) -> [Option<Repack>; 2],
) -> Result<(crate::Weights, Pins), Failure> {
    let single = Parts::even(1);
    let parts = if parts.ranks() == 0 { &single } else { parts };
    let mut pins = pins.unwrap_or_else(|| Pins::all(tessera_engine::form::BF16_FORM));
    let base = (parts.ranks() > 1)
        .then(|| shard_mode(graph, parts, &pins.shares(graph), moe).ok())
        .flatten();
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(graph.weights.len());
    let mut upgrades: Vec<Option<Upgrade>> = vec![None; graph.weights.len()];
    let mut layers = 0u64;
    for (idx, w) in graph.weights.iter().enumerate() {
        for seg in &w.path {
            if let PathSeg::Index(i) = *seg {
                layers = layers.max(u64::from(i) + 1);
            }
        }
        let src = pins.form(&w.path);
        let placement = base.as_ref().map(|s| s.graph.weights[idx].ty.placement);
        let dims = fixed_shape(graph, &w.ty.shape.0);
        let picked = dims.and_then(|dims| {
            let cands = pick(idx, &w.path);
            let eligible = |t: Repack| {
                if !is_repackable_into(src.name(), t.form.name()) || src.name() == t.form.name() {
                    return false;
                }
                match (parts.ranks() > 1, placement) {
                    (false, _) => fits_placement(t, dims, Placement::Replicated, parts),
                    // Defer ragged splits so sharder can pick aligned groups.
                    (true, Some(p)) if is_ragged(p) => {
                        (dims.0.is_none() || REPACK_3D.contains(&t.form.name())) && t.fits(dims.1)
                    }
                    (true, Some(p)) => fits_placement(t, dims, p, parts),
                    (true, None) => false,
                }
            };
            if let Some(first) = cands[0].filter(|&t| eligible(t)) {
                let fb = cands[1].filter(|&t| eligible(t));
                Some((first, fb, dims))
            } else {
                cands[1].filter(|&t| eligible(t)).map(|t| (t, None, dims))
            }
        });
        match picked {
            Some((target, fb, dims)) => {
                forms.push(target.form);
                upgrades[idx] = Some((target, fb, dims, src));
            }
            None => forms.push(src),
        }
    }
    if let Some(base) = base.as_ref() {
        settle_upgrades(
            graph,
            &base.graph,
            (&pins, layers),
            (parts, moe),
            (&mut forms, &mut upgrades),
        );
    }
    let rebuilt = crate::names::pins(graph, &forms, layers);
    pins.weights = rebuilt.weights;
    pins.named = rebuilt.named;
    if !pins.input_scales.is_empty() {
        for (idx, upgrade) in upgrades.iter().enumerate() {
            if upgrade.is_some() {
                let path = PathSeg::dotted(&graph.weights[idx].path);
                if pins.input_scales.contains_key(&path) {
                    std::sync::Arc::make_mut(&mut pins.input_scales).remove(&path);
                }
            }
        }
    }
    let weights = match weights {
        crate::Weights::Streamed(inner) => crate::Weights::Streamed(Box::new(RepackStream {
            inner,
            graph: graph.clone(),
            pins: pins.clone(),
        })),
        crate::Weights::Held(all) => {
            let out = all
                .into_iter()
                .enumerate()
                .map(|(at, w)| repack_at(graph, &pins, at, w, None))
                .collect::<Result<Vec<_>, _>>()?;
            crate::Weights::Held(out)
        }
    };
    Ok((weights, pins))
}

/// Splits single or comma-separated `--weight-dtype` forms into `(dense, planar4)`.
fn parse_weight_repacks(spec: &str) -> Result<(Option<Repack>, Option<Repack>), Failure> {
    let (mut dense, mut planar4) = (None, None);
    for raw in spec.split(',') {
        let r = weight_repack(raw.trim())?;
        let slot = if r.form.name() == "mxfp4p" {
            &mut planar4
        } else {
            &mut dense
        };
        if slot.replace(r).is_some() {
            return Err(format!("duplicate --weight-dtype category `{spec}`").into());
        }
    }
    Ok((dense, planar4))
}

/// Repacks float matmul weights for any graph and weight stream.
fn repack_graph(
    graph: &Graph,
    weights: crate::Weights,
    pins: Option<Pins>,
    (weight, head, router): (Option<&str>, Option<&str>, Option<&str>),
    parts: &Parts,
    moe: MoeShard,
) -> Result<(crate::Weights, Pins), Failure> {
    let keep_head = head == Some("native");
    let (dense, planar4) = weight
        .map(parse_weight_repacks)
        .transpose()?
        .unwrap_or_default();
    let fallback = match dense.map(|w| w.form.name()) {
        Some("ec_mxfp8" | "mxfp8p") => Repack::body("mxfp8"),
        Some("mxint8_soa") => Repack::body("mxint8"),
        _ => None,
    };
    let head = match head {
        None | Some("native") => None,
        Some(form) => Some(head_repack(form)?),
    };
    let head_fallback = head
        .filter(|h| h.form.name() == "mxfp8p")
        .and_then(|_| Repack::mxfp8());
    let router = router.map(router_repack).transpose()?;
    let want_p8 = dense.is_some_and(|w| w.form.name() == "mxfp8p");
    let matmuls = dense.map(|_| graph.matmul_weights());
    let direct = want_p8.then(|| {
        (
            graph.direct_matmul_weights(),
            graph.stacked_matmul_weights(),
        )
    });
    let mut quant = weights
        .stream_ref()
        .map(Stream::decoded_float)
        .unwrap_or_default();
    if let Some(p) = pins.as_ref().filter(|_| want_p8) {
        quant.resize(graph.weights.len(), false);
        for (q, w) in quant.iter_mut().zip(&graph.weights) {
            *q |= p.form(&w.path).name() == "mxfp8";
        }
    }
    let only_quant = quant.iter().any(|&q| q);
    let tp_dn = parts.ranks() <= 1 || matches!(moe, MoeShard::Tp);
    let p4_dn = tp_dn
        .then(|| Repack::named("mxfp4p", [256, 64], 64))
        .flatten();
    let pick_w = |idx: usize, path: &[PathSeg]| -> [Option<Repack>; 2] {
        if let Some(p4) = planar4
            && let Some((Some(_), _)) = fixed_shape(graph, &graph.weights[idx].ty.shape.0)
        {
            return match path.last() {
                Some(PathSeg::Field(f)) if f == "gate" || f == "up" => [Some(p4), None],
                Some(PathSeg::Field(f)) if f == "down" => [p4_dn, None],
                _ => [None, None],
            };
        }
        if !matmuls.as_ref().is_some_and(|m| m[idx])
            || (only_quant && !quant.get(idx).copied().unwrap_or(false))
        {
            [None, None]
        } else if direct.as_ref().is_some_and(|(d, s)| !d[idx] && !s[idx]) {
            [fallback, None]
        } else {
            [dense, fallback]
        }
    };
    repack_matching(graph, weights, pins, parts, moe, |idx, path| {
        if is_head(path) && keep_head {
            return [None, None];
        }
        if is_head(path) && head.is_some() {
            return [head, head_fallback];
        }
        if is_router(path) {
            return [router, None];
        }
        if is_head(path) || !is_overlay(path) {
            pick_w(idx, path)
        } else {
            [None, None]
        }
    })
}

/// Repacks float weights, keeping native floats in quantized checkpoints.
pub(crate) fn repack_weights(
    bundle: crate::Bundle,
    weight: Option<&str>,
    head: Option<&str>,
    parts: &Parts,
    moe: MoeShard,
) -> Result<crate::Bundle, Failure> {
    repack_bundle(bundle, (weight, head, None), parts, moe)
}

/// Repacks bundle weights with optional `router` quant opt-in.
pub(crate) fn repack_bundle(
    mut bundle: crate::Bundle,
    forms: (Option<&str>, Option<&str>, Option<&str>),
    parts: &Parts,
    moe: MoeShard,
) -> Result<crate::Bundle, Failure> {
    if forms.0.is_none() && (forms.1.is_none() || forms.1 == Some("native")) && forms.2.is_none() {
        return Ok(bundle);
    }
    let (w, p) = repack_graph(&bundle.graph, bundle.weights, bundle.pins, forms, parts, moe)?;
    (bundle.weights, bundle.pins) = (w, Some(p));
    Ok(bundle)
}

/// Repacks float matmul weights of a hidden-state graph into `weight`.
pub fn repack_hidden(
    mut hidden: crate::Hidden,
    weight: Option<&str>,
) -> Result<crate::Hidden, Failure> {
    let Some(form) = weight else {
        return Ok(hidden);
    };
    let (weights, pins) = repack_graph(
        &hidden.graph,
        hidden.weights,
        Some(hidden.pins),
        (Some(form), None, None),
        &Parts::even(1),
        MoeShard::Ep,
    )?;
    hidden.weights = weights;
    hidden.pins = pins;
    Ok(hidden)
}

/// Repacks an untied float `head` projection of `bundle` into `form`.
pub fn repack_head(
    bundle: crate::Bundle,
    form: &str,
    ranks: usize,
) -> Result<crate::Bundle, Failure> {
    repack_weights(
        bundle,
        None,
        Some(form),
        &Parts::even(ranks.max(1)),
        MoeShard::Ep,
    )
}

/// Repacks a 2D or 3D weight slice across CPU threads.
pub(crate) fn repack_weight(
    w: Weight,
    dims: Option<MatrixDims>,
    share: Option<tessera_engine::WeightShare>,
    target: &'static dyn Load,
) -> Result<Weight, Failure> {
    let same = match &w {
        Weight::Floats(_) => target.name() == "f32",
        Weight::Packed(src, _) | Weight::Filed(src, _) => src.name() == target.name(),
    };
    if !can_repack_into(target) || same || target.name() == "mxfp4p" {
        return Ok(w);
    }
    let held = match w.held(Reads::default())? {
        Some(loaded) => loaded,
        None => w,
    };
    let Some((outer, [rows, cols])) = dims else {
        return Ok(held);
    };
    let (oe, oc) = share
        .and_then(|s| s.outer)
        .unwrap_or((0, outer.unwrap_or(1)));
    let (e0, e_cnt, r0, r_cnt, c0, c_cnt) = match share
        .filter(|s| outer.is_some() || s.outer.is_none())
    {
        Some(s) if outer.is_some() && s.outer.is_none() && s.axis == 0 => {
            (s.first, s.count, 0, rows, 0, cols)
        }
        Some(s) if s.axis + u32::from(outer.is_none()) == 1 => (oe, oc, s.first, s.count, 0, cols),
        Some(s) if s.axis + u32::from(outer.is_none()) == 2 => (oe, oc, 0, rows, s.first, s.count),
        _ => (0, outer.unwrap_or(1), 0, rows, 0, cols),
    };
    let (src, len_elems) = match &held {
        Weight::Packed(f, b) if f.name() == "bf16" => (Source::Bf16(b), b.len() / 2),
        Weight::Packed(f, b) if f.name() == "f16" => (Source::F16(b), b.len() / 2),
        Weight::Packed(f, b) if f.name() == "fp8_g128" => (Source::Fp8G128(b), f.elements(b.len())),
        Weight::Packed(f, b) => (Source::Form(*f, b), f.elements(b.len())),
        Weight::Floats(t) => {
            let v = t.floats().map_err(|e| e.to_string())?;
            (Source::Floats(v), v.len())
        }
        Weight::Filed(..) => unreachable!("filed weights materialized above"),
    };
    // Pre-sliced shares already hold only `[e_cnt, r_cnt, c_cnt]`.
    let packed = if share.is_some() && len_elems == e_cnt * r_cnt * c_cnt {
        repack_2d(src, c_cnt, [0, e_cnt * r_cnt, 0, c_cnt], target)
    } else if e_cnt == 1 || (r0 == 0 && r_cnt == rows) {
        repack_2d(
            src,
            cols,
            [e0 * rows + r0, e_cnt * r_cnt, c0, c_cnt],
            target,
        )
    } else {
        (e0..e0 + e_cnt)
            .flat_map(|ei| repack_2d(src, cols, [ei * rows + r0, r_cnt, c0, c_cnt], target))
            .collect()
    };
    Ok(Weight::Packed(target, packed))
}

/// Dispatches `out` in `chunk_bytes` slices across `threads` workers.
pub(crate) fn run_chunks<S: Send>(
    out: &mut [u8],
    chunk_bytes: usize,
    threads: usize,
    mut init: impl FnMut() -> S,
    work: impl Fn(&mut S, usize, &mut [u8]) + Sync,
) {
    let queue = std::sync::Mutex::new(out.chunks_mut(chunk_bytes).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let mut state = init();
            let (queue, work) = (&queue, &work);
            scope.spawn(move || {
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some((ci, chunk)) = next else { break };
                    work(&mut state, ci, chunk);
                }
            });
        }
    });
}

/// Packs a `[r_cnt, c_cnt]` window into `target` in parallel.
fn repack_2d(
    src: Source<'_>,
    stride: usize,
    [r0, r_cnt, c0, c_cnt]: [usize; 4],
    target: &'static dyn Load,
) -> Vec<u8> {
    if r_cnt == 0 || c_cnt == 0 {
        return Vec::new();
    }
    let ec = target.name() == "ec_mxfp8" && c_cnt.is_multiple_of(tessera_engine::ec_mxfp8::CHUNK);
    if ec || (target.name() == "mxint8_soa" && c_cnt.is_multiple_of(32)) {
        let base = if ec { "mxfp8" } else { "mxint8" };
        let win = [r0, r_cnt, c0, c_cnt];
        let raw = src.slice_mx33(base, stride, win).unwrap_or_else(|| {
            std::borrow::Cow::Owned(repack_2d(src, stride, win, named(base).expect(base)))
        });
        return if ec {
            tessera_engine::ec_mxfp8::pack_mxfp8(&raw, r_cnt, c_cnt)
        } else {
            tessera_engine::mxint8_soa::pack_mxint8(&raw, r_cnt, c_cnt)
        };
    }
    if target.name() == "mxfp8p"
        && let Some(mx) = named("mxfp8")
    {
        let win = [r0, r_cnt, c0, c_cnt];
        let raw = src.slice_mx33("mxfp8", stride, win).unwrap_or_else(|| std::borrow::Cow::Owned(repack_2d(src, stride, win, mx)));
        return to_planar(&raw, r_cnt * c_cnt);
    }
    if target.bytes(0) != 0 || !c_cnt.is_multiple_of(target.block()) {
        let mut all = vec![0.0f32; r_cnt * c_cnt];
        for r in 0..r_cnt {
            src.row(r0 + r, c0, stride, &mut all[r * c_cnt..(r + 1) * c_cnt]);
        }
        return target.pack(&all);
    }
    let row_out = target.bytes(c_cnt);
    let mut out = vec![0u8; r_cnt * row_out];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(r_cnt);
    let direct_mxfp8 = target.name() == "mxfp8" && c_cnt.is_multiple_of(32);
    // Dynamic row chunks keep fast and slow cores balanced.
    let tile = (r_cnt / (threads * 4)).clamp(1, 64);
    run_chunks(
        &mut out,
        tile * row_out,
        threads,
        Vec::new,
        |buf, ci, chunk| {
            let start_r = r0 + ci * tile;
            let count_r = chunk.len() / row_out;
            if direct_mxfp8 {
                for (dr, row_dst) in chunk.chunks_exact_mut(row_out).enumerate() {
                    src.pack_mxfp8_row(start_r + dr, c0, stride, c_cnt, row_dst);
                }
                return;
            }
            let batch = (65_536 / c_cnt.max(1)).clamp(1, count_r);
            buf.resize(batch * c_cnt, 0.0);
            for (bi, out_blk) in chunk.chunks_mut(batch * row_out).enumerate() {
                let take = out_blk.len() / row_out;
                let floats = &mut buf[..take * c_cnt];
                for (dr, dst) in floats.chunks_exact_mut(c_cnt).enumerate() {
                    src.row(start_r + bi * batch + dr, c0, stride, dst);
                }
                out_blk.copy_from_slice(&target.pack(floats));
            }
        },
    );
    out
}

/// Applies overlays and optional weight dtype repacking.
pub fn prepare_bundle(
    bundle: Bundle,
    overlays: Vec<tessera_overlay::OverlaySpec>,
    weight_dtype: Option<&str>,
    head_dtype: Option<&str>,
    parts: &Parts,
    moe: MoeShard,
) -> Result<Bundle, Failure> {
    if weight_dtype.is_none() && (head_dtype.is_none() || head_dtype == Some("native")) {
        return apply_overlays(bundle, &overlays);
    }
    let (pre, post): (Vec<_>, Vec<_>) = overlays
        .into_iter()
        .partition(|s| s.apply != tessera_overlay::Apply::Graph);
    let bundle = apply_overlays(bundle, &pre)?;
    let bundle = repack_weights(bundle, weight_dtype, head_dtype, parts, moe)?;
    apply_overlays(bundle, &post)
}
