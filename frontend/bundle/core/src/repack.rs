//! Generic Pins-driven load-time weight repacking for streamed bundles.

use crate::names::Rule;
use crate::{Bundle, Failure, Stream, apply_overlays, numbered};
use tessera_checkpoint::Offer;
use tessera_engine::form::{Load, named};
use tessera_engine::mxfp8::{pack_f32_row, pack_mxfp8_scalar, pack_u16_row, to_planar, widen_f16};
use tessera_engine::{
    DimExpr, E4M3, EpPart, Graph, MoeShard, Outer, Parts, PathSeg, Pins, Placement, Reads, Weight,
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

    /// Repack 2D weights into `ec_mxfp8` or planar `mxfp8p` (512-element rows).
    pub fn chunked(form: &str) -> Option<Self> {
        Self::named(form, [16, 512], 512)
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
    form.packs() || form.name() == "ec_mxfp8"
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
    matches!(name, "bf16" | "f32" | "f16" | "fp8_g128") || (name == "mxfp8" && target == "ec_mxfp8")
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
    Ok(crate::attach_mixed(pins, graph, offer, &claims))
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

fn keep_float(path: &[PathSeg]) -> bool {
    matches!(path.last(), Some(PathSeg::Field(f)) if f == "router")
        || path
            .iter()
            .any(|seg| matches!(seg, PathSeg::Field(f) if f == "overlay"))
}

pub fn is_head(path: &[PathSeg]) -> bool {
    matches!(path, [PathSeg::Field(f)] if f == "head")
}

fn weight_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "mxfp8" | "mxint8" | "q8_0" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2" => {
            Repack::body(form).ok_or(format!("{form} form unavailable").into())
        }
        "ec_mxfp8" | "mxfp8p" => {
            Repack::chunked(form).ok_or(format!("{form} weight form unavailable").into())
        }
        "int4_g32" => Repack::int4_g32().ok_or("int4_g32 weight form unavailable".into()),
        other => Err(format!(
            "unsupported --weight-dtype `{other}` (use mxfp8, mxfp8p, mxint8, q8_0, ec_mxfp8, int4_g32, rocmfp4, rocmfp4_fast, or rocmfp2)"
        )
        .into()),
    }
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
    counts
        .into_iter()
        .all(|n| n > 0 && n.is_multiple_of(align) && target.form.shares(shape, axis, n))
}

const REPACK_3D: &[&str] = &["mxfp8", "rocmfp4", "rocmfp4_fast", "rocmfp2"];

/// Whether `target` fits `dims` under its sharded `placement`.
fn fits_placement(target: Repack, dims: MatrixDims, placement: Placement, parts: &Parts) -> bool {
    let (outer, [r, c]) = dims;
    if (outer.is_some() && !REPACK_3D.contains(&target.form.name())) || !target.fits([r, c]) {
        return false;
    }
    if parts.ranks() <= 1 {
        return true;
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
            if parts.group(tp, 0).is_none() {
                return false;
            }
            let tp_parts = Parts::even(tp as usize);
            if !axis_fits(target, dims, (axis as usize, groups), &tp_parts) {
                return false;
            }
            if outer_mode == Outer::Split {
                let Some(n0) = outer else {
                    return false;
                };
                let Some(counts) = parts.outer_counts(n0, tp) else {
                    return false;
                };
                let shape = [n0, r, c];
                if !counts
                    .into_iter()
                    .all(|n| n > 0 && target.form.shares(&shape, 0, n))
                {
                    return false;
                }
            }
            true
        }
        Placement::GroupEp {
            tp,
            kind: EpPart::Split,
        } => {
            let (n0, align, shape): (usize, usize, &[usize]) = match outer {
                Some(e) => (e, 1, &[e, r, c]),
                None => (r, target.align[0], &[r, c]),
            };
            parts.outer_counts(n0, tp).is_some_and(|cs| {
                cs.into_iter()
                    .all(|n| n > 0 && n.is_multiple_of(align) && target.form.shares(shape, 0, n))
            })
        }
        Placement::Overlap { extra } => {
            let (whole, align, shape): (usize, usize, &[usize]) = match outer {
                Some(e) => (e, 1, &[e, r, c]),
                None => (r, target.align[0].max(1), &[r, c]),
            };
            let ok = |x: usize| x.is_multiple_of(align) && target.form.shares(shape, 0, x);
            (0..parts.ranks()).all(|rk| {
                parts
                    .overlap_part(whole, extra, rk)
                    .is_some_and(|(f, n)| n > 0 && ok(f) && ok(n))
            })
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
        (Placement::Group { .. } | Placement::Overlap { .. }, Placement::Split { .. }) => true,
        (Placement::GroupEp { tp: t0, kind: k0 }, Placement::GroupEp { tp: t1, kind: k1 }) => {
            t0 != t1 || k0 != k1
        }
        (Placement::GroupEp { .. }, Placement::Split { .. }) => true,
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

/// Repacks float matmul weights for any graph and weight stream.
fn repack_graph(
    graph: &Graph,
    weights: crate::Weights,
    pins: Option<Pins>,
    weight: Option<&str>,
    head: Option<&str>,
    parts: &Parts,
    moe: MoeShard,
) -> Result<(crate::Weights, Pins), Failure> {
    let keep_head = head == Some("native");
    let weight = weight.map(weight_repack).transpose()?;
    let fallback = weight
        .filter(|w| matches!(w.form.name(), "ec_mxfp8" | "mxfp8p"))
        .and_then(|_| Repack::body("mxfp8"));
    let head = match head {
        None | Some("native") => None,
        Some(form) => Some(head_repack(form)?),
    };
    let head_fallback = head
        .filter(|h| h.form.name() == "mxfp8p")
        .and_then(|_| Repack::mxfp8());
    let matmuls = weight.map(|_| graph.matmul_weights());
    let decoded = weights
        .stream_ref()
        .map(Stream::decoded_float)
        .unwrap_or_default();
    let only_decoded = decoded.iter().any(|&q| q);
    let can_weight = |idx: usize| {
        matmuls.as_ref().is_some_and(|m| m[idx])
            && (!only_decoded || decoded.get(idx).copied().unwrap_or(false))
    };
    repack_matching(graph, weights, pins, parts, moe, |idx, path| {
        if is_head(path) {
            if keep_head {
                return [None, None];
            }
            if let Some(h) = head {
                return [Some(h), head_fallback];
            }
            let ok = can_weight(idx);
            return [weight.filter(|_| ok), fallback.filter(|_| ok)];
        }
        let ok = can_weight(idx) && !keep_float(path);
        [weight.filter(|_| ok), fallback.filter(|_| ok)]
    })
}

/// Repacks float weights, keeping native floats in quantized checkpoints.
pub(crate) fn repack_weights(
    mut bundle: crate::Bundle,
    weight: Option<&str>,
    head: Option<&str>,
    parts: &Parts,
    moe: MoeShard,
) -> Result<crate::Bundle, Failure> {
    if weight.is_none() && (head.is_none() || head == Some("native")) {
        return Ok(bundle);
    }
    let (weights, pins) = repack_graph(
        &bundle.graph,
        bundle.weights,
        bundle.pins,
        weight,
        head,
        parts,
        moe,
    )?;
    bundle.weights = weights;
    bundle.pins = Some(pins);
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
        Some(form),
        None,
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

/// Source view for row-parallel unpacking into f32 batches.
#[derive(Clone, Copy)]
enum Source<'a> {
    Bf16(&'a [u8]),
    F16(&'a [u8]),
    Fp8G128(&'a [u8]),
    Floats(&'a [f32]),
    Form(&'static dyn Load, &'a [u8]),
}

/// Decodes `dst.len()` contiguous elements starting at `first` from `fp8_g128` bytes.
fn unpack_fp8_g128_slice(bytes: &[u8], mut first: usize, mut dst: &mut [f32]) {
    while !dst.is_empty() {
        let blk = first / 128;
        let off = first % 128;
        let take = (128 - off).min(dst.len());
        let raw = &bytes[blk * 132..blk * 132 + 132];
        let scale = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        for (o, &code) in dst[..take].iter_mut().zip(&raw[4 + off..4 + off + take]) {
            *o = E4M3(code).to_f32() * scale;
        }
        first += take;
        dst = &mut dst[take..];
    }
}

impl Source<'_> {
    /// Copies `count` elements from `row` starting at `col` into `dst`.
    fn row(&self, row: usize, col: usize, stride: usize, dst: &mut [f32]) {
        let first = row * stride + col;
        let widen = |bytes: &[u8], dst: &mut [f32], f: fn(u16) -> f32| {
            let raw = &bytes[first * 2..(first + dst.len()) * 2];
            for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f(u16::from_le_bytes(pair));
            }
        };
        match *self {
            Source::Bf16(b) => widen(b, dst, |h| f32::from_bits(u32::from(h) << 16)),
            Source::F16(b) => widen(b, dst, widen_f16),
            Source::Fp8G128(b) => unpack_fp8_g128_slice(b, first, dst),
            Source::Floats(vals) => dst.copy_from_slice(&vals[first..first + dst.len()]),
            Source::Form(form, bytes) => {
                for (i, o) in dst.iter_mut().enumerate() {
                    *o = form.unpack(bytes, first + i);
                }
            }
        }
    }

    /// Packs `c_cnt` elements of one row directly into MXFP8 blocks.
    fn pack_mxfp8_row(&self, row: usize, col: usize, stride: usize, c_cnt: usize, out: &mut [u8]) {
        let first = row * stride + col;
        let (blocks, _) = out.as_chunks_mut::<33>();
        match *self {
            Source::Bf16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, false),
            Source::F16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, true),
            Source::Fp8G128(b) => {
                let mut vals = [0.0f32; 128];
                let mut elem = first;
                for chunk in blocks.chunks_mut(4) {
                    let n = chunk.len() * 32;
                    unpack_fp8_g128_slice(b, elem, &mut vals[..n]);
                    pack_f32_row(&vals[..n], chunk);
                    elem += n;
                }
            }
            Source::Floats(vals) => pack_f32_row(&vals[first..first + c_cnt], blocks),
            Source::Form(form, bytes) => {
                let mut vals = [0.0f32; 32];
                for (b, dst) in blocks.iter_mut().enumerate() {
                    for (i, o) in vals.iter_mut().enumerate() {
                        *o = form.unpack(bytes, first + b * 32 + i);
                    }
                    pack_mxfp8_scalar(&vals, dst);
                }
            }
        }
    }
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
    if !can_repack_into(target) || same {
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

/// Packs a `[r_cnt, c_cnt]` window into `ec_mxfp8` without f32 staging.
fn repack_ec_mxfp8(src: Source<'_>, stride: usize, [r0, r_cnt, c0, c_cnt]: [usize; 4]) -> Vec<u8> {
    let row_out = (c_cnt / 32) * 33;
    if let Source::Form(f, b) = src
        && f.name() == "mxfp8"
        && c0.is_multiple_of(32)
        && stride.is_multiple_of(32)
    {
        if r0 == 0 && c0 == 0 && c_cnt == stride && b.len() == r_cnt * row_out {
            return tessera_engine::ec_mxfp8::pack_mxfp8(b, r_cnt, c_cnt);
        }
        let src_row = (stride / 32) * 33;
        let col_off = (c0 / 32) * 33;
        let mut raw = vec![0u8; r_cnt * row_out];
        for r in 0..r_cnt {
            let s = (r0 + r) * src_row + col_off;
            raw[r * row_out..(r + 1) * row_out].copy_from_slice(&b[s..s + row_out]);
        }
        return tessera_engine::ec_mxfp8::pack_mxfp8(&raw, r_cnt, c_cnt);
    }
    let mut raw = vec![0u8; r_cnt * row_out];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(r_cnt);
    let tile = (r_cnt / (threads * 4)).clamp(1, 64);
    run_chunks(
        &mut raw,
        tile * row_out,
        threads,
        || (),
        |_, ci, chunk| {
            let start_r = r0 + ci * tile;
            for (dr, row_dst) in chunk.chunks_exact_mut(row_out).enumerate() {
                src.pack_mxfp8_row(start_r + dr, c0, stride, c_cnt, row_dst);
            }
        },
    );
    tessera_engine::ec_mxfp8::pack_mxfp8(&raw, r_cnt, c_cnt)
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
    if target.name() == "ec_mxfp8" && c_cnt.is_multiple_of(tessera_engine::ec_mxfp8::CHUNK) {
        return repack_ec_mxfp8(src, stride, [r0, r_cnt, c0, c_cnt]);
    }
    if target.name() == "mxfp8p"
        && let Some(mx) = named("mxfp8")
    {
        let blocks = repack_2d(src, stride, [r0, r_cnt, c0, c_cnt], mx);
        return to_planar(&blocks, r_cnt * c_cnt);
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
