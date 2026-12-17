//! Overlay weight stream and graph application for bundles.

use crate::{Bundle, Failure, Stream, Weights};
use tessera_checkpoint::Offer;
use tessera_engine::form::BF16_FORM;
use tessera_engine::{Pins, Weight, WeightShare};

struct OverlayStream {
    inner: Box<dyn Stream>,
    orig_count: usize,
    plan: tessera_overlay::Plan,
}

impl Stream for OverlayStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let adj = |at: u32| {
            (!self.plan.needs_whole(at as usize))
                .then(|| shares(at))
                .flatten()
        };
        self.inner.stream(&adj, &mut |at, w| {
            let w = self.plan.stream_weight(at as usize, w, shares(at))?;
            take(at, w)
        })?;
        self.plan.stream_extra(self.orig_count, shares, take)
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

/// Whether any overlay targets the root `embed` weight.
pub fn overlays_touch_embed(specs: &[tessera_overlay::OverlaySpec]) -> bool {
    specs.iter().any(|spec| {
        let Ok(file) = tessera_overlay::OverlayFile::open(spec) else {
            return false;
        };
        let pat = spec.tensor.as_deref();
        let single_explicit = file.entries().len() == 1 && pat.is_some_and(|t| !t.contains('*'));
        file.entries().iter().any(|e| match pat {
            None => crate::names::is_embed_stem(&e.stem),
            Some(p) => {
                (crate::names::is_embed_stem(&e.stem) && tessera_overlay::glob_match(p, "embed"))
                    || (single_explicit && crate::names::is_embed_stem(p))
            }
        })
    })
}

/// Applies `specs` to `bundle` by float merge or graph rewrite.
pub fn apply_overlays(
    mut bundle: Bundle,
    specs: &[tessera_overlay::OverlaySpec],
) -> Result<Bundle, Failure> {
    if specs.is_empty() {
        return Ok(bundle);
    }
    if bundle.ple.is_some()
        && crate::names::match_weight(&bundle.graph, "embed").is_none()
        && overlays_touch_embed(specs)
    {
        return Err("overlay targets host-backed `embed`; reload with --no-host-embed".into());
    }
    let orig_count = bundle.graph.weights.len();
    let pins = bundle.pins.unwrap_or_else(|| Pins::all(BF16_FORM));
    let planned = tessera_overlay::plan(&bundle.graph, pins, specs, |stem| {
        if let Some(idx) = crate::names::match_weight(&bundle.graph, stem) {
            return vec![(idx, tessera_overlay::merge::SliceOp::Full)];
        }
        tessera_overlay::mapped_targets(stem)
            .into_iter()
            .filter_map(|(t, op)| crate::names::match_weight(&bundle.graph, &t).map(|i| (i, op)))
            .collect()
    })?;
    if !planned.graph_ops.is_empty() {
        bundle.graph = tessera_overlay::apply_overlays(&bundle.graph, &planned.graph_ops)?;
    }
    bundle.pins = Some(planned.pins.clone());
    bundle.weights = match bundle.weights {
        Weights::Held(mut held) => {
            planned.apply_held(&mut held)?;
            Weights::Held(held)
        }
        Weights::Streamed(inner) => Weights::Streamed(Box::new(OverlayStream {
            inner,
            orig_count,
            plan: planned,
        })),
    };
    Ok(bundle)
}
