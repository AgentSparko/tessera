//! Checkpoint `Offer` wrapper that merges float overlays on read.

use crate::merge::{SliceOp, merge_floats, merge_packed};
use crate::spec::glob_match;
use crate::{Apply, Failure, OverlayFile, OverlaySpec, Term, fit_term, load_terms};
use std::collections::HashMap;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Filed;

fn resolve_target(stem: &str, base_shapes: &HashMap<String, Vec<usize>>) -> Vec<(String, SliceOp)> {
    let direct = if stem.ends_with(".bias") {
        stem.to_string()
    } else {
        format!("{stem}.weight")
    };
    if base_shapes.contains_key(&direct) {
        return vec![(direct, SliceOp::Full)];
    }
    if base_shapes.contains_key(stem) {
        return vec![(stem.to_string(), SliceOp::Full)];
    }
    let with_model = format!("model.{direct}");
    if base_shapes.contains_key(&with_model) {
        return vec![(with_model, SliceOp::Full)];
    }
    crate::mapped_targets(stem)
}

/// Checkpoint wrapper that merges overlays on float weight reads.
pub struct OverlayOffer {
    base: Box<dyn Offer>,
    files: Vec<OverlayFile>,
    terms: HashMap<String, Vec<Term>>,
    slices: HashMap<String, Slice>,
}

/// Backward-compatible alias for LoRA checkpoint wrappers.
pub type LoraOffer = OverlayOffer;

impl OverlayOffer {
    /// Wraps `base` with one or more weight overlays.
    pub fn open(base: Box<dyn Offer>, specs: &[OverlaySpec]) -> Result<Self, Failure> {
        let base_slices = base.slices();
        let mut base_shapes = HashMap::with_capacity(base_slices.len());
        let mut slices = HashMap::with_capacity(base_slices.len());
        for s in base_slices {
            base_shapes.insert(s.name.clone(), s.shape.clone());
            slices.insert(s.name.clone(), s);
        }
        let mut files = Vec::with_capacity(specs.len());
        let mut terms: HashMap<String, Vec<Term>> = HashMap::new();
        for spec in specs {
            if spec.apply == Apply::Graph {
                return Err("apply=graph is unsupported on direct checkpoint offers".into());
            }
            let file = OverlayFile::open(spec)?;
            let idx = files.len();
            let mut added = 0usize;
            let single_explicit = file.entries().len() == 1
                && spec.tensor.as_deref().is_some_and(|t| !t.contains('*'));
            for entry in file.entries() {
                let mut targets = resolve_target(&entry.stem, &base_shapes);
                if let Some(pat) = spec.tensor.as_deref() {
                    if !targets.iter().any(|(t, _)| base_shapes.contains_key(t)) && single_explicit
                    {
                        targets = resolve_target(pat, &base_shapes);
                    } else {
                        targets.retain(|(t, _)| glob_match(pat, t));
                    }
                    if targets.is_empty() {
                        continue;
                    }
                }
                for (target, op) in targets {
                    let base_shape = base_shapes.get(&target).ok_or_else(|| {
                        format!("overlay `{}` targets missing `{target}`", entry.stem)
                    })?;
                    let term = fit_term(idx, entry, &target, base_shape, op, spec.side)?;
                    terms.entry(target).or_default().push(term);
                    added += 1;
                }
            }
            if added == 0 {
                return Err("no matching base weights in overlay file".into());
            }
            files.push(file);
        }
        Ok(Self {
            base,
            files,
            terms,
            slices,
        })
    }
}

impl Offer for OverlayOffer {
    fn slices(&self) -> Vec<Slice> {
        self.base.slices()
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.terms.contains_key(name) {
            return None;
        }
        self.base.input_scale(name)
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.base.mixed_widths(name)
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        self.base.share_align(name)
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        self.base.is_decoded_float(name)
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        let mut w = self.base.floats(name)?;
        if let Some(terms) = self.terms.get(name) {
            let loaded = load_terms(&self.files, terms)?;
            merge_floats(&mut w, &self.slices[name].shape, &loaded);
        }
        Ok(w)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, CpError> {
        if self.terms.contains_key(name) {
            return Err(CpError::DType(format!(
                "{name} cannot be read in float rows"
            )));
        }
        self.base.float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        let mut raw = self.base.packed(name)?;
        if let Some(terms) = self.terms.get(name) {
            let slice = &self.slices[name];
            let bf16 = match slice.stored {
                k if k == Stored::BF16 => true,
                k if k == Stored::F16 => false,
                other => {
                    return Err(CpError::DType(format!(
                        "overlay merge requires F32/BF16/F16, not {}",
                        other.name()
                    )));
                }
            };
            let loaded = load_terms(&self.files, terms)?;
            merge_packed(&mut raw, &slice.shape, &loaded, bf16);
        }
        Ok(raw)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, CpError> {
        self.base.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if self.terms.contains_key(name) {
            return None;
        }
        self.base.filed(name)
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, CpError> {
        if !self.terms.contains_key(name) {
            return self.base.packed_rows(name, (first, count));
        }
        let all = self.packed(name)?;
        let rows = self.slices[name].shape.first().copied().unwrap_or(0);
        if rows == 0 {
            return Ok(Vec::new());
        }
        let stride = all.len() / rows;
        Ok(all[first * stride..(first + count) * stride].to_vec())
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, CpError> {
        if !self.terms.contains_key(name) {
            return self.base.packed_share(name, rows);
        }
        self.packed(name)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        range: (usize, usize),
    ) -> Result<Vec<u8>, CpError> {
        if !self.terms.contains_key(name) {
            return self.base.packed_axis(name, axis, range);
        }
        self.packed(name)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, CpError> {
        if !self.terms.contains_key(name) {
            return self.base.packed_axes(name, axis0, inner);
        }
        self.packed(name)
    }

    fn origin(&self) -> Option<String> {
        self.base.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.base.notes()
    }

    fn max_readers(&self) -> usize {
        self.base.max_readers()
    }
}
