//! Shared offer wrapper and row-sliced head offer for Drama-3.

use std::collections::HashMap;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, RawSpan, Slice, Stored};
use tessera_engine::Filed;

type Read<T> = std::result::Result<T, CpError>;
type Err = Box<dyn std::error::Error + Send + Sync>;

/// Thin `Offer` delegating to a shared `Arc<dyn Offer>`.
pub(crate) struct ArcOffer(pub(crate) Arc<dyn Offer>);

impl Offer for ArcOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.slices()
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        self.0.input_scale(name)
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.0.mixed_widths(name)
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        self.0.share_align(name)
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        self.0.is_decoded_float(name)
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        self.0.floats(name)
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        self.0.float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        self.0.packed(name)
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        self.0.packed_rows(name, rows)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.0.filed(name)
    }
    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        self.0.raw_span(name)
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.0.i64s(name)
    }
    fn notes(&self) -> Vec<String> {
        self.0.notes()
    }
    fn origin(&self) -> Option<String> {
        self.0.origin()
    }
    fn max_readers(&self) -> usize {
        self.0.max_readers()
    }
}

fn row_runs(ids: &[u32]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &id in ids {
        let row = id as usize;
        match runs.last_mut() {
            Some((s, c)) if *s + *c == row => *c += 1,
            _ => runs.push((row, 1)),
        }
    }
    runs
}

struct SliceSpec {
    runs: Vec<(usize, usize)>,
    valid_rows: usize,
    padded_rows: usize,
    cols: usize,
    stored: Stored,
}

impl SliceSpec {
    fn read_packed(&self, inner: &dyn Offer, name: &str) -> Read<Vec<u8>> {
        let mut out = Vec::new();
        for &(first, count) in &self.runs {
            out.extend_from_slice(&inner.packed_rows(name, (first, count))?);
        }
        let row_bytes = out.len() / self.valid_rows;
        if self.padded_rows > self.valid_rows {
            out.resize(self.padded_rows * row_bytes, 0);
        }
        Ok(out)
    }

    fn read_floats(&self, inner: &dyn Offer, name: &str) -> Read<Vec<f32>> {
        let mut out = Vec::with_capacity(self.padded_rows * self.cols);
        for &(first, count) in &self.runs {
            if let Ok(chunk) = inner.float_rows(name, (first, count)) {
                out.extend_from_slice(&chunk);
                continue;
            }
            let raw = inner.packed_rows(name, (first, count))?;
            match self.stored {
                Stored::Form(form) => out.extend_from_slice(&form.unpack_all(&raw)),
                Stored::Other => {
                    return Err(CpError::DType(format!("{name} cannot widen format")));
                }
            }
        }
        out.resize(self.padded_rows * self.cols, 0.0);
        Ok(out)
    }
}

/// Slices one or more 2D matrices to selected padded rows.
pub(crate) struct SlicedHeadOffer {
    inner: Box<dyn Offer>,
    specs: HashMap<String, SliceSpec>,
    slices: Vec<Slice>,
}

impl SlicedHeadOffer {
    /// Slices `target` to sorted `ids`, zero-padded to `padded_rows`.
    pub(crate) fn wrap(
        inner: Box<dyn Offer>,
        target: &str,
        ids: &[u32],
        padded_rows: usize,
    ) -> Result<Box<dyn Offer>, Err> {
        Self::wrap_many(inner, &[(target, ids, padded_rows)])
    }

    /// Slices each `(name, count)` matrix to its leading `0..count` rows.
    pub(crate) fn wrap_prefixes(
        inner: Box<dyn Offer>,
        targets: &[(String, usize)],
    ) -> Result<Box<dyn Offer>, Err> {
        let owned: Vec<(String, Vec<u32>, usize)> = targets
            .iter()
            .map(|(n, c)| (n.clone(), (0..*c as u32).collect(), *c))
            .collect();
        let refs: Vec<(&str, &[u32], usize)> = owned
            .iter()
            .map(|(n, ids, c)| (n.as_str(), ids.as_slice(), *c))
            .collect();
        Self::wrap_many(inner, &refs)
    }

    fn wrap_many(
        inner: Box<dyn Offer>,
        items: &[(&str, &[u32], usize)],
    ) -> Result<Box<dyn Offer>, Err> {
        let mut slices = inner.slices();
        let mut specs = HashMap::with_capacity(items.len());
        for &(target, ids, padded_rows) in items {
            let Some(entry) = slices.iter_mut().find(|s| s.name == target) else {
                return Err(format!("{target}: missing from checkpoint offer").into());
            };
            if entry.shape.len() != 2 {
                return Err(format!("{target}: expected 2D shape, got {:?}", entry.shape).into());
            }
            let (rows, cols, stored) = (entry.shape[0], entry.shape[1], entry.stored);
            if ids.is_empty() || padded_rows < ids.len() {
                return Err(format!("{target}: invalid sliced head rows {padded_rows}").into());
            }
            if ids.iter().any(|&id| id as usize >= rows) {
                return Err(format!("{target}: candidate id out of bounds for {rows} rows").into());
            }
            entry.shape = vec![padded_rows, cols];
            specs.insert(
                target.to_string(),
                SliceSpec {
                    runs: row_runs(ids),
                    valid_rows: ids.len(),
                    padded_rows,
                    cols,
                    stored,
                },
            );
        }
        Ok(Box::new(Self {
            inner,
            specs,
            slices,
        }))
    }
}

impl Offer for SlicedHeadOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        match self.specs.get(name) {
            Some(spec) => spec.read_floats(&*self.inner, name),
            None => self.inner.floats(name),
        }
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        let Some(spec) = self.specs.get(name) else {
            return self.inner.float_rows(name, rows);
        };
        let all = spec.read_floats(&*self.inner, name)?;
        let (s, e) = (rows.0 * spec.cols, (rows.0 + rows.1) * spec.cols);
        Ok(all[s..e].to_vec())
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.specs.get(name) {
            Some(spec) => spec.read_packed(&*self.inner, name),
            None => self.inner.packed(name),
        }
    }
    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        let Some(spec) = self.specs.get(name) else {
            return self.inner.packed_rows(name, rows);
        };
        let all = spec.read_packed(&*self.inner, name)?;
        let row_bytes = all.len() / spec.padded_rows;
        Ok(all[rows.0 * row_bytes..(rows.0 + rows.1) * row_bytes].to_vec())
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.specs.contains_key(name) {
            return None;
        }
        self.inner.input_scale(name)
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
    tessera_checkpoint::forward_offer!(self.inner, name => name; share_align);
    fn is_decoded_float(&self, name: &str) -> bool {
        self.inner.is_decoded_float(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        match self.specs.contains_key(name) {
            true => None,
            false => self.inner.filed(name),
        }
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
}
