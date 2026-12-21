//! Shape-adjusting `Offer` adapter for pre-projected Code Predictor embeddings.

use std::collections::HashMap;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, RawSpan, Slice, Stored};
use tessera_engine::Filed;

type Read<T> = std::result::Result<T, CpError>;

/// Exposes Code Predictor embeddings at projected `[vocab, hidden]` shape.
pub(crate) struct CpShapeOffer<'a> {
    inner: &'a dyn Offer,
    slices: Vec<Slice>,
    overrides: HashMap<String, (usize, usize, Stored)>,
}

impl<'a> CpShapeOffer<'a> {
    pub(crate) fn new(inner: &'a dyn Offer, groups: usize, hidden: usize) -> Self {
        let mut slices = inner.slices();
        let mut overrides = HashMap::new();
        for g in 0..groups.saturating_sub(1) {
            let name = format!("talker.code_predictor.model.codec_embedding.{g}.weight");
            if let Some(s) = slices.iter_mut().find(|s| s.name == name)
                && s.shape.len() == 2
            {
                let rows = s.shape[0];
                s.shape = vec![rows, hidden];
                overrides.insert(name, (rows, hidden, s.stored));
            }
        }
        Self {
            inner,
            slices,
            overrides,
        }
    }
}

impl Offer for CpShapeOffer<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        match self.overrides.get(name) {
            Some(&(rows, cols, _)) => Ok(vec![0.0; rows * cols]),
            None => self.inner.floats(name),
        }
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        match self.overrides.get(name) {
            Some(&(_, cols, _)) => Ok(vec![0.0; rows.1 * cols]),
            None => self.inner.float_rows(name, rows),
        }
    }
    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.overrides.get(name) {
            Some(&(rows, cols, Stored::Form(form))) => Ok(vec![0u8; rows * form.bytes(cols)]),
            Some(&(rows, cols, Stored::Other)) => Ok(vec![0u8; rows * cols * 4]),
            None => self.inner.packed(name),
        }
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.overrides.contains_key(name) {
            return None;
        }
        self.inner.input_scale(name)
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if self.overrides.contains_key(name) {
            return None;
        }
        self.inner.share_align(name)
    }

    fn is_decoded_float(&self, name: &str) -> bool {
        self.inner.is_decoded_float(name)
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.overrides.get(name) {
            Some(&(_, cols, Stored::Form(form))) => Ok(vec![0u8; rows.1 * form.bytes(cols)]),
            Some(&(_, cols, Stored::Other)) => Ok(vec![0u8; rows.1 * cols * 4]),
            None => self.inner.packed_rows(name, rows),
        }
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        match self.overrides.contains_key(name) {
            true => None,
            false => self.inner.filed(name),
        }
    }
    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        match self.overrides.contains_key(name) {
            true => Ok(None),
            false => self.inner.raw_span(name),
        }
    }
}
