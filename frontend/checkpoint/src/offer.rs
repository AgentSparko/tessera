//! A checkpoint's offer: named slices, read when claimed.

use crate::Error;
use std::sync::Arc;
use tessera_engine::Filed;
use tessera_engine::storage::{Bf16, F16, F32, Form};

/// How a slice's elements lie in the file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stored {
    /// A registered form's bytes, in `Form::pack` layout.
    Form(&'static dyn Form),
    /// An element type without a widening reader here.
    Other,
}

impl Stored {
    pub const F32: Self = Self::Form(&F32);
    pub const BF16: Self = Self::Form(&Bf16);
    pub const F16: Self = Self::Form(&F16);

    /// The name manifests write.
    pub fn name(&self) -> &'static str {
        match self {
            Stored::Form(f) => f.name(),
            Stored::Other => "other",
        }
    }

    /// The type `name` stands for, in `Stored::name` spelling.
    pub fn parse(name: &str) -> Result<Stored, Error> {
        match name {
            "other" => Ok(Stored::Other),
            _ => match tessera_engine::storage::named(name) {
                Some(form) => Ok(Stored::Form(form)),
                None => Err(Error::Format(format!("unknown stored type {name:?}"))),
            },
        }
    }
}

/// On-disk location, dtype and shape for an unquantized tensor.
#[derive(Clone, Debug)]
pub struct RawSpan {
    pub path: std::path::PathBuf,
    pub file: Option<Arc<std::fs::File>>,
    pub offset: u64,
    pub bytes: u64,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// One tensor on offer, by name, shape and storage.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    pub name: String,
    /// Row-major, the slowest axis first.
    pub shape: Vec<usize>,
    pub stored: Stored,
}

impl Slice {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A checkpoint: slices listed up front, bytes read on demand.
pub trait Offer: Send + Sync {
    fn slices(&self) -> Vec<Slice>;
    /// Per-expert widths of a mixed trellis tensor.
    fn mixed_widths(&self, _name: &str) -> Option<Vec<u32>> {
        None
    }
    /// True if `name` decodes quantized bytes to float.
    fn is_decoded_float(&self, _name: &str) -> bool {
        false
    }
    /// Slice `name` widened to f32.
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error>;
    /// Rows `first..first + count` of `name`, widened to f32.
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        let _ = rows;
        Err(Error::DType(format!("{name} cannot be read in float rows")))
    }
    /// Slice `name` as its form's bytes.
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error>;
    /// An `I64` slice's values.
    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        Err(Error::DType(format!("{name} cannot be read as I64")))
    }
    /// Slice `name` left on disk, as stored.
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        let _ = name;
        None
    }
    /// On-disk span, dtype and shape for an unquantized slice.
    fn raw_span(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        let _ = name;
        Ok(None)
    }
    /// Rows `first..first + count` of a packed slice.
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let _ = rows;
        Err(Error::DType(format!("{name} cannot be read in rows")))
    }
    /// A rank's rows of a packed slice, or the whole.
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let _ = rows;
        self.packed(name)
    }
    /// One rank's slice of a packed tensor.
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        if axis == 0 {
            return self.packed_share(name, range);
        }
        self.packed(name)
    }
    /// One rank's 2D slice of a packed tensor.
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let _ = (axis0, inner);
        self.packed(name)
    }
    /// Checkpoint path, folder or URL, if known.
    fn origin(&self) -> Option<String> {
        None
    }
    /// Notes on missing or skipped weight files found on scan.
    fn notes(&self) -> Vec<String> {
        Vec::new()
    }
    /// Parallel reader thread limit for this checkpoint.
    fn max_readers(&self) -> usize {
        1
    }
}

/// Forwards the listed `Offer` methods to `$s.$inner`, reading `$real`.
#[macro_export]
macro_rules! forward_offer {
    ($s:ident . $inner:ident, $n:ident => $real:expr; $($m:ident),+ $(,)?) => {
        $($crate::forward_offer!(@one $m, $s, $inner, $n, $real);)+
    };
    (@one packed_rows, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn packed_rows(
            &$s,
            $n: &str,
            rows: (usize, usize),
        ) -> ::core::result::Result<Vec<u8>, $crate::Error> {
            $s.$inner.packed_rows($real, rows)
        }
    };
    (@one packed_share, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn packed_share(
            &$s,
            $n: &str,
            rows: (usize, usize),
        ) -> ::core::result::Result<Vec<u8>, $crate::Error> {
            $s.$inner.packed_share($real, rows)
        }
    };
    (@one packed_axis, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn packed_axis(
            &$s,
            $n: &str,
            axis: u32,
            range: (usize, usize),
        ) -> ::core::result::Result<Vec<u8>, $crate::Error> {
            $s.$inner.packed_axis($real, axis, range)
        }
    };
    (@one packed_axes, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn packed_axes(
            &$s,
            $n: &str,
            axis0: (usize, usize),
            inner: (u32, usize, usize),
        ) -> ::core::result::Result<Vec<u8>, $crate::Error> {
            $s.$inner.packed_axes($real, axis0, inner)
        }
    };
    (@one i64s, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn i64s(&$s, $n: &str) -> ::core::result::Result<Vec<i64>, $crate::Error> {
            $s.$inner.i64s($real)
        }
    };
    (@one mixed_widths, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn mixed_widths(&$s, $n: &str) -> Option<Vec<u32>> {
            $s.$inner.mixed_widths($real)
        }
    };
    (@one is_decoded_float, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn is_decoded_float(&$s, $n: &str) -> bool {
            $s.$inner.is_decoded_float($real)
        }
    };
    (@one origin, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn origin(&$s) -> Option<String> {
            $s.$inner.origin()
        }
    };
    (@one notes, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn notes(&$s) -> Vec<String> {
            $s.$inner.notes()
        }
    };
    (@one max_readers, $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn max_readers(&$s) -> usize {
            $s.$inner.max_readers()
        }
    };
}

/// A float's bf16 bytes.
pub(crate) fn narrow(x: &f32) -> [u8; 2] {
    tessera_engine::Bf16::from(*x).0.to_le_bytes()
}

type HideFilter = Box<dyn Fn(&str, &std::collections::HashSet<String>) -> bool + Send + Sync>;

/// Overlays tensors from `top` on top of `base`.
pub struct OfferOverlay {
    top: Box<dyn Offer>,
    base: Box<dyn Offer>,
    top_names: std::collections::HashSet<String>,
    hide_base: Option<HideFilter>,
}

impl OfferOverlay {
    /// Creates an overlay where `top` shadows matching names in `base`.
    pub fn new(top: Box<dyn Offer>, base: Box<dyn Offer>) -> Self {
        let top_names = top.slices().into_iter().map(|s| s.name).collect();
        Self {
            top,
            base,
            top_names,
            hide_base: None,
        }
    }

    /// Creates an overlay with a filter hiding extra `base` tensors.
    pub fn with_filter(
        top: Box<dyn Offer>,
        base: Box<dyn Offer>,
        hide_base: impl Fn(&str, &std::collections::HashSet<String>) -> bool + Send + Sync + 'static,
    ) -> Self {
        let top_names = top.slices().into_iter().map(|s| s.name).collect();
        Self {
            top,
            base,
            top_names,
            hide_base: Some(Box::new(hide_base)),
        }
    }

    fn pick(&self, name: &str) -> &dyn Offer {
        if self.top_names.contains(name) {
            self.top.as_ref()
        } else {
            self.base.as_ref()
        }
    }
}

impl Offer for OfferOverlay {
    fn slices(&self) -> Vec<Slice> {
        let mut out = self.top.slices();
        for s in self.base.slices() {
            if self.top_names.contains(&s.name) {
                continue;
            }
            if self
                .hide_base
                .as_ref()
                .is_some_and(|f| f(&s.name, &self.top_names))
            {
                continue;
            }
            out.push(s);
        }
        out
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.pick(name).mixed_widths(name)
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        self.pick(name).is_decoded_float(name)
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.pick(name).floats(name)
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        self.pick(name).float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        self.pick(name).packed(name)
    }
    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.pick(name).i64s(name)
    }
    fn filed(&self, name: &str) -> Option<std::sync::Arc<dyn tessera_engine::Filed>> {
        self.pick(name).filed(name)
    }
    fn raw_span(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        self.pick(name).raw_span(name)
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.pick(name).packed_rows(name, rows)
    }
    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.pick(name).packed_share(name, rows)
    }
    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.pick(name).packed_axis(name, axis, range)
    }
    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        self.pick(name).packed_axes(name, axis0, inner)
    }
    fn origin(&self) -> Option<String> {
        self.base.origin()
    }
    fn notes(&self) -> Vec<String> {
        let mut out = self.base.notes();
        out.extend(self.top.notes());
        out
    }
    fn max_readers(&self) -> usize {
        self.base.max_readers().max(self.top.max_readers())
    }
}
