//! A checkpoint's offer: named slices, read when claimed.

use crate::Error;
use std::sync::{Arc, LazyLock};
use tessera_engine::storage::{Bf16, F16, F32, Form};
use tessera_engine::{E4M3, Filed};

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
    pub(crate) fn new(name: String, shape: Vec<usize>, stored: Stored) -> Self {
        Self {
            name,
            shape,
            stored,
        }
    }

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
    (@one origin, $($t:tt)*) => { $crate::forward_offer!(@bare origin -> Option<String>, $($t)*); };
    (@one notes, $($t:tt)*) => { $crate::forward_offer!(@bare notes -> Vec<String>, $($t)*); };
    (@one max_readers, $($t:tt)*) => {
        $crate::forward_offer!(@bare max_readers -> usize, $($t)*);
    };
    (@one mixed_widths, $($t:tt)*) => {
        $crate::forward_offer!(@fn mixed_widths() -> Option<Vec<u32>>, $($t)*);
    };
    (@one is_decoded_float, $($t:tt)*) => {
        $crate::forward_offer!(@fn is_decoded_float() -> bool, $($t)*);
    };
    (@one i64s, $($t:tt)*) => { $crate::forward_offer!(@res i64s() -> Vec<i64>, $($t)*); };
    (@one packed_rows, $($t:tt)*) => {
        $crate::forward_offer!(@res packed_rows(rows: (usize, usize)) -> Vec<u8>, $($t)*);
    };
    (@one packed_share, $($t:tt)*) => {
        $crate::forward_offer!(@res packed_share(rows: (usize, usize)) -> Vec<u8>, $($t)*);
    };
    (@one packed_axis, $($t:tt)*) => {
        $crate::forward_offer!(
            @res packed_axis(axis: u32, range: (usize, usize)) -> Vec<u8>, $($t)*
        );
    };
    (@one packed_axes, $($t:tt)*) => {
        $crate::forward_offer!(
            @res packed_axes(axis0: (usize, usize), inner: (u32, usize, usize)) -> Vec<u8>, $($t)*
        );
    };
    (@bare $m:ident -> $ret:ty, $s:ident, $inner:ident, $($rest:tt)*) => {
        fn $m(&$s) -> $ret {
            $s.$inner.$m()
        }
    };
    (@res $m:ident($($a:ident: $ty:ty),*) -> $ret:ty, $($t:tt)*) => {
        $crate::forward_offer!(
            @fn $m($($a: $ty),*) -> ::core::result::Result<$ret, $crate::Error>, $($t)*
        );
    };
    (@fn $m:ident($($a:ident: $ty:ty),*) -> $ret:ty,
        $s:ident, $inner:ident, $n:ident, $real:expr) => {
        fn $m(&$s, $n: &str $(, $a: $ty)*) -> $ret {
            $s.$inner.$m($real $(, $a)*)
        }
    };
}

/// Each `N`-byte word of `bytes` through `word`.
pub(crate) fn words<const N: usize, T>(bytes: &[u8], word: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks::<N>().0.iter().map(|b| word(*b)).collect()
}

/// A float's bf16 bytes.
pub(crate) fn narrow(x: &f32) -> [u8; 2] {
    tessera_engine::Bf16::from(*x).0.to_le_bytes()
}

/// Lookup table for all 256 E4M3 byte values.
pub(crate) fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|b| f32::from(E4M3(b as u8))));
    &LUT
}

/// Runs `work` over row strips, capped at `max_threads`.
pub(crate) fn for_row_strips<T: Send>(
    dst: &mut [T],
    row_len: usize,
    rows: usize,
    max_threads: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    if rows == 0 || row_len == 0 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(rows)
        .min(max_threads);
    if threads <= 1 {
        work(0, dst);
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (ti, chunk) in dst.chunks_mut(per * row_len).enumerate() {
            let start = ti * per;
            let f = &work;
            scope.spawn(move || f(start, chunk));
        }
    });
}

/// Widens little-endian F32, BF16 or F16 bytes to f32.
pub(crate) fn widen_floats(kind: Stored, bytes: &[u8]) -> Vec<f32> {
    if kind == Stored::F32 {
        return words(bytes, f32::from_le_bytes);
    }
    let convert: fn([u8; 2]) -> f32 = if kind == Stored::BF16 {
        |b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
    } else {
        |b| f32::from(tessera_engine::F16(u16::from_le_bytes(b)))
    };
    let src = bytes.as_chunks::<2>().0;
    let mut out = vec![0.0f32; src.len()];
    for_row_strips(&mut out, 1, src.len(), src.len() / 65_536, |start, dst| {
        for (o, b) in dst.iter_mut().zip(&src[start..]) {
            *o = convert(*b);
        }
    });
    out
}

/// Slices packed rows, falling back to whole packed tensor.
pub(crate) fn packed_share(
    offer: &dyn Offer,
    name: &str,
    rows: (usize, usize),
) -> Result<Vec<u8>, Error> {
    match offer.packed_rows(name, rows) {
        Ok(bytes) => Ok(bytes),
        Err(Error::DType(_)) => offer.packed(name),
        Err(e) => Err(e),
    }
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
    fn build(top: Box<dyn Offer>, base: Box<dyn Offer>, hide_base: Option<HideFilter>) -> Self {
        let top_names = top.slices().into_iter().map(|s| s.name).collect();
        Self {
            top,
            base,
            top_names,
            hide_base,
        }
    }

    /// Creates an overlay where `top` shadows matching names in `base`.
    pub fn new(top: Box<dyn Offer>, base: Box<dyn Offer>) -> Self {
        Self::build(top, base, None)
    }

    /// Creates an overlay with a filter hiding extra `base` tensors.
    pub fn with_filter(
        top: Box<dyn Offer>,
        base: Box<dyn Offer>,
        hide_base: impl Fn(&str, &std::collections::HashSet<String>) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self::build(top, base, Some(Box::new(hide_base)))
    }

    fn pick(&self, name: &str) -> &dyn Offer {
        if self.top_names.contains(name) {
            self.top.as_ref()
        } else {
            self.base.as_ref()
        }
    }
}

macro_rules! fwd_pick {
    ($($fn:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {$(
        fn $fn(&self, name: &str $(, $arg: $ty)*) -> $ret {
            self.pick(name).$fn(name $(, $arg)*)
        }
    )+};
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
    fwd_pick! {
        mixed_widths() -> Option<Vec<u32>>;
        is_decoded_float() -> bool;
        floats() -> Result<Vec<f32>, Error>;
        float_rows(rows: (usize, usize)) -> Result<Vec<f32>, Error>;
        packed() -> Result<Vec<u8>, Error>;
        i64s() -> Result<Vec<i64>, Error>;
        filed() -> Option<std::sync::Arc<dyn tessera_engine::Filed>>;
        raw_span() -> Result<Option<RawSpan>, Error>;
        packed_rows(rows: (usize, usize)) -> Result<Vec<u8>, Error>;
        packed_share(rows: (usize, usize)) -> Result<Vec<u8>, Error>;
        packed_axis(axis: u32, range: (usize, usize)) -> Result<Vec<u8>, Error>;
        packed_axes(axis0: (usize, usize), inner: (u32, usize, usize)) -> Result<Vec<u8>, Error>;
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

/// Host-computed f32 tensors by name.
#[derive(Default)]
pub struct Floats(std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Floats {
    /// Adds `values` as `name` with `shape`.
    pub fn with(mut self, name: &str, shape: Vec<usize>, values: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        self.0.insert(name.to_string(), (shape, values));
        self
    }

    fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>), Error> {
        self.0
            .get(name)
            .ok_or_else(|| Error::DType(format!("{name}: not a host tensor")))
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Offer for Floats {
    fn slices(&self) -> Vec<Slice> {
        let mut out = Vec::new();
        for (name, (shape, _)) in &self.0 {
            out.push(Slice::new(name.clone(), shape.clone(), Stored::F32));
        }
        out
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Ok(self.get(name)?.1.clone())
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Ok(f32_bytes(&self.get(name)?.1))
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, Error> {
        let (shape, v) = self.get(name)?;
        let stride: usize = shape[1..].iter().product();
        let range = first * stride..(first + count) * stride;
        let rows = v.get(range).ok_or_else(|| {
            Error::DType(format!("{name}: rows {first}+{count} out of {}", shape[0]))
        })?;
        Ok(f32_bytes(rows))
    }
}
