//! PyTorch zip checkpoints, read without running their pickles.

use crate::Error;
use crate::offer::{Offer, Slice, Stored};
use crate::pickle::{self, DType, MAX_PICKLE, Value, View};
use crate::zip::{self, Entry};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, F16};

/// A `torch.save` file. Nested dict keys join with `.`.
pub struct Torch {
    path: PathBuf,
    file: fs::File,
    size: u64,
    views: BTreeMap<String, (View, Entry)>,
    scalars: BTreeMap<String, f64>,
    strings: BTreeMap<String, String>,
    labels: BTreeMap<usize, String>,
}

/// Extracted tensors and metadata from a parsed pickle root.
#[derive(Default)]
struct Extracted {
    tensors: BTreeMap<String, View>,
    scalars: BTreeMap<String, f64>,
    strings: BTreeMap<String, String>,
    labels: BTreeMap<usize, String>,
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::Format(format!("torch: {what}"))
}

fn join_path(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.into()
    } else {
        format!("{prefix}.{key}")
    }
}

/// Extracts class index labels from a `names` dict or list.
fn read_labels(v: Value, labels: &mut BTreeMap<usize, String>) {
    match v {
        Value::Dict(pairs) => {
            for (k, val) in pairs {
                let id = match k {
                    Value::Int(n) if n >= 0 => Some(n as usize),
                    Value::Str(s) => s.parse().ok(),
                    _ => None,
                };
                if let (Some(i), Value::Str(label)) = (id, val) {
                    labels.insert(i, label);
                }
            }
        }
        Value::List(items) => {
            for (i, val) in items.into_iter().enumerate() {
                if let Value::Str(label) = val {
                    labels.insert(i, label);
                }
            }
        }
        _ => {}
    }
}

/// Records a scalar or string metadata leaf under `path`.
fn put_meta(path: String, v: Value, out: &mut Extracted) {
    match v {
        Value::Float(x) => _ = out.scalars.insert(path, x),
        Value::Int(n) => _ = out.scalars.insert(path, n as f64),
        Value::Bool(b) => _ = out.scalars.insert(path, f64::from(b)),
        Value::Str(s) => _ = out.strings.insert(path, s),
        _ => {}
    }
}

/// Extracts scalar and string metadata from a nested config dict.
fn read_meta(prefix: &str, v: Value, out: &mut Extracted) {
    match v {
        Value::Dict(pairs) => {
            for (k, val) in pairs {
                if let Value::Str(k) = k {
                    read_meta(&join_path(prefix, &k), val, out);
                }
            }
        }
        other if !prefix.is_empty() => put_meta(prefix.into(), other, out),
        _ => {}
    }
}

/// Walks a pickled `nn.Module` tree into dotted parameter names.
fn walk_module(prefix: &str, v: Value, out: &mut Extracted) {
    let Value::Object(pairs) = v else { return };
    for (k, val) in pairs {
        let Value::Str(key) = k else { continue };
        match (key.as_str(), val) {
            ("_parameters" | "_buffers", Value::Dict(items)) => {
                for (pk, pv) in items {
                    if let (Value::Str(name), Value::Tensor(view)) = (pk, pv) {
                        out.tensors.insert(join_path(prefix, &name), view);
                    }
                }
            }
            ("_modules", Value::Dict(mods)) => {
                for (mk, mv) in mods {
                    if let Value::Str(name) = mk {
                        walk_module(&join_path(prefix, &name), mv, out);
                    }
                }
            }
            ("names", v) if out.labels.is_empty() => read_labels(v, &mut out.labels),
            ("yaml", v) => read_meta("yaml", v, out),
            (other, v) if !other.starts_with('_') => put_meta(join_path(prefix, other), v, out),
            _ => {}
        }
    }
}

/// Extracts either an `nn.Module` checkpoint or a plain state dict.
fn extract(root: Value) -> Extracted {
    let mut out = Extracted::default();
    match root {
        obj @ Value::Object(_) => walk_module("", obj, &mut out),
        Value::Dict(pairs)
            if pairs.iter().any(|(k, v)| {
                matches!(k, Value::Str(s) if s == "ema" || s == "model")
                    && matches!(v, Value::Object(_))
            }) =>
        {
            let (mut ema, mut model) = (None, None);
            for (k, v) in pairs {
                let Value::Str(key) = k else { continue };
                match key.as_str() {
                    "ema" if matches!(v, Value::Object(_)) => ema = Some(v),
                    "model" if matches!(v, Value::Object(_)) => model = Some(v),
                    "version" | "date" => put_meta(key, v, &mut out),
                    _ => {}
                }
            }
            if let Some(chosen) = ema.or(model) {
                walk_module("", chosen, &mut out);
            }
        }
        other => flatten("", other, &mut out),
    }
    out
}

/// Tensors and numeric scalars under `name` in nested dicts.
fn flatten(name: &str, v: Value, out: &mut Extracted) {
    match v {
        Value::Tensor(view) => _ = out.tensors.insert(name.into(), view),
        Value::Float(x) if !name.is_empty() => _ = out.scalars.insert(name.into(), x),
        Value::Int(n) if !name.is_empty() => _ = out.scalars.insert(name.into(), n as f64),
        Value::Dict(pairs) => {
            for (k, v) in pairs {
                if let Value::Str(k) = k {
                    flatten(&join_path(name, &k), v, out);
                }
            }
        }
        Value::Tuple(items) => {
            for (i, v) in items.into_iter().enumerate() {
                flatten(&join_path(name, &i.to_string()), v, out);
            }
        }
        _ => {}
    }
}

fn stored(dtype: DType) -> Stored {
    match dtype {
        DType::F32 => Stored::F32,
        DType::F16 => Stored::F16,
        DType::Bf16 => Stored::BF16,
        _ => Stored::Other,
    }
}

/// The form of a two-byte float type.
fn half(dtype: DType) -> Option<&'static dyn Form> {
    match stored(dtype) {
        Stored::Form(f) if f.dtype().bytes() == 2 => Some(f),
        _ => None,
    }
}

/// Whether a view is contiguous in row-major order.
fn is_contiguous(view: &View) -> bool {
    if view.shape.len() != view.stride.len() {
        return false;
    }
    let mut step = 1u64;
    for (&dim, &stride) in view.shape.iter().zip(&view.stride).rev() {
        if dim > 1 {
            if stride != step {
                return false;
            }
            let Some(next) = step.checked_mul(dim as u64) else {
                return false;
            };
            step = next;
        }
    }
    true
}

/// Widens contiguous bytes of `dtype` into f32 values.
fn widen_contiguous(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    fn map<const N: usize>(b: &[u8], f: fn([u8; N]) -> f32) -> Vec<f32> {
        b.as_chunks::<N>().0.iter().copied().map(f).collect()
    }
    match dtype {
        DType::F64 => map(bytes, |c| f64::from_le_bytes(c) as f32),
        DType::F32 => map(bytes, f32::from_le_bytes),
        DType::F16 => F16::floats(bytes),
        DType::Bf16 => map(bytes, |c| {
            f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16)
        }),
        DType::I64 => map(bytes, |c| i64::from_le_bytes(c) as f32),
        DType::I32 => map(bytes, |c| i32::from_le_bytes(c) as f32),
        DType::I16 => map(bytes, |c| i16::from_le_bytes(c) as f32),
        DType::I8 => bytes.iter().map(|&b| b as i8 as f32).collect(),
        DType::U8 | DType::Bool => bytes.iter().map(|&b| f32::from(b)).collect(),
    }
}

/// Reads little-endian f32 values directly from `file`.
#[cfg(target_endian = "little")]
fn read_f32_direct(file: &fs::File, at: u64, count: usize, size: u64) -> Result<Vec<f32>, Error> {
    use tessera_engine::kv::file_at::FileExt;
    let len = (count as u64)
        .checked_mul(4)
        .ok_or_else(|| bad("byte length overflow"))?;
    if at.checked_add(len).is_none_or(|end| end > size) {
        return Err(bad("a range runs past the end"));
    }
    let mut out = vec![0.0f32; count];
    // SAFETY: `out` is initialized memory valid for byte writes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 4) };
    file.read_exact_at(bytes, at)?;
    Ok(out)
}

/// Visits strided element offsets in row-major order.
fn visit_strided(view: &View, first: u64, count: usize, mut take: impl FnMut(usize)) {
    let mut index = vec![0usize; view.shape.len()];
    for _ in 0..count {
        let mut at = view.offset - first;
        for (&i, &s) in index.iter().zip(&view.stride) {
            at += i as u64 * s;
        }
        take(at as usize);
        for axis in (0..index.len()).rev() {
            index[axis] += 1;
            if index[axis] < view.shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// One element at the start of `b`, as f32.
fn widen(dtype: DType, b: &[u8]) -> f32 {
    let two = || u16::from_le_bytes([b[0], b[1]]);
    match dtype {
        DType::F64 => f64::from_le_bytes(b[..8].try_into().expect("8 bytes")) as f32,
        DType::F32 => f32::from_le_bytes(b[..4].try_into().expect("4 bytes")),
        DType::F16 => f32::from(F16(two())),
        DType::Bf16 => f32::from(Bf16(two())),
        DType::I64 => i64::from_le_bytes(b[..8].try_into().expect("8 bytes")) as f32,
        DType::I32 => i32::from_le_bytes(b[..4].try_into().expect("4 bytes")) as f32,
        DType::I16 => two() as i16 as f32,
        DType::I8 => b[0] as i8 as f32,
        DType::U8 | DType::Bool => b[0] as f32,
    }
}

impl Torch {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = fs::File::open(path)?;
        let size = file.metadata()?.len();
        let entries = zip::entries(&file)?;
        let root = archive_root(&entries)?;
        let read = |name: &str, most: usize| -> Result<Option<Vec<u8>>, Error> {
            let Some(e) = entries.get(&format!("{root}/{name}")) else {
                return Ok(None);
            };
            if e.compressed {
                return Err(bad(format_args!("{name} is compressed")));
            }
            if e.len > most as u64 {
                return Err(bad(format_args!("{name} is too large")));
            }
            zip::read_at(&file, e.start, e.len, size).map(Some)
        };
        if let Some(order) = read("byteorder", 16)?
            && order != b"little"
        {
            return Err(bad("big-endian storages are unsupported"));
        }
        let has_data = entries
            .keys()
            .any(|n| n.starts_with(&format!("{root}/data/")));
        let is_ts = !has_data && entries.contains_key(&format!("{root}/constants.pkl"));
        let (pkl_name, dir) = match is_ts {
            true => ("constants.pkl", "constants"),
            false => ("data.pkl", "data"),
        };
        let pkl =
            read(pkl_name, MAX_PICKLE)?.ok_or_else(|| bad(format_args!("missing {pkl_name}")))?;
        let parsed = pickle::parse(&pkl)?;
        let extracted = if is_ts {
            let mut out = Extracted::default();
            flatten("constants", parsed, &mut out);
            out
        } else {
            extract(parsed)
        };
        let mut views = BTreeMap::new();
        for (name, view) in extracted.tensors {
            let s = &view.storage;
            let entry = entries.get(&format!("{root}/{dir}/{}", s.key));
            let entry = *entry.ok_or_else(|| bad(format_args!("no storage {}", s.key)))?;
            if entry.compressed {
                return Err(bad(format_args!("storage {} is compressed", s.key)));
            }
            if s.count.checked_mul(s.dtype.width()) != Some(entry.len) {
                return Err(bad(format_args!("storage {} has the wrong size", s.key)));
            }
            views.insert(name, (view, entry));
        }
        tessera_pagecache::evict_cache(&file);
        Ok(Self {
            path: path.to_path_buf(),
            file,
            size,
            views,
            scalars: extracted.scalars,
            strings: extracted.strings,
            labels: extracted.labels,
        })
    }

    fn read_bytes(&self, at: u64, len: u64) -> Result<Vec<u8>, Error> {
        let bytes = zip::read_at(&self.file, at, len, self.size)?;
        tessera_pagecache::evict_cache(&self.file);
        Ok(bytes)
    }

    fn row_span(view: &View, first: usize, count: usize) -> Result<Option<usize>, Error> {
        let rows = *view.shape.first().unwrap_or(&0);
        if rows == 0 || count == 0 {
            return Ok(None);
        }
        if first.checked_add(count).is_none_or(|end| end > rows) {
            return Err(bad("row slice runs past the end"));
        }
        Ok(Some(view.shape[1..].iter().product()))
    }

    fn read_row_bytes(
        &self,
        view: &View,
        entry: &zip::Entry,
        (first, count): (usize, usize),
    ) -> Result<Vec<u8>, Error> {
        let Some(row_elems) = Self::row_span(view, first, count)? else {
            return Ok(Vec::new());
        };
        let width = view.storage.dtype.width();
        let elems = count * row_elems;
        if is_contiguous(view) {
            let _ = view.end().ok_or_else(|| bad("a view overflows"))?;
            let off = entry.start + (view.offset + (first * row_elems) as u64) * width;
            return self.read_bytes(off, elems as u64 * width);
        }
        let sub = slice_rows(view, first, count)?;
        let end = sub.end().ok_or_else(|| bad("a view overflows"))?;
        let lo = sub.offset.min(end);
        let bytes = self.read_bytes(entry.start + lo * width, (end - lo) * width)?;
        let w = width as usize;
        let mut out = Vec::with_capacity(elems * w);
        visit_strided(&sub, lo, elems, |at| {
            out.extend_from_slice(&bytes[at * w..at * w + w]);
        });
        Ok(out)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.views.get(name).map(|(v, _)| v.shape.as_slice())
    }

    /// Numeric scalar stored at dotted `name`, if any.
    pub fn scalar(&self, name: &str) -> Option<f64> {
        self.scalars.get(name).copied()
    }

    /// String metadata stored at dotted `name`, if any.
    pub fn string(&self, name: &str) -> Option<&str> {
        self.strings.get(name).map(String::as_str)
    }

    /// Class labels mapped by index, if present.
    pub fn labels(&self) -> &BTreeMap<usize, String> {
        &self.labels
    }

    fn view(&self, name: &str) -> Result<(&View, &Entry), Error> {
        self.views
            .get(name)
            .map(|(v, e)| (v, e))
            .ok_or_else(|| Error::Missing(name.into()))
    }

    /// A tensor's values in row-major order, widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let (view, entry) = self.view(name)?;
        let count: usize = view.shape.iter().product();
        if count == 0 {
            return Ok(Vec::new());
        }
        let width = view.storage.dtype.width();
        let end = view.end().ok_or_else(|| bad("a view overflows"))?;
        let first = view.offset.min(end);
        let byte_start = entry.start + first * width;
        let byte_len = (end - first) * width;
        if is_contiguous(view) {
            #[cfg(target_endian = "little")]
            if view.storage.dtype == DType::F32 {
                let out = read_f32_direct(&self.file, byte_start, count, self.size)?;
                tessera_pagecache::evict_cache(&self.file);
                return Ok(out);
            }
            let bytes = self.read_bytes(byte_start, byte_len)?;
            return Ok(widen_contiguous(view.storage.dtype, &bytes));
        }
        let bytes = self.read_bytes(byte_start, byte_len)?;
        let mut out = Vec::with_capacity(count);
        let elem_w = width as usize;
        visit_strided(view, first, count, |at| {
            out.push(widen(view.storage.dtype, &bytes[at * elem_w..]));
        });
        Ok(out)
    }
}

impl Offer for Torch {
    fn slices(&self) -> Vec<Slice> {
        (self.views.iter())
            .map(|(name, (v, _))| Slice {
                name: name.clone(),
                shape: v.shape.clone(),
                stored: stored(v.storage.dtype),
            })
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Torch::floats(self, name)
    }

    fn float_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<f32>, Error> {
        let (view, entry) = self.view(name)?;
        #[cfg(target_endian = "little")]
        if view.storage.dtype == DType::F32 && is_contiguous(view) {
            let Some(row_elems) = Self::row_span(view, first, count)? else {
                return Ok(Vec::new());
            };
            let _ = view.end().ok_or_else(|| bad("a view overflows"))?;
            let off = entry.start + (view.offset + (first * row_elems) as u64) * 4;
            let out = read_f32_direct(&self.file, off, count * row_elems, self.size)?;
            tessera_pagecache::evict_cache(&self.file);
            return Ok(out);
        }
        let bytes = self.read_row_bytes(view, entry, (first, count))?;
        Ok(widen_contiguous(view.storage.dtype, &bytes))
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        let (view, entry) = self.view(name)?;
        if half(view.storage.dtype).is_none() {
            return Err(Error::DType(format!("{name} holds floats, not a form")));
        }
        let count: usize = view.shape.iter().product();
        if count == 0 {
            return Ok(Vec::new());
        }
        let end = view.end().ok_or_else(|| bad("a view overflows"))?;
        let first = view.offset.min(end);
        let byte_start = entry.start + first * 2;
        let byte_len = (end - first) * 2;
        if is_contiguous(view) {
            return self.read_bytes(byte_start, byte_len);
        }
        let bytes = self.read_bytes(byte_start, byte_len)?;
        let mut out = Vec::with_capacity(count * 2);
        visit_strided(view, first, count, |at| {
            out.extend_from_slice(&bytes[at * 2..at * 2 + 2]);
        });
        Ok(out)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        let (view, entry) = self.view(name)?;
        if half(view.storage.dtype).is_none() {
            return Err(Error::DType(format!("{name} cannot be read in rows")));
        }
        self.read_row_bytes(view, entry, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.packed_rows(name, rows) {
            Ok(bytes) => Ok(bytes),
            Err(Error::DType(_)) => self.packed(name),
            Err(e) => Err(e),
        }
    }

    fn origin(&self) -> Option<String> {
        Some(self.path.display().to_string())
    }
}

/// Sub-view covering axis-0 rows `first..first + count`.
fn slice_rows(view: &View, first: usize, count: usize) -> Result<View, Error> {
    let step = *view.stride.first().unwrap_or(&0);
    let offset = (first as u64)
        .checked_mul(step)
        .and_then(|d| view.offset.checked_add(d))
        .ok_or_else(|| bad("row slice overflows"))?;
    let mut sub = view.clone();
    sub.offset = offset;
    sub.shape[0] = count;
    Ok(sub)
}

/// Finds the single top-level directory containing the pickle.
fn archive_root(entries: &BTreeMap<String, Entry>) -> Result<String, Error> {
    let mut roots: Vec<&str> = entries
        .keys()
        .filter_map(|n| {
            n.strip_suffix("/data.pkl")
                .or_else(|| n.strip_suffix("/constants.pkl"))
        })
        .collect();
    roots.sort_unstable();
    roots.dedup();
    let [root] = roots.as_slice() else {
        return Err(bad("want one data.pkl or constants.pkl"));
    };
    if root.contains('/') || entries.keys().any(|n| !n.starts_with(&format!("{root}/"))) {
        return Err(bad("an entry lies outside the archive's directory"));
    }
    Ok((*root).to_string())
}

fn open_torch(
    path: &Path,
    _: Option<&str>,
    _: tessera_engine::Reads,
) -> Option<Result<Box<dyn Offer>, Error>> {
    let ext = path.extension().and_then(|e| e.to_str());
    let is_pt = path.is_file() && matches!(ext, Some("pt" | "pth" | "bin" | "ts"));
    is_pt.then(|| Ok(Box::new(Torch::open(path)?) as Box<dyn Offer>))
}

crate::loader!(crate::SPECIFIC, open_torch);
