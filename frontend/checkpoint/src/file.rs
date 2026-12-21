//! One safetensors file: a JSON header, then tensor bytes.

use crate::offer::{self, Offer, Slice, Stored};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;
use tessera_engine::{Filed, Reads};
use tessera_http::client::{Range, RangeError, get_range};
use tessera_pagecache::{Disk, Span};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint: {0}")]
    Io(#[from] io::Error),
    /// A failed range request.
    #[error("checkpoint over http: {0}")]
    Net(String),
    /// The file breaks the format's rules.
    #[error("checkpoint format: {0}")]
    Format(String),
    #[error("no tensor named {0}")]
    Missing(String),
    /// An element type this reader cannot widen to f32.
    #[error("unsupported element type: {0}")]
    DType(String),
}

fn format(e: impl fmt::Display) -> Error {
    Error::Format(e.to_string())
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    /// Byte range, counted from the end of the header.
    data_offsets: [u64; 2],
}

/// Where the bytes live.
enum Backing {
    Disk(Arc<Disk>),
    /// Read by range requests.
    Web(String),
    /// Held in memory.
    Memory(Arc<[u8]>),
}

/// The header pad in exlr8 files: one request reads it.
const HEADER_PAD: u64 = 65_536;
const MAX_REMOTE_HEADER: u64 = 128 << 20;

pub struct File {
    backing: Backing,
    /// Where tensor bytes start.
    data: u64,
    reads: Reads,
    entries: BTreeMap<String, Entry>,
    /// The header's `__metadata__` strings.
    meta: BTreeMap<String, String>,
}

/// How a safetensors dtype name lies in the file.
fn stored(dtype: &str) -> Stored {
    match dtype {
        "F32" => Stored::F32,
        "BF16" => Stored::BF16,
        "F16" => Stored::F16,
        _ => Stored::Other,
    }
}

/// Whether a safetensors dtype is a two-byte float.
fn half(dtype: &str) -> bool {
    matches!(dtype, "BF16" | "F16")
}

/// Bytes in `start..start + len` of `url`.
fn fetch(url: &str, start: u64, len: u64, exact: bool) -> Result<Range, Error> {
    get_range(url, start, len, exact)?.ok_or_else(|| Error::Net(format!("{url}: status 404")))
}

impl From<RangeError> for Error {
    fn from(e: RangeError) -> Self {
        match e {
            RangeError::Io(e) => Error::Io(e),
            RangeError::Net(m) => Error::Net(m),
        }
    }
}

impl File {
    pub fn open(path: &Path) -> Result<Self, Error> {
        Self::open_with(path, tessera_frontend_settings::current_reads())
    }

    /// Opens `path` using `reads` for disk reads.
    pub fn open_with(path: &Path, reads: Reads) -> Result<Self, Error> {
        let mut file = fs::File::open(path)?;
        let size = file.metadata()?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        let len = u64::from_le_bytes(len);
        if len > size.saturating_sub(8) {
            return Err(format(format_args!("a {len}-byte header in {size} bytes")));
        }
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header)?;
        let disk = Disk::new(path, file);
        Self::parse(Backing::Disk(Arc::new(disk)), &header, size, reads)
    }

    /// Parses an in-memory safetensors buffer.
    pub fn from_memory(bytes: Vec<u8>) -> Result<Self, Error> {
        let size = bytes.len() as u64;
        if size < 8 {
            return Err(format(format_args!("a {size}-byte header")));
        }
        let len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        if len > size - 8 {
            return Err(format(format_args!("a {len}-byte header in {size} bytes")));
        }
        let mem: Arc<[u8]> = bytes.into();
        let hdr = &mem[8..8 + len as usize];
        Self::parse(Backing::Memory(Arc::clone(&mem)), hdr, size, Reads::Cached)
    }

    /// The disk read mode used for this file.
    #[cfg(test)]
    pub(crate) fn reads(&self) -> Reads {
        self.reads
    }

    /// A remote file, or `None` when the server returns 404.
    pub fn remote_opt(url: &str) -> Result<Option<Self>, Error> {
        let Some(chunk) = get_range(url, 0, HEADER_PAD, false)? else {
            return Ok(None);
        };
        Self::from_remote(url, chunk).map(Some)
    }

    fn from_remote(url: &str, chunk: Range) -> Result<Self, Error> {
        let Range {
            mut bytes,
            mut total,
        } = chunk;
        if bytes.len() < 8 {
            return Err(format(format_args!("a {}-byte remote header", bytes.len())));
        }
        let len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        let need = len
            .checked_add(8)
            .ok_or_else(|| format("header length overflow"))?;
        if let Some(size) = total
            && need > size
        {
            return Err(format(format_args!("a {len}-byte header in {size} bytes")));
        }
        if len > MAX_REMOTE_HEADER || usize::try_from(need).is_err() {
            return Err(format(format_args!("remote header too large: {len} bytes")));
        }
        if need > bytes.len() as u64 {
            let have = bytes.len() as u64;
            let rest = fetch(url, have, need - have, true)?;
            if let Some(size) = rest.total {
                if let Some(prev) = total
                    && prev != size
                {
                    return Err(Error::Net(format!(
                        "{url}: file size changed {prev} != {size}"
                    )));
                }
                total = Some(size);
            }
            bytes.extend(rest.bytes);
        }
        let size = total.unwrap_or(u64::MAX);
        Self::parse(
            Backing::Web(url.into()),
            &bytes[8..need as usize],
            size,
            Reads::Cached,
        )
    }

    fn parse(backing: Backing, header: &[u8], size: u64, reads: Reads) -> Result<Self, Error> {
        let len = header.len() as u64;
        let mut all: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(header).map_err(format)?;
        let meta = match all.remove("__metadata__") {
            Some(serde_json::Value::Null) | None => BTreeMap::new(),
            Some(m) => serde_json::from_value(m).map_err(format)?,
        };
        let data = 8 + len;
        let mut entries = BTreeMap::new();
        for (name, value) in all {
            let e: Entry = serde_json::from_value(value).map_err(format)?;
            let [start, end] = e.data_offsets;
            if start > end || end > size - data {
                return Err(format(format_args!("{name} lies outside the file")));
            }
            entries.insert(name, e);
        }
        Ok(Self {
            backing,
            data,
            reads,
            entries,
            meta,
        })
    }

    /// Bytes `start..end` of the tensor area.
    fn read(&self, start: u64, end: u64) -> Result<Vec<u8>, Error> {
        match &self.backing {
            Backing::Disk(disk) => {
                let mut bytes = vec![0u8; (end - start) as usize];
                disk.read(self.data + start, &mut bytes, self.reads)?;
                Ok(bytes)
            }
            Backing::Web(url) => Ok(fetch(url, self.data + start, end - start, true)?.bytes),
            Backing::Memory(m) => {
                Ok(m[(self.data + start) as usize..(self.data + end) as usize].to_vec())
            }
        }
    }

    fn entry(&self, name: &str) -> Result<&Entry, Error> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))
    }

    /// A `__metadata__` value.
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(String::as_str)
    }

    /// Every tensor name in this file, in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub fn dtype(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(|e| e.dtype.as_str())
    }

    /// Disk path, file byte offset and byte length of `name`.
    pub(crate) fn location(&self, name: &str) -> Option<(&Path, u64, u64)> {
        let e = self.entries.get(name)?;
        let Backing::Disk(disk) = &self.backing else {
            return None;
        };
        let [start, end] = e.data_offsets;
        Some((disk.path(), self.data + start, end - start))
    }

    /// File byte range `[start, end)` of `name`.
    pub fn data_range(&self, name: &str) -> Option<(u64, u64)> {
        let e = self.entries.get(name)?;
        let [start, end] = e.data_offsets;
        Some((self.data + start, self.data + end))
    }

    /// Whether `name` holds two-byte floats, read as their form.
    pub fn is_half(&self, name: &str) -> bool {
        self.entries.get(name).is_some_and(|e| half(&e.dtype))
    }

    /// An `I64` or `I32` tensor's values, in little-endian order.
    pub fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let e = self.entry(name)?;
        let bytes = self.bytes(name)?;
        match e.dtype.as_str() {
            "I64" => Ok(offer::words(&bytes, i64::from_le_bytes)),
            "I32" => Ok(offer::words(&bytes, |b| i64::from(i32::from_le_bytes(b)))),
            other => Err(Error::DType(format!("{name} is {other}, not I64/I32"))),
        }
    }

    /// A tensor's bytes as stored.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, Error> {
        self.bytes_at(name, 0, None)
    }

    /// Byte length of tensor `name`.
    pub fn byte_len(&self, name: &str) -> Result<u64, Error> {
        let e = self.entry(name)?;
        Ok(e.data_offsets[1] - e.data_offsets[0])
    }

    /// Reads `dst.len()` bytes of `name` from `from` into `dst`.
    pub fn read_into(&self, name: &str, from: u64, dst: &mut [u8]) -> Result<(), Error> {
        self.read_slice(name, from, dst, false)
    }

    /// Reads `dst.len()` bytes of `name` on the calling thread.
    pub fn read_into_one(&self, name: &str, from: u64, dst: &mut [u8]) -> Result<(), Error> {
        self.read_slice(name, from, dst, true)
    }

    /// Maximum parallel reader threads for this file.
    pub fn max_readers(&self) -> usize {
        match &self.backing {
            Backing::Disk(disk) => disk.max_readers(),
            Backing::Web(_) | Backing::Memory(_) => 1,
        }
    }

    fn entry_span(&self, name: &str, from: u64, len: Option<u64>) -> Result<(u64, u64), Error> {
        let e = self.entry(name)?;
        let [start, end] = e.data_offsets;
        let at = start + from;
        let to = len.map_or(end, |n| at + n);
        if to > end {
            return Err(format(format_args!("{name}: bytes {from}.. past its end")));
        }
        Ok((at, to))
    }

    fn read_slice(&self, name: &str, from: u64, dst: &mut [u8], single: bool) -> Result<(), Error> {
        let (at, to) = self.entry_span(name, from, Some(dst.len() as u64))?;
        match &self.backing {
            Backing::Disk(disk) if single => disk.read_one(self.data + at, dst, self.reads)?,
            Backing::Disk(disk) => disk.read(self.data + at, dst, self.reads)?,
            Backing::Web(url) => {
                let chunk = fetch(url, self.data + at, dst.len() as u64, true)?;
                dst.copy_from_slice(&chunk.bytes);
            }
            Backing::Memory(m) => {
                dst.copy_from_slice(&m[(self.data + at) as usize..(self.data + to) as usize]);
            }
        }
        Ok(())
    }

    /// `len` bytes of a tensor from `from`, or the rest.
    pub fn bytes_at(&self, name: &str, from: u64, len: Option<u64>) -> Result<Vec<u8>, Error> {
        let (at, to) = self.entry_span(name, from, len)?;
        self.read(at, to)
    }

    /// A tensor's values, widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.floats_span(name, None)
    }

    fn floats_span(&self, name: &str, rows: Option<(usize, usize)>) -> Result<Vec<f32>, Error> {
        let e = self.entry(name)?;
        let unknown = || Error::DType(format!("{name} is {}", e.dtype));
        let kind = stored(&e.dtype);
        let width = match kind {
            k if k == Stored::F32 => 4,
            k if k == Stored::BF16 || k == Stored::F16 => 2,
            _ => return Err(unknown()),
        };
        let [start, end] = e.data_offsets;
        let total = e.shape.iter().product::<usize>();
        if end - start != total as u64 * width {
            return Err(format(format_args!("{name} has the wrong byte count")));
        }
        let (off, count) = match rows {
            None => (start, total),
            Some((first, want)) => {
                let n = *e.shape.first().unwrap_or(&0);
                if first.checked_add(want).is_none_or(|hi| hi > n) {
                    return Err(format(format_args!("{name}: rows past {n}")));
                }
                if want == 0 {
                    return Ok(Vec::new());
                }
                let stride = total / n;
                (start + (first * stride) as u64 * width, want * stride)
            }
        };
        #[cfg(target_endian = "little")]
        if kind == Stored::F32
            && let Backing::Disk(disk) = &self.backing
        {
            let mut out = vec![0.0f32; count];
            // SAFETY: every 4-byte pattern is a valid f32.
            let raw =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 4) };
            disk.read(self.data + off, raw, self.reads)?;
            return Ok(out);
        }
        let bytes = self.read(off, off + count as u64 * width)?;
        Ok(offer::widen_floats(kind, &bytes))
    }
}

impl Offer for File {
    fn slices(&self) -> Vec<Slice> {
        (self.entries.iter())
            .map(|(name, e)| Slice::new(name.clone(), e.shape.clone(), stored(&e.dtype)))
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        File::floats(self, name)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        self.floats_span(name, Some(rows))
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.entries.get(name) {
            Some(e) if half(&e.dtype) => self.bytes(name),
            Some(_) => Err(Error::DType(format!("{name} holds floats, not a form"))),
            None => Err(Error::Missing(name.into())),
        }
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, Error> {
        let e = self.entry(name)?;
        if !half(&e.dtype) {
            return Err(Error::DType(format!("{name} cannot be read in rows")));
        }
        let rows = *e.shape.first().unwrap_or(&0);
        if rows == 0 {
            return Ok(Vec::new());
        }
        let elems: usize = e.shape.iter().product();
        let stride = (2 * elems / rows) as u64;
        self.bytes_at(name, first as u64 * stride, Some(count as u64 * stride))
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        offer::packed_share(self, name, rows)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        File::i64s(self, name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        let e = self.entries.get(name)?;
        let Backing::Disk(disk) = &self.backing else {
            return None;
        };
        let [start, end] = e.data_offsets;
        Some(Arc::new(Span {
            disk: disk.clone(),
            at: self.data + start,
            bytes: (end - start) as usize,
        }))
    }

    fn raw_span(&self, name: &str) -> Result<Option<crate::RawSpan>, Error> {
        let (Some((p, offset, bytes)), Some(dt), Some(sh)) =
            (self.location(name), self.dtype(name), self.shape(name))
        else {
            return Ok(None);
        };
        let file = match &self.backing {
            Backing::Disk(disk) => Some(Arc::new(disk.open_pinned()?)),
            Backing::Web(_) | Backing::Memory(_) => None,
        };
        Ok(Some(crate::RawSpan {
            path: p.to_path_buf(),
            file,
            offset,
            bytes,
            dtype: dt.to_string(),
            shape: sh.to_vec(),
        }))
    }

    fn origin(&self) -> Option<String> {
        match &self.backing {
            Backing::Disk(disk) => Some(disk.path().display().to_string()),
            Backing::Web(url) => Some(url.clone()),
            Backing::Memory(_) => None,
        }
    }

    fn max_readers(&self) -> usize {
        File::max_readers(self)
    }
}

pub type ShardOverrides = HashMap<String, (Arc<File>, String)>;

/// One safetensors file, or a split one's shards.
pub struct Shards {
    files: Vec<(String, Arc<File>)>,
    overrides: ShardOverrides,
}

impl Shards {
    /// Every `.safetensors` file in `dir`, in name order.
    pub fn open(dir: &Path) -> Result<Self, Error> {
        Self::open_with(dir, tessera_frontend_settings::current_reads())
    }

    /// Every `.safetensors` file in `dir`, using `reads`.
    pub fn open_with(dir: &Path, reads: Reads) -> Result<Self, Error> {
        let mut paths: Vec<_> = (std::fs::read_dir(dir)?.flatten())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Missing(format!("{}/*.safetensors", dir.display())));
        }
        let files = paths.iter().map(|p| File::open_with(p, reads));
        Ok(Self::from_files(files.collect::<Result<_, _>>()?))
    }

    /// The file holding `name`, and its local key.
    fn holding<'a, 's: 'a>(&'s self, name: &'a str) -> Result<(&'s File, &'a str), Error> {
        if let Some((f, key)) = self.overrides.get(name) {
            return Ok((f.as_ref(), key.as_str()));
        }
        let find = |(p, f): &'s (String, Arc<File>)| {
            let local = name.strip_prefix(p.as_str())?;
            f.shape(local).map(|_| (f.as_ref(), local))
        };
        self.files
            .iter()
            .find_map(find)
            .ok_or_else(|| Error::Missing(name.into()))
    }

    pub fn from_files(files: Vec<File>) -> Self {
        let f = files
            .into_iter()
            .map(|f| (String::new(), Arc::new(f)))
            .collect();
        Self {
            files: f,
            overrides: HashMap::new(),
        }
    }

    pub fn from_prefixed(files: Vec<(String, Arc<File>)>, overrides: ShardOverrides) -> Self {
        Self { files, overrides }
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.holding(name).ok().and_then(|(f, l)| f.shape(l))
    }

    pub fn dtype(&self, name: &str) -> Option<&str> {
        self.holding(name).ok().and_then(|(f, l)| f.dtype(l))
    }

    /// A `__metadata__` value from the file holding `name`.
    pub fn meta(&self, name: &str, key: &str) -> Option<&str> {
        self.holding(name).ok().and_then(|(f, _)| f.meta(key))
    }

    /// Disk path, file byte offset and byte length of `name`.
    pub fn location(&self, name: &str) -> Option<(&Path, u64, u64)> {
        self.holding(name).ok().and_then(|(f, l)| f.location(l))
    }

    pub(crate) fn bytes_at(
        &self,
        name: &str,
        from: u64,
        len: Option<u64>,
    ) -> Result<Vec<u8>, Error> {
        let (f, local) = self.holding(name)?;
        f.bytes_at(local, from, len)
    }
}

macro_rules! fwd_shard {
    ($($fn:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {$(
        fn $fn(&self, name: &str $(, $arg: $ty)*) -> $ret {
            let (f, local) = self.holding(name)?;
            Offer::$fn(f, local $(, $arg)*)
        }
    )+};
}

impl Offer for Shards {
    fn slices(&self) -> Vec<Slice> {
        let mut out = Vec::new();
        for (p, f) in &self.files {
            for mut s in f.slices() {
                if !p.is_empty() {
                    s.name = format!("{p}{}", s.name);
                }
                out.push(s);
            }
        }
        out
    }

    fwd_shard! {
        floats() -> Result<Vec<f32>, Error>;
        float_rows(rows: (usize, usize)) -> Result<Vec<f32>, Error>;
        packed() -> Result<Vec<u8>, Error>;
        packed_rows(rows: (usize, usize)) -> Result<Vec<u8>, Error>;
        packed_share(rows: (usize, usize)) -> Result<Vec<u8>, Error>;
        i64s() -> Result<Vec<i64>, Error>;
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.holding(name).ok().and_then(|(f, l)| f.filed(l))
    }

    fn raw_span(&self, name: &str) -> Result<Option<crate::RawSpan>, Error> {
        match self.holding(name) {
            Ok((file, local)) => file.raw_span(local),
            Err(_) => Ok(None),
        }
    }

    fn origin(&self) -> Option<String> {
        let (_, first) = self.files.first()?;
        if self.files.len() == 1 {
            return first.origin();
        }
        match &first.backing {
            Backing::Disk(disk) => {
                let dir = disk.path().parent().unwrap_or(disk.path());
                Some(format!("{} ({} shards)", dir.display(), self.files.len()))
            }
            Backing::Web(url) => Some(url.clone()),
            Backing::Memory(_) => None,
        }
    }

    fn max_readers(&self) -> usize {
        self.files.first().map_or(1, |(_, f)| f.max_readers())
    }
}

/// True if `path` is a FITQ file or folder.
pub fn is_fitq_release(path: &Path) -> bool {
    if path.is_file() {
        return path.extension().and_then(|e| e.to_str()) == Some("fitq");
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("fitq") {
            return true;
        }
    }
    false
}

fn open_file(path: &Path, _: Option<&str>, reads: Reads) -> Option<Result<Box<dyn Offer>, Error>> {
    let is_st = path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("safetensors");
    is_st.then(|| crate::quant::wrap_file(path, File::open_with(path, reads)?))
}

fn open_shards(
    path: &Path,
    _: Option<&str>,
    reads: Reads,
) -> Option<Result<Box<dyn Offer>, Error>> {
    (!path.is_file()).then(|| {
        if crate::is_exlr8_release(path) {
            return Err(Error::Format(format!(
                "{}: exlr8 release: link tessera-exlr8",
                path.display()
            )));
        }
        if crate::is_fitq_release(path) {
            return Err(Error::Format(format!(
                "{}: fitq release: link tessera-fitq",
                path.display()
            )));
        }
        crate::quant::wrap(path, Shards::open_with(path, reads)?)
    })
}

crate::loader!(crate::SPECIFIC, open_file);
crate::loader!(crate::FALLBACK, open_shards);
