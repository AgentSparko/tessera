//! A GGUF header and tensor bytes read on demand.

use crate::Error;
use crate::offer::{Offer, Slice, Stored};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use tessera_engine::block;
use tessera_engine::kv::file_at::FileExt;
use tessera_engine::rocmfpx;
use tessera_engine::storage::{self, Form};

#[derive(Clone, Debug, PartialEq)]
pub enum Meta {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Meta>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q8_0,
    Q4_0RocmFp4,
    Q4_0RocmFp4Fast,
    Q2_0RocmFpX,
}

fn format(message: impl ToString) -> Error {
    Error::Format(message.to_string())
}

fn align_up(n: u64, alignment: u64) -> Result<u64, Error> {
    n.checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .ok_or_else(|| format("GGUF alignment overflow"))
}

/// Checks that `left` bytes from `at` are zero.
fn check_zeros(file: &File, mut at: u64, mut left: u64, why: &str) -> Result<(), Error> {
    let mut buf = [0u8; 4096];
    while left > 0 {
        let n = (left as usize).min(buf.len());
        file.read_exact_at(&mut buf[..n], at).map_err(format)?;
        if buf[..n].iter().any(|&b| b != 0) {
            return Err(format(why));
        }
        at += n as u64;
        left -= n as u64;
    }
    Ok(())
}

/// Rejects gaps, non-zero padding, and trailing GGUF bytes.
fn check_layout(
    file: &File,
    (end, data, available, alignment): (u64, u64, u64, u64),
    entries: &BTreeMap<String, Entry>,
) -> Result<(), Error> {
    check_zeros(file, end, data - end, "non-zero GGUF alignment padding")?;
    let mut spans = Vec::with_capacity(entries.len());
    for (name, entry) in entries {
        if entry.offset % alignment != 0 {
            return Err(format(format!("{name} is not aligned in GGUF")));
        }
        let span_end = entry
            .offset
            .checked_add(entry.bytes as u64)
            .filter(|&e| e <= available)
            .ok_or_else(|| format(format!("{name} lies outside the GGUF file")))?;
        spans.push((entry.offset, span_end));
    }
    spans.sort_unstable();
    let mut cursor = 0u64;
    for (start, span_end) in spans {
        if start < cursor {
            cursor = cursor.max(span_end);
            continue;
        }
        let aligned = align_up(cursor, alignment)?;
        if start > aligned {
            return Err(format("unexpected gap between GGUF tensors"));
        }
        if start > cursor {
            check_zeros(
                file,
                data + cursor,
                start - cursor,
                "non-zero GGUF alignment padding",
            )?;
        }
        cursor = span_end;
    }
    let aligned_end = align_up(cursor, alignment)?;
    if available > aligned_end {
        return Err(format("trailing bytes after GGUF tensors"));
    }
    if available > cursor {
        check_zeros(
            file,
            data + cursor,
            available - cursor,
            "non-zero trailing GGUF bytes",
        )?;
    }
    Ok(())
}

impl GgufType {
    fn parse(id: u32, name: &str) -> Result<Self, Error> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::BF16),
            100 => Ok(Self::Q4_0RocmFp4),
            101 => Ok(Self::Q4_0RocmFp4Fast),
            107 => Err(Error::DType(format!(
                "{name}: GGUF type 107 (ambiguous legacy ROCmFP2) is refused; retag to type 111"
            ))),
            111 => Ok(Self::Q2_0RocmFpX),
            _ => Err(Error::DType(format!("{name}: GGUF type {id}"))),
        }
    }

    pub(crate) fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::BF16 => 30,
            Self::Q4_0RocmFp4 => 100,
            Self::Q4_0RocmFp4Fast => 101,
            Self::Q2_0RocmFpX => 111,
        }
    }

    fn bytes(self, elements: usize) -> Result<usize, Error> {
        let of = |form: &dyn Form| (form.block(), form.bytes(form.block()));
        let (block, bytes) = match self {
            Self::F32 => of(&storage::F32),
            Self::F16 => (1, size_of::<tessera_engine::F16>()),
            Self::BF16 => (1, size_of::<tessera_engine::Bf16>()),
            Self::Q4_0 => of(&block::Q4_0),
            Self::Q8_0 => of(&block::Q8_0),
            Self::Q4_0RocmFp4 => of(&rocmfpx::ROCMFP4),
            Self::Q4_0RocmFp4Fast => of(&rocmfpx::ROCMFP4_FAST),
            Self::Q2_0RocmFpX => of(&rocmfpx::ROCMFP2),
        };
        if !elements.is_multiple_of(block) {
            return Err(format("incomplete GGUF block"));
        }
        (elements / block)
            .checked_mul(bytes)
            .ok_or_else(|| format("GGUF byte count overflow"))
    }
}

struct Reader {
    file: BufReader<File>,
    left: u64,
}

impl Reader {
    fn read(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        self.left = self
            .left
            .checked_sub(bytes.len() as u64)
            .ok_or_else(|| format("truncated GGUF header"))?;
        self.file.read_exact(bytes).map_err(format)
    }

    fn number<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.number()?))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.number()?))
    }

    fn count(&mut self, minimum: u64) -> Result<usize, Error> {
        let n = self.u64()?;
        if n > self.left / minimum {
            return Err(format("GGUF count exceeds file size"));
        }
        usize::try_from(n).map_err(format)
    }

    fn string(&mut self) -> Result<String, Error> {
        let n = self.count(1)?;
        let mut bytes = vec![0; n];
        self.read(&mut bytes)?;
        String::from_utf8(bytes).map_err(format)
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<Meta, Error> {
        Ok(match ty {
            0 => Meta::U8(self.number::<1>()?[0]),
            1 => Meta::I8(self.number::<1>()?[0] as i8),
            2 => Meta::U16(u16::from_le_bytes(self.number()?)),
            3 => Meta::I16(i16::from_le_bytes(self.number()?)),
            4 => Meta::U32(self.u32()?),
            5 => Meta::I32(i32::from_le_bytes(self.number()?)),
            6 => Meta::F32(f32::from_le_bytes(self.number()?)),
            7 => Meta::Bool(match self.number::<1>()?[0] {
                0 => false,
                1 => true,
                _ => return Err(format("invalid GGUF boolean")),
            }),
            8 => Meta::Str(self.string()?),
            9 => {
                if depth >= 64 {
                    return Err(format("GGUF arrays are nested too deeply"));
                }
                let elem = self.u32()?;
                let minimum = match elem {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8 | 10..=12 => 8,
                    9 => 12,
                    _ => return Err(format("invalid GGUF array type")),
                };
                let n = self.count(minimum)?;
                Meta::Array(
                    (0..n)
                        .map(|_| self.value(elem, depth + 1))
                        .collect::<Result<_, _>>()?,
                )
            }
            10 => Meta::U64(self.u64()?),
            11 => Meta::I64(i64::from_le_bytes(self.number()?)),
            12 => Meta::F64(f64::from_le_bytes(self.number()?)),
            _ => return Err(format(format!("invalid GGUF metadata type {ty}"))),
        })
    }

    fn entry(&mut self) -> Result<(String, Entry), Error> {
        let name = self.string()?;
        let rank = self.u32()?;
        if u64::from(rank) > self.left / 8 {
            return Err(format("GGUF rank exceeds file size"));
        }
        let mut dims = Vec::new();
        let mut elements = 1usize;
        for _ in 0..rank {
            let dim = self.u64()?;
            elements = elements
                .checked_mul(usize::try_from(dim).map_err(format)?)
                .ok_or_else(|| format("GGUF dimensions overflow"))?;
            dims.push(dim);
        }
        let ty = GgufType::parse(self.u32()?, &name)?;
        let offset = self.u64()?;
        let bytes = ty.bytes(elements)?;
        Ok((
            name,
            Entry {
                dims,
                elements,
                ty,
                offset,
                bytes,
            },
        ))
    }
}

struct Entry {
    dims: Vec<u64>,
    elements: usize,
    ty: GgufType,
    offset: u64,
    bytes: usize,
}

pub struct Gguf {
    path: PathBuf,
    file: File,
    data: u64,
    metadata: BTreeMap<String, Meta>,
    entries: BTreeMap<String, Entry>,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut reader = Reader {
            file: BufReader::new(file),
            left: size,
        };
        if reader.number::<4>()? != *b"GGUF" {
            return Err(format("invalid GGUF magic"));
        }
        if !matches!(reader.u32()?, 2 | 3) {
            return Err(format("unsupported GGUF version"));
        }
        let tensors = reader.count(24)?;
        let pairs = reader.count(12)?;
        let mut metadata = BTreeMap::new();
        for _ in 0..pairs {
            let key = reader.string()?;
            let ty = reader.u32()?;
            if metadata.insert(key, reader.value(ty, 0)?).is_some() {
                return Err(format("duplicate GGUF metadata key"));
            }
        }
        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(Meta::U32(n)) => u64::from(*n),
            Some(Meta::U64(n)) => *n,
            _ => return Err(format("invalid GGUF alignment type")),
        };
        if !alignment.is_power_of_two() {
            return Err(format("invalid GGUF alignment"));
        }
        let mut entries = BTreeMap::new();
        for _ in 0..tensors {
            let (name, entry) = reader.entry()?;
            if entries.insert(name, entry).is_some() {
                return Err(format("duplicate GGUF tensor name"));
            }
        }
        let end = size - reader.left;
        let data = align_up(end, alignment)?;
        let available = size
            .checked_sub(data)
            .ok_or_else(|| format("truncated GGUF data"))?;
        let file = reader.file.into_inner();
        check_layout(&file, (end, data, available, alignment), &entries)?;
        tessera_pagecache::evict_cache(&file);
        Ok(Self {
            path: path.to_path_buf(),
            file,
            data,
            metadata,
            entries,
        })
    }

    pub fn meta(&self, key: &str) -> Option<&Meta> {
        self.metadata.get(key)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.meta(key)? {
            Meta::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        match self.meta(key)? {
            Meta::U32(n) => Some(u64::from(*n)),
            Meta::U64(n) => Some(*n),
            Meta::I32(n) => u64::try_from(*n).ok(),
            Meta::I64(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        match self.meta(key)? {
            Meta::F32(n) => Some(*n),
            Meta::F64(n) => Some(*n as f32),
            _ => None,
        }
    }

    pub fn strs(&self, key: &str) -> Option<Vec<&str>> {
        let Meta::Array(values) = self.meta(key)? else {
            return None;
        };
        values
            .iter()
            .map(|v| match v {
                Meta::Str(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    pub fn u32s(&self, key: &str) -> Option<Vec<u32>> {
        let Meta::Array(values) = self.meta(key)? else {
            return None;
        };
        values
            .iter()
            .map(|v| match v {
                Meta::U32(n) => Some(*n),
                Meta::I32(n) => u32::try_from(*n).ok(),
                _ => None,
            })
            .collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn entry(&self, name: &str) -> Result<&Entry, Error> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))
    }

    pub fn dims(&self, name: &str) -> Result<&[u64], Error> {
        Ok(&self.entry(name)?.dims)
    }

    pub fn elements(&self, name: &str) -> Result<usize, Error> {
        Ok(self.entry(name)?.elements)
    }

    pub fn tensor_type(&self, name: &str) -> Result<GgufType, Error> {
        Ok(self.entry(name)?.ty)
    }

    pub fn bytes(&self, name: &str) -> Result<(GgufType, usize, Vec<u8>), Error> {
        let entry = self.entry(name)?;
        let mut bytes = vec![0; entry.bytes];
        self.file
            .read_exact_at(&mut bytes, self.data + entry.offset)
            .map_err(format)?;
        tessera_pagecache::evict_cache(&self.file);
        Ok((entry.ty, entry.elements, bytes))
    }

    /// Whether two tensors have the same type and bytes.
    pub fn same_bytes(&self, a: &str, b: &str) -> Result<bool, Error> {
        let (ea, eb) = (self.entry(a)?, self.entry(b)?);
        if ea.ty != eb.ty || ea.elements != eb.elements || ea.bytes != eb.bytes {
            return Ok(false);
        }
        if ea.offset == eb.offset {
            return Ok(true);
        }
        const CHUNK: usize = 64 << 10;
        let (mut ba, mut bb) = (vec![0u8; CHUNK], vec![0u8; CHUNK]);
        let mut off = 0usize;
        let mut same = true;
        while off < ea.bytes {
            let n = CHUNK.min(ea.bytes - off);
            let at = self.data + off as u64;
            self.file
                .read_exact_at(&mut ba[..n], at + ea.offset)
                .map_err(format)?;
            self.file
                .read_exact_at(&mut bb[..n], at + eb.offset)
                .map_err(format)?;
            if ba[..n] != bb[..n] {
                same = false;
                break;
            }
            off += n;
        }
        tessera_pagecache::evict_cache(&self.file);
        Ok(same)
    }

    fn bytes_rows(
        &self,
        name: &str,
        (first, count): (usize, usize),
    ) -> Result<(GgufType, Vec<u8>), Error> {
        let entry = self.entry(name)?;
        let rows = *entry.dims.last().unwrap_or(&0) as usize;
        if first.checked_add(count).is_none_or(|hi| hi > rows) {
            return Err(format(format_args!("{name}: rows past {rows}")));
        }
        if count == 0 || entry.bytes == 0 {
            return Ok((entry.ty, Vec::new()));
        }
        let block = match entry.ty {
            GgufType::Q4_0
            | GgufType::Q8_0
            | GgufType::Q4_0RocmFp4
            | GgufType::Q4_0RocmFp4Fast
            | GgufType::Q2_0RocmFpX => 32,
            _ => 1,
        };
        if !entry.bytes.is_multiple_of(rows)
            || !entry.elements.is_multiple_of(rows)
            || !(entry.elements / rows).is_multiple_of(block)
        {
            return Err(Error::DType(format!("{name} cannot be read in rows")));
        }
        let stride = entry.bytes / rows;
        let mut bytes = vec![0; count * stride];
        let at = self.data + entry.offset + (first * stride) as u64;
        self.file.read_exact_at(&mut bytes, at).map_err(format)?;
        tessera_pagecache::evict_cache(&self.file);
        Ok((entry.ty, bytes))
    }

    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let rows = self.entry(name)?.dims.last().copied().unwrap_or(1) as usize;
        self.float_rows_inner(name, (0, rows))
    }

    fn float_rows_inner(
        &self,
        name: &str,
        (first, count): (usize, usize),
    ) -> Result<Vec<f32>, Error> {
        let entry = self.entry(name)?;
        match entry.ty {
            GgufType::F32 | GgufType::F16 | GgufType::BF16 => {}
            ty => return Err(Error::DType(format!("{name}: {ty:?} is packed"))),
        }
        let rows = entry.dims.last().copied().unwrap_or(1) as usize;
        if first.checked_add(count).is_none_or(|hi| hi > rows) {
            return Err(format(format_args!("{name}: rows past {rows}")));
        }
        if count == 0 || entry.bytes == 0 {
            return Ok(Vec::new());
        }
        let stride = entry.bytes / rows;
        let at = self.data + entry.offset + (first * stride) as u64;
        #[cfg(target_endian = "little")]
        if entry.ty == GgufType::F32 {
            let elems = (count * stride) / 4;
            let mut out = vec![0.0f32; elems];
            // SAFETY: every 4-byte pattern is a valid f32.
            let raw =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), elems * 4) };
            self.file.read_exact_at(raw, at).map_err(format)?;
            tessera_pagecache::evict_cache(&self.file);
            return Ok(out);
        }
        let mut bytes = vec![0; count * stride];
        self.file.read_exact_at(&mut bytes, at).map_err(format)?;
        tessera_pagecache::evict_cache(&self.file);
        let kind = match entry.ty {
            GgufType::F32 => Stored::F32,
            GgufType::BF16 => Stored::BF16,
            _ => Stored::F16,
        };
        Ok(crate::offer::widen_floats(kind, &bytes))
    }
}

impl Offer for Gguf {
    /// GGUF puts the fastest axis first, a slice last.
    fn slices(&self) -> Vec<Slice> {
        let stored = |ty: GgufType| match ty {
            GgufType::F32 => Stored::F32,
            GgufType::F16 => Stored::F16,
            GgufType::BF16 => Stored::BF16,
            GgufType::Q8_0 => Stored::Form(&block::Q8_0),
            GgufType::Q4_0 => Stored::Form(&block::Q4_0),
            GgufType::Q4_0RocmFp4 => Stored::Form(&rocmfpx::ROCMFP4),
            GgufType::Q4_0RocmFp4Fast => Stored::Form(&rocmfpx::ROCMFP4_FAST),
            GgufType::Q2_0RocmFpX => Stored::Form(&rocmfpx::ROCMFP2),
        };
        (self.entries.iter())
            .map(|(name, e)| {
                let shape = e.dims.iter().rev().map(|d| *d as usize).collect();
                Slice::new(name.clone(), shape, stored(e.ty))
            })
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Gguf::floats(self, name)
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<f32>, Error> {
        self.float_rows_inner(name, rows)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.tensor_type(name)? {
            GgufType::F32 => Err(Error::DType(format!("{name} holds floats, not a form"))),
            _ => Ok(self.bytes(name)?.2),
        }
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.tensor_type(name)? {
            GgufType::F32 => Err(Error::DType(format!("{name} holds floats, not a form"))),
            _ => Ok(self.bytes_rows(name, rows)?.1),
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        crate::offer::packed_share(self, name, rows)
    }

    fn origin(&self) -> Option<String> {
        Some(self.path.display().to_string())
    }
}

fn open_gguf(
    path: &Path,
    _: Option<&str>,
    _: tessera_engine::Reads,
) -> Option<Result<Box<dyn Offer>, Error>> {
    path.is_file()
        .then(|| Ok(Box::new(Gguf::open(path)?) as Box<dyn Offer>))
}

crate::loader!(crate::FALLBACK, open_gguf);
