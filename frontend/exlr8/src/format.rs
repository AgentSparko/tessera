//! exlr8 matrix formats: records and their decoders.

use crate::experts::width_tag;
use crate::overlay::View;
use crate::pack::{fp8_row_bf16, fp8_row_g128, pack_blocks, pack_turned};
use std::collections::BTreeMap;
use std::ops::Range;
use tessera_checkpoint::RawSpan;
use tessera_checkpoint::{Error, File};
use tessera_checkpoint::{e4m3_lut, narrow, words};
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};
use tessera_engine::{F16, block};

/// Record field 0: how the matrix is stored.
pub(crate) const TRELLIS: i64 = 1;
pub(crate) const INT4: i64 = 2;
pub(crate) const MXFP8: i64 = 3;
pub(crate) const FP8_BLOCK: i64 = 4;
pub(crate) const FP8_ROW: i64 = 5;
pub(crate) const BF16: i64 = 6;
pub(crate) const FP32: i64 = 7;
pub(crate) const ROWS: i64 = 9;
pub(crate) const INT2: i64 = 10;
/// `int8 gG`: no legacy code, so only `matrices` names it.
pub(crate) const INT8: i64 = 11;

/// A matrix's record: format, shape, quarter-bit trellis width, sharded side.
#[derive(PartialEq, Eq)]
pub(crate) struct Record {
    pub(crate) format: i64,
    pub(crate) out: usize,
    pub(crate) inp: usize,
    pub(crate) k4: u32,
    pub(crate) side: i64,
    /// Inputs per int8 scale, else 0.
    pub(crate) group: usize,
}

pub(crate) fn record(f: View<'_>, name: &str) -> Result<Record, Error> {
    let key = format!("{name}.record");
    let Some(dtype) = f.dtype(&key) else {
        return Err(Error::Missing(key));
    };
    if dtype != "I64" {
        return Err(Error::Format(format!("{key}: expected I64, got {dtype}")));
    }
    let Some(shape) = f.shape(&key) else {
        return Err(Error::Missing(key));
    };
    let bytes = f.bytes(&key)?;
    let (chunks, rem) = bytes.as_chunks::<8>();
    if shape.len() != 1 || shape[0] != chunks.len() || !rem.is_empty() || chunks.len() < 5 {
        return Err(Error::Format(format!(
            "{key}: malformed record {shape:?} ({} bytes)",
            bytes.len()
        )));
    }
    let field = |i: usize| chunks.get(i).map_or(0, |c| i64::from_le_bytes(*c));
    let desc: [i64; 9] = match described(f.file(), name)? {
        Some(mut desc) => {
            let differs = |&i: &usize| {
                let got = field(i);
                got != 0
                    && if i == 3 {
                        width_k4(got) != width_k4(desc[i])
                    } else {
                        got != desc[i]
                    }
            };
            if let Some(i) = [0, 3, 4, 5, 6, 7].into_iter().find(differs) {
                let (got, want) = (field(i), desc[i]);
                return Err(Error::Format(format!("{key}: field {i} {got}, not {want}")));
            }
            (desc[1], desc[2]) = (field(1), field(2));
            desc
        }
        None => std::array::from_fn(|i| if i < 8 { field(i) } else { 0 }),
    };
    let bad = |what: &str, v: i64| Error::Format(format!("{key}: invalid {what} {v}"));
    let out = usize::try_from(desc[1]).map_err(|_| bad("out", desc[1]))?;
    let inp = usize::try_from(desc[2]).map_err(|_| bad("in", desc[2]))?;
    let k4 = width_k4(desc[3]).ok_or_else(|| bad("width", desc[3]))?;
    let side = desc[4];
    if !(0..=2).contains(&side) {
        return Err(bad("side", side));
    }
    let (format, group) = match desc[8] {
        0 => (desc[0], 0),
        g => (INT8, g as usize),
    };
    Ok(Record {
        format,
        out,
        inp,
        k4,
        side,
        group,
    })
}

/// Legacy record width field decoded to quarter-bits (`k4`).
fn width_k4(v: i64) -> Option<u32> {
    match v {
        0.. => u32::try_from(v).ok().and_then(|k| k.checked_mul(4)),
        -99..=-1 => Some((-v) as u32 * 2),
        v if v <= -103 => (-100i64).checked_sub(v).and_then(|q| u32::try_from(q).ok()),
        _ => None,
    }
}

/// One `matrices` entry, before its strings are read.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    format: String,
    side: String,
    unit: Option<i64>,
    rotation: Option<String>,
    solve: String,
}

/// `name`'s legacy record fields, then int8 group, from `matrices`.
fn described(f: &File, name: &str) -> Result<Option<[i64; 9]>, Error> {
    let Some(raw) = f.meta("matrices") else {
        return Ok(None);
    };
    let bad = |why: String| Error::Format(format!("matrices: {why}"));
    let all: BTreeMap<String, Entry> = serde_json::from_str(raw).map_err(|e| bad(e.to_string()))?;
    let held: Vec<&str> = f
        .names()
        .filter_map(|n| n.strip_suffix(".record"))
        .collect();
    if let Some(m) = held.iter().find(|m| !all.contains_key(**m)) {
        return Err(bad(format!("{m} is not described")));
    }
    let rotations = f.meta("rotations").unwrap_or("attn_in,q_resid,mlp_in");
    let mut found = None;
    for (matrix, e) in all {
        if !held.contains(&matrix.as_str()) {
            return Err(bad(format!("{matrix} is not in the file")));
        }
        let desc = entry(e, rotations).ok_or_else(|| bad(format!("{matrix}: unknown value")))?;
        found = found.or((matrix == name).then_some(desc));
    }
    Ok(found)
}

/// Position of `s` in `list`.
fn pick(list: &[&str], s: &str) -> Option<i64> {
    list.iter().position(|x| *x == s).map(|i| i as i64)
}

/// An entry as record fields and int8 group, if known.
fn entry(e: Entry, rotations: &str) -> Option<[i64; 9]> {
    let plain = [
        "", "", "int4 g32", "mxfp8", "fp8 b128", "fp8 row", "bf16", "fp32",
    ];
    let (kind, arg) = e.format.split_once(' ').unwrap_or((&e.format, ""));
    let num = |p: char| arg.strip_prefix(p)?.parse::<i64>().ok();
    let k = match arg {
        "k0.75" => Some(-103),
        "k1.25" => Some(-105),
        "k1.5" => Some(-3),
        "k2.5" => Some(-5),
        "k3.5" => Some(-7),
        "k4.5" => Some(-9),
        _ => num('k').filter(|k| (1..=8).contains(k)),
    };
    let g = num('g').filter(|g| matches!(g, 16 | 32 | 64 | 128));
    let (format, k, group) = match kind {
        "trellis" => (TRELLIS, k?, 0),
        "row-trellis" => (ROWS, k?, 0),
        "int8" => (0, 0, g?),
        _ => (pick(&plain[2..], &e.format)? + 2, 0, 0),
    };
    let side = pick(&["replicated", "out", "in"], &e.side)?;
    let unit = match (side, e.unit) {
        (0, None) => 0,
        (1.., Some(u @ 1..)) => u,
        _ => return None,
    };
    let rotation = match e.rotation.as_deref() {
        None | Some("own") => 0,
        Some(_) if !matches!(format, TRELLIS | ROWS) => return None,
        Some(r) => pick(&rotations.split(',').collect::<Vec<_>>(), r)? + 1,
    };
    let solve = pick(&["rtn", "hessian", "copy"], &e.solve)? % 2;
    Some([format, 0, 0, k, side, unit, rotation, solve, group])
}

pub(crate) fn halves(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    Ok(F16::floats(&f.bytes(name)?))
}

/// Tensor `stem` in a known codebook, and that codebook.
pub(crate) fn coded(f: View<'_>, stem: &str) -> Result<(String, Codebook), Error> {
    for book in Codebook::ALL {
        let tensor = format!("{stem}{}", book.suffix());
        if f.shape(&tensor).is_some() {
            return Ok((tensor, book));
        }
    }
    Err(Error::Missing(format!("{stem} in a known codebook")))
}

/// On-disk span, codebook, width, and scales of row trellis.
pub struct RowTrellisSpan {
    pub span: RawSpan,
    pub k: u32,
    pub codebook: Codebook,
    pub suh: Vec<f32>,
    pub svh: Vec<f32>,
}

fn split_part(local: &str) -> (&str, &str) {
    match local.rsplit_once('.') {
        Some((m, p)) if ["weight", "codes", "suh", "svh"].contains(&p) => (m, p),
        _ => (local, "weight"),
    }
}

/// Raw byte span for a plain BF16 or F32 tensor.
pub(crate) fn raw_span(f: View<'_>, local: &str) -> Result<Option<RawSpan>, Error> {
    let (matrix, part) = split_part(local);
    if part == "weight" && f.shape(&format!("{matrix}.record")).is_some() {
        match record(f, matrix) {
            Ok(r) => {
                f.verify_matrix(matrix)?;
                let (ext, dt) = match r.format {
                    BF16 => ("bf16", "BF16"),
                    FP32 => ("fp32", "F32"),
                    _ => return Ok(None),
                };
                return Ok(f
                    .raw_span(&format!("{matrix}.{ext}"))?
                    .filter(|s| s.dtype == dt && s.shape == [r.out, r.inp]));
            }
            Err(Error::Format(_)) if f.is_half(local) => {}
            Err(e) => return Err(e),
        }
    }
    f.raw_span(local)
}

/// On-disk span and scales for a row-trellis matrix.
pub(crate) fn row_trellis(f: View<'_>, local: &str) -> Result<Option<RowTrellisSpan>, Error> {
    let (matrix, part) = split_part(local);
    if part != "weight" || f.shape(&format!("{matrix}.record")).is_none() {
        return Ok(None);
    }
    let r = match record(f, matrix) {
        Ok(r) if r.format == ROWS => r,
        Ok(_) => return Ok(None),
        Err(Error::Format(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    f.verify_matrix(matrix)?;
    let (tensor, codebook) = coded(f, &format!("{matrix}.rows"))?;
    let Some(span) = f.raw_span(&tensor)? else {
        return Ok(None);
    };
    if !r.k4.is_multiple_of(4) {
        return Ok(None);
    }
    let k = r.k4 / 4;
    let Some(rb) = trellis::row_bytes(k, codebook, r.inp) else {
        return Ok(None);
    };
    if span.bytes != (r.out as u64).saturating_mul(rb as u64) {
        return Ok(None);
    }
    let suh = halves(f, &format!("{matrix}.suh"))?;
    let svh = halves(f, &format!("{matrix}.svh"))?;
    if suh.len() != r.inp || svh.len() != r.out {
        return Ok(None);
    }
    Ok(Some(RowTrellisSpan {
        span,
        k,
        codebook,
        suh,
        svh,
    }))
}

/// Row trellis `name`, each value through `each`.
pub(crate) fn rows<T: Clone + Send>(
    f: View<'_>,
    name: &str,
    r: &Record,
    each: impl Fn(&f32) -> T + Sync,
) -> Result<Vec<T>, Error> {
    let (tensor, book) = coded(f, &format!("{name}.rows"))?;
    let side = |s: &str| halves(f, &format!("{name}.{s}"));
    let (suh, svh) = (side("suh")?, side("svh")?);
    let bad = || {
        Error::DType(format!(
            "{name}: unreadable {} {book:?} rows",
            width_tag(r.k4)
        ))
    };
    trellis::rows_quarter(r.k4, book, &f.bytes(&tensor)?, [&suh, &svh], each).ok_or_else(bad)
}

/// Trellis matrix `name` packed: a header, then its entries.
fn packed(f: View<'_>, name: &str, r: &Record) -> Result<Vec<u8>, Error> {
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let len = f.byte_len(&tensor)? as usize;
    let mut out = trellis::alloc_packed(r.inp, r.out, r.side as u32, len);
    f.read_into(&tensor, 0, &mut out[trellis::HEAD..])?;
    Ok(out)
}

/// Trellis matrix `name` as f32 `[out][in]`, before its rotations.
fn decoded(f: View<'_>, name: &str, r: &Record) -> Result<Vec<f32>, Error> {
    let book = coded(f, &format!("{name}.trellis"))?.1;
    let form = trellis::form_for_quarter(r.k4, book)
        .ok_or_else(|| Error::DType(format!("{name}: {} {book:?}", width_tag(r.k4))))?;
    let bytes = packed(f, name, r)?;
    Ok(form.unpack_all(&bytes))
}

/// Matrix `name` as f32 `[out][in]`, decoded by its record.
pub(crate) fn matrix(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    let r = record(f, name)?;
    match r.format {
        TRELLIS => {
            let suh = halves(f, &format!("{name}.suh"))?;
            let svh = halves(f, &format!("{name}.svh"))?;
            let t = decoded(f, name, &r)?;
            Ok(trellis::rotated(&t, r.inp, r.out, &suh, &svh))
        }
        other => plain(f, name, &r, other),
    }
}

fn trellis_record(f: View<'_>, name: &str) -> Result<Record, Error> {
    let r = record(f, name)?;
    if r.format != TRELLIS {
        return Err(Error::DType(format!(
            "{name} is in exlr8 format {}, not trellis",
            r.format
        )));
    }
    Ok(r)
}

/// Packed codes of `name`, or `rows` as `(first, count)`.
pub(crate) fn codes_packed(
    f: View<'_>,
    name: &str,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let r = trellis_record(f, name)?;
    let Some((first, count)) = rows else {
        return packed(f, name, &r);
    };
    // Output-side entries are 128 rows: a range is whole entries.
    let entry = r.inp * 128 * r.k4 as usize / 32;
    if r.side == trellis::INPUT_SIDE as i64 || first % 128 != 0 || count % 128 != 0 {
        return Err(Error::DType(format!(
            "{name}: rows {first}.. are not whole entries"
        )));
    }
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let at = (first / 128 * entry) as u64;
    let take = count / 128 * entry;
    let mut out = trellis::alloc_packed(r.inp, count, r.side as u32, take);
    f.read_into(&tensor, at, &mut out[trellis::HEAD..])?;
    Ok(out)
}

/// Matrix `name` as f32 `[out][in]` before rotations, with overrides.
pub(crate) fn codes(f: View<'_>, name: &str) -> Result<Vec<f32>, Error> {
    let r = record(f, name)?;
    match r.format {
        TRELLIS => decoded(f, name, &r),
        other => plain(f, name, &r, other),
    }
}

/// A trellis matrix as a rotated file, rotations after codes.
pub(crate) fn turned(
    f: View<'_>,
    name: &str,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let r = trellis_record(f, name)?;
    pack_turned(f, name, r.out, r.inp, r.k4, r.side, rows)
}

/// True if fp8-row aligns to fp8_g128 fast kernels.
pub(crate) fn fp8_row_is_g128(out: usize, inp: usize) -> bool {
    out.is_multiple_of(16) && inp.is_multiple_of(256)
}

/// Storage form reported for a non-trellis matrix record.
pub(crate) fn dense_stored(r: &Record) -> tessera_checkpoint::Stored {
    use tessera_checkpoint::Stored;
    match r.format {
        FP32 => Stored::F32,
        FP8_ROW if fp8_row_is_g128(r.out, r.inp) => Stored::Form(&block::FP8_G128),
        _ => block_form(r).map_or(Stored::BF16, Stored::Form),
    }
}

/// The block form a record's planes join into.
pub(crate) fn block_form(r: &Record) -> Option<&'static dyn Form> {
    match r.format {
        INT4 => Some(&block::INT4_G32),
        INT2 => Some(&block::INT2_G32),
        INT8 => block::int8_group(r.group),
        MXFP8 => Some(&block::MXFP8),
        _ => None,
    }
}

/// Scale and code planes, bytes per group, and group size.
fn planes(r: &Record) -> (&'static str, &'static str, [usize; 2], usize) {
    match r.format {
        INT4 => ("s4", "q4", [2, 16], 32),
        INT2 => ("s2", "q2", [2, 8], 32),
        INT8 => ("s8", "q8", [2, r.group], r.group),
        _ => ("e8m0", "fp8", [1, 32], 32),
    }
}

/// Whether the planes are stored by 128-input entry.
fn by_entry(r: &Record) -> bool {
    matches!(r.format, INT4 | INT8) && r.side == trellis::INPUT_SIDE as i64
}

/// Rows `first..first + count` of a block form matrix.
pub(crate) fn blocks(
    f: View<'_>,
    name: &str,
    r: &Record,
    (first, count): (usize, usize),
) -> Result<Vec<u8>, Error> {
    let (scale, code, bytes, group) = planes(r);
    if r.format == INT8 {
        int8_shapes(f, name, r)?;
    }
    if !r.inp.is_multiple_of(group) || first + count > r.out {
        return Err(Error::DType(format!("{name}: {count} rows of {}", r.inp)));
    }
    if count == 0 || r.inp == 0 {
        return Ok(Vec::new());
    }
    let entry = by_entry(r).then_some(128 / group);
    let groups = r.inp / group;
    let read = |part: &str, each: usize| match entry {
        Some(_) => f.bytes(&format!("{name}.{part}")),
        None => f.bytes_at(
            &format!("{name}.{part}"),
            (first * groups * each) as u64,
            Some((count * groups * each) as u64),
        ),
    };
    let (scales, codes) = (read(scale, bytes[0])?, read(code, bytes[1])?);
    let bad = codes.contains(&0x80) || scales.as_chunks::<2>().0.iter().any(bad_scale);
    if r.format == INT8 && bad {
        return Err(Error::Format(format!("{name}: code -128 or a bad scale")));
    }
    let rows = (if entry.is_some() { first } else { 0 }, count);
    Ok(pack_blocks(
        &scales, &codes, r.out, groups, bytes, entry, rows,
    ))
}

/// An fp16 scale that is infinite, NaN or below zero.
fn bad_scale(s: &[u8; 2]) -> bool {
    let bits = u16::from_le_bytes(*s);
    bits & 0x7C00 == 0x7C00 || bits > 0x8000
}

/// Checks `int8 gG` planes' dtypes and shapes against the record.
fn int8_shapes(f: View<'_>, name: &str, r: &Record) -> Result<(), Error> {
    let (g, by_in) = (r.group, by_entry(r));
    if !r.inp.is_multiple_of(if by_in { 128 } else { g }) {
        return Err(Error::Format(format!("{name}: in {} for int8 g{g}", r.inp)));
    }
    let (q, s) = match by_in {
        true => ([r.inp / 128, r.out, 128], [r.inp / 128, r.out, 128 / g]),
        false => ([r.out, r.inp, 0], [r.out, r.inp / g, 0]),
    };
    let dims = if by_in { 3 } else { 2 };
    for (part, dtype, shape) in [("q8", "I8", q), ("s8", "F16", s)] {
        let tensor = format!("{name}.{part}");
        let got = (f.dtype(&tensor), f.shape(&tensor));
        if got != (Some(dtype), Some(&shape[..dims])) {
            return Err(Error::Format(format!("{tensor}: not {dtype} {shape:?}")));
        }
    }
    Ok(())
}

/// A matrix in a format other than trellis, as `[out][in]`.
pub(crate) fn plain(f: View<'_>, name: &str, r: &Record, format: i64) -> Result<Vec<f32>, Error> {
    let inp = r.inp;
    if let Some(form) = block_form(r) {
        return Ok(form.unpack_all(&blocks(f, name, r, (0, r.out))?));
    }
    let lut = e4m3_lut();
    match format {
        FP8_ROW => {
            let (codes, scale) = fp8_planes(f, name, r, format)?;
            let row = |(i, c): (usize, &u8)| lut[*c as usize] * scale[i / inp];
            Ok(codes.iter().enumerate().map(row).collect())
        }
        FP8_BLOCK => {
            let (codes, scale) = fp8_planes(f, name, r, format)?;
            let at = |i: usize| scale[i / inp / 128 * inp.div_ceil(128) + i % inp / 128];
            let value = |(i, c): (usize, &u8)| lut[*c as usize] * at(i);
            Ok(codes.iter().enumerate().map(value).collect())
        }
        BF16 => f.floats(&format!("{name}.bf16")),
        FP32 => f.floats(&format!("{name}.fp32")),
        ROWS => rows(f, name, r, |x| *x),
        other => Err(Error::DType(format!("{name} is in exlr8 format {other}"))),
    }
}

/// Checked fp8 codes and scales of an fp8 matrix.
fn fp8_planes(
    f: View<'_>,
    name: &str,
    r: &Record,
    format: i64,
) -> Result<(Vec<u8>, Vec<f32>), Error> {
    let codes = f.bytes(&format!("{name}.fp8"))?;
    let scale = f.floats(&format!("{name}.scale"))?;
    let scales = match format {
        FP8_ROW => Some(r.out),
        _ => r.out.div_ceil(128).checked_mul(r.inp.div_ceil(128)),
    };
    if r.out.checked_mul(r.inp) != Some(codes.len()) || scales != Some(scale.len()) {
        return Err(Error::Format(format!(
            "{name}: {} fp8 codes and {} scales do not fit [{}, {}]",
            codes.len(),
            scale.len(),
            r.out,
            r.inp
        )));
    }
    Ok((codes, scale))
}

/// Element range of rows `(first, count)`, `width` per row.
pub(crate) fn bounds(
    name: &str,
    len: usize,
    rows: Option<(usize, usize)>,
    width: usize,
) -> Result<Range<usize>, Error> {
    let Some((first, count)) = rows else {
        return Ok(0..len);
    };
    let end = first.checked_add(count).and_then(|e| e.checked_mul(width));
    match end {
        Some(end) if end <= len => Ok(first * width..end),
        _ => Err(Error::DType(format!(
            "{name}: rows {first}..+{count} of {width} past {len} elements"
        ))),
    }
}

/// Packed dense bytes, slicing `range` rows when supported.
pub(crate) fn packed_dense_axis0(
    f: View<'_>,
    local: &str,
    range: (usize, usize),
) -> Result<Vec<u8>, Error> {
    packed_dense_with(f, local, Some(range), true)
}

/// Packed bytes of dense tensor `local`, or `range` rows.
pub(crate) fn packed_dense(
    f: View<'_>,
    local: &str,
    range: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    packed_dense_with(f, local, range, false)
}

fn packed_dense_with(
    f: View<'_>,
    local: &str,
    range: Option<(usize, usize)>,
    soft: bool,
) -> Result<Vec<u8>, Error> {
    let matrix = local
        .strip_suffix(".codes")
        .or(local.strip_suffix(".weight"))
        .unwrap_or(local);
    let whole = local.ends_with(".weight");
    match record(f, matrix) {
        Ok(r) => {
            let range = if soft {
                range.filter(|&(a, n)| r.format != TRELLIS && a.saturating_add(n) <= r.out)
            } else {
                range
            };
            f.verify_matrix(matrix)?;
            match r.format {
                _ if block_form(&r).is_some() => blocks(f, matrix, &r, range.unwrap_or((0, r.out))),
                BF16 | FP32 => {
                    let (ext, width) = if r.format == BF16 {
                        ("bf16", 2u64)
                    } else {
                        ("fp32", 4u64)
                    };
                    let tensor = format!("{matrix}.{ext}");
                    match range {
                        Some((first, count)) => {
                            let stride = width * r.inp as u64;
                            f.bytes_at(&tensor, first as u64 * stride, Some(count as u64 * stride))
                        }
                        None => f.bytes(&tensor),
                    }
                }
                ROWS => {
                    let mut all = rows(f, matrix, &r, narrow)?;
                    let keep = bounds(matrix, all.len(), range, r.inp)?;
                    all.truncate(keep.end);
                    all.drain(..keep.start);
                    Ok(all.into_flattened())
                }
                FP8_ROW if fp8_row_is_g128(r.out, r.inp) => {
                    fp8_row_g128(f, matrix, r.out, r.inp, range.unwrap_or((0, r.out)))
                }
                FP8_ROW => fp8_row_bf16(f, matrix, r.out, r.inp, range.unwrap_or((0, r.out))),
                FP8_BLOCK => {
                    let floats = plain(f, matrix, &r, r.format)?;
                    Ok(span(matrix, &floats, range, r.inp)?
                        .iter()
                        .flat_map(narrow)
                        .collect())
                }
                TRELLIS if whole => turned(f, matrix, range),
                _ => codes_packed(f, matrix, range),
            }
        }
        Err(e) => {
            if f.is_half(local) {
                let range = if soft {
                    range.filter(|&(a, n)| {
                        f.shape(local)
                            .and_then(|s| s.first())
                            .is_some_and(|&rows| a.saturating_add(n) <= rows)
                    })
                } else {
                    range
                };
                return match range {
                    Some(r) => f.packed_rows(local, r),
                    None => f.bytes(local),
                };
            }
            Err(e)
        }
    }
}

/// Rows `first..first + count` of `all`, each `width` long.
pub(crate) fn span<'a, T>(
    name: &str,
    all: &'a [T],
    rows: Option<(usize, usize)>,
    width: usize,
) -> Result<&'a [T], Error> {
    Ok(&all[bounds(name, all.len(), rows, width)?])
}

const XXH_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH_P5: u64 = 0x27D4_EB2F_1656_67C5;

fn xxh_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

fn xxh_merge(acc: u64, val: u64) -> u64 {
    (acc ^ xxh_round(0, val))
        .wrapping_mul(XXH_P1)
        .wrapping_add(XXH_P4)
}

/// Streaming xxHash64 hasher with seed 0.
pub(crate) struct Xxh64 {
    v: [u64; 4],
    total: u64,
    buf: [u8; 32],
    fill: usize,
}

impl Xxh64 {
    pub(crate) fn new() -> Self {
        Self {
            v: [
                XXH_P1.wrapping_add(XXH_P2),
                XXH_P2,
                0,
                0u64.wrapping_sub(XXH_P1),
            ],
            total: 0,
            buf: [0; 32],
            fill: 0,
        }
    }

    fn stripe(&mut self, block: &[u8; 32]) {
        for (slot, chunk) in self.v.iter_mut().zip(block.as_chunks::<8>().0) {
            *slot = xxh_round(*slot, u64::from_le_bytes(*chunk));
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.fill > 0 {
            let need = 32 - self.fill;
            if data.len() < need {
                self.buf[self.fill..self.fill + data.len()].copy_from_slice(data);
                self.fill += data.len();
                return;
            }
            self.buf[self.fill..].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.stripe(&block);
            data = &data[need..];
            self.fill = 0;
        }
        let (blocks, rest) = data.as_chunks::<32>();
        for block in blocks {
            self.stripe(block);
        }
        self.buf[..rest.len()].copy_from_slice(rest);
        self.fill = rest.len();
    }

    pub(crate) fn finish(&self) -> u64 {
        let mut h = if self.total >= 32 {
            let mut acc = self.v[0]
                .rotate_left(1)
                .wrapping_add(self.v[1].rotate_left(7))
                .wrapping_add(self.v[2].rotate_left(12))
                .wrapping_add(self.v[3].rotate_left(18));
            for v in self.v {
                acc = xxh_merge(acc, v);
            }
            acc
        } else {
            XXH_P5
        };
        h = h.wrapping_add(self.total);
        let mut rem = &self.buf[..self.fill];
        while let Some((head, tail)) = rem.split_at_checked(8) {
            let k = u64::from_le_bytes(head.try_into().expect("8 bytes"));
            h ^= xxh_round(0, k);
            h = h.rotate_left(27).wrapping_mul(XXH_P1).wrapping_add(XXH_P4);
            rem = tail;
        }
        if let Some((head, tail)) = rem.split_at_checked(4) {
            let k = u64::from(u32::from_le_bytes(head.try_into().expect("4 bytes")));
            h ^= k.wrapping_mul(XXH_P1);
            h = h.rotate_left(23).wrapping_mul(XXH_P2).wrapping_add(XXH_P3);
            rem = tail;
        }
        for &b in rem {
            h ^= u64::from(b).wrapping_mul(XXH_P5);
            h = h.rotate_left(11).wrapping_mul(XXH_P1);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(XXH_P2);
        h ^= h >> 29;
        h = h.wrapping_mul(XXH_P3);
        h ^ (h >> 32)
    }
}

/// Reads and validates a `U64` checksum tensor of `want_shape`.
pub(crate) fn read_checksums(
    file: &File,
    name: &str,
    want_shape: &[usize],
) -> Result<Vec<u64>, Error> {
    let Some(dtype) = file.dtype(name) else {
        return Err(Error::Format(format!("missing base checksum {name}")));
    };
    if dtype != "U64" {
        return Err(Error::Format(format!("{name}: expected U64, got {dtype}")));
    }
    if file.shape(name) != Some(want_shape) {
        return Err(Error::Format(format!(
            "{name}: expected shape {want_shape:?}, got {:?}",
            file.shape(name)
        )));
    }
    let bytes = file.bytes(name)?;
    let elems: usize = want_shape.iter().product();
    if bytes.len() != elems * 8 {
        return Err(Error::Format(format!("{name}: wrong byte length")));
    }
    Ok(words(&bytes, u64::from_le_bytes))
}

fn slice_dim0(file: &File, name: &str, r0: usize, r1: usize) -> Result<Vec<u8>, Error> {
    let Some(shape) = file.shape(name) else {
        return Err(Error::Missing(name.into()));
    };
    let Some(&dim0) = shape.first() else {
        return Err(Error::Format(format!("{name}: scalar tensor")));
    };
    let total = file.byte_len(name)?;
    if dim0 == 0 || !total.is_multiple_of(dim0 as u64) {
        return Err(Error::Format(format!("{name}: bad shape {shape:?}")));
    }
    if r0 >= dim0 {
        return Err(Error::Format(format!("{name}: row {r0} past {dim0}")));
    }
    let stride = total / dim0 as u64;
    let end = r1.min(dim0);
    file.bytes_at(name, r0 as u64 * stride, Some((end - r0) as u64 * stride))
}

fn check_sum(label: &str, block: usize, got: u64, want: u64) -> Result<(), Error> {
    if got != want {
        return Err(Error::Format(format!(
            "{label} block {block}: base checksum {got:#x} != {want:#x}"
        )));
    }
    Ok(())
}

fn hash_blocks(
    base: &File,
    label: &str,
    parts: [(&str, usize); 2],
    tail: &[u8],
    want: &[u64],
) -> Result<(), Error> {
    let [(a, sa), (b, sb)] = parts;
    for (idx, &exp) in want.iter().enumerate() {
        let mut h = Xxh64::new();
        h.update(&slice_dim0(base, a, sa * idx, sa * (idx + 1))?);
        h.update(&slice_dim0(base, b, sb * idx, sb * (idx + 1))?);
        if !tail.is_empty() {
            h.update(tail);
        }
        check_sum(label, idx, h.finish(), exp)?;
    }
    Ok(())
}

/// Verifies stored base dense checksums before applying overrides.
pub(crate) fn verify_dense(base: &File, shard: &str, stem: &str) -> Result<(), Error> {
    let rec = record(View::plain(base), stem)?;
    let label = format!("{shard}:{stem}");
    if rec.out == 0 || rec.inp == 0 {
        return Err(Error::Format(format!("{label}: empty matrix")));
    }
    let in_side = rec.side == trellis::INPUT_SIDE as i64;
    if in_side && matches!(rec.format, MXFP8 | FP8_BLOCK | FP8_ROW | BF16 | FP32 | ROWS) {
        return Err(Error::Format(format!(
            "{label}: invalid side=IN for format {}",
            rec.format
        )));
    }
    let dim = if in_side { rec.inp } else { rec.out };
    let want = read_checksums(base, &format!("{stem}.checksum"), &[dim.div_ceil(128)])?;
    let step = if in_side { 1 } else { 128 };
    match rec.format {
        TRELLIS => {
            let codes = coded(View::plain(base), &format!("{stem}.trellis"))?.0;
            let (own_s, other_s) = if in_side {
                ("suh", "svh")
            } else {
                ("svh", "suh")
            };
            let own = format!("{stem}.{own_s}");
            let other = base.bytes(&format!("{stem}.{other_s}"))?;
            hash_blocks(base, &label, [(&codes, 1), (&own, 128)], &other, &want)?;
        }
        ROWS => {
            let codes = coded(View::plain(base), &format!("{stem}.rows"))?.0;
            let svh = format!("{stem}.svh");
            let suh = base.bytes(&format!("{stem}.suh"))?;
            hash_blocks(base, &label, [(&codes, 128), (&svh, 128)], &suh, &want)?;
        }
        INT4 | INT8 => {
            let (s, q, _, _) = planes(&rec);
            let (q, s) = (format!("{stem}.{q}"), format!("{stem}.{s}"));
            hash_blocks(base, &label, [(&q, step), (&s, step)], &[], &want)?;
        }
        MXFP8 | FP8_ROW | FP8_BLOCK | 8 => {
            let (scale, sq, ss) = match rec.format {
                FP8_ROW => ("scale", 128, 128),
                FP8_BLOCK => ("scale", 128, 1),
                8 if in_side => ("e8m0", 1, 1),
                8 => ("e8m0", 128, 4),
                _ => ("e8m0", 128, 128),
            };
            let (q, s) = (format!("{stem}.fp8"), format!("{stem}.{scale}"));
            hash_blocks(base, &label, [(&q, sq), (&s, ss)], &[], &want)?;
        }
        BF16 | FP32 => {
            let ext = if rec.format == BF16 { "bf16" } else { "fp32" };
            let data = format!("{stem}.{ext}");
            for (idx, &exp) in want.iter().enumerate() {
                let mut h = Xxh64::new();
                h.update(&slice_dim0(base, &data, 128 * idx, 128 * (idx + 1))?);
                check_sum(&label, idx, h.finish(), exp)?;
            }
        }
        other => {
            return Err(Error::Format(format!(
                "{label}: unsupported checksum format {other}"
            )));
        }
    }
    Ok(())
}
