//! `tessera_checkpoint::Offer` implementation for FITQ 1.0 containers.

use crate::container::{FitqFile, Record, is_release};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{
    Error, Offer, Opened, RawSpan, Slice, Stored, e4m3_lut, for_row_strips, narrow,
};
use tessera_engine::fitq::{
    FITQ_MIX, FitqCode, HEAD, MatrixMeta, MixMeta, check_pad, decode_int8_row, decode_packed_row,
    matrix_bytes, pack_mix, payload_bytes, sign_bytes, slice_matrix_cols, slice_payload_cols,
    slice_sign_bits, unpack_mix, unpack_payload, write_header,
};
use tessera_engine::storage::Fp8;
use tessera_engine::{F16, Reads};

#[derive(Clone, Debug)]
struct ExpertGroup {
    experts: Vec<String>,
    n: usize,
    k: usize,
    row_off: usize,
    rot_in: usize,
    rot_out: usize,
}

#[derive(Clone, Debug)]
enum Entry {
    Direct(String),
    Experts(ExpertGroup),
}

/// Checkpoint offer backed by a FITQ 1.0 container file.
pub struct FitqOffer {
    file: Arc<FitqFile>,
    slices: Vec<Slice>,
    entries: HashMap<String, Entry>,
}

/// Opens a FITQ 1.0 file or folder as a `FitqOffer`.
pub fn open(path: &Path) -> Result<FitqOffer, Error> {
    let file = Arc::new(FitqFile::open(path)?);
    if file.partial {
        return Err(Error::Format(format!(
            "{}: partial FITQ file cannot be opened as a full model",
            file.path.display()
        )));
    }
    FitqOffer::new(file)
}

fn exact_stored(dtype: &str) -> Stored {
    match dtype {
        "F32" => Stored::F32,
        "BF16" => Stored::BF16,
        "F16" => Stored::F16,
        "F8_E4M3" => Stored::Form(&Fp8),
        _ => Stored::Other,
    }
}

fn exact_elem_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "U16" | "I16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

/// Parses `<base>.<experts>.<idx>.<kind>` where `kind` is `gate_up` or `down`.
fn parse_expert_name<'a>(name: &'a str, experts: &str) -> Option<(&'a str, usize, &'a str)> {
    let (head, kind) = if let Some(h) = name.strip_suffix(".gate_up") {
        (h, "gate_up")
    } else {
        (name.strip_suffix(".down")?, "down")
    };
    let (prefix, idx_str) = head.rsplit_once('.')?;
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let needle = format!(".{experts}");
    if !prefix.ends_with(&needle) {
        return None;
    }
    Some((prefix, idx, kind))
}

impl FitqOffer {
    /// Builds an offer from an opened `FitqFile`.
    pub fn new(file: Arc<FitqFile>) -> Result<Self, Error> {
        let experts_mod = file.names.experts.clone();
        let mut grouped: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
        let mut slices = Vec::new();
        let mut entries = HashMap::new();

        for (name, rec) in &file.records {
            if rec.kind == "signs" {
                continue;
            }
            if let Some((prefix, idx, kind)) = parse_expert_name(name, &experts_mod) {
                grouped
                    .entry((prefix.to_string(), kind.to_string()))
                    .or_default()
                    .insert(idx, name.clone());
                continue;
            }
            let stored = match rec.kind.as_str() {
                "exact" => exact_stored(rec.dtype.as_deref().unwrap_or("")),
                "packed" | "plain8" => {
                    let Some(code) = rec.code else {
                        continue;
                    };
                    Stored::Form(code.form())
                }
                "int8row" | "packedrow" => Stored::BF16,
                _ => continue,
            };
            slices.push(Slice::new(name.clone(), rec.shape.clone(), stored));
            entries.insert(name.clone(), Entry::Direct(name.clone()));
        }

        for ((prefix, kind), by_idx) in grouped {
            let count = by_idx.len();
            let mut names = Vec::with_capacity(count);
            for i in 0..count {
                let n = by_idx.get(&i).ok_or_else(|| {
                    Error::Format(format!("{prefix}.{i}.{kind}: missing expert {i}"))
                })?;
                names.push(n.clone());
            }
            let first = &file.records[&names[0]];
            if first.shape.len() != 2 {
                return Err(Error::Format(format!("{prefix}.{kind}: non-2D expert")));
            }
            let (full_n, k) = (first.shape[0], first.shape[1]);
            let (rot_in, rot_out) = (first.rot_in, first.rot_out);
            for en in &names[1..] {
                let r = &file.records[en];
                if r.shape != [full_n, k] || r.rot_in != rot_in || r.rot_out != rot_out {
                    return Err(Error::Format(format!(
                        "{en}: shape or rotation mismatch across experts"
                    )));
                }
            }
            if kind == "gate_up" {
                let half = full_n / 2;
                let step = rot_out.max(16);
                if !full_n.is_multiple_of(2) || !half.is_multiple_of(step) {
                    return Err(Error::Format(format!(
                        "{prefix}.gate_up: N={full_n} cannot split on rot_out={rot_out}"
                    )));
                }
                for (tag, row_off) in [("gate_proj.weight", 0), ("up_proj.weight", half)] {
                    let vname = format!("{prefix}.{tag}");
                    let grp = ExpertGroup {
                        experts: names.clone(),
                        n: half,
                        k,
                        row_off,
                        rot_in,
                        rot_out,
                    };
                    slices.push(Slice::new(
                        vname.clone(),
                        vec![count, half, k],
                        Stored::Form(&FITQ_MIX),
                    ));
                    entries.insert(vname, Entry::Experts(grp));
                }
            } else {
                let vname = format!("{prefix}.down_proj.weight");
                let grp = ExpertGroup {
                    experts: names,
                    n: full_n,
                    k,
                    row_off: 0,
                    rot_in,
                    rot_out,
                };
                slices.push(Slice::new(
                    vname.clone(),
                    vec![count, full_n, k],
                    Stored::Form(&FITQ_MIX),
                ));
                entries.insert(vname, Entry::Experts(grp));
            }
        }

        Ok(Self {
            file,
            slices,
            entries,
        })
    }

    fn matrix_payload_rows(
        &self,
        rec: &Record,
        first: usize,
        count: usize,
    ) -> Result<(MatrixMeta, Vec<u8>), Error> {
        let code = rec
            .code
            .ok_or_else(|| Error::DType(format!("{}: missing FITQ code", rec.name)))?;
        let unit = rec.unit.unwrap_or(1.0);
        let &[n, k] = rec.shape.as_slice() else {
            return Err(Error::Format(format!("{}: non-2D matrix", rec.name)));
        };
        let step = rec.rot_out.max(16);
        if count == 0
            || first + count > n
            || !first.is_multiple_of(step)
            || !count.is_multiple_of(step)
        {
            return Err(Error::Format(format!(
                "{}: rows {first}..+{count} misaligned for rot_out={}",
                rec.name, rec.rot_out
            )));
        }
        let stream_part = if matches!(code, FitqCode::Plain8) {
            "u8"
        } else {
            "streams"
        };
        let s_off = code.stream_bytes(first, k) as u64;
        let s_len = code.stream_bytes(count, k);
        let streams = self.file.read_part_range(rec, stream_part, s_off, s_len)?;
        let srow = self
            .file
            .read_part_range(rec, "s_row", (first * 2) as u64, count * 2)?;
        let sin = match (&rec.sign_in, rec.rot_in > 1) {
            (Some(sname), true) => self.file.read_signs(sname, k, rec.rot_in)?,
            (None, false) => Vec::new(),
            _ => {
                return Err(Error::Format(format!(
                    "{}: sign_in/rot_in mismatch",
                    rec.name
                )));
            }
        };
        let sout = if rec.rot_out > 1 {
            let full_sout = self.file.read_part(rec, "out_signs")?;
            let mut sliced = vec![0u8; sign_bytes(count, rec.rot_out)];
            slice_sign_bits(&full_sout, first, count, &mut sliced);
            sliced
        } else {
            Vec::new()
        };
        let mut body = Vec::with_capacity(payload_bytes(code, count, k, rec.rot_in, rec.rot_out));
        body.extend_from_slice(&streams);
        body.extend_from_slice(&srow);
        body.extend_from_slice(&sin);
        body.extend_from_slice(&sout);
        let meta = MatrixMeta {
            n: count,
            k,
            rot_in: rec.rot_in,
            rot_out: rec.rot_out,
            unit,
            code,
        };
        Ok((meta, body))
    }

    fn pack_matrix(&self, rec: &Record, rows: Option<(usize, usize)>) -> Result<Vec<u8>, Error> {
        let &[n, _] = rec.shape.as_slice() else {
            return Err(Error::Format(format!("{}: non-2D matrix", rec.name)));
        };
        let (first, count) = rows.unwrap_or((0, n));
        let (meta, body) = self.matrix_payload_rows(rec, first, count)?;
        let mut out = vec![0u8; matrix_bytes(meta.code, meta.n, meta.k, meta.rot_in, meta.rot_out)];
        write_header(&mut out, meta);
        out[HEAD..].copy_from_slice(&body);
        Ok(out)
    }

    fn pack_experts(
        &self,
        grp: &ExpertGroup,
        e_range: (usize, usize),
        inner: Option<(u32, usize, usize)>,
    ) -> Result<Vec<u8>, Error> {
        let (e0, ec) = e_range;
        if ec == 0 || e0 + ec > grp.experts.len() {
            return Err(Error::Format(format!(
                "expert range {e0}..+{ec} out of bounds"
            )));
        }
        let mut out_n = grp.n;
        let mut out_k = grp.k;
        let mut metas = Vec::with_capacity(ec);
        let mut bodies = Vec::with_capacity(ec);
        for ename in &grp.experts[e0..e0 + ec] {
            let rec = &self.file.records[ename];
            let (mut meta, mut body) = match inner {
                Some((1, first, count)) => {
                    out_n = count;
                    self.matrix_payload_rows(rec, grp.row_off + first, count)?
                }
                _ => self.matrix_payload_rows(rec, grp.row_off, grp.n)?,
            };
            if let Some((2, first, count)) = inner {
                out_k = count;
                body = slice_payload_cols(meta, &body, first, count).ok_or_else(|| {
                    Error::Format(format!(
                        "{ename}: cols {first}..+{count} misaligned for rot_in={}",
                        meta.rot_in
                    ))
                })?;
                meta.k = count;
            }
            metas.push((meta.code, meta.unit));
            bodies.push(body);
        }
        let items: Vec<_> = metas
            .iter()
            .zip(&bodies)
            .map(|(&(c, u), b)| (c, u, b.as_slice()))
            .collect();
        let meta = MixMeta {
            experts: ec,
            n: out_n,
            k: out_k,
            rot_in: grp.rot_in,
            rot_out: grp.rot_out,
        };
        Ok(pack_mix(meta, &items))
    }

    fn decode_table_rows(
        &self,
        rec: &Record,
        first: usize,
        count: usize,
    ) -> Result<Vec<f32>, Error> {
        let &[rows, d] = rec.shape.as_slice() else {
            return Err(Error::Format(format!("{}: non-2D table", rec.name)));
        };
        if first + count > rows {
            return Err(Error::DType(format!(
                "{}: rows {first}+{count} > {rows}",
                rec.name
            )));
        }
        if count == 0 || d == 0 {
            return Ok(Vec::new());
        }
        let scales = self
            .file
            .read_part_range(rec, "scale", (first * 2) as u64, count * 2)?;
        let mut out = vec![0.0f32; count * d];
        if rec.kind == "int8row" {
            let raw = self
                .file
                .read_part_range(rec, "u8", (first * d) as u64, count * d)?;
            let max_t = if count * d >= 65_536 { count } else { 1 };
            for_row_strips(&mut out, d, count, max_t, |row_off, dst| {
                for (i, dst_row) in dst.chunks_exact_mut(d).enumerate() {
                    let r = row_off + i;
                    let sc = F16(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
                    decode_int8_row(&raw[r * d..(r + 1) * d], sc, dst_row);
                }
            });
            return Ok(out);
        }
        let code = rec
            .code
            .ok_or_else(|| Error::Format(format!("{}: missing packedrow code", rec.name)))?;
        let unit = rec.unit.unwrap_or(1.0);
        let rw = code
            .row_words(d)
            .ok_or_else(|| Error::Format(format!("{}: bad packedrow width {d}", rec.name)))?;
        let rb = rw * 4;
        let raw = self
            .file
            .read_part_range(rec, "streams", (first * rb) as u64, count * rb)?;
        let rem = d % 256;
        let full_w = (d / 256) * code.tile_words();
        for r in 0..count {
            let mut words = vec![0u32; rw];
            for (w, b) in words
                .iter_mut()
                .zip(raw[r * rb..(r + 1) * rb].as_chunks::<4>().0)
            {
                *w = u32::from_le_bytes(*b);
            }
            if rem > 0 && !check_pad(code, &words[full_w..], rem) {
                return Err(Error::Format(format!(
                    "{}: non-zero tail pad bits in row {}",
                    rec.name,
                    first + r
                )));
            }
            let sc = F16(u16::from_le_bytes([scales[r * 2], scales[r * 2 + 1]]));
            decode_packed_row(code, &words, sc, unit, &mut out[r * d..(r + 1) * d]);
        }
        Ok(out)
    }

    fn exact_floats(&self, rec: &Record, raw: &[u8]) -> Result<Vec<f32>, Error> {
        let dt = rec.dtype.as_deref().unwrap_or("");
        match dt {
            "F32" => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()),
            "BF16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect()),
            "F16" => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from(F16(u16::from_le_bytes(*b))))
                .collect()),
            "F8_E4M3" => {
                let lut = e4m3_lut();
                Ok(raw.iter().map(|&b| lut[b as usize]).collect())
            }
            "F64" => Ok(raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b) as f32)
                .collect()),
            other => Err(Error::DType(format!(
                "{}: cannot widen {other} to f32",
                rec.name
            ))),
        }
    }

    fn get_entry(&self, name: &str) -> Result<&Entry, Error> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.to_string()))
    }
}

impl Offer for FitqOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        let (rot_out, rot_in) = match self.entries.get(name)? {
            Entry::Experts(grp) => (grp.rot_out, grp.rot_in),
            Entry::Direct(rname) => {
                let rec = &self.file.records[rname];
                if !matches!(rec.kind.as_str(), "packed" | "plain8") {
                    return None;
                }
                (rec.rot_out, rec.rot_in)
            }
        };
        Some([rot_out.max(16), rot_in.max(16)])
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        match self.get_entry(name)? {
            Entry::Experts(grp) => {
                let raw = self.pack_experts(grp, (0, grp.experts.len()), None)?;
                Ok(unpack_mix(&raw))
            }
            Entry::Direct(rname) => {
                let rec = &self.file.records[rname];
                match rec.kind.as_str() {
                    "exact" => {
                        let raw = self.file.read_part(rec, "data")?;
                        self.exact_floats(rec, &raw)
                    }
                    "packed" | "plain8" => {
                        let &[n, _] = rec.shape.as_slice() else {
                            return Err(Error::Format(format!("{name}: non-2D matrix")));
                        };
                        let (meta, body) = self.matrix_payload_rows(rec, 0, n)?;
                        Ok(unpack_payload(meta, &body))
                    }
                    "int8row" | "packedrow" => self.decode_table_rows(rec, 0, rec.shape[0]),
                    other => Err(Error::DType(format!("{name}: unsupported kind {other}"))),
                }
            }
        }
    }

    fn float_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<f32>, Error> {
        let Entry::Direct(rname) = self.get_entry(name)? else {
            return Err(Error::DType(format!("{name}: float_rows not supported")));
        };
        let rec = &self.file.records[rname];
        match rec.kind.as_str() {
            "int8row" | "packedrow" => self.decode_table_rows(rec, first, count),
            "exact" => {
                let dt = rec.dtype.as_deref().unwrap_or("");
                let eb = exact_elem_bytes(dt)
                    .ok_or_else(|| Error::DType(format!("{name}: unknown dtype {dt}")))?;
                let row_elems: usize = rec.shape[1..].iter().product();
                let raw = self.file.read_part_range(
                    rec,
                    "data",
                    (first * row_elems * eb) as u64,
                    count * row_elems * eb,
                )?;
                self.exact_floats(rec, &raw)
            }
            _ => Err(Error::DType(format!("{name}: float_rows not supported"))),
        }
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.get_entry(name)? {
            Entry::Experts(grp) => self.pack_experts(grp, (0, grp.experts.len()), None),
            Entry::Direct(rname) => {
                let rec = &self.file.records[rname];
                match rec.kind.as_str() {
                    "exact" => self.file.read_part(rec, "data"),
                    "packed" | "plain8" => self.pack_matrix(rec, None),
                    "int8row" | "packedrow" => self.packed_rows(name, (0, rec.shape[0])),
                    other => Err(Error::DType(format!("{name}: unsupported kind {other}"))),
                }
            }
        }
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, Error> {
        match self.get_entry(name)? {
            Entry::Experts(grp) => self.pack_experts(grp, (first, count), None),
            Entry::Direct(rname) => {
                let rec = &self.file.records[rname];
                match rec.kind.as_str() {
                    "exact" => {
                        let dt = rec.dtype.as_deref().unwrap_or("");
                        let eb = exact_elem_bytes(dt)
                            .ok_or_else(|| Error::DType(format!("{name}: unknown dtype {dt}")))?;
                        let row_elems: usize = rec.shape[1..].iter().product();
                        self.file.read_part_range(
                            rec,
                            "data",
                            (first * row_elems * eb) as u64,
                            count * row_elems * eb,
                        )
                    }
                    "packed" | "plain8" => self.pack_matrix(rec, Some((first, count))),
                    "int8row" | "packedrow" => {
                        let vals = self.decode_table_rows(rec, first, count)?;
                        let mut out = vec![0u8; vals.len() * 2];
                        for (slot, v) in out.as_chunks_mut::<2>().0.iter_mut().zip(&vals) {
                            *slot = narrow(v);
                        }
                        Ok(out)
                    }
                    other => Err(Error::DType(format!("{name}: unsupported kind {other}"))),
                }
            }
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        self.packed_rows(name, rows)
    }

    fn packed_axis(
        &self,
        name: &str,
        axis: u32,
        (first, count): (usize, usize),
    ) -> Result<Vec<u8>, Error> {
        match self.get_entry(name)? {
            Entry::Experts(grp) => match axis {
                0 => self.pack_experts(grp, (first, count), None),
                1 | 2 => self.pack_experts(grp, (0, grp.experts.len()), Some((axis, first, count))),
                _ => self.packed(name),
            },
            Entry::Direct(rname) => {
                let rec = &self.file.records[rname];
                if axis == 0 {
                    return self.packed_rows(name, (first, count));
                }
                if axis == 1 && matches!(rec.kind.as_str(), "packed" | "plain8") {
                    let whole = self.pack_matrix(rec, None)?;
                    return slice_matrix_cols(&whole, first, count).ok_or_else(|| {
                        Error::Format(format!("{name}: cols {first}..+{count} misaligned"))
                    });
                }
                self.packed(name)
            }
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Result<Vec<u8>, Error> {
        if let Entry::Experts(grp) = self.get_entry(name)? {
            return self.pack_experts(grp, axis0, Some(inner));
        }
        self.packed(name)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let Entry::Direct(rname) = self.get_entry(name)? else {
            return Err(Error::DType(format!("{name}: not I64")));
        };
        let rec = &self.file.records[rname];
        if rec.kind != "exact" || rec.dtype.as_deref() != Some("I64") {
            return Err(Error::DType(format!("{name}: not I64")));
        }
        let raw = self.file.read_part(rec, "data")?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect())
    }

    fn raw_span(&self, name: &str) -> Result<Option<RawSpan>, Error> {
        let Entry::Direct(rname) = self.get_entry(name)? else {
            return Ok(None);
        };
        let rec = &self.file.records[rname];
        if rec.kind != "exact" {
            return Ok(None);
        }
        let Some(part) = rec.parts.get("data") else {
            return Ok(None);
        };
        Ok(Some(RawSpan {
            path: self.file.path.clone(),
            file: Some(self.file.file.clone()),
            offset: self.file.payload_base + part.offset,
            bytes: part.nbytes,
            dtype: rec.dtype.clone().unwrap_or_default(),
            shape: rec.shape.clone(),
        }))
    }

    fn origin(&self) -> Option<String> {
        Some(self.file.path.display().to_string())
    }

    fn max_readers(&self) -> usize {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16)
    }
}

fn open_fitq(path: &Path, _: Option<&str>, _: Reads) -> Opened {
    is_release(path).then(|| Ok(Box::new(open(path)?) as Box<dyn Offer>))
}

tessera_checkpoint::loader!(tessera_checkpoint::SPECIFIC, open_fitq);
