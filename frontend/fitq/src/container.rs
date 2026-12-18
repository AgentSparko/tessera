//! FITQ 1.0 binary container parser and verifier.

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_checkpoint::Error;
use tessera_engine::fitq::{FitqCode, sign_bytes};

const MAGIC: &[u8; 4] = b"FITQ";

/// One contiguous payload byte range `[offset, nbytes]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub offset: u64,
    pub nbytes: u64,
}

/// Required `meta.names` prefixes from a FITQ 1.0 header.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Names {
    pub layers: String,
    pub experts: String,
    pub embedding: String,
    pub head: String,
}

/// One parsed tensor record from the FITQ header.
#[derive(Clone, Debug)]
pub struct Record {
    pub name: String,
    pub kind: String,
    pub shape: Vec<usize>,
    pub parts: BTreeMap<String, Part>,
    pub code: Option<FitqCode>,
    pub unit: Option<f32>,
    pub rot_in: usize,
    pub rot_out: usize,
    pub sign_in: Option<String>,
    pub dtype: Option<String>,
    pub block: usize,
}

/// Opened and verified FITQ 1.0 container file.
pub struct FitqFile {
    pub path: PathBuf,
    pub file: Arc<File>,
    pub payload_base: u64,
    pub names: Names,
    pub partial: bool,
    pub records: BTreeMap<String, Record>,
}

/// True if `path` is a FITQ file or folder.
pub fn is_release(path: &Path) -> bool {
    tessera_checkpoint::is_fitq_release(path)
}

/// Resolves a `.fitq` file from a path.
pub(crate) fn find_fitq(path: &Path) -> Result<PathBuf, Error> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let mut found = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("fitq") {
            found.push(p);
        }
    }
    found.sort();
    match found.len() {
        0 => Err(Error::Format(format!("{}: no .fitq file", path.display()))),
        1 => Ok(found.remove(0)),
        n => Err(Error::Format(format!(
            "{}: ambiguous folder with {n} .fitq files",
            path.display()
        ))),
    }
}

fn bad(path: &Path, msg: impl std::fmt::Display) -> Error {
    Error::Format(format!("{}: {msg}", path.display()))
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Finds raw JSON value for `needle` at `want_depth`.
fn find_json_value<'a>(text: &'a [u8], needle: &[u8], want_depth: usize) -> Option<&'a [u8]> {
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < text.len() {
        let b = text[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                if depth == want_depth && text[i..].starts_with(needle) {
                    let vstart = i + needle.len();
                    let vend = scan_value_end(text, vstart)?;
                    return Some(&text[vstart..vend]);
                }
                in_str = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

fn scan_value_end(text: &[u8], start: usize) -> Option<usize> {
    if start >= text.len() {
        return None;
    }
    let mut i = start;
    if text[i] == b'{' || text[i] == b'[' {
        let mut depth = 0usize;
        let mut in_str = false;
        let mut esc = false;
        while i < text.len() {
            let b = text[i];
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(i + 1);
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        return None;
    }
    None
}

fn verify_signature(path: &Path, json_bytes: &[u8], sig: &str) -> Result<(), Error> {
    if !is_hex64(sig) {
        return Err(bad(path, "invalid meta.signature format"));
    }
    let needle = br#""signature":""#;
    let mut hits = Vec::new();
    let mut pos = 0;
    while let Some(rel) = json_bytes[pos..]
        .windows(needle.len())
        .position(|w| w == needle)
    {
        let at = pos + rel;
        hits.push(at);
        pos = at + needle.len();
    }
    if hits.len() != 1 {
        return Err(bad(path, "meta.signature key must occur once"));
    }
    let val_start = hits[0] + needle.len();
    if val_start + 64 > json_bytes.len() {
        return Err(bad(path, "truncated meta.signature"));
    }
    let mut hasher = Sha256::new();
    hasher.update(&json_bytes[..val_start]);
    hasher.update([b'0'; 64]);
    hasher.update(&json_bytes[val_start + 64..]);
    let got = hex_digest(&hasher.finalize());
    if got != sig {
        return Err(bad(path, "meta.signature mismatch"));
    }
    Ok(())
}

fn verify_weights_hash(path: &Path, json_bytes: &[u8], want: &str) -> Result<(), Error> {
    if !is_hex64(want) {
        return Err(bad(path, "invalid meta.weights_sha256 format"));
    }
    let t_slice = find_json_value(json_bytes, br#""tensor_sha256":"#, 2)
        .ok_or_else(|| bad(path, "missing meta.tensor_sha256"))?;
    let r_slice = find_json_value(json_bytes, br#""tensors":"#, 1)
        .ok_or_else(|| bad(path, "missing tensors"))?;
    let mut hasher = Sha256::new();
    hasher.update(br#"{"tensor_sha256":"#);
    hasher.update(t_slice);
    hasher.update(br#","tensors":"#);
    hasher.update(r_slice);
    hasher.update(b"}");
    let got = hex_digest(&hasher.finalize());
    if got != want {
        return Err(bad(path, "meta.weights_sha256 mismatch"));
    }
    Ok(())
}

fn parse_parts(
    path: &Path,
    name: &str,
    v: &serde_json::Value,
) -> Result<BTreeMap<String, Part>, Error> {
    let obj = v
        .as_object()
        .ok_or_else(|| bad(path, format!("{name}: parts must be object")))?;
    let mut out = BTreeMap::new();
    for (k, arr) in obj {
        let items = arr
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or_else(|| bad(path, format!("{name}.{k}: part must be [off, len]")))?;
        let offset = items[0]
            .as_u64()
            .ok_or_else(|| bad(path, format!("{name}.{k}: bad offset")))?;
        let nbytes = items[1]
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| bad(path, format!("{name}.{k}: bad nbytes")))?;
        out.insert(k.clone(), Part { offset, nbytes });
    }
    Ok(out)
}

fn parse_record(path: &Path, name: &str, v: &serde_json::Value) -> Result<Record, Error> {
    let obj = v
        .as_object()
        .ok_or_else(|| bad(path, format!("{name}: record must be object")))?;
    let str_key = |k: &str| -> Result<String, Error> {
        obj.get(k)
            .and_then(|x| x.as_str())
            .map(str::to_string)
            .ok_or_else(|| bad(path, format!("{name}: missing string {k}")))
    };
    let kind = str_key("kind")?;
    let _ = str_key("role")?;
    let _ = obj
        .get("layer")
        .and_then(|x| x.as_i64())
        .ok_or_else(|| bad(path, format!("{name}: missing int layer")))?;
    let shape_arr = obj
        .get("shape")
        .and_then(|x| x.as_array())
        .ok_or_else(|| bad(path, format!("{name}: missing shape")))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for dim in shape_arr {
        let d = dim
            .as_u64()
            .ok_or_else(|| bad(path, format!("{name}: bad shape dim")))?;
        shape.push(d as usize);
    }
    let parts_v = obj
        .get("parts")
        .ok_or_else(|| bad(path, format!("{name}: missing parts")))?;
    let parts = parse_parts(path, name, parts_v)?;

    let mut code = None;
    let mut unit = None;
    let mut rot_in = 1usize;
    let mut rot_out = 1usize;
    let mut sign_in = None;
    let mut dtype = None;
    let mut block = 1usize;

    match kind.as_str() {
        "packed" => {
            let cname = str_key("code")?;
            let c = FitqCode::from_name(&cname)
                .filter(|&x| !matches!(x, FitqCode::Plain8))
                .ok_or_else(|| bad(path, format!("{name}: unknown code {cname}")))?;
            let u = obj
                .get("unit")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| bad(path, format!("{name}: bad unit")))?;
            rot_in = obj
                .get("rot_in")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad(path, format!("{name}: missing rot_in")))?
                as usize;
            rot_out = obj
                .get("rot_out")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad(path, format!("{name}: missing rot_out")))?
                as usize;
            sign_in = match obj.get("sign_in") {
                Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(s.clone()),
                _ => return Err(bad(path, format!("{name}: bad sign_in"))),
            };
            code = Some(c);
            unit = Some(u);
        }
        "plain8" => {
            rot_in = obj
                .get("rot_in")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad(path, format!("{name}: missing rot_in")))?
                as usize;
            rot_out = obj
                .get("rot_out")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad(path, format!("{name}: missing rot_out")))?
                as usize;
            sign_in = match obj.get("sign_in") {
                Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(s.clone()),
                _ => return Err(bad(path, format!("{name}: bad sign_in"))),
            };
            code = Some(FitqCode::Plain8);
            unit = Some(1.0);
        }
        "packedrow" => {
            let cname = str_key("code")?;
            let c = FitqCode::from_name(&cname)
                .filter(|&x| !matches!(x, FitqCode::Plain8))
                .ok_or_else(|| bad(path, format!("{name}: unknown code {cname}")))?;
            let u = obj
                .get("unit")
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| bad(path, format!("{name}: bad unit")))?;
            code = Some(c);
            unit = Some(u);
        }
        "exact" => {
            dtype = Some(str_key("dtype")?);
        }
        "signs" => {
            block = obj
                .get("block")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| bad(path, format!("{name}: missing block")))?
                as usize;
        }
        "int8row" => {}
        _ => {}
    }

    Ok(Record {
        name: name.to_string(),
        kind,
        shape,
        parts,
        code,
        unit,
        rot_in,
        rot_out,
        sign_in,
        dtype,
        block,
    })
}

fn check_layout(
    path: &Path,
    records: &BTreeMap<String, Record>,
    payload_len: u64,
) -> Result<(), Error> {
    let mut expected = 0u64;
    let mut last_end = 0u64;
    for (tname, rec) in records {
        for (pname, part) in &rec.parts {
            if part.offset != expected {
                return Err(bad(
                    path,
                    format!("{tname}.{pname}: offset {} != {expected}", part.offset),
                ));
            }
            last_end = part
                .offset
                .checked_add(part.nbytes)
                .ok_or_else(|| bad(path, format!("{tname}.{pname}: offset overflow")))?;
            expected = last_end.next_multiple_of(64);
        }
    }
    if last_end != payload_len {
        return Err(bad(
            path,
            format!("file payload {payload_len} != expected {last_end}"),
        ));
    }
    Ok(())
}

impl FitqFile {
    /// Opens and validates a FITQ 1.0 file or folder.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file_path = find_fitq(path)?;
        let mut f = File::open(&file_path)?;
        let file_len = f.metadata()?.len();
        if file_len < 16 {
            return Err(bad(&file_path, "file shorter than 16-byte preamble"));
        }
        let mut pre = [0u8; 16];
        f.read_exact(&mut pre)?;
        if &pre[0..4] != MAGIC {
            return Err(bad(&file_path, "bad FITQ magic"));
        }
        let ver = u32::from_le_bytes(pre[4..8].try_into().expect("u32"));
        if ver != 1 {
            return Err(bad(
                &file_path,
                format!("unsupported container version {ver}"),
            ));
        }
        let hlen = u64::from_le_bytes(pre[8..16].try_into().expect("u64"));
        let payload_base = 16u64
            .checked_add(hlen)
            .ok_or_else(|| bad(&file_path, "header length overflow"))?;
        if hlen == 0 || !payload_base.is_multiple_of(64) || payload_base > file_len {
            return Err(bad(&file_path, format!("invalid header length {hlen}")));
        }
        let mut raw = vec![0u8; hlen as usize];
        f.read_exact(&mut raw)?;
        let mut trimmed_len = raw.len();
        while trimmed_len > 0 && raw[trimmed_len - 1] == b' ' {
            trimmed_len -= 1;
        }
        let pad = raw.len() - trimmed_len;
        if pad >= 64 || trimmed_len == 0 || raw[trimmed_len - 1] != b'}' {
            return Err(bad(&file_path, "invalid header space padding"));
        }
        let json_bytes = &raw[..trimmed_len];
        let root: serde_json::Value =
            serde_json::from_slice(json_bytes).map_err(|e| bad(&file_path, e))?;
        let top = root
            .as_object()
            .ok_or_else(|| bad(&file_path, "header must be JSON object"))?;
        if top.len() != 4
            || !top.contains_key("format")
            || !top.contains_key("version")
            || !top.contains_key("meta")
            || !top.contains_key("tensors")
        {
            return Err(bad(&file_path, "unexpected top-level header keys"));
        }
        if top["format"].as_str() != Some("FITQ") || top["version"].as_u64() != Some(1) {
            return Err(bad(&file_path, "header format/version mismatch"));
        }
        let meta = top["meta"]
            .as_object()
            .ok_or_else(|| bad(&file_path, "meta must be object"))?;
        if meta.contains_key("sizes") || meta.contains_key("stats") {
            return Err(bad(&file_path, "1.0 header must not carry sizes or stats"));
        }
        let sig = meta
            .get("signature")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad(&file_path, "missing meta.signature"))?;
        verify_signature(&file_path, json_bytes, sig)?;
        let whash = meta
            .get("weights_sha256")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad(&file_path, "missing meta.weights_sha256"))?;
        verify_weights_hash(&file_path, json_bytes, whash)?;

        let names_v = meta
            .get("names")
            .ok_or_else(|| bad(&file_path, "missing meta.names"))?;
        let names_obj = names_v
            .as_object()
            .filter(|m| m.len() == 4)
            .ok_or_else(|| bad(&file_path, "meta.names must have 4 keys"))?;
        let names: Names = serde_json::from_value(names_v.clone())
            .map_err(|e| bad(&file_path, format!("meta.names: {e}")))?;
        if names.layers.is_empty()
            || names.experts.is_empty()
            || names.embedding.is_empty()
            || names.head.is_empty()
            || names_obj.len() != 4
        {
            return Err(bad(&file_path, "meta.names values must be non-empty"));
        }
        let partial = meta.get("partial").is_some_and(|v| !v.is_null());

        let tensors_obj = top["tensors"]
            .as_object()
            .filter(|t| !t.is_empty())
            .ok_or_else(|| bad(&file_path, "tensors must be non-empty object"))?;
        let mut records = BTreeMap::new();
        for (name, rec_v) in tensors_obj {
            records.insert(name.clone(), parse_record(&file_path, name, rec_v)?);
        }
        check_layout(&file_path, &records, file_len - payload_base)?;

        Ok(Self {
            path: file_path,
            file: Arc::new(f),
            payload_base,
            names,
            partial,
            records,
        })
    }

    /// Reads exact bytes from file offset `self.payload_base + off`.
    pub fn read_payload(&self, off: u64, dst: &mut [u8]) -> Result<(), Error> {
        let abs = self.payload_base + off;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(dst, abs)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(abs))?;
            f.read_exact(dst)?;
            Ok(())
        }
    }

    /// Reads an entire named part of `rec`.
    pub fn read_part(&self, rec: &Record, part_name: &str) -> Result<Vec<u8>, Error> {
        let part = rec.parts.get(part_name).ok_or_else(|| {
            bad(
                &self.path,
                format!("{}: missing part {part_name}", rec.name),
            )
        })?;
        let mut buf = vec![0u8; part.nbytes as usize];
        self.read_payload(part.offset, &mut buf)?;
        Ok(buf)
    }

    /// Reads a sub-range `[rel..rel + len]` of a named part.
    pub fn read_part_range(
        &self,
        rec: &Record,
        part_name: &str,
        rel: u64,
        len: usize,
    ) -> Result<Vec<u8>, Error> {
        let part = rec.parts.get(part_name).ok_or_else(|| {
            bad(
                &self.path,
                format!("{}: missing part {part_name}", rec.name),
            )
        })?;
        if rel + len as u64 > part.nbytes {
            return Err(bad(
                &self.path,
                format!("{}.{part_name}: range out of bounds", rec.name),
            ));
        }
        let mut buf = vec![0u8; len];
        self.read_payload(part.offset + rel, &mut buf)?;
        Ok(buf)
    }

    /// Reads the `bits` part of `sign_name`, validating length.
    pub fn read_signs(&self, sign_name: &str, len: usize, rot: usize) -> Result<Vec<u8>, Error> {
        let rec = self
            .records
            .get(sign_name)
            .ok_or_else(|| bad(&self.path, format!("missing signs record {sign_name}")))?;
        if rec.kind != "signs" || rec.shape != [len] || rec.block != rot {
            return Err(bad(&self.path, format!("signs {sign_name} mismatch")));
        }
        let want = sign_bytes(len, rot);
        let bits = self.read_part(rec, "bits")?;
        if bits.len() != want {
            return Err(bad(&self.path, format!("signs {sign_name} size mismatch")));
        }
        Ok(bits)
    }
}
