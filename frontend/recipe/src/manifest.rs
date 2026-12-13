//! Safetensors manifest resolution and metadata extraction for Hugging Face repos.

use crate::hub::{get_range, http, make_parent, part_of, small_spans};
use crate::{Error, io};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{Read, Seek, Write};
use std::path::Path;

const FORMAT: &str = "exlr8-v4-manifest";
const MAX_HEADER: u64 = 128 << 20;

/// Resolved manifest file path inside an exlr8 repository.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Pick {
    Json(String),
    Safe(String),
}

/// Picks `name` from repository filenames, refusing `.json` + `.safetensors` ambiguity.
pub(crate) fn pick_manifest(repo: &str, name: &str, names: &[String]) -> Result<Pick, Error> {
    let json = format!("manifests/exlr8-manifest-{name}.json");
    let safe = format!("manifests/exlr8-manifest-{name}.safetensors");
    let has_json = names.iter().any(|n| n == &json);
    let has_safe = names.iter().any(|n| n == &safe);
    match (has_json, has_safe) {
        (true, true) => Err(Error::Source(
            repo.into(),
            "ambiguous manifest: both .json and .safetensors exist",
        )),
        (false, true) => Ok(Pick::Safe(safe)),
        (true, false) => Ok(Pick::Json(json)),
        (false, false) => Err(Error::Source(
            repo.into(),
            "manifest not found in repository",
        )),
    }
}

pub(crate) fn check_header_len(source: &str, len: u64, size: Option<u64>) -> Result<(), Error> {
    let end = len.checked_add(8).ok_or_else(|| short(source))?;
    if len == 0 || size.is_some_and(|s| end > s) {
        return Err(short(source));
    }
    if len > MAX_HEADER || usize::try_from(len).is_err() {
        return Err(Error::Http(
            source.into(),
            format!("safetensors header too large: {len} bytes"),
        ));
    }
    Ok(())
}

/// Reads raw JSON header bytes from a local safetensors file.
pub(crate) fn read_header(path: &Path) -> Result<Vec<u8>, Error> {
    let mut file = std::fs::File::open(path).map_err(io(path))?;
    let size = file.metadata().map_err(io(path))?.len();
    let mut head = [0u8; 8];
    file.read_exact(&mut head).map_err(io(path))?;
    let len = u64::from_le_bytes(head);
    check_header_len(&path.display().to_string(), len, Some(size))?;
    let mut header = vec![0u8; len as usize];
    file.read_exact(&mut header).map_err(io(path))?;
    Ok(header)
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "__metadata__")]
    meta: Option<BTreeMap<String, String>>,
}

/// Extracts `__metadata__.manifest` from a safetensors manifest header.
pub(crate) fn safe_manifest(header: &[u8]) -> Result<String, String> {
    let parsed: Header = serde_json::from_slice(header).map_err(|e| e.to_string())?;
    let Some(meta) = parsed.meta else {
        return Err("safetensors manifest missing __metadata__".into());
    };
    let fmt = meta.get("format").map(String::as_str);
    if fmt != Some(FORMAT) {
        return Err(format!("format {fmt:?} is not {FORMAT:?}"));
    }
    let Some(raw) = meta.get("manifest").filter(|s| !s.is_empty()) else {
        return Err("safetensors manifest missing 'manifest' metadata".into());
    };
    Ok(raw.clone())
}

fn short(url: &str) -> Error {
    Error::Http(url.into(), "short safetensors header".into())
}

fn parse_dec(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn check_content_range(url: &str, header: Option<&str>, from: u64, last: u64) -> Result<(), Error> {
    let bad = |msg: String| Error::Http(url.into(), msg);
    let Some(raw) = header else {
        return Err(bad("missing Content-Range header".into()));
    };
    let Some((unit, spec)) = raw.trim().split_once(' ') else {
        return Err(bad(format!("invalid Content-Range: {raw}")));
    };
    if !unit.eq_ignore_ascii_case("bytes") {
        return Err(bad(format!("invalid Content-Range: {raw}")));
    }
    let Some((span, total)) = spec.trim().split_once('/') else {
        return Err(bad(format!("invalid Content-Range: {raw}")));
    };
    let Some((a, b)) = span.split_once('-') else {
        return Err(bad(format!("invalid Content-Range: {raw}")));
    };
    let (Some(start), Some(end)) = (parse_dec(a), parse_dec(b)) else {
        return Err(bad(format!("invalid Content-Range: {raw}")));
    };
    if total != "*" {
        let Some(complete) = parse_dec(total) else {
            return Err(bad(format!("invalid Content-Range: {raw}")));
        };
        if end >= complete {
            return Err(bad(format!("invalid Content-Range: {raw}")));
        }
    }
    if start != from || end != last {
        return Err(bad(format!(
            "wrong Content-Range: {raw} (expected bytes {from}-{last})"
        )));
    }
    Ok(())
}

/// Reads exactly `len` bytes of `url` from byte `from`.
pub(crate) fn read_range(
    url: &str,
    token: Option<&str>,
    from: u64,
    len: u64,
) -> Result<Vec<u8>, Error> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let cap = len.checked_add(1).ok_or_else(|| short(url))?;
    let last = from
        .checked_add(len)
        .and_then(|end| end.checked_sub(1))
        .ok_or_else(|| short(url))?;
    let range = format!("bytes={from}-{last}");
    let response = get_range(url, token, Some(&range)).map_err(|e| http(url)(*e))?;
    if response.status() != 206 {
        return Err(Error::Http(
            url.into(),
            "the server ignored the byte range".into(),
        ));
    }
    check_content_range(url, response.header("Content-Range"), from, last)?;
    if let Some(raw_len) = response.header("Content-Length") {
        let Some(declared) = parse_dec(raw_len.trim()) else {
            return Err(Error::Http(
                url.into(),
                format!("invalid Content-Length: {raw_len}"),
            ));
        };
        if declared != len {
            let kind = if declared < len { "short" } else { "oversized" };
            return Err(Error::Http(
                url.into(),
                format!("{kind} byte range: Content-Length {declared} != {len}"),
            ));
        }
    }
    let mut bytes = Vec::new();
    let reader = response.into_reader().take(cap);
    std::io::BufReader::new(reader)
        .read_to_end(&mut bytes)
        .map_err(|e| Error::Http(url.into(), e.to_string()))?;
    if (bytes.len() as u64) < len {
        return Err(Error::Http(
            url.into(),
            format!("short byte range: {} of {len} bytes", bytes.len()),
        ));
    }
    if bytes.len() as u64 > len {
        return Err(Error::Http(
            url.into(),
            format!("oversized byte range: more than {len} bytes"),
        ));
    }
    Ok(bytes)
}

/// Reads a remote safetensors length prefix and JSON header.
pub(crate) fn remote_header(
    url: &str,
    token: Option<&str>,
    size: Option<u64>,
) -> Result<(Vec<u8>, Vec<u8>), Error> {
    let head = read_range(url, token, 0, 8)?;
    let len = u64::from_le_bytes(head.as_slice().try_into().map_err(|_| short(url))?);
    check_header_len(url, len, size)?;
    let header = read_range(url, token, 8, len)?;
    Ok((head, header))
}

/// Absolute file ranges of small tensors used during sizing.
pub(crate) fn small_ranges(
    source: &str,
    header: &[u8],
    size: u64,
) -> Result<Vec<(u64, u64)>, Error> {
    let base = 8 + header.len() as u64;
    let mut spans = small_spans(header);
    for (from, to) in &mut spans {
        *to = base
            .checked_add(*to)
            .filter(|&end| end <= size)
            .ok_or_else(|| short(source))?;
        *from += base;
    }
    Ok(spans)
}

/// Writes `url`'s safetensors header and small spans to `path`.
pub(crate) fn fetch_header(
    url: &str,
    path: &Path,
    token: Option<&str>,
    size: u64,
) -> Result<(), Error> {
    let (head, header) = remote_header(url, token, Some(size))?;
    let ranges = small_ranges(url, &header, size)?;
    make_parent(path)?;
    let part = part_of(path);
    let fill = || -> Result<(), Error> {
        let mut file = std::fs::File::create(&part).map_err(io(&part))?;
        file.write_all(&head).map_err(io(&part))?;
        file.write_all(&header).map_err(io(&part))?;
        file.set_len(size).map_err(io(&part))?;
        for (at, end) in ranges {
            let bytes = read_range(url, token, at, end - at)?;
            file.seek(std::io::SeekFrom::Start(at)).map_err(io(&part))?;
            file.write_all(&bytes).map_err(io(&part))?;
        }
        Ok(())
    };
    if let Err(e) = fill() {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    std::fs::rename(&part, path).map_err(io(path))
}
