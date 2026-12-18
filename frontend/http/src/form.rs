//! `multipart/form-data` bodies.

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_param<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    for line in header.lines() {
        let Some((hdr, val)) = line.split_once(':') else {
            continue;
        };
        if !hdr.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for part in val.split(';') {
            let Some((k, v)) = part.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim().trim_matches('"'));
            }
        }
    }
    None
}

/// One named field from a multipart form body.
pub struct FormPart<'a> {
    pub name: &'a str,
    pub filename: Option<&'a str>,
    pub data: &'a [u8],
}

/// Splits a `multipart/form-data` body into named parts.
pub fn multipart_parts<'a>(
    content_type: &str,
    body: &'a [u8],
) -> Result<Vec<FormPart<'a>>, &'static str> {
    let boundary = content_type
        .split(';')
        .find_map(|p| {
            let (k, v) = p.split_once('=')?;
            k.trim().eq_ignore_ascii_case("boundary").then_some(v)
        })
        .map(|v| v.trim().trim_matches('"'))
        .filter(|v| !v.is_empty())
        .ok_or("missing multipart boundary")?;
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let mut pos = find_bytes(body, &delim).ok_or("malformed multipart body")?;
    while pos < body.len() {
        pos += delim.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let next = find_bytes(&body[pos..], &delim).unwrap_or(body.len() - pos);
        let mut part = &body[pos..pos + next];
        pos += next;
        part = part
            .strip_suffix(b"\r\n")
            .or_else(|| part.strip_suffix(b"\n"))
            .unwrap_or(part);
        let Some((hdr_end, sep_len)) = find_bytes(part, b"\r\n\r\n")
            .map(|i| (i, 4))
            .or_else(|| find_bytes(part, b"\n\n").map(|i| (i, 2)))
        else {
            continue;
        };
        let hdr = std::str::from_utf8(&part[..hdr_end]).unwrap_or_default();
        let data = &part[hdr_end + sep_len..];
        let Some(name) = parse_param(hdr, "name") else {
            continue;
        };
        parts.push(FormPart {
            name,
            filename: parse_param(hdr, "filename"),
            data,
        });
    }
    Ok(parts)
}

/// Trimmed non-empty UTF-8 form field value.
pub fn trim_field(data: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(data).trim().to_string();
    (!s.is_empty()).then_some(s)
}
