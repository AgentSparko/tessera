//! Image data URI and base64 decoding, and the vision tower.

pub mod tower;

use crate::Error;
use std::sync::atomic::{AtomicU8, Ordering};
pub(crate) use tessera_engine::codec::decode_image;
use tessera_engine::codec::{parallel_chunks, workers};

const B64_PAD: u8 = 64;
const B64_WS: u8 = 254;
const B64_BAD: u8 = 255;

/// Builds a 256-entry base64 lookup table at compile time.
const fn build_b64_lut() -> [u8; 256] {
    let mut lut = [B64_BAD; 256];
    let mut i = 0usize;
    while i < 26 {
        lut[b'A' as usize + i] = i as u8;
        lut[b'a' as usize + i] = (i + 26) as u8;
        i += 1;
    }
    i = 0;
    while i < 10 {
        lut[b'0' as usize + i] = (i + 52) as u8;
        i += 1;
    }
    lut[b'+' as usize] = 62;
    lut[b'-' as usize] = 62;
    lut[b'/' as usize] = 63;
    lut[b'_' as usize] = 63;
    lut[b'=' as usize] = B64_PAD;
    lut[b' ' as usize] = B64_WS;
    lut[b'\t' as usize] = B64_WS;
    lut[b'\n' as usize] = B64_WS;
    lut[b'\r' as usize] = B64_WS;
    lut[0x0C] = B64_WS;
    lut
}

const B64_LUT: [u8; 256] = build_b64_lut();

/// Decodes unpadded 4-byte base64 chunks into 3-byte output chunks.
fn b64_chunk(src: &[u8], dst: &mut [u8]) -> Result<(), u8> {
    let (in_quads, _) = src.as_chunks::<4>();
    let (out_trips, _) = dst.as_chunks_mut::<3>();
    for (s, o) in in_quads.iter().zip(out_trips.iter_mut()) {
        let [a, b, c, d] = s.map(|x| B64_LUT[x as usize]);
        if (a | b | c | d) >= 64 {
            for code in [B64_WS, B64_PAD] {
                if [a, b, c, d].contains(&code) {
                    return Err(code);
                }
            }
            return Err(B64_BAD);
        }
        let n = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        o[0] = (n >> 16) as u8;
        o[1] = (n >> 8) as u8;
        o[2] = n as u8;
    }
    Ok(())
}

/// Decodes a clean base64 buffer with optional parallel body pass.
fn decode_b64_clean(src: &[u8]) -> Result<Vec<u8>, u8> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let groups = src.len() / 4;
    let body_groups = groups - 1;
    let body_in = &src[..body_groups * 4];
    let tail = &src[body_groups * 4..];
    let pad2 = tail[2] == b'=';
    let pad3 = tail[3] == b'=';
    let extra = if pad2 {
        1
    } else if pad3 {
        2
    } else {
        3
    };
    let mut out = vec![0u8; body_groups * 3 + extra];
    let body_out = &mut out[..body_groups * 3];
    let n = workers(body_in.len(), 256 * 1024);
    if n <= 1 {
        b64_chunk(body_in, body_out)?;
    } else {
        let g_per = 16_384usize;
        let err = AtomicU8::new(0);
        parallel_chunks(body_out, g_per * 3, n, |idx, out_s| {
            let start = idx * g_per * 4;
            let len = (out_s.len() / 3) * 4;
            if let Err(code) = b64_chunk(&body_in[start..start + len], out_s) {
                let _ = err.compare_exchange(0, code, Ordering::Relaxed, Ordering::Relaxed);
            }
        });
        let code = err.load(Ordering::Relaxed);
        if code != 0 {
            return Err(code);
        }
    }
    let [a, b, c, d] = [tail[0], tail[1], tail[2], tail[3]].map(|x| B64_LUT[x as usize]);
    if [a, b, c, d].contains(&B64_WS) {
        return Err(B64_WS);
    }
    if a >= 64 || b >= 64 {
        return Err(if a == B64_PAD || b == B64_PAD {
            B64_PAD
        } else {
            B64_BAD
        });
    }
    if pad2 && !pad3 {
        return Err(B64_PAD);
    }
    let cv = if pad2 {
        0
    } else if c < 64 {
        c
    } else {
        return Err(B64_BAD);
    };
    let dv = if pad3 {
        0
    } else if d < 64 {
        d
    } else {
        return Err(B64_BAD);
    };
    let v = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(cv) << 6) | u32::from(dv);
    let base = body_groups * 3;
    out[base] = (v >> 16) as u8;
    if !pad2 {
        out[base + 1] = (v >> 8) as u8;
    }
    if !pad3 {
        out[base + 2] = v as u8;
    }
    Ok(out)
}

/// Decodes standard or URL-safe base64, ignoring ASCII whitespace.
pub fn decode_base64(text: &str) -> Result<Vec<u8>, Error> {
    let raw = text.as_bytes();
    if raw.len().is_multiple_of(4) {
        match decode_b64_clean(raw) {
            Ok(out) => return Ok(out),
            Err(B64_WS) => {}
            Err(B64_PAD) => return Err("unexpected base64 padding".into()),
            Err(_) => return Err("invalid base64 character".into()),
        }
    }
    let mut clean = raw.to_vec();
    clean.retain(|b| !b.is_ascii_whitespace());
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    decode_b64_clean(&clean).map_err(|code| match code {
        B64_PAD => "unexpected base64 padding".into(),
        _ => "invalid base64 character".into(),
    })
}

/// Decodes an image data URI or raw base64 string.
pub fn decode_uri(uri: &str) -> Result<Vec<u8>, Error> {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or("malformed image data URI")?;
        if !meta.contains(";base64") {
            return Err("image data URI must use base64".into());
        }
        return decode_base64(payload);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err("remote image URLs are not fetched; pass a data URI".into());
    }
    decode_base64(trimmed)
}
