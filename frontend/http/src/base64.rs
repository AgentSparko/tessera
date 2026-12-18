//! RFC 4648 base64 encoding and decoding.

use std::sync::atomic::{AtomicU8, Ordering};
use tessera_engine::codec::{parallel_chunks, workers};

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes full 3-byte input chunks into 4-byte ASCII chunks.
fn encode_scalar(in_chunks: &[[u8; 3]], out_chunks: &mut [[u8; 4]]) {
    for (g, slot) in in_chunks.iter().zip(out_chunks) {
        let n = u32::from(g[0]) << 16 | u32::from(g[1]) << 8 | u32::from(g[2]);
        slot[0] = ALPHABET[(n >> 18) as usize];
        slot[1] = ALPHABET[((n >> 12) & 63) as usize];
        slot[2] = ALPHABET[((n >> 6) & 63) as usize];
        slot[3] = ALPHABET[(n & 63) as usize];
    }
}

/// Encodes 48-byte blocks via NEON `vld3`/`vtbl4`/`vst4`.
#[cfg(target_arch = "aarch64")]
fn encode_neon(src: &[u8], dst: &mut [u8]) -> usize {
    use std::arch::aarch64::{
        uint8x16x4_t, vandq_u8, vdupq_n_u8, vld1q_u8, vld3q_u8, vorrq_u8, vqtbl4q_u8, vshlq_n_u8,
        vshrq_n_u8, vst4q_u8,
    };
    let blocks = src.len() / 48;
    if blocks == 0 {
        return 0;
    }
    // NEON reads `blocks * 48` and writes `blocks * 64` bytes.
    unsafe {
        let tbl = uint8x16x4_t(
            vld1q_u8(ALPHABET.as_ptr()),
            vld1q_u8(ALPHABET.as_ptr().add(16)),
            vld1q_u8(ALPHABET.as_ptr().add(32)),
            vld1q_u8(ALPHABET.as_ptr().add(48)),
        );
        let mask63 = vdupq_n_u8(63);
        let mut s = src.as_ptr();
        let mut d = dst.as_mut_ptr();
        for _ in 0..blocks {
            let in3 = vld3q_u8(s);
            let i0 = vshrq_n_u8::<2>(in3.0);
            let i1 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<4>(in3.0), vshrq_n_u8::<4>(in3.1)),
                mask63,
            );
            let i2 = vandq_u8(
                vorrq_u8(vshlq_n_u8::<2>(in3.1), vshrq_n_u8::<6>(in3.2)),
                mask63,
            );
            let i3 = vandq_u8(in3.2, mask63);
            let out4 = uint8x16x4_t(
                vqtbl4q_u8(tbl, i0),
                vqtbl4q_u8(tbl, i1),
                vqtbl4q_u8(tbl, i2),
                vqtbl4q_u8(tbl, i3),
            );
            vst4q_u8(d, out4);
            s = s.add(48);
            d = d.add(64);
        }
    }
    blocks * 48
}

/// Standard base64 with padding.
pub fn encode(bytes: &[u8]) -> String {
    let out_len = bytes.len().div_ceil(3) * 4;
    let mut out = vec![0u8; out_len];
    #[cfg(target_arch = "aarch64")]
    let done = encode_neon(bytes, &mut out);
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    let (in_chunks, rem) = bytes[done..].as_chunks::<3>();
    let out_pos = (done / 3) * 4;
    let (out_chunks, _) = out[out_pos..].as_chunks_mut::<4>();
    encode_scalar(in_chunks, out_chunks);
    let tail_pos = out_pos + in_chunks.len() * 4;
    match rem {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out[tail_pos] = ALPHABET[(n >> 18) as usize];
            out[tail_pos + 1] = ALPHABET[((n >> 12) & 63) as usize];
            out[tail_pos + 2] = b'=';
            out[tail_pos + 3] = b'=';
        }
        [b0, b1] => {
            let n = u32::from(*b0) << 16 | u32::from(*b1) << 8;
            out[tail_pos] = ALPHABET[(n >> 18) as usize];
            out[tail_pos + 1] = ALPHABET[((n >> 12) & 63) as usize];
            out[tail_pos + 2] = ALPHABET[((n >> 6) & 63) as usize];
            out[tail_pos + 3] = b'=';
        }
        _ => {}
    }
    // Every byte comes from ASCII `ALPHABET` or `b'='`.
    unsafe { String::from_utf8_unchecked(out) }
}

const PAD: u8 = 64;
const WS: u8 = 254;
const BAD: u8 = 255;

/// A 256-entry decode table. `url` adds the URL-safe `-` and `_`.
const fn table(url: bool) -> [u8; 256] {
    let mut lut = [BAD; 256];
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
    lut[b'/' as usize] = 63;
    if url {
        lut[b'-' as usize] = 62;
        lut[b'_' as usize] = 63;
    }
    lut[b'=' as usize] = PAD;
    lut[b' ' as usize] = WS;
    lut[b'\t' as usize] = WS;
    lut[b'\n' as usize] = WS;
    lut[b'\r' as usize] = WS;
    lut[0x0C] = WS;
    lut
}

type Table = [u8; 256];

const STANDARD: Table = table(false);
const ANY: Table = table(true);

/// Decodes unpadded 4-byte base64 chunks into 3-byte output chunks.
fn quads(lut: &Table, src: &[u8], dst: &mut [u8]) -> Result<(), u8> {
    let (in_quads, _) = src.as_chunks::<4>();
    let (out_trips, _) = dst.as_chunks_mut::<3>();
    for (s, o) in in_quads.iter().zip(out_trips.iter_mut()) {
        let [a, b, c, d] = s.map(|x| lut[x as usize]);
        if (a | b | c | d) >= 64 {
            for code in [WS, PAD] {
                if [a, b, c, d].contains(&code) {
                    return Err(code);
                }
            }
            return Err(BAD);
        }
        let n = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        o[0] = (n >> 16) as u8;
        o[1] = (n >> 8) as u8;
        o[2] = n as u8;
    }
    Ok(())
}

/// Decodes a clean base64 buffer with optional parallel body pass.
fn clean(lut: &Table, src: &[u8]) -> Result<Vec<u8>, u8> {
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
        quads(lut, body_in, body_out)?;
    } else {
        let g_per = 16_384usize;
        let err = AtomicU8::new(0);
        parallel_chunks(body_out, g_per * 3, n, |idx, out_s| {
            let start = idx * g_per * 4;
            let len = (out_s.len() / 3) * 4;
            if let Err(code) = quads(lut, &body_in[start..start + len], out_s) {
                let _ = err.compare_exchange(0, code, Ordering::Relaxed, Ordering::Relaxed);
            }
        });
        let code = err.load(Ordering::Relaxed);
        if code != 0 {
            return Err(code);
        }
    }
    let [a, b, c, d] = [tail[0], tail[1], tail[2], tail[3]].map(|x| lut[x as usize]);
    if [a, b, c, d].contains(&WS) {
        return Err(WS);
    }
    if a >= 64 || b >= 64 {
        return Err(if a == PAD || b == PAD { PAD } else { BAD });
    }
    if pad2 && !pad3 {
        return Err(PAD);
    }
    let cv = if pad2 {
        0
    } else if c < 64 {
        c
    } else {
        return Err(BAD);
    };
    let dv = if pad3 {
        0
    } else if d < 64 {
        d
    } else {
        return Err(BAD);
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

fn decode_with(lut: &Table, text: &str) -> Result<Vec<u8>, &'static str> {
    let raw = text.as_bytes();
    if raw.len().is_multiple_of(4) {
        match clean(lut, raw) {
            Ok(out) => return Ok(out),
            Err(WS) => {}
            Err(PAD) => return Err("unexpected base64 padding"),
            Err(_) => return Err("invalid base64 character"),
        }
    }
    let mut kept = raw.to_vec();
    kept.retain(|b| !b.is_ascii_whitespace());
    if kept.is_empty() {
        return Ok(Vec::new());
    }
    if !kept.len().is_multiple_of(4) {
        return Err("invalid base64 length");
    }
    clean(lut, &kept).map_err(|code| match code {
        PAD => "unexpected base64 padding",
        _ => "invalid base64 character",
    })
}

/// Decodes standard RFC 4648 base64, ignoring ASCII whitespace.
pub fn decode(input: &str) -> Result<Vec<u8>, &'static str> {
    decode_with(&STANDARD, input)
}

/// Decodes standard or URL-safe base64, ignoring ASCII whitespace.
pub fn base64_decode_any(input: &str) -> Result<Vec<u8>, &'static str> {
    decode_with(&ANY, input)
}
