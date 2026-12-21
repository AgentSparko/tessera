use crate::testing::floats;
use crate::{Error, File, Offer, Stored};
use std::path::PathBuf;
use tessera_engine::Reads;

/// Writes a header and tensor bytes to a temporary file.
fn write(name: &str, header: &str, data: &[u8]) -> PathBuf {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    tessera_testkit::stage(&format!("{name}.safetensors"), &bytes)
}

const B: [u8; 4] = [0x80, 0x3f, 0x00, 0xbf];

const HEADER: &str = r#"{"__metadata__":{"format":"pt"},
"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
"b":{"dtype":"BF16","shape":[1,2],"data_offsets":[8,12]},
"c":{"dtype":"I64","shape":[1],"data_offsets":[12,20]}}"#;

/// `HEADER` bytes: a = [1.5, -2.0], b = [1.0, -0.5], c = 7.
fn header_data() -> Vec<u8> {
    let mut data = floats(&[1.5, -2.0]);
    data.extend(B);
    data.extend(7i64.to_le_bytes());
    data
}

#[test]
fn widens_to_f32() {
    let path = write("widen", HEADER, &header_data());
    let f = File::open(&path).unwrap();
    assert_eq!(f.floats("a").unwrap(), [1.5, -2.0]);
    assert_eq!(f.floats("b").unwrap(), [1.0, -0.5]);
    assert_eq!(f.shape("b"), Some(&[1, 2][..]));
    assert!(matches!(f.floats("c"), Err(Error::DType(_))));
    assert!(matches!(f.floats("d"), Err(Error::Missing(_))));
    let stored: Vec<Stored> = f.slices().iter().map(|s| s.stored).collect();
    assert_eq!(stored, [Stored::F32, Stored::BF16, Stored::Other]);
    assert!(matches!(Offer::packed(&f, "a"), Err(Error::DType(_))));
    assert_eq!(Offer::packed(&f, "b").unwrap(), B);
    assert_eq!(Offer::packed_rows(&f, "b", (0, 1)).unwrap(), B);
    assert_eq!(crate::open(&path, None).unwrap().packed("b").unwrap(), B);
    let nh = r#"{"__metadata__":null,"h":{"dtype":"F16","shape":[3],"data_offsets":[0,6]}}"#;
    let np = write("null-meta", nh, &[0x00, 0x3c, 0x66, 0x2e, 0x80, 0xc2]);
    let nf = File::open(&np).unwrap();
    assert!(nf.floats("h").unwrap() == [1.0, 0.099_975_586, -3.25] && nf.meta("format").is_none());
    std::fs::remove_file(np).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn refuses_short_files() {
    let path = write("short", HEADER, &[0; 8]);
    assert!(matches!(File::open(&path), Err(Error::Format(_))));
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, 99u64.to_le_bytes()).unwrap();
    assert!(matches!(File::open(&path), Err(Error::Format(_))));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn reads_filed_spans() {
    // Two reader threads, starting off a block boundary.
    let bytes = 10 << 20;
    let header = format!(
        r#"{{"w":{{"dtype":"BF16","shape":[{}],"data_offsets":[2,{}]}}}}"#,
        bytes / 2,
        2 + bytes
    );
    let data: Vec<u8> = (0..2 + bytes).map(|i| (i % 251) as u8).collect();
    let path = write("filed", &header, &data);
    let raw = std::fs::File::open(&path).unwrap();
    assert!(tessera_pagecache::is_local(&raw));
    let span = File::open(&path).unwrap().filed("w").unwrap();
    for reads in [Reads::Cached, Reads::Direct, Reads::Mmap] {
        let mut got = vec![0u8; span.bytes()];
        span.read(&mut got, reads).unwrap();
        assert!(got == data[2..], "{reads:?} reads differ");
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn widens_large_tensors() {
    use tessera_engine::{Bf16, F16};
    let n = 200_003usize;
    let bits = |m: usize, mask: u16| -> Vec<u16> {
        (0..n)
            .map(|i| ((i * m) as u16) & mask | ((i as u16 & 1) << 15))
            .collect()
    };
    let (bf_bits, f16_bits) = (bits(257, 0x7f7f), bits(193, 0x7bff));
    let f32_vals: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 10_000.0).collect();
    let le16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|b| b.to_le_bytes()).collect() };
    let mut data = le16(&bf_bits);
    let f16_at = data.len();
    data.extend(le16(&f16_bits));
    let f32_at = data.len();
    data.extend(floats(&f32_vals));
    let end = data.len();
    let header = format!(
        r#"{{"bf":{{"dtype":"BF16","shape":[{n}],"data_offsets":[0,{f16_at}]}},"h":{{"dtype":"F16","shape":[{n}],"data_offsets":[{f16_at},{f32_at}]}},"f":{{"dtype":"F32","shape":[{n}],"data_offsets":[{f32_at},{end}]}}}}"#
    );
    let path = write("large_floats", &header, &data);
    let f = File::open(&path).unwrap();
    let stored: Vec<Stored> = f.slices().iter().map(|s| s.stored).collect();
    assert_eq!(stored, [Stored::BF16, Stored::F32, Stored::F16]);
    let got_bf = f.floats("bf").unwrap();
    for (g, &b) in got_bf.iter().zip(&bf_bits) {
        assert_eq!(g.to_bits(), f32::from(Bf16(b)).to_bits());
    }
    let got_f16 = f.floats("h").unwrap();
    for (g, &h) in got_f16.iter().zip(&f16_bits) {
        assert_eq!(g.to_bits(), f32::from(F16(h)).to_bits());
    }
    assert_eq!(f.floats("f").unwrap(), f32_vals);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn honors_reads_mode() {
    let path = write("reads_mode", HEADER, &header_data());
    for reads in [Reads::Cached, Reads::Direct, Reads::Mmap] {
        let f = File::open_with(&path, reads).unwrap();
        assert_eq!(f.reads(), reads);
        assert_eq!(f.floats("a").unwrap(), [1.5, -2.0]);
        assert_eq!(f.bytes("b").unwrap(), B);
        let mut dst = [0u8; 4];
        f.read_into("b", 0, &mut dst).unwrap();
        assert_eq!(dst, B);
        let opened = crate::open_with(&path, None, reads).unwrap();
        assert_eq!(opened.packed("b").unwrap(), B);
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn direct_survives_rename() {
    let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    let (ones, twos) = (floats(&[1.0; 4]), floats(&[2.0; 4]));
    let path = write("direct_rename_orig", header, &ones);
    let repl = write("direct_rename_repl", header, &twos);
    let f = File::open_with(&path, Reads::Direct).unwrap();
    std::fs::rename(&repl, &path).unwrap();
    assert_eq!(f.floats("w").unwrap(), [1.0; 4]);
    let mut dst = [0u8; 16];
    f.filed("w").unwrap().read(&mut dst, Reads::Direct).unwrap();
    assert_eq!(dst, ones.as_slice());
    // A fresh open sees the replacement file.
    let fresh = File::open_with(&path, Reads::Direct).unwrap();
    assert_eq!(fresh.floats("w").unwrap(), [2.0; 4]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn exlr8_release_needs_exlr8() {
    let dir = tessera_testkit::Scratch::new("exlr8_unlinked");
    std::fs::write(dir.join("exlr8-vocab.safetensors"), b"").unwrap();
    let Err(err) = crate::open(&dir, None) else {
        panic!("an exlr8 release opened without tessera-exlr8");
    };
    assert!(err.to_string().contains("link tessera-exlr8"), "{err}");
}

