//! Tests single-file safetensors manifests, overlay overrides and checksums.

use super::format;
use super::overlay::View;
use crate::exlr8::{self, Release};
use crate::exlr8_fixture::{
    Tensor, bf16_bytes, bf16t, f16t, f32t, flip_tensor_byte, floats, halves, i64s,
    make_overlay_release, ramp, record, serve, serve_with, sum_u64, u64s, write, write_manifest,
    write_meta, write_overlay, xxh64,
};
use crate::{File, Offer, Stored};
use std::path::Path;
use tessera_engine::block::{INT4_G32, INT8_G64, MXFP8, Q8_0};
use tessera_engine::storage::Form;
use tessera_engine::trellis;

const EMPTY: [(&str, &str); 2] = [("format", "exlr8-v4-manifest"), ("manifest", "{}")];

fn check_xxh64_vectors() {
    let h: Vec<u8> = (0..100).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let seq16: Vec<u8> = (0..16).collect();
    let seq32: Vec<u8> = (0..32).collect();
    assert_eq!(xxh64(&[]), 0xef46_db37_51d8_e999);
    assert_eq!(xxh64(&[b"a"]), 0xd24e_c4f1_a98c_6e5b);
    assert_eq!(xxh64(&[b"abc"]), 0x44bc_2cf5_ad77_0999);
    assert_eq!(xxh64(&[&seq16]), 0x44b6_ef2f_b841_69f7);
    assert_eq!(xxh64(&[&seq32]), 0xcbf5_9c51_16ff_32b4);
    assert_eq!(xxh64(&[&h]), 0x4826_e367_566e_a023);
    // Streaming splits across arbitrary boundaries must match one-shot digest.
    let parts = [&h[..7], &h[7..40], &h[40..99], &h[99..]];
    assert_eq!(xxh64(&parts), 0x4826_e367_566e_a023);
}

fn check_overlay_dense(dir: &Path) {
    make_overlay_release(dir);
    assert_eq!(Release::open(dir).manifests(), ["bit225", "ov225"]);
    let base = Release::open(dir).manifest("bit225").unwrap();
    let ov = Release::open(dir).manifest("ov225").unwrap();
    let ov_file = dir.join("manifests/exlr8-manifest-ov225.safetensors");
    let l0n = "model.layers.0.norm.weight";
    assert_eq!(ov.floats(l0n).unwrap(), [2.0; 4]);
    assert_eq!(Offer::packed(&ov, l0n).unwrap(), bf16_bytes(&[2.0; 4]));
    assert_eq!(
        Offer::packed_rows(&ov, l0n, (1, 2)).unwrap(),
        bf16_bytes(&[2.0; 2])
    );
    let loc = ov.raw_location("model.norm.weight").unwrap().unwrap();
    assert_eq!(loc.path, ov_file);
    assert_eq!(ov.floats("model.norm.weight").unwrap(), [3.0; 4]);
    assert_eq!(ov.floats("aux.norm.weight").unwrap(), [9.0, 10.0]);
    assert_eq!(ov.floats("model.layers.0.tr.suh").unwrap(), [1.0; 128]);
    assert_eq!(ov.floats("model.layers.0.tr.svh").unwrap(), [4.0; 128]);
    let scaled = |name: &str, factor: f32| {
        let want = base.floats(name).unwrap();
        let got = ov.floats(name).unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b * factor).abs() <= 1e-4, "{name}: {a} vs {b}");
        }
        got
    };
    let tr_w = scaled("model.layers.0.tr.weight", 4.0);
    let tr = "model.layers.0.tr.weight";
    let tr_p = ov.packed(tr, None).unwrap();
    assert_eq!(trellis::TRELLIS_K2_ROT.unpack_all(&tr_p), tr_w);
    assert_eq!(ov.packed(tr, Some((0, 128))).unwrap(), tr_p);
    let q_w = scaled("model.layers.0.q.weight", 3.0);
    let q_p = ov.packed("model.layers.0.q.weight", None).unwrap();
    assert_eq!(trellis::TRELLIS_K3_PMCGX_ROT.unpack_all(&q_p), q_w);
    for (short, form) in [
        ("i4", &INT4_G32 as &dyn Form),
        ("i4i", &INT4_G32),
        ("mx", &MXFP8),
    ] {
        let name = format!("model.layers.0.{short}.weight");
        let want = scaled(&name, 2.0);
        assert_eq!(form.unpack_all(&ov.packed(&name, None).unwrap()), want);
        let row = ov.packed(&name, Some((1, 1))).unwrap();
        assert_eq!(form.unpack_all(&row), want[want.len() / 2..]);
    }
    for (name, factor) in [
        ("model.layers.0.blk.weight", 3.0),
        ("model.layers.0.row.weight", 2.0),
        ("model.embed_tokens.weight", 2.0),
    ] {
        let want_b = bf16_bytes(&scaled(name, factor));
        let half = &want_b[want_b.len() / 2..];
        assert_eq!(Offer::packed(&ov, name).unwrap(), want_b, "{name}");
        assert_eq!(Offer::packed_rows(&ov, name, (1, 1)).unwrap(), half);
    }
    // Switching back to a JSON manifest clears overlay overrides.
    let reset = ov.manifest("bit225").unwrap();
    assert_eq!(reset.floats("model.norm.weight").unwrap(), [1.0; 4]);
    assert_eq!(reset.floats(l0n).unwrap(), [1.0; 4]);
}

fn check_overlay_single(dir: &Path) {
    let key = "model.language_model.layers.0.norm.weight";
    let (d, v) = ([f32t(key, &[1.0, 2.0])], [f32t("norm.weight", &[1.0])]);
    write(&dir.join("dense/exlr8-dense.safetensors"), &d);
    write(&dir.join("dense/exlr8-vocab.safetensors"), &v);
    let ov = [
        f32t("dense.L000.norm.weight", &[5.0, 6.0]),
        ("__pad.0", "U8", vec![8], vec![0u8; 8]),
        f32t("vocab.norm.weight", &[7.0]),
    ];
    write_overlay(dir, "m", &EMPTY, &ov);
    let rel = exlr8::open_manifest(dir, None).unwrap();
    assert_eq!(rel.floats(key).unwrap(), [5.0, 6.0]);
    assert_eq!(rel.floats("model.norm.weight").unwrap(), [7.0]);
}

fn check_whole_manifest(dir: &Path) {
    let (l, n) = ("model.llm.layers.0.norm.weight", "model.llm.norm.weight");
    let q = "model.llm.attn_res.output_query";
    let base = [
        bf16t(l, &[1.0, 2.0]),
        bf16t(n, &[1.0, 1.0]),
        f32t(q, &[0.5, 0.5]),
        f32t("model.llm.layers.0.err_k", &[0.0]),
        f32t("model.llm.layers.0.heldout_tokens", &[0.0]),
        f32t("model.llm.layers.0.__pad0", &[0.0]),
    ];
    write(&dir.join("model-nonexperts.safetensors"), &base);
    write(&dir.join("experts/exlr8-layer-000.index.safetensors"), &[]);
    let ok_ts = [
        bf16t("dense.L000.norm.weight", &[3.0, 4.0]),
        bf16t("vocab.model.llm.norm.weight", &[5.0, 6.0]),
        f32t("vocab.model.llm.attn_res.output_query", &[7.0, 8.0]),
    ];
    write_overlay(dir, "m", &EMPTY, &ok_ts);
    let rel = Release::open(dir).manifest("m").unwrap();
    assert_eq!(rel.floats(l).unwrap(), [3.0, 4.0]);
    assert_eq!(rel.floats(n).unwrap(), [5.0, 6.0]);
    assert_eq!(Offer::packed(&rel, n).unwrap(), bf16_bytes(&[5.0, 6.0]));
    assert_eq!(rel.floats(q).unwrap(), [7.0, 8.0]);
    let ok = dir.join("manifests/exlr8-manifest-m.safetensors");
    assert_eq!(rel.raw_location(q).unwrap().unwrap().path, ok);
    let bad = |name, ts: &[Tensor], msg| {
        write_overlay(dir, name, &EMPTY, ts);
        let err = Release::open(dir).manifest(name).err().unwrap().to_string();
        assert!(err.contains(msg), "{name}: {err}");
    };
    let dup = [
        bf16t("dense.L000.norm.weight", &[3.0, 4.0]),
        bf16t("vocab.model.llm.layers.0.norm.weight", &[5.0, 6.0]),
    ];
    bad("dup", &dup, "duplicate manifest override");
    let ne = "not an eligible";
    let absent = "absent from model-nonexperts.safetensors";
    let misses = [
        ("miss", "vocab.missing.weight", absent),
        ("err", "vocab.model.llm.layers.0.err_k", ne),
        ("held", "vocab.model.llm.layers.0.heldout_tokens", ne),
        ("pad", "vocab.model.llm.layers.0.__pad0", ne),
    ];
    for (name, key, msg) in misses {
        bad(name, &[f32t(key, &[1.0])], msg);
    }
}

fn check_overlay_remote(dir: &Path) {
    let f = "exlr8-v4-manifest";
    let pad = "x".repeat(70_000);
    let big_json = format!(r#"{{"format":"{f}","note":"{pad}","dense":{{"0":{{"q":3}}}}}}"#);
    let b4 = [bf16t("vocab.norm.weight", &[4.0; 4])];
    write_overlay(dir, "big", &[("format", f), ("manifest", &big_json)], &b4);
    let nan = [("vocab.norm.weight", "BF16", vec![4], [0xC0, 0x7F].repeat(4))];
    let q3 = [("format", f), ("manifest", r#"{"dense":{"0":{"q":3}}}"#)];
    write_overlay(dir, "rnan", &q3, &nan);
    write_manifest(dir, "rdup", "{}");
    write_overlay(dir, "rdup", &EMPTY, &[]);
    let (base, server) = serve(dir.to_path_buf());
    let ov = Release::from_url(&base).manifest("ov225").unwrap();
    assert_eq!(ov.floats("model.norm.weight").unwrap(), [3.0; 4]);
    assert_eq!(ov.floats("model.layers.0.tr.suh").unwrap(), [1.0; 128]);
    let big = Release::from_url(&base).manifest("big").unwrap();
    assert_eq!(big.floats("model.norm.weight").unwrap(), [4.0; 4]);
    let dup = Release::from_url(&base).manifest("rdup").err().unwrap();
    assert!(dup.to_string().contains("ambiguous manifest"), "{dup}");
    let rnan = Release::from_url(&base).manifest("rnan").unwrap();
    let err = rnan.floats("model.norm.weight").unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");
    let _ = ureq::get(&format!("{base}/stop")).call();
    server.join().unwrap();
    check_remote_range_faults(dir);
}

#[derive(Clone, Copy, Debug)]
enum RemoteFault {
    WrongSpan,
    MissingRange,
    OverLength,
    OverStream,
    ShortContinuation,
    ContinuationOob,
    HugeKnownTotal,
    HugeUnknownTotal,
}

fn serve_faulty_remote(
    root: std::path::PathBuf,
    fault: RemoteFault,
) -> (String, std::thread::JoinHandle<()>) {
    serve_with(root, move |path, span, reply| {
        if !path.contains("exlr8-manifest-") {
            return;
        }
        let Some((start, end)) = span else {
            return;
        };
        match fault {
            RemoteFault::HugeKnownTotal | RemoteFault::HugeUnknownTotal => {
                let known = matches!(fault, RemoteFault::HugeKnownTotal);
                let (len, total) = if known { (64, "64") } else { (65_536, "*") };
                let mut body = vec![0u8; len];
                body[..8].copy_from_slice(&500_000_000u64.to_le_bytes());
                reply.headers = vec![format!("Content-Range: bytes 0-{}/{total}", len - 1)];
                reply.body = body;
            }
            RemoteFault::ContinuationOob if start == 0 => {
                reply.headers = vec![format!("Content-Range: bytes 0-{end}/*")];
            }
            RemoteFault::ContinuationOob => {
                reply.headers = vec![format!("Content-Range: bytes {start}-{end}/{}", end + 1)];
            }
            RemoteFault::WrongSpan if start > 0 => {
                let total = reply.headers[0].rsplit('/').next().unwrap().to_string();
                reply.headers = vec![format!("Content-Range: bytes 0-{}/{total}", end - start)];
            }
            RemoteFault::MissingRange if start > 0 => reply.headers.clear(),
            RemoteFault::OverLength if start > 0 => reply.body.extend_from_slice(&[0u8; 4]),
            RemoteFault::OverStream if start > 0 => {
                reply.body.extend_from_slice(&[0u8; 4]);
                reply.headers.push("Connection: close".into());
            }
            RemoteFault::ShortContinuation if start > 0 => {
                reply.body.truncate(reply.body.len().saturating_sub(4));
                reply.headers.push("Connection: close".into());
            }
            _ => {}
        }
    })
}

/// Remote reads reject bad ranges, oversized bodies, and huge headers.
fn check_remote_range_faults(dir: &Path) {
    use RemoteFault as F;
    let cases = [
        ("ov225", true, F::WrongSpan, "wrong Content-Range"),
        ("ov225", true, F::MissingRange, "missing Content-Range"),
        ("ov225", true, F::OverLength, "Content-Length"),
        ("ov225", true, F::OverStream, "oversized byte range"),
        ("big", false, F::ShortContinuation, "short byte range"),
        ("big", false, F::ContinuationOob, "lies outside the file"),
        ("ov225", false, F::HugeKnownTotal, "header in 64 bytes"),
        ("ov225", false, F::HugeUnknownTotal, "header too large"),
    ];
    for (name, read, fault, want) in cases {
        let (base, srv) = serve_faulty_remote(dir.to_path_buf(), fault);
        let err = if read {
            let ov = Release::from_url(&base).manifest(name).unwrap();
            ov.floats("model.norm.weight").unwrap_err().to_string()
        } else {
            let Err(e) = Release::from_url(&base).manifest(name) else {
                panic!("{fault:?}");
            };
            e.to_string()
        };
        assert!(err.contains(want), "{fault:?}: {err}");
        let _ = ureq::get(&format!("{base}/stop")).call();
        srv.join().unwrap();
    }
}

fn check_overlay_bad(dir: &Path) {
    let valid_json =
        r#"{"format":"exlr8-v4-manifest","name":"ov","set_id":"s1","dense":{"0":{"q":3}}}"#;
    let ok_meta = [("format", "exlr8-v4-manifest"), ("manifest", valid_json)];
    let check_err = |name: &str, meta: &[(&str, &str)], tensors: &[Tensor], want: &str| {
        write_overlay(dir, name, meta, tensors);
        let err = Release::open(dir).manifest(name).err().expect(name);
        assert!(err.to_string().contains(want), "{name}: {err}");
        let _ =
            std::fs::remove_file(dir.join(format!("manifests/exlr8-manifest-{name}.safetensors")));
    };
    let dup_dir = dir.join("dup_only");
    write(&dup_dir.join("dense/exlr8-vocab.safetensors"), &[]);
    write_manifest(&dup_dir, "a", "{}");
    write_overlay(&dup_dir, "a", &EMPTY, &[]);
    let err = exlr8::open_manifest(&dup_dir, None).err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "{err}");
    let err = Release::open(&dup_dir).manifest("a").err().unwrap();
    assert!(err.to_string().contains("ambiguous manifest"), "{err}");
    let vnorm = bf16t("vocab.norm.weight", &[1.0; 4]);
    let (f, vj, m) = ("exlr8-v4-manifest", valid_json, "manifest");
    let (fm, sl, sm) = (("format", f), "slices", "slices metadata");
    let bad_meta: &[(&[(&str, &str)], &str)] = &[
        (&[("format", "exlr8-v4"), (m, "{}")], f),
        (&[fm], "missing 'manifest'"),
        (&[fm, (m, "")], "missing 'manifest'"),
        (&[fm, (m, "[]")], "JSON object"),
        (&[fm, (m, vj), ("name", "other")], "manifest name"),
        (&[fm, (m, vj), ("set_id", "bad")], "manifest set_id"),
        (&[fm, (m, "{}"), (sl, "[]")], sm),
        (&[fm, (m, "{}"), (sl, "{")], sm),
    ];
    for (i, &(meta, want)) in bad_meta.iter().enumerate() {
        check_err(&format!("m{i}"), meta, std::slice::from_ref(&vnorm), want);
    }
    let b4 = bf16_bytes(&[1.0; 4]);
    let ns = [
        "unknown.foo",
        "dense.L0.norm.weight",
        "dense.L000.",
        "vocab.",
        "extra.aux.",
        "slices.tpX.k4.rank0.L000.chan",
    ];
    let inv = "invalid manifest tensor namespace";
    for (i, &k) in ns.iter().enumerate() {
        let t = [(k, "BF16", vec![4], b4.clone())];
        check_err(&format!("ns{i}"), &ok_meta, &t, inv);
    }
    let (nf, ne) = ("non-finite", "not an eligible");
    let (e, s, v) = (
        "extra.aux.aux.norm.weight",
        "slices.tp2.k4.rank0.L000.f8",
        "vocab.norm.weight",
    );
    let (f4, suh) = (floats(&[1.0; 4]), "dense.L000.tr.suh");
    let (ch, tt) = ("slices.tp2.k4.rank0.L000.chan", "dense.L000.tr.trellis");
    let (qt, tr) = ("dense.L000.q.k3.trellis.pmcgx", "dense.L000.tr.record");
    let (h128, b2) = (halves(&[1.0; 128]), bf16_bytes(&[1.0; 2]));
    let vm = "vocab.missing.weight";
    let cases = vec![
        (e, "F32", vec![2], floats(&[f32::NAN, 1.0]), nf),
        (e, "F32", vec![2], floats(&[f32::INFINITY, 1.0]), nf),
        (suh, "F16", vec![128], [0, 0x7E].repeat(128), nf),
        (suh, "F16", vec![128], [0, 0x7C].repeat(128), nf),
        (v, "BF16", vec![4], [0xC0, 0x7F].repeat(4), nf),
        (v, "BF16", vec![4], [0x80, 0x7F].repeat(4), nf),
        (ch, "F16", vec![2], [0, 0x7E].repeat(2), nf),
        (s, "F8_E4M3", vec![2], vec![0x7F, 0], nf),
        (s, "F8_E5M2", vec![2], vec![0x7C, 0], nf),
        (tt, "U8", vec![1, 4096], vec![0; 4096], ne),
        (qt, "U8", vec![1, 6144], vec![0; 6144], ne),
        ("dense.L000.i4.q4", "U8", vec![2, 32], vec![0; 64], ne),
        ("dense.L000.mx.fp8", "U8", vec![2, 64], vec![0; 128], ne),
        ("dense.L000.raw.bf16", "BF16", vec![2, 2], b4.clone(), ne),
        ("dense.L000.raw32.fp32", "F32", vec![2, 2], f4.clone(), ne),
        (tr, "I64", vec![8], record(1, 128, 128, 1), ne),
        ("dense.L000.tr.checksum", "U64", vec![1], vec![0; 8], ne),
        ("dense.L000.signs.in", "I8", vec![4], vec![1; 4], ne),
        ("dense.L000.err_gate", "F32", vec![1], floats(&[0.0]), ne),
        ("dense.L000.heldout_tokens", "I32", vec![1], vec![0; 4], ne),
        ("dense.L000.__pad.0", "U8", vec![8], vec![0; 8], ne),
        ("dense.L000.q.k2.suh", "F16", vec![128], h128, "unpicked"),
        (vm, "BF16", vec![4], b4.clone(), "absent from"),
        (v, "F32", vec![4], f4, "expected BF16"),
        (v, "BF16", vec![2], b2, "expected BF16 [4]"),
        ("dense.L099.norm.weight", "BF16", vec![4], b4, "checkpoint"),
    ];
    for (i, (k, dt, sh, b, want)) in cases.into_iter().enumerate() {
        check_err(&format!("c{i}"), &ok_meta, &[(k, dt, sh, b)], want);
    }
}

/// Corrupted base matrices must fail checksum verification before substitution.
fn check_corrupt_base(dir: &Path) {
    let d1 = dir.join("corrupt_dense");
    make_overlay_release(&d1);
    let dense_path = d1.join("dense/exlr8-dense-000.safetensors");
    flip_tensor_byte(&dense_path, "tr.trellis");
    flip_tensor_byte(&dense_path, "i4.q4");
    let vocab = d1.join("dense/exlr8-vocab.safetensors");
    flip_tensor_byte(&vocab, "embed_tokens.fp8");
    // Sparse header-only inspection (manifest + slices) stays valid.
    let overridden = Release::open(&d1).manifest("ov225").unwrap();
    assert!(!overridden.slices().is_empty());
    // Every read on a corrupted overridden matrix must fail.
    for name in [
        "model.layers.0.tr.suh",
        "model.layers.0.tr.svh",
        "model.layers.0.tr.codes",
        "model.layers.0.tr.weight",
        "model.layers.0.i4.weight",
        "model.embed_tokens.weight",
    ] {
        let err = overridden.floats(name).unwrap_err();
        assert!(err.to_string().contains("base checksum"), "{name}: {err}");
        if name.ends_with("suh") || name.ends_with("svh") {
            continue;
        }
        let err = Offer::packed(&overridden, name).unwrap_err();
        assert!(err.to_string().contains("base checksum"), "{name}: {err}");
    }
    // Missing base checksum on an overridden matrix must fail too.
    let d2 = dir.join("missing_ck");
    let v2 = [
        ("embed_tokens.record", "I64", vec![8], record(5, 2, 4, 1)),
        ("embed_tokens.fp8", "U8", vec![2, 4], ramp(8, 3)),
        f32t("embed_tokens.scale", &[1.0, 2.0]),
    ];
    write(&d2.join("dense/exlr8-vocab.safetensors"), &v2);
    let o2 = [f32t("vocab.embed_tokens.scale", &[2.0, 4.0])];
    write_overlay(&d2, "ov", &EMPTY, &o2);
    let r2 = Release::open(&d2).manifest("ov").unwrap();
    let err = r2.floats("model.embed_tokens.weight").unwrap_err();
    assert!(err.to_string().contains("missing base checksum"), "{err}");
    // Multi-block matrix catches block 1 corruption on row 0.
    let (d3, rows) = (dir.join("multi_block"), 130usize);
    let (fp8, scales) = (ramp(rows * 4, 5), floats(&vec![1.0; rows]));
    let b0 = xxh64(&[&fp8[..128 * 4], &scales[..128 * 4]]);
    let b1 = xxh64(&[&fp8[128 * 4..], &scales[128 * 4..]]);
    let v3 = [
        ("embed_tokens.record", "I64", vec![8], record(5, rows, 4, 1)),
        ("embed_tokens.checksum", "U64", vec![2], u64s(&[b0, b1 ^ 1])),
        ("embed_tokens.fp8", "U8", vec![rows, 4], fp8),
        ("embed_tokens.scale", "F32", vec![rows], scales),
    ];
    write(&d3.join("dense/exlr8-vocab.safetensors"), &v3);
    let o3 = [f32t("vocab.embed_tokens.scale", &vec![2.0; rows])];
    write_overlay(&d3, "ov", &EMPTY, &o3);
    let r3 = Release::open(&d3).manifest("ov").unwrap();
    let err = Offer::packed_rows(&r3, "model.embed_tokens.weight", (0, 1)).unwrap_err();
    assert!(err.to_string().contains("block 1: base checksum"), "{err}");
}

/// Malformed base `.record` tensors return format errors without panicking.
fn check_malformed_record(dir: &Path) {
    let (v1, ov) = (
        [f32t("norm.weight", &[1.0])],
        [f16t("dense.L000.tr.suh", &[128], &[1.0; 128])],
    );
    let neg = i64s(&[1, -4, 128, 2, 1, 0, 0, 0]);
    let side = i64s(&[1, 128, 128, 2, 9, 0, 0, 0]);
    let cases = [
        ("short", "I64", vec![3], i64s(&[1, 128, 128]), "malformed"),
        ("dtype", "I32", vec![8], vec![0u8; 32], "expected I64"),
        ("neg", "I64", vec![8], neg, "invalid out"),
        ("side", "I64", vec![8], side, "invalid side"),
    ];
    for (tag, dt, sh, bytes, want) in cases {
        let sub = dir.join(format!("rec_{tag}"));
        write(&sub.join("dense/exlr8-vocab.safetensors"), &v1);
        let dn = [
            ("tr.record", dt, sh, bytes),
            f16t("tr.suh", &[128], &[0.5; 128]),
        ];
        write(&sub.join("dense/exlr8-dense-000.safetensors"), &dn);
        write_overlay(&sub, "ov", &EMPTY, &ov);
        let err = Release::open(&sub).manifest("ov").err().expect(tag);
        assert!(err.to_string().contains(want), "{tag}: {err}");
    }
}

#[test]
fn overlay_manifest() {
    let dir = tessera_testkit::scratch(&format!("{}-overlay-exlr8", std::process::id()));
    let main = dir.join("main");
    check_xxh64_vectors();
    check_overlay_dense(&main);
    check_overlay_single(&dir.join("single"));
    check_whole_manifest(&dir.join("whole"));
    check_overlay_remote(&main);
    check_overlay_bad(&main);
    check_corrupt_base(&dir.join("corrupt"));
    check_malformed_record(&dir.join("malformed"));
    check_int8(&dir.join("int8"));
    check_matrices_width(&dir.join("mat-width"));
    check_vocab_override(&dir.join("vocab-ov"));
    check_vocab_compose(&dir.join("vocab-compose"));
    check_dense_overrides(&dir.join("dense-ov"));
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_vocab_override(dir: &Path) {
    make_overlay_release(dir);
    for (name, t) in [
        ("layer0", bf16t("dense.L000.norm.weight", &[2.0; 4])),
        ("vnorm", bf16t("vocab.norm.weight", &[3.0; 4])),
    ] {
        let mj = format!(
            r#"{{"format":"exlr8-v4-manifest","name":"{name}","dense":{{"0":{{"q":3}}}}}}"#
        );
        let meta = [
            ("format", "exlr8-v4-manifest"),
            ("manifest", &mj),
            ("name", name),
            ("slices", "{}"),
        ];
        write_overlay(dir, name, &meta, &[t]);
    }
    let ov_path = dir.join("alt-vocab.safetensors");
    let vt = [
        ("lm_head.record", "I64", vec![8], record(6, 2, 2, 0)),
        ("lm_head.bf16", "BF16", vec![2, 2], bf16_bytes(&[-1.0; 4])),
        bf16t("norm.weight", &[-1.0; 4]),
    ];
    write(&ov_path, &vt);
    let lay = exlr8::open_manifest_vocab(dir, Some("layer0"), Some(&ov_path)).unwrap();
    assert_eq!(lay.floats("model.norm.weight").unwrap(), [-1.0; 4]);
    assert_eq!(lay.floats("lm_head.weight").unwrap(), [-1.0; 4]);
    assert_eq!(lay.floats("model.layers.0.norm.weight").unwrap(), [2.0; 4]);
    let m = exlr8::open_manifest_vocab(dir, Some("vnorm"), Some(&ov_path))
        .err()
        .unwrap()
        .to_string();
    assert!(m.contains("conflict") && m.contains("norm.weight"), "{m}");
    use sha2::Digest as _;
    let raw = std::fs::read(&ov_path).unwrap();
    let got: String = sha2::Sha256::digest(&raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let sc = dir.join("alt.sha256");
    std::fs::write(&sc, format!("{got}  alt-vocab.safetensors\n")).unwrap();
    exlr8::verify_sha256(&ov_path, &got, Some(&sc)).unwrap();
    let bad = "0".repeat(64);
    assert!(exlr8::verify_sha256(&ov_path, &bad, Some(&sc)).is_err());
    assert!(exlr8::verify_sha256(&ov_path, &bad, None).is_err());
    assert!(exlr8::verify_sha256(&dir.join("missing.safetensors"), &got, None).is_err());
}

fn check_vocab_compose(dir: &Path) {
    let (fd, out, inp) = (dir.join("fp8_row"), 16usize, 256usize);
    let sg: Vec<_> = (0..inp).map(|j| (j * 7 + 3) % 3 == 0).collect();
    let bn: Vec<_> = (0..inp).map(|j| ((j % 9) as f32 - 4.0) * 0.25).collect();
    let on: Vec<_> = (0..inp).map(|j| ((j % 11) as f32 - 5.0) * 0.5).collect();
    let fp = |i| (((i * 19 + 5) % 120) as u8) | if i % 5 == 0 { 0x80 } else { 0 };
    let (bf, be): (Vec<_>, _) = ((0..out * inp).map(fp).collect(), ramp(out * inp, 13));
    let bs: Vec<_> = (0..out).map(|r| 0.5 + (r as f32) * 0.125).collect();
    let os: Vec<_> = (0..out).map(|r| 0.75 + (r as f32) * 0.25).collect();
    let flip = |src: &[u8], s: &[bool], rows: usize, el: usize| {
        let mut v = src.to_vec();
        for (r, j) in (0..rows).flat_map(|r| (0..s.len()).map(move |j| (r, j))) {
            v[(r * s.len() + j) * el + el - 1] ^= u8::from(s[j]) << 7;
        }
        v
    };
    let mk = |p: &Path, e: &[u8], h: &[u8], s: &[f32], ck: Option<&[u8]>, n: &[u8]| {
        let (es, hs, r5) = (floats(&bs), floats(s), record(5, out, inp, 1));
        let mut ts = vec![
            ("embed_tokens.record", "I64", vec![8], r5.clone()),
            ("embed_tokens.checksum", "U64", vec![1], sum_u64(&[e, &es])),
            ("embed_tokens.fp8", "U8", vec![out, inp], e.to_vec()),
            ("embed_tokens.scale", "F32", vec![out], es),
            ("lm_head.record", "I64", vec![8], r5),
            ("lm_head.fp8", "U8", vec![out, inp], h.to_vec()),
            ("lm_head.scale", "F32", vec![out], hs),
            ("norm.weight", "BF16", vec![inp], n.to_vec()),
        ];
        ts.extend(ck.map(|c| ("lm_head.checksum", "U64", vec![1], c.to_vec())));
        write(p, &ts);
    };
    let (ff, br, bsb) = (flip(&bf, &sg, out, 1), bf16_bytes(&bn), floats(&bs));
    let (fnm, d0) = (flip(&br, &sg, 1, 2), [bf16t("norm.weight", &[1.0; 4])]);
    let dense = |root: &Path, s| root.join(format!("dense/exlr8-{s}.safetensors"));
    write(&dense(&fd, "dense-000"), &d0);
    let (vp, bck) = (dense(&fd, "vocab"), sum_u64(&[&bf, &bsb]));
    mk(&vp, &be, &bf, &bs, Some(&bck), &br);
    let vn = bf16t("vocab.norm.weight", &on);
    let ls = f32t("vocab.lm_head.scale", &os);
    write_overlay(&fd, "both", &EMPTY, &[vn.clone(), ls.clone()]);
    write_overlay(&fd, "norm_only", &EMPTY, &[vn]);
    write_overlay(&fd, "scale_only", &EMPTY, &[ls]);
    let es = f32t("vocab.embed_tokens.scale", &os);
    write_overlay(&fd, "emb_scale", &EMPTY, &[es]);
    let (tv_ok, ok_ck) = (dir.join("tv-ok.st"), sum_u64(&[&ff, &bsb]));
    mk(&tv_ok, &be, &ff, &bs, Some(&ok_ck), &fnm);
    let (nm, lh) = ("model.norm.weight", "lm_head.weight");
    let x: Vec<_> = (0..inp).map(|j| ((j % 7) as f32 - 3.0) * 0.125).collect();
    let mv = |r: &Release, o: usize, k: usize, xv: &[f32]| -> Vec<f32> {
        let (nw, w) = (r.floats(nm).unwrap(), r.floats(lh).unwrap());
        let h: Vec<_> = xv.iter().zip(&nw).map(|(a, b)| a * b).collect();
        let dot = |r: &[f32]| r.iter().zip(&h).map(|(u, v)| u * v).sum();
        w.chunks_exact(k).take(o).map(dot).collect()
    };
    let wb = flip(&bf16_bytes(&on), &sg, 1, 2);
    let neg = |(&v, &f): (&f32, &bool)| if f { -v } else { v };
    let wf: Vec<_> = on.iter().zip(&sg).map(neg).collect();
    let open = |m: &str, p: Option<&Path>| exlr8::open_manifest_vocab(&fd, Some(m), p);
    for m in ["both", "norm_only", "scale_only"] {
        let (plain, comp) = (open(m, None).unwrap(), open(m, Some(&tv_ok)).unwrap());
        assert_eq!(mv(&comp, out, inp, &x), mv(&plain, out, inp, &x), "{m}");
        let (pk, rb) = (Offer::packed(&comp, lh).unwrap(), (inp / 128) * 132);
        let ax = Offer::packed_axis(&comp, lh, 0, (4, 8)).unwrap();
        assert_eq!(ax, pk[4 * rb..12 * rb]);
        if m != "scale_only" {
            assert!(comp.raw_location(nm).unwrap().is_none());
            assert_eq!(comp.floats(nm).unwrap(), wf);
            assert_eq!(Offer::packed(&comp, nm).unwrap(), wb);
            assert_eq!(Offer::packed_rows(&comp, nm, (8, 16)).unwrap(), wb[16..48]);
            assert_eq!(Offer::float_rows(&comp, nm, (8, 16)).unwrap(), wf[8..24]);
        }
    }
    let re = open("both", Some(&tv_ok)).unwrap();
    assert_eq!(re.with_vocab_override(&vp).unwrap().floats(nm).unwrap(), on);
    let em = open("emb_scale", Some(&tv_ok)).unwrap();
    let ew = em.floats("model.embed_tokens.weight").unwrap();
    assert_eq!(ew.len(), out * inp);
    let (mut xn, mut xc, mut xs, mut xe) = (on, ff.clone(), bs.clone(), be.clone());
    (xn[0], xc[inp + 5], xs[0], xe[0]) =
        (bn[0] + 1.0, xc[inp + 5] ^ 0x80, xs[0] + 0.5, xe[0] ^ 0x80);
    let xnb = bf16_bytes(&xn);
    for (tag, ms, e, h, s, n) in [
        ("mag", &["both"][..], &be[..], &ff[..], &bs[..], &xnb[..]),
        ("col", &["both"], &be, &xc, &bs, &fnm),
        ("sc", &["both", "scale_only"], &be, &ff, &xs, &fnm),
        ("emb", &["emb_scale"], &xe, &ff, &bs, &fnm),
    ] {
        let p = dir.join(format!("tv-{tag}.st"));
        mk(&p, e, h, s, Some(&sum_u64(&[h, &floats(s)])), n);
        for &m in ms {
            let msg = open(m, Some(&p)).err().expect(tag).to_string();
            assert!(msg.contains("conflict"), "{tag}/{m}: {msg}");
        }
    }
    let (mut bck2, tv_ck, tv_nc) = (ok_ck, dir.join("tv-ck.st"), dir.join("tv-nc.st"));
    bck2[0] ^= 0xFF;
    mk(&tv_ck, &be, &ff, &bs, Some(&bck2), &fnm);
    mk(&tv_nc, &be, &ff, &bs, None, &fnm);
    let pre = exlr8::open_manifest(&fd, Some("both")).unwrap();
    assert_eq!(pre.floats(lh).unwrap().len(), out * inp);
    assert!(pre.with_vocab_override(&tv_ck).unwrap().floats(lh).is_err());
    let nc = open("scale_only", Some(&tv_nc)).unwrap();
    let msg = nc.floats(lh).unwrap_err().to_string();
    assert!(msg.contains("missing base checksum"));
    // BF16 lm_head sign-flip composition parity.
    let (bd, r6, bx) = (dir.join("bf16"), record(6, 4, 4, 0), [0.5, -1.0, 2.0, 0.25]);
    let bw: Vec<_> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let (bn2, bon) = ([1.0, -2.0, 0.5, 3.0], [2.0, 1.5, -1.0, 0.25]);
    let bsg = [true, false, true, false];
    let (bw0, bn0) = (bf16_bytes(&bw), bf16_bytes(&bn2));
    let mkb = |p: &Path, w, n| {
        let r = ("lm_head.record", "I64", vec![8], r6.clone());
        let h = ("lm_head.bf16", "BF16", vec![4, 4], w);
        write(p, &[r, h, ("norm.weight", "BF16", vec![4], n)]);
    };
    write(&dense(&bd, "dense-000"), &d0);
    mkb(&dense(&bd, "vocab"), bw0.clone(), bn0.clone());
    write_overlay(&bd, "ov", &EMPTY, &[bf16t("vocab.norm.weight", &bon)]);
    let tv_bf = dir.join("tv-bf16.st");
    mkb(&tv_bf, flip(&bw0, &bsg, 4, 2), flip(&bn0, &bsg, 1, 2));
    let bp = exlr8::open_manifest_vocab(&bd, Some("ov"), None).unwrap();
    let bc = exlr8::open_manifest_vocab(&bd, Some("ov"), Some(&tv_bf)).unwrap();
    assert!(bc.raw_location(nm).unwrap().is_none());
    assert_eq!(bc.floats(nm).unwrap(), [-2.0, 1.5, 1.0, 0.25]);
    assert_eq!(mv(&bc, 4, 4, &bx), mv(&bp, 4, 4, &bx));
}

/// Tests `matrices` metadata and `int8 gG` dense matrices.
fn check_int8(dir: &Path) {
    let descs = r#"{"a":{"format":"int8 g64","side":"out","unit":128,"solve":"hessian"},"b":{"format":"int8 g32","side":"in","unit":128,"solve":"rtn"},"c":{"format":"int8 g64","side":"in","unit":128,"solve":"rtn"},"mx":{"format":"mxfp8","side":"replicated","solve":"copy"}}"#;
    let mats: [(&str, [usize; 3], bool); 3] = [
        ("a", [3, 128, 64], false),
        ("b", [2, 256, 32], true),
        ("c", [2, 128, 64], true),
    ];
    let build = |path: &Path, meta: &str, edit: &dyn Fn(&mut [Tensor])| -> Vec<Vec<f32>> {
        let (mut all, mut want) = (Vec::new(), Vec::new());
        for &(name, [out, inp, g], by_in) in &mats {
            let q: Vec<u8> = (0..out * inp)
                .map(|i| ((i * (7 + g) % 255) as i32 - 127) as u8)
                .collect();
            let s: Vec<f32> = (0..out * inp / g).map(|i| (i % 5) as f32 * 0.25).collect();
            let at = |i: usize| {
                if by_in {
                    (i % inp / 128 * out + i / inp) * 128 + i % 128
                } else {
                    i
                }
            };
            want.push(
                (0..out * inp)
                    .map(|i| f32::from(q[at(i)] as i8) * s[at(i) / g])
                    .collect(),
            );
            let (blocks, cols) = if by_in { (inp / 128, 128) } else { (1, inp) };
            let sh = halves(&s);
            let (qn, sn) = (q.len() / blocks, sh.len() / blocks);
            let sums: Vec<u8> = (0..blocks)
                .flat_map(|b| sum_u64(&[&q[b * qn..][..qn], &sh[b * sn..][..sn]]))
                .collect();
            let shape = |n: usize| [&[inp / 128][..usize::from(by_in)], &[out, n]].concat();
            let k = |p: &str| &*Box::leak(format!("{name}.{p}").into_boxed_str());
            let r = i64s(&[0, out as i64, inp as i64, 0, 0, 0, 0, 0]);
            all.extend([
                (k("record"), "I64", vec![8], r),
                (k("q8"), "I8", shape(cols), q),
                (k("s8"), "F16", shape(cols / g), sh),
                (k("checksum"), "U64", vec![blocks], sums),
            ]);
        }
        let (mx, mrec) = (ramp(128, 7), i64s(&[3, 2, 64, 0, 0, 0, 0, 0]));
        let msum = sum_u64(&[mx.as_slice(), &[127; 4]]);
        all.extend([
            ("mx.record", "I64", vec![8], mrec),
            ("mx.fp8", "U8", vec![2, 64], mx),
            ("mx.e8m0", "U8", vec![2, 2], vec![127; 4]),
            ("mx.checksum", "U64", vec![1], msum),
        ]);
        edit(&mut all);
        write_meta(path, &[("matrices", meta)], &all);
        want
    };
    let layer = dir.join("dense/exlr8-dense-000.safetensors");
    let want = build(&layer, descs, &|_| {});
    write(&dir.join("dense/exlr8-vocab.safetensors"), &[]);
    let release = Release::open(dir);
    let (slices, file) = (release.slices(), File::open(&layer).unwrap());
    assert!(
        slices
            .iter()
            .all(|s| !s.name.ends_with(".q8") && !s.name.ends_with(".s8"))
    );
    let forms: [&dyn Form; 3] = [&INT8_G64, &Q8_0, &INT8_G64];
    for (((name, [_, inp, _], _), w), form) in mats.iter().zip(&want).zip(forms) {
        let full = format!("model.layers.0.{name}.weight");
        let got_form = slices.iter().find(|s| s.name == full).unwrap().stored;
        assert_eq!(got_form, Stored::Form(form));
        assert_eq!(&release.floats(&full).unwrap(), w);
        let row = release.packed(&full, Some((1, 1))).unwrap();
        assert_eq!(form.unpack_all(&row), w[*inp..2 * inp]);
        format::verify_dense(&file, "dense", name).unwrap();
    }
    format::verify_dense(&file, "dense", "mx").unwrap();
    let rot = r#""copy","rotation":"attn_in""#;
    let bads = [
        (r#""mx":"#, r#""z":"#, None, "mx is not described"),
        (r#""a":{"#, r#""a":{"x":1,"#, None, "unknown field"),
        ("int8 g64", "int8 g8", None, "unknown"),
        ("mxfp8", "fp8 b32", None, "unknown"),
        (r#""out","unit":128"#, r#""out""#, None, "unknown"),
        ("hessian", "lsq", None, "unknown"),
        (r#""copy""#, rot, None, "unknown"),
        ("", "", Some((0, 0, 2)), "field 0"),
        ("", "", Some((1, 5, 0x80)), "scale"),
        ("", "", Some((2, 3, 0xB4)), "scale"),
    ];
    for (i, (from, to, set, why)) in bads.into_iter().enumerate() {
        let path = dir.join(format!("bad{i}.safetensors"));
        let meta = descs.replacen(from, to, 1);
        build(&path, &meta, &|all| {
            set.iter().for_each(|&(t, b, v)| all[t].3[b] = v)
        });
        let f = File::open(&path).unwrap();
        let v = View::plain(&f);
        let res = format::record(v, "a").and_then(|r| format::blocks(v, "a", &r, (0, r.out)));
        assert!(res.expect_err(why).to_string().contains(why), "case {i}");
    }
    let sp = dir.join("sums.safetensors");
    build(&sp, descs, &|t| t[7].3[0] ^= 1);
    assert!(format::verify_dense(&File::open(&sp).unwrap(), "dense", "b").is_err());
}

/// Tests `matrices` trellis widths against equivalent legacy `record[3]` codes.
fn check_matrices_width(dir: &Path) {
    let open = |name: &str, fmt: &str, rec: [i64; 8]| {
        let path = dir.join(format!("{name}.safetensors"));
        let meta = format!(r#"{{"tr":{{"format":"{fmt}","side":"replicated","solve":"rtn"}}}}"#);
        write_meta(
            &path,
            &[("matrices", &meta)],
            &[("tr.record", "I64", vec![8], i64s(&rec))],
        );
        format::record(View::plain(&File::open(&path).unwrap()), "tr")
    };
    let cases = [
        ("trellis k1", 1, -104, Ok(4)),
        ("trellis k1", 1, 1, Ok(4)),
        ("trellis k1", 1, 0, Ok(4)),
        ("trellis k0.75", 1, -103, Ok(3)),
        ("trellis k1.25", 1, -105, Ok(5)),
        ("trellis k1", 1, -105, Err("field 3 -105, not 1")),
        ("trellis k1", 1, 2, Err("field 3 2, not 1")),
        ("trellis k1", 1, -101, Err("field 3 -101, not 1")),
        ("mxfp8", 3, -104, Err("field 3 -104, not 0")),
    ];
    for (i, (fmt, rec0, raw, want)) in cases.into_iter().enumerate() {
        let got = open(&format!("w{i}"), fmt, [rec0, 16, 16, raw, 0, 0, 0, 0]);
        match (got, want) {
            (Ok(rec), Ok(k4)) => assert_eq!(rec.k4, k4, "case {i}"),
            (Err(err), Err(msg)) => assert!(err.to_string().contains(msg), "case {i}: {err}"),
            (got, _) => panic!("case {i}: {:?}", got.map(|r| r.k4)),
        }
    }
}

fn check_dense_overrides(dir: &Path) {
    let m4 = [("format", "exlr8-v4"), ("tensor_prefix", "model.layers.")];
    let fl = |r: &Release, k| r.floats(k).unwrap();
    for (rel, v) in [
        ("exlr8-dense-000", 1.0),
        ("exlr8-dense-001", 1.5),
        ("mxfp8/exlr8-dense-000", 2.0),
        ("mxfp8/exlr8-dense-001", 2.5),
        ("bf16_l0/exlr8-dense-000", 3.0),
    ] {
        let mut w = [v; 16];
        w[0] = v + 0.5;
        let raw = bf16_bytes(&w);
        let ts = [
            bf16t("norm.weight", &[v; 4]),
            ("proj.bf16", "BF16", vec![4, 4], raw.clone()),
            ("proj.record", "I64", vec![8], record(6, 4, 4, 0)),
            ("proj.checksum", "U64", vec![1], u64s(&[xxh64(&[&raw])])),
        ];
        write_meta(&dir.join(format!("dense/{rel}.safetensors")), &m4, &ts);
    }
    for (sub, v) in [("dense/", 1.0), ("dense/bf16_vocab/", 4.0)] {
        let p = |f| dir.join(format!("{sub}{f}.safetensors"));
        write(&p("exlr8-vocab"), &[bf16t("norm.weight", &[v; 4])]);
        write(&p("exlr8-extra-aux"), &[bf16t("aux.norm.weight", &[v; 4])]);
    }
    for (n, x) in [
        ("base", ""),
        ("mx", r#","dense":["mxfp8"]"#),
        ("stack", r#","dense":["mxfp8","bf16_l0","bf16_vocab"]"#),
        ("comb", r#","dense":{"overrides":["bf16_vocab"]}"#),
    ] {
        let j = format!(r#"{{"format":"exlr8-v4-manifest","name":"{n}"{x},"layers":{{}}}}"#);
        write_manifest(dir, n, &j);
    }
    let (l0n, l1n) = ("model.layers.0.norm.weight", "model.layers.1.norm.weight");
    let (vn, p0) = ("model.norm.weight", "model.layers.0.proj.weight");
    for (name, e0, e1, ev) in [
        ("mx", 2.0, 2.5, 1.0),
        ("stack", 3.0, 2.5, 4.0),
        ("comb", 1.0, 1.5, 4.0),
    ] {
        let r = Release::open(dir).manifest(name).unwrap();
        assert_eq!(
            [fl(&r, l0n)[0], fl(&r, l1n)[0], fl(&r, p0)[0]],
            [e0, e1, e0 + 0.5]
        );
        assert_eq!([fl(&r, vn)[0], fl(&r, "aux.norm.weight")[0]], [ev, ev]);
        if name == "comb" {
            assert_eq!(fl(&r.manifest("base").unwrap(), vn), [1.0; 4]);
        }
    }
    let ov_j = r#"{"format":"exlr8-v4-manifest","name":"ov_mx","dense":["mxfp8"],"layers":{}}"#;
    let om = [("format", "exlr8-v4-manifest"), ("manifest", ov_j)];
    let l0t = [bf16t("dense.L000.norm.weight", &[9.0; 4])];
    write_overlay(dir, "ov_mx", &om, &l0t);
    let ov = Release::open(dir).manifest("ov_mx").unwrap();
    assert_eq!([fl(&ov, l0n)[0], fl(&ov, p0)[0]], [9.0, 2.5]);
    std::fs::create_dir_all(dir.join("dense/empty_opt")).unwrap();
    for (n, d) in [
        ("missing", r#"["no_such"]"#),
        ("empty", r#"["empty_opt"]"#),
        ("dup", r#"["mxfp8","mxfp8"]"#),
        ("unsafe", r#"["../etc"]"#),
        ("badtype", r#""mxfp8""#),
    ] {
        write_manifest(dir, n, &format!(r#"{{"dense":{d},"layers":{{}}}}"#));
        assert!(Release::open(dir).manifest(n).is_err(), "{n}");
    }
    let gdir = dir.join("groups");
    let gm = [("format", "exlr8-v4"), ("model_profile", "qwen4_text")];
    for (rel, val) in [
        ("bf16/exlr8-vocab", 4.0),
        ("exlr8-dense-text-000", 1.0),
        ("bf16/exlr8-dense-text-000", 5.0),
    ] {
        let p = gdir.join(format!("dense/{rel}.safetensors"));
        write_meta(&p, &gm, &[bf16t("norm.weight", &[val; 4])]);
    }
    write_manifest(&gdir, "bf", r#"{"name":"bf","dense":["bf16"],"layers":{}}"#);
    assert!(exlr8::is_release(&gdir));
    let gr = exlr8::open_manifest(&gdir, Some("bf")).unwrap();
    assert_eq!([fl(&gr, l0n)[0], fl(&gr, vn)[0]], [5.0, 4.0]);
}

/// Needs `TESSERA_K56_SAMPLES`: K5 and K6 mul1-f16 encodes and weights.
#[test]
#[ignore]
#[expect(
    clippy::disallowed_methods,
    reason = "the sample directory comes from the caller"
)]
fn encoder_weights_match() {
    use super::format::{codes, halves as read_halves, record};
    use super::overlay::View;
    use tessera_engine::trellis::rotated;
    let dir = std::env::var("TESSERA_K56_SAMPLES").unwrap();
    let names = [
        "self_attn.o_proj",
        "self_attn.q_b_proj",
        "self_attn.q_a_proj",
        "self_attn.kv_a_proj_with_mqa",
    ];
    for k in [5, 6] {
        let open = |what: &str| {
            File::open(&Path::new(&dir).join(format!("k{k}-{what}-044.safetensors"))).unwrap()
        };
        let (file, dw) = (open("exlr8-dense"), open("dw"));
        for name in names {
            let f = View::plain(&file);
            let r = record(f, name).unwrap();
            let side = |s: &str| read_halves(f, &format!("{name}.{s}")).unwrap();
            let (suh, svh) = (side("suh"), side("svh"));
            let got = rotated(&codes(f, name).unwrap(), r.inp, r.out, &suh, &svh);
            let want: Vec<u16> = dw
                .bytes(&format!("model.layers.44.{name}.weight"))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            let rms = (got.iter().map(|x| x * x).sum::<f32>() / got.len() as f32).sqrt();
            let (mut wrong, mut worst) = (0usize, 0f32);
            for (x, w) in got.iter().zip(&want) {
                let b = x.to_bits();
                let ulps = (i32::from(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16)
                    - i32::from(*w))
                .abs();
                wrong += usize::from(ulps > 0);
                if ulps > 1 {
                    worst = worst.max((x - f32::from_bits(u32::from(*w) << 16)).abs() / rms);
                }
            }
            assert!(
                wrong * 1000 < want.len() && worst < 1e-5,
                "K{k} {name}: {wrong} {worst}"
            );
        }
    }
}
