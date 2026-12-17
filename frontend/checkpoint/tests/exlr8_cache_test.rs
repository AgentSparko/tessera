//! Tests `exlr8::Release` slice list caching and invalidation.

use std::path::Path;
use tessera_checkpoint::Offer;
use tessera_checkpoint::exlr8::Release;

fn write_st(path: &Path, meta: &str, items: &[(&str, &str, &str, &[u8])]) {
    let (mut hdr, mut data) = (Vec::new(), Vec::new());
    if !meta.is_empty() {
        hdr.push(format!(r#""__metadata__":{{{meta}}}"#));
    }
    for &(name, dt, sh, bytes) in items {
        let lo = data.len();
        data.extend_from_slice(bytes);
        let hi = data.len();
        hdr.push(format!(
            r#""{name}":{{"dtype":"{dt}","shape":[{sh}],"data_offsets":[{lo},{hi}]}}"#
        ));
    }
    let header = format!("{{{}}}", hdr.join(","));
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&data);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, raw).unwrap();
}

fn le_i64(vs: &[i64]) -> Vec<u8> {
    vs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn le_f32(vs: &[f32]) -> Vec<u8> {
    vs.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn wf(dir: &Path, stem: &str, meta: &str, name: &str, vs: &[f32]) {
    let p = dir.join(format!("{stem}.safetensors"));
    write_st(
        &p,
        meta,
        &[(name, "F32", &vs.len().to_string(), &le_f32(vs))],
    );
}

#[test]
fn slices_cache_invalidates() {
    let d = tessera_testkit::Scratch::new("exlr8-cache");
    wf(&d, "dense/exlr8-vocab", "", "norm.weight", &[1.0, 2.0]);
    wf(&d, "dense/exlr8-dense-000", "", "a.weight", &[1.0, 2.0]);
    let r = Release::open(&d);
    let first = r.slices();
    wf(&d, "dense/exlr8-dense-001", "", "b.weight", &[3.0, 4.0]);
    let second = r.slices();
    let b1 = "model.layers.1.b.weight";
    assert_eq!(first.len(), second.len());
    assert!(second.iter().all(|s| s.name != b1));
    assert!(r.width(2).slices().iter().any(|s| s.name == b1));
}

#[test]
fn dense_vocab_prefix() {
    let d = tessera_testkit::Scratch::new("exlr8-vocab-pfx");
    let rec = le_i64(&[3, 1, 32, 0, 0, 0, 0, 0]);
    let norm = le_f32(&[0.5, 1.5]);
    write_st(
        &d.join("dense/exlr8-vocab.safetensors"),
        r#""format":"exlr8-v2","hf_names":"{}""#,
        &[
            ("fc.record", "I64", "8", &rec),
            ("fc.fp8", "U8", "1,32", &[0x38u8; 32]),
            ("fc.e8m0", "U8", "1,1", &[127u8]),
            ("norm.weight", "F32", "2", &norm),
        ],
    );
    let r = Release::open(&d);
    let sl = r.slices();
    assert!(sl.iter().any(|s| s.name == "model.fc.weight"));
    assert!(sl.iter().any(|s| s.name == "model.norm.weight"));
    assert_eq!(r.floats("model.norm.weight").unwrap(), [0.5, 1.5]);
    assert_eq!(r.floats("model.fc.weight").unwrap(), vec![1.0; 32]);
    assert_eq!(r.packed("model.fc.weight", None).unwrap().len(), 33);
}

#[test]
fn exlr8_raw_span_inode() {
    use tessera_engine::kv::file_at::FileExt;
    let d = tessera_testkit::Scratch::new("exlr8-raw-span");
    let (r_bf16, bad, r_fp8) = (
        le_i64(&[6, 2, 4, 0, 0, 0, 0, 0]),
        le_i64(&[99, 2]),
        le_i64(&[5, 2, 4, 0, 0, 0, 0, 0]),
    );
    let a: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(1)).collect();
    let b: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(33)).collect();
    let (sc, csum) = (le_f32(&[1.0, 1.0]), 999u64.to_le_bytes());
    let path = d.join("dense/exlr8-vocab.safetensors");
    write_st(
        &path,
        r#""format":"exlr8-v4","hf_names":"{}""#,
        &[
            ("a.record", "I64", "8", &r_bf16),
            ("a.bf16", "BF16", "2,4", &a),
            ("b.record", "I64", "2", &bad),
            ("b.weight", "BF16", "2,4", &b),
            ("c.record", "I64", "8", &r_fp8),
            ("c.checksum", "U64", "1", &csum),
            ("c.fp8", "U8", "2,4", &[0x38u8; 8]),
            ("c.scale", "F32", "2", &sc),
            ("c.weight", "BF16", "2,4", &b),
        ],
    );
    let qm = r#""format":"exlr8-v4-manifest","manifest":"{}""#;
    let q = "manifests/exlr8-manifest-q";
    wf(&d, q, qm, "vocab.c.scale", &[1.0, 1.0]);
    let r = Release::open(&d).manifest("q").unwrap();
    let exp = ("BF16", vec![2, 4], 16);
    // Record-backed BF16 resolves through .bf16.
    let sa = r.raw_span("model.a.weight").unwrap().unwrap();
    assert_eq!((sa.dtype.as_str(), sa.shape, sa.bytes), exp);
    // Corrupt side record falls back to physical BF16 .weight.
    let sb = r.raw_span("model.b.weight").unwrap().unwrap();
    assert_eq!((sb.dtype.as_str(), sb.shape, sb.bytes), exp);
    // Valid record with failing checksum propagates error without fallback.
    assert!(r.raw_span("model.c.weight").is_err());
    // Atomic rename keeps pinned handles reading original bytes.
    let len = std::fs::metadata(&path).unwrap().len() as usize;
    let repl = d.join("dense/repl.safetensors");
    std::fs::write(&repl, vec![0xEEu8; len]).unwrap();
    std::fs::rename(&repl, &path).unwrap();
    let (mut ga, mut gb) = ([0u8; 16], [0u8; 16]);
    sa.file.unwrap().read_exact_at(&mut ga, sa.offset).unwrap();
    sb.file.unwrap().read_exact_at(&mut gb, sb.offset).unwrap();
    assert_eq!((&ga[..], &gb[..]), (&a[..], &b[..]));
}

#[test]
fn dense_layer_full_names() {
    let d = tessera_testkit::Scratch::new("exlr8-dense-full-names");
    let m = r#""tensor_prefix":"model.layers.""#;
    let (l0, l1) = ("model.layers.0.norm.weight", "model.layers.1.norm.weight");
    let b0 = "model.layers.0.mlp.fc1.bias";
    wf(&d, "dense/exlr8-vocab", m, "model.norm.weight", &[1.0, 2.0]);
    write_st(
        &d.join("dense/exlr8-dense-000.safetensors"),
        m,
        &[
            (l0, "F32", "2", &le_f32(&[3.0, 4.0])),
            (b0, "F32", "2", &le_f32(&[9.0, 10.0])),
        ],
    );
    wf(&d, "dense/exlr8-dense-001", m, l1, &[5.0, 6.0]);
    let r = Release::open(&d);
    let ns: Vec<String> = r.slices().into_iter().map(|s| s.name).collect();
    for w in ["model.norm.weight", l0, l1] {
        assert!(ns.iter().any(|n| n == w));
    }
    assert!(ns.iter().all(|n| !n.contains("model.layers.0.model.")));
    assert_eq!(r.floats(l0).unwrap(), [3.0, 4.0]);
    assert_eq!(r.floats(l1).unwrap(), [5.0, 6.0]);
    assert!(r.raw_span(l0).unwrap().is_some());
    // Override targets full name and keeps `.bias` un-suffixed.
    let qm = r#""format":"exlr8-v4-manifest","manifest":"{\"dense\":{\"0\":{\"mlp.fc1\":4}}}""#;
    let ov = "manifests/exlr8-manifest-ov";
    let ovn = "dense.L000.model.layers.0.norm.weight";
    wf(&d, ov, qm, ovn, &[7.0, 8.0]);
    let h = Release::open(&d).manifest("ov").unwrap();
    assert_eq!(h.floats(l0).unwrap(), [7.0, 8.0]);
    assert_eq!(h.floats(l1).unwrap(), [5.0, 6.0]);
    assert_eq!(h.floats(b0).unwrap(), [9.0, 10.0]);
}

#[test]
fn mistral5_vocab_full_names() {
    let d = tessera_testkit::Scratch::new("exlr8-mistral5-full-names");
    let m = r#""tensor_prefix":"layers.""#;
    let tok = "mm_embeddings.tok_embeddings.weight";
    let norm = "norm.weight";
    let wr = "wide_residual_readout.0.weight";
    let out = "output.weight";
    let l0 = "layers.0.attention_norm.weight";
    write_st(
        &d.join("dense/exlr8-vocab.safetensors"),
        m,
        &[
            (tok, "F32", "2", &le_f32(&[1.0, 2.0])),
            (norm, "F32", "2", &le_f32(&[3.0, 4.0])),
            (wr, "F32", "2", &le_f32(&[5.0, 6.0])),
            (out, "F32", "2", &le_f32(&[7.0, 8.0])),
            ("tok_embeddings.record", "U8", "2", &[0, 0]),
        ],
    );
    wf(&d, "dense/exlr8-dense-000", m, l0, &[9.0, 10.0]);
    let r = Release::open(&d);
    let ns: Vec<String> = r.slices().into_iter().map(|s| s.name).collect();
    for w in [tok, norm, wr, out, l0] {
        assert!(ns.iter().any(|n| n == w), "missing {w} in {ns:?}");
    }
    assert!(ns.iter().all(|n| !n.starts_with("model.")));
    assert_eq!(r.floats(tok).unwrap(), [1.0, 2.0]);
    assert_eq!(r.floats(norm).unwrap(), [3.0, 4.0]);
    assert_eq!(r.floats(wr).unwrap(), [5.0, 6.0]);
    assert_eq!(r.floats(out).unwrap(), [7.0, 8.0]);
    assert_eq!(r.floats(l0).unwrap(), [9.0, 10.0]);
}
