use crate::Offer;
use crate::exlr8::Release;
use crate::exlr8_fixture::{f32t, i64s, record, write_meta};
use std::path::Path;

fn wf(dir: &Path, stem: &str, meta: &[(&str, &str)], name: &str, vs: &[f32]) {
    write_meta(
        &dir.join(format!("{stem}.safetensors")),
        meta,
        &[f32t(name, vs)],
    );
}

#[test]
fn slices_cache_invalidates() {
    let d = tessera_testkit::Scratch::new("exlr8-cache");
    wf(&d, "dense/exlr8-vocab", &[], "norm.weight", &[1.0, 2.0]);
    wf(&d, "dense/exlr8-dense-000", &[], "a.weight", &[1.0, 2.0]);
    let r = Release::open(&d);
    let first = r.slices();
    wf(&d, "dense/exlr8-dense-001", &[], "b.weight", &[3.0, 4.0]);
    let second = r.slices();
    let b1 = "model.layers.1.b.weight";
    assert_eq!(first.len(), second.len());
    assert!(second.iter().all(|s| s.name != b1));
    assert!(r.width(2).slices().iter().any(|s| s.name == b1));
}

#[test]
fn dense_vocab_prefix() {
    let d = tessera_testkit::Scratch::new("exlr8-vocab-pfx");
    write_meta(
        &d.join("dense/exlr8-vocab.safetensors"),
        &[("format", "exlr8-v2"), ("hf_names", "{}")],
        &[
            ("fc.record", "I64", vec![8], record(3, 1, 32, 0)),
            ("fc.fp8", "U8", vec![1, 32], vec![0x38u8; 32]),
            ("fc.e8m0", "U8", vec![1, 1], vec![127u8]),
            f32t("norm.weight", &[0.5, 1.5]),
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
    let a: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(1)).collect();
    let b: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(33)).collect();
    let path = d.join("dense/exlr8-vocab.safetensors");
    write_meta(
        &path,
        &[("format", "exlr8-v4"), ("hf_names", "{}")],
        &[
            ("a.record", "I64", vec![8], record(6, 2, 4, 0)),
            ("a.bf16", "BF16", vec![2, 4], a.clone()),
            ("b.record", "I64", vec![2], i64s(&[99, 2])),
            ("b.weight", "BF16", vec![2, 4], b.clone()),
            ("c.record", "I64", vec![8], record(5, 2, 4, 0)),
            ("c.checksum", "U64", vec![1], 999u64.to_le_bytes().to_vec()),
            ("c.fp8", "U8", vec![2, 4], vec![0x38u8; 8]),
            f32t("c.scale", &[1.0, 1.0]),
            ("c.weight", "BF16", vec![2, 4], b.clone()),
        ],
    );
    let qm = [("format", "exlr8-v4-manifest"), ("manifest", "{}")];
    wf(
        &d,
        "manifests/exlr8-manifest-q",
        &qm,
        "vocab.c.scale",
        &[1.0, 1.0],
    );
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
    let m = [("tensor_prefix", "model.layers.")];
    let (l0, l1) = ("model.layers.0.norm.weight", "model.layers.1.norm.weight");
    let b0 = "model.layers.0.mlp.fc1.bias";
    wf(
        &d,
        "dense/exlr8-vocab",
        &m,
        "model.norm.weight",
        &[1.0, 2.0],
    );
    let dense0 = [f32t(l0, &[3.0, 4.0]), f32t(b0, &[9.0, 10.0])];
    write_meta(&d.join("dense/exlr8-dense-000.safetensors"), &m, &dense0);
    wf(&d, "dense/exlr8-dense-001", &m, l1, &[5.0, 6.0]);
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
    let qm = [
        ("format", "exlr8-v4-manifest"),
        ("manifest", r#"{"dense":{"0":{"mlp.fc1":4}}}"#),
    ];
    let ovn = "dense.L000.model.layers.0.norm.weight";
    wf(&d, "manifests/exlr8-manifest-ov", &qm, ovn, &[7.0, 8.0]);
    let h = Release::open(&d).manifest("ov").unwrap();
    assert_eq!(h.floats(l0).unwrap(), [7.0, 8.0]);
    assert_eq!(h.floats(l1).unwrap(), [5.0, 6.0]);
    assert_eq!(h.floats(b0).unwrap(), [9.0, 10.0]);
}
