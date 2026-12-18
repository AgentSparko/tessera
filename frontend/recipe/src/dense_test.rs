use crate::dense::{
    Widths, is_layer_shard, plan, selected_files, selected_ple, spans, subtract,
    validate_overrides, validate_ple,
};
use tessera_exlr8::Manifest;

#[test]
fn spans_skip_unread() {
    let header = br#"{"__metadata__": {"layer": "5"},
        "o.trellis": {"data_offsets": [0, 100]},
        "__pad.0": {"data_offsets": [100, 200000]},
        "q.k2.trellis": {"data_offsets": [200000, 200100]},
        "q.k3.trellis": {"data_offsets": [200100, 200300]},
        "q.k3.suh": {"data_offsets": [200300, 200310]}}"#;
    let base = 8 + header.len() as u64;
    let at = |a: u64, b: u64| (base + a, base + b);
    let widths = Manifest::parse(r#"{"dense": {"5": {"q": 3}}, "layers": {}}"#).unwrap();
    assert_eq!(
        spans(header, base + 200310, widths.dense()).unwrap(),
        [at(0, 100), at(200100, 200310)]
    );
    let other = Manifest::parse(r#"{"dense": {"6": {"q": 3}}}"#).unwrap();
    let all = [at(0, 100), at(200000, 200310)];
    assert_eq!(spans(header, base + 200310, other.dense()).unwrap(), all);
    assert!(spans(header, base + 200309, other.dense()).is_err());
}

#[test]
fn partial_head_checked() {
    let dir = tessera_testkit::scratch(&format!("{}-dense-head", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("x.safetensors"), (u64::MAX - 4).to_le_bytes()).unwrap();
    std::fs::write(dir.join("x.safetensors.ranges"), b"").unwrap();
    let shards = [("x.safetensors", 100)];
    assert!(plan(("r", "c"), &shards, &dir, &Widths::new(), None).is_err());
}

#[test]
fn subtract_leaves_gaps() {
    let have = [(10, 20), (30, 40)];
    assert_eq!(subtract(&[(0, 50)], &have), [(0, 10), (20, 30), (40, 50)]);
    assert!(subtract(&[(12, 18)], &have).is_empty());
}

#[test]
fn dense_override_selection() {
    let f = |s| format!("dense/{s}.safetensors");
    let names: Vec<_> = "exlr8-vocab vision-bf16 exlr8-dense-000 exlr8-dense-001 \
        mxfp8/exlr8-dense-000 mxfp8/exlr8-dense-001 bf16_l0/exlr8-dense-000 \
        bf16/exlr8-dense-000 nested/deep/exlr8-dense-000"
        .split_whitespace()
        .map(f)
        .collect();
    assert!(is_layer_shard(&names[2]) && is_layer_shard(&names[4]));
    assert!(!is_layer_shard(&names[0]) && !is_layer_shard(&names[8]));
    let pick = |ov: &[String]| {
        let mut v: Vec<_> = selected_files(&names, ov).into_iter().collect();
        v.sort();
        v
    };
    assert_eq!(pick(&[]), [&names[2], &names[3], &names[0], &names[1]]);
    let stack = Manifest::parse(r#"{"dense":["mxfp8","bf16_l0"],"layers":{}}"#).unwrap();
    validate_overrides(&names, stack.dense_overrides()).unwrap();
    assert_eq!(
        pick(stack.dense_overrides()),
        [&names[6], &names[0], &names[5], &names[1]]
    );
    let miss = Manifest::parse(r#"{"dense":["none"],"layers":{}}"#).unwrap();
    assert!(validate_overrides(&names, miss.dense_overrides()).is_err());
}

#[test]
fn ple_override_selection() {
    let f = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
    let names = f(
        "ple/p-1.safetensors ple/p-2.safetensors ple/small/s-1.safetensors \
        ple/small/s-2.safetensors ple/empty/note.json ple/nested/deep/x.safetensors \
        ple/nf4/n-1.safetensors ple/hot_bin/L1.bin ple/opt1/a.safetensors ple/opt2/b.safetensors",
    );
    fn pick<'a>(list: &'a [String], ov: &[String]) -> Vec<&'a str> {
        let mut v: Vec<_> = selected_ple(list, ov).into_iter().collect();
        v.sort();
        v
    }
    let ov = |j: &str| Manifest::parse(j).unwrap().ple_overrides().to_vec();
    let s = ov(r#"{"ple":"small"}"#);
    assert_eq!(pick(&names, &[]), [&names[0], &names[1]]);
    for (o, want) in [
        (s.clone(), [&names[2], &names[3]]),
        (ov(r#"{"ple":["small"]}"#), [&names[2], &names[3]]),
        (ov(r#"{"ple":["nf4","hot_bin"]}"#), [&names[7], &names[6]]),
        (ov(r#"{"ple":["opt1","opt2"]}"#), [&names[8], &names[9]]),
    ] {
        validate_ple(&names, &o).unwrap();
        assert_eq!(pick(&names, &o), want);
    }
    for b in [r#"{"ple":"none"}"#, r#"{"ple":"empty"}"#] {
        assert!(validate_ple(&names, &ov(b)).is_err());
    }
    for b in ["123", r#"["../x"]"#, r#"["a","a"]"#] {
        assert!(
            Manifest::parse(&format!(r#"{{"ple":{b}}}"#)).is_err(),
            "{b}"
        );
    }
    let leg = f("ple/L1.bin ple/L1.json ple/L2.bin ple/small/L1.bin");
    assert_eq!(pick(&leg, &s), [&leg[1], &leg[2], &leg[3]]);
}
