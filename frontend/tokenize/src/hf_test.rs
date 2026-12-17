use super::hf::Hf;
use serde_json::{Value, json};
use std::fs;

fn bpe_json(vocab: Value, ignore_merges: bool) -> String {
    json!({
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": { "type": "Whitespace" },
        "model": {
            "type": "BPE",
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": [],
        },
    })
    .to_string()
}

#[test]
fn compat_fallback() {
    let dir = tessera_testkit::scratch(&format!("tok-compat-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let compat = dir.join("tokenizer-compat");
    fs::create_dir_all(&compat).unwrap();
    fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1}"#).unwrap();
    fs::write(dir.join("merges.txt"), "").unwrap();
    fs::write(
        compat.join("tokenizer.json"),
        bpe_json(json!({ "a": 0, "b": 1, "ab": 2 }), true),
    )
    .unwrap();

    let from_compat = Hf::open_dir(&dir).unwrap();
    assert_eq!(from_compat.encode("ab").unwrap(), vec![2]);

    fs::write(
        dir.join("tokenizer.json"),
        bpe_json(json!({ "ab": 0, "a": 1, "b": 2 }), false),
    )
    .unwrap();

    let from_root = Hf::open_dir(&dir).unwrap();
    assert_eq!(from_root.encode("ab").unwrap(), vec![1, 2]);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reads_marks() {
    let mut doc: Value = serde_json::from_str(&bpe_json(
        json!({"a": 0, "b": 1, "ab": 2, "<": 3, "|": 4, "e": 5, ">": 6, "\u{FDD0}": 7}),
        false,
    ))
    .unwrap();
    doc["model"]["merges"] = json!([["a", "b"]]);
    let flags = ["single_word", "lstrip", "rstrip", "normalized"].map(|f| (f, false));
    let mut control = json!({"id": 8, "content": "<|e|>", "special": true});
    control
        .as_object_mut()
        .unwrap()
        .extend(flags.map(|(f, v)| (f.into(), v.into())));
    doc["added_tokens"] = json!([control]);
    let mut hf = Hf::from_json(doc.to_string().as_bytes()).unwrap();
    hf.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
    assert_eq!(hf.added(), ["<|e|>"]);
    assert_eq!(hf.encode_marked("ab<|e|>").unwrap(), [2, 8]);
    let marked = hf.encode_marked("a\u{FDD1}b<\u{FDD0}|e|>").unwrap();
    assert_eq!(marked, [0, 1, 3, 4, 5, 4, 6]);
    // Plain encoding keeps the marks as text.
    assert_eq!(hf.encode("<\u{FDD0}|").unwrap(), [3, 7, 4]);
}

#[test]
fn compressed_vocab_normalizes() {
    let doc = bpe_json(
        json!({"Hello": 0, "hello": 1, "é": 2, "e": 3, " ": 4, "\t": 5}),
        false,
    );
    let hf = Hf::from_json(doc.as_bytes()).unwrap();
    let (map, cvocab) = hf.compressed_vocab().unwrap();
    assert_eq!(map.len(), 6);
    assert_eq!(map[0], map[1]);
    assert_eq!(map[2], map[3]);
    assert_eq!(map[4], map[5]);
    assert_eq!(cvocab, 3);
}
