use super::hf::Hf;
use base64::Engine as _;
use serde_json::json;
use tessera_testkit::Scratch;

const MERGED: [&str; 9] = [
    "he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world",
];

fn open() -> Hf {
    let dir = Scratch::new("tekken");
    let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut vocab = Vec::new();
    for b in 0..=255u8 {
        vocab.push(json!({ "rank": b, "token_bytes": b64(&[b]) }));
    }
    for (i, token) in MERGED.iter().enumerate() {
        vocab.push(json!({
            "rank": 256 + i,
            "token_bytes": b64(token.as_bytes()),
        }));
    }
    // Extra tail entry past default_vocab_size must be ignored.
    vocab.push(json!({
        "rank": 265,
        "token_bytes": b64(b"ignored"),
    }));
    let specials = vec![
        json!({ "rank": 0, "token_str": "<unk>", "is_control": true }),
        json!({ "rank": 1, "token_str": "<s>", "is_control": true }),
        json!({ "rank": 2, "token_str": "</s>", "is_control": true }),
        json!({ "rank": 3, "token_str": "[INST]", "is_control": true }),
        json!({ "rank": 4, "token_str": "[/INST]", "is_control": true }),
        json!({ "rank": 5, "token_str": "[THINK]", "is_control": false }),
        json!({ "rank": 6, "token_str": "[/THINK]", "is_control": false }),
    ];
    let doc = json!({
        "config": {
            "pattern": concat!(
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
                r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|",
                r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            "default_vocab_size": 10 + 265,
            "default_num_special_tokens": 10,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
    });
    std::fs::write(dir.join("tekken.json"), doc.to_string()).unwrap();
    Hf::open_dir(&dir).unwrap()
}

#[test]
fn tekken_specials_and_merges() {
    let tok = open();
    assert_eq!(tok.id("<unk>"), Some(0));
    assert_eq!(tok.id("<s>"), Some(1));
    assert_eq!(tok.id("</s>"), Some(2));
    assert_eq!(tok.id("[INST]"), Some(3));
    assert_eq!(tok.id("[/INST]"), Some(4));
    assert_eq!(tok.id("[THINK]"), Some(5));
    // Ranks shift by default_num_special_tokens (10).
    assert_eq!(tok.encode("hello world").unwrap(), [10 + 259, 10 + 264]);
    assert_eq!(tok.encode("hellow").unwrap(), [10 + 259, 10 + 119]);
    assert_eq!(tok.encode("[INST]hello[/INST]").unwrap(), [3, 10 + 259, 4]);
    // Control specials drop on decode while non-control specials stay.
    assert_eq!(tok.decode(&[1, 10 + 259, 10 + 264, 2]), "hello world");
    assert_eq!(tok.decode(&[5, 10 + 259, 6]), "[THINK]hello[/THINK]");
    assert_eq!(tok.decode_raw(&[1, 10 + 259, 2]), "<s>hello</s>");
}
