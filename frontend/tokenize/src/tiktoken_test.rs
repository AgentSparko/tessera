use super::hf::Hf;
use base64::Engine as _;
use tessera_testkit::Scratch;

/// Bytes take their own ranks, then merges in rank order.
const MERGED: [&str; 9] = [
    "he", "ll", "hell", "hello", " w", "or", " wor", "ld", " world",
];

fn open() -> Hf {
    let dir = Scratch::new("tiktoken");
    let b64 = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let mut ranks = String::new();
    for b in 0..=255u8 {
        ranks += &format!("{} {b}\n", b64(&[b]));
    }
    for (i, token) in MERGED.iter().enumerate() {
        ranks += &format!("{} {}\n", b64(token.as_bytes()), 256 + i);
    }
    std::fs::write(dir.join("tiktoken.model"), ranks).unwrap();
    let config = r#"{"pretokenize_regex":"\\p{L}+| ?\\p{L}+|\\s+","added_tokens_decoder":{"265":{"content":"<|end|>","special":true}}}"#;
    std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
    Hf::open_dir(&dir).unwrap()
}

#[test]
fn ranks_decide_merges() {
    let tok = open();
    // Vocabulary hits stay whole. Other words merge by rank.
    assert_eq!(tok.encode("hello world").unwrap(), [259, 264]);
    assert_eq!(tok.encode("hellow").unwrap(), [259, 119]);
    assert_eq!(tok.encode("hello<|end|>").unwrap(), [259, 265]);
    assert_eq!(tok.decode(&[259, 264]), "hello world");
}
