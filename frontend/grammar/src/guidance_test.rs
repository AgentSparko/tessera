use crate::{Matcher, Vocab};
use serde_json::json;
use tessera_tokenize::hf::Hf;

const EOS: u32 = 256;
const ROWS: usize = 300;

/// GPT-2's printable stand-in for each byte.
fn byte_char(b: u8) -> char {
    let printable = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    if printable(b) {
        return b as char;
    }
    let skipped = (0..b).filter(|&c| !printable(c)).count() as u32;
    char::from_u32(256 + skipped).unwrap_or_default()
}

/// A byte-level BPE file: one token per byte, then `<eos>`.
fn tokenizer() -> Vec<u8> {
    let vocab: serde_json::Map<_, _> = (0..=255u8)
        .map(|b| (byte_char(b).to_string(), json!(b)))
        .collect();
    let level = json!({ "type": "ByteLevel", "add_prefix_space": false,
        "trim_offsets": true, "use_regex": true });
    let eos = json!({ "id": EOS, "content": "<eos>", "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false, "special": true });
    let file = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [eos], "normalizer": null, "post_processor": null,
        "pre_tokenizer": level, "decoder": level,
        "model": { "type": "BPE", "vocab": vocab, "merges": [] },
    });
    serde_json::to_vec(&file).unwrap_or_default()
}

fn allowed_ids(m: &mut Matcher) -> Vec<u32> {
    let mut mask = vec![0; m.words()];
    m.mask(&mut mask).unwrap();
    (0..ROWS as u32)
        .filter(|&id| mask[id as usize / 32] >> (id % 32) & 1 == 1)
        .collect()
}

fn step(m: &mut Matcher, bytes: &[u8]) {
    for &b in bytes {
        let ids = allowed_ids(m);
        assert!(ids.contains(&u32::from(b)) && !ids.contains(&EOS) && !m.accepting());
        m.accept(u32::from(b)).unwrap();
    }
}

#[test]
fn schema_steps() {
    let vocab = Vocab::new(&tokenizer(), &[EOS], ROWS).unwrap();
    let schema = json!({ "type": "object", "properties": { "a": { "type": "integer" } },
        "required": ["a"], "additionalProperties": false });
    let mut m = vocab.schema(schema).unwrap();
    assert!(!allowed_ids(&mut m).contains(&u32::from(b'x')));
    step(&mut m, br#"{"a":12}"#);
    assert_eq!(allowed_ids(&mut m), [EOS]);
    assert!(m.accepting());
}

#[test]
fn regex_masks_digits() {
    let json = tokenizer();
    let digits: Vec<u32> = (b'0'..=b'9').map(u32::from).collect();
    assert_eq!(Hf::from_json(&json).unwrap().digits(), digits);
    let vocab = Vocab::new(&json, &[EOS], ROWS).unwrap();
    let mut m = vocab.regex("[0-9]+").unwrap();
    assert_eq!(allowed_ids(&mut m), digits);
}

#[test]
fn split_characters_kept() {
    let vocab = Vocab::new(&tokenizer(), &[EOS], ROWS).unwrap();
    // The first byte of `é` stays itself, not U+FFFD.
    assert_eq!(vocab.tokenize(&[b'a', 0xC3]), [u32::from(b'a'), 0xC3]);
}

#[test]
fn special_token_lookup() {
    let vocab = Vocab::new(&tokenizer(), &[EOS], ROWS).unwrap();
    assert!(vocab.is_special("<eos>") && !vocab.is_special("hello"));
}

#[test]
fn lark_json_closer() {
    let vocab = Vocab::new(&tokenizer(), &[EOS], ROWS).unwrap();
    let g = r#"start: body "</end>"
body: %json {"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#;
    let mut m = vocab.lark(g).unwrap();
    assert!(!allowed_ids(&mut m).contains(&u32::from(b'x')));
    step(&mut m, br#"{"a":1}"#);
    let mut fork = m.clone();
    step(&mut fork, b"</end>");
    assert_eq!(allowed_ids(&mut fork), [EOS]);
    assert!(fork.accepting() && !m.accepting());
    assert!(allowed_ids(&mut m).contains(&u32::from(b'<')));
}

#[test]
fn subspan_excludes_eos() {
    let stop2 = u32::from(b'2');
    let vocab = Vocab::new(&tokenizer(), &[EOS, stop2], ROWS).unwrap();
    let mut m = vocab.regex("[0-9]+").unwrap().without_eos();
    m.accept(u32::from(b'1')).unwrap();
    let ids = allowed_ids(&mut m);
    assert!(m.accepting() && !ids.contains(&EOS) && !ids.contains(&stop2));
    assert!(ids.contains(&u32::from(b'3')));
}
