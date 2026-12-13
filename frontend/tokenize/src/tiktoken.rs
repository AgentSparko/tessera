//! `tokenizer.json` documents from tiktoken rank files.

use super::Error;
use base64::Engine as _;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// The rank file name.
pub(crate) const FILE: &str = "tiktoken.model";

/// The GPT-2 text each byte takes in a byte-level vocabulary.
fn letters() -> [char; 256] {
    let plain = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut out = ['\0'; 256];
    let mut next = 256;
    for b in 0..256u32 {
        let code = if plain(b) {
            b
        } else {
            next += 1;
            next - 1
        };
        out[b as usize] = char::from_u32(code).expect("below the surrogates");
    }
    out
}

/// Each token with its rank, from base64 lines.
fn ranks(text: &str) -> Result<HashMap<Vec<u8>, u32>, Error> {
    let mut out = HashMap::new();
    for line in text.lines().filter(|l| !l.is_empty()) {
        let (token, rank) = line.split_once(' ').ok_or("a rank line needs two fields")?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(token)?;
        out.insert(bytes, rank.parse()?);
    }
    Ok(out)
}

/// The two lower-rank tokens whose merge makes `token`.
fn halves(ranks: &HashMap<Vec<u8>, u32>, token: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let below = ranks[token];
    let mut parts: Vec<Vec<u8>> = token.iter().map(|b| vec![*b]).collect();
    while parts.len() > 2 {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..parts.len() - 1 {
            let joined = [parts[i].as_slice(), parts[i + 1].as_slice()].concat();
            match ranks.get(&joined) {
                Some(&r) if r < below && best.is_none_or(|(b, _)| r < b) => best = Some((r, i)),
                _ => {}
            }
        }
        let (_, i) = best?;
        let next = parts.remove(i + 1);
        parts[i].extend(next);
    }
    let [a, b]: [Vec<u8>; 2] = parts.try_into().ok()?;
    Some((a, b))
}

/// A tokenizer document for `dir`'s rank file, split by `pretokenize_regex`.
pub(crate) fn document(dir: &Path) -> Result<Value, Error> {
    let ranks = ranks(&fs::read_to_string(dir.join(FILE))?)?;
    let config: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
    let pattern = config["pretokenize_regex"]
        .as_str()
        .ok_or("tokenizer_config.json needs pretokenize_regex")?;
    let letters = letters();
    let text = |bytes: &[u8]| -> String { bytes.iter().map(|b| letters[*b as usize]).collect() };
    let mut by_rank: Vec<(&Vec<u8>, u32)> = ranks.iter().map(|(t, r)| (t, *r)).collect();
    by_rank.sort_unstable_by_key(|(_, r)| *r);
    let (mut vocab, mut merges) = (Map::new(), Vec::new());
    for (token, rank) in by_rank {
        vocab.insert(text(token), json!(rank));
        // Unreachable tokens stay whole in the vocabulary.
        if let Some((a, b)) = halves(&ranks, token) {
            merges.push(json!([text(&a), text(&b)]));
        }
    }
    let mut added = Vec::new();
    for (id, token) in config["added_tokens_decoder"]
        .as_object()
        .into_iter()
        .flatten()
    {
        added.push(json!({
            "id": id.parse::<u64>()?,
            "content": token["content"].as_str().unwrap_or_default(),
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": token["special"].as_bool().unwrap_or(false),
        }));
    }
    let byte_level = json!({
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false,
    });
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": pattern },
                    "behavior": "Isolated",
                    "invert": false,
                },
                byte_level,
            ],
        },
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": vocab,
            "merges": merges,
        },
    }))
}
