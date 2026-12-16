//! One GGUF file: graph, weights, tokenizer and template.

use serde_json::{Map, Value, json};
use std::path::Path;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{Bundle, ChatConfig, Overrides};
use tessera_checkpoint::Gguf;
use tessera_engine::decoder::{Config, Scales};
use tessera_engine::{Stack, Steps};
use tessera_tokenize::hf::Hf;

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// The stack's sizes, under the file's own architecture prefix.
fn config(gguf: &Gguf, arch: &str, slots: u64, context: u64) -> Result<Config, Failure> {
    let integer = |key: &str| {
        gguf.u64(&format!("{arch}.{key}"))
            .filter(|n| *n > 0)
            .ok_or_else(|| format!("missing or invalid {arch}.{key}"))
    };
    let float = |key: &str| {
        gguf.f32(&format!("{arch}.{key}"))
            .filter(|n| n.is_finite() && *n > 0.)
            .ok_or_else(|| format!("missing or invalid {arch}.{key}"))
    };
    let hidden = integer("embedding_length")?;
    let heads = integer("attention.head_count")?;
    let vocab = match gguf.u64(&format!("{arch}.vocab_size")) {
        Some(n) => n,
        None => gguf.elements("token_embd.weight")? as u64 / hidden,
    };
    let config = Config {
        stack: Stack {
            vocab,
            hidden,
            layers: integer("block_count")?,
            heads,
            head_dim: head_dim(integer("attention.key_length").ok(), hidden, heads),
            ffn: integer("feed_forward_length")?,
            max_seqs: slots,
            max_context: context,
            steps: Steps::Plain,
            taps: Vec::new(),
        },
        kv_heads: integer("attention.head_count_kv")?,
        rope_theta: float("rope.freq_base")?,
        rope_scale: None,
        eps: float("attention.layer_norm_rms_epsilon")?,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: true,
    };
    if vocab == 0
        || slots == 0
        || context == 0
        || !config.stack.heads.is_multiple_of(config.kv_heads)
    {
        return Err(format!("invalid {arch} dimensions").into());
    }
    Ok(config)
}

fn tokenizer(gguf: &Gguf) -> Result<Hf, Failure> {
    let tokens = gguf
        .strs("tokenizer.ggml.tokens")
        .ok_or("missing tokenizer tokens")?;
    let types = match gguf.meta("tokenizer.ggml.token_type") {
        Some(_) => gguf
            .u32s("tokenizer.ggml.token_type")
            .ok_or("invalid token types")?,
        None => vec![1; tokens.len()],
    };
    if tokens.len() != types.len() {
        return Err("token type count differs from token count".into());
    }
    let mut vocab = Map::new();
    let mut added = Vec::new();
    for (id, (token, ty)) in tokens.iter().zip(types).enumerate() {
        match ty {
            1 => {
                vocab.insert((*token).into(), json!(id));
            }
            3 | 4 => added.push(json!({
                "id": id, "content": token, "special": ty == 3,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
            })),
            _ => {}
        }
    }
    let raw = gguf
        .strs("tokenizer.ggml.merges")
        .ok_or("missing tokenizer merges")?;
    let merges = raw
        .iter()
        .map(|s| {
            let (a, b) = s.split_once(' ').ok_or("invalid tokenizer merge")?;
            Ok::<_, Failure>(json!([a, b]))
        })
        .collect::<Result<Vec<Value>, _>>()?;
    let byte = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let data = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false}, byte.clone()
        ]},
        "post_processor": byte.clone(), "decoder": byte,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
            "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": merges}
    });
    Hf::from_json(&serde_json::to_vec(&data)?)
}

/// True if the file starts with the GGUF magic.
fn reads(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    let file = std::fs::File::open(path);
    file.is_ok_and(|mut f| {
        std::io::Read::read_exact(&mut f, &mut magic).is_ok() && &magic == b"GGUF"
    })
}

tessera_bundle_core::arch::scatter! {
    #[scatter(tessera_bundle_core::arch::FILE_OPENERS)]
    static OPENER: tessera_bundle_core::arch::FileOpener = tessera_bundle_core::arch::FileOpener { reads, load };
}

fn load(
    path: &Path,
    [slots, context]: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    taps: &[u64],
) -> Result<Bundle, Failure> {
    if !taps.is_empty() {
        return Err("gguf checkpoints do not support step taps yet".into());
    }
    let gguf = Gguf::open(path)?;
    let arch = gguf
        .str("general.architecture")
        .ok_or("a GGUF file names its architecture")?;
    let mut config = config(&gguf, arch, slots, context)?;
    config.stack.steps = steps;
    // An output table unlike the embedding is the head's own.
    config.tied =
        !gguf.has("output.weight") || gguf.same_bytes("output.weight", "token_embd.weight")?;
    let spec = tessera_bundle_core::arch::find(arch)
        .ok_or_else(|| tessera_bundle_core::arch::unknown(arch))?;
    let graph = (crate::family::decoder::family(arch)?.step)(&config);
    let layers = config.stack.layers;
    let template = match overrides.chat_template() {
        Some(source) => Some(source),
        None => match gguf.str("tokenizer.chat_template") {
            Some(source) => {
                verify_reference(arch, source, spec.templates(), overrides.trusts_template())?;
                Some(source)
            }
            None => None,
        },
    };
    let chat = template.map(|s| ChatConfig {
        dir: path.parent().unwrap_or(path).to_owned(),
        text: json!({ "chat_template": s }).to_string(),
    });
    let mut stop = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = gguf.u64(key) {
            let id = u32::try_from(id)?;
            if !stop.contains(&id) {
                stop.push(id);
            }
        }
    }
    let tokenizer = tokenizer(&gguf)?;
    let (graph, weights, pins) =
        tessera_bundle_core::streamed(graph, Box::new(gguf), layers, user.to_vec())?;
    Ok(Bundle {
        graph,
        weights,
        pins: Some(pins),
        tokenizer,
        chat,
        stop,
        config: None,
        ple: None,
        vision: None,
        audio: None,
    })
}

/// A head's width, where a file leaves it out.
fn head_dim(given: Option<u64>, hidden: u64, heads: u64) -> u64 {
    given.unwrap_or(hidden / heads)
}

/// Trimmed lines of `text`, normalized across line endings.
fn norm_lines(text: &str) -> Vec<&str> {
    text.trim()
        .lines()
        .map(|line| line.trim_end_matches([' ', '\t', '\r']))
        .collect()
}

/// First differing line between `source` and `reference`, 1-based.
fn first_diff(source: &str, reference: &str) -> (usize, String) {
    let got = norm_lines(source);
    let want = norm_lines(reference);
    let at = got
        .iter()
        .zip(&want)
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| got.len().min(want.len()));
    let line = got.get(at).copied().unwrap_or("<eof>");
    let mut preview: String = line.chars().take(80).collect();
    if line.chars().count() > 80 {
        preview.push_str("...");
    }
    (at + 1, preview)
}

/// Checks `source` against `arch`'s shipped reference chat templates.
fn verify_reference(arch: &str, source: &str, refs: &[&str], trust: bool) -> Result<(), String> {
    if trust {
        return Ok(());
    }
    if refs.is_empty() {
        return Err(format!(
            "gguf: no reference chat template for {arch}; pass --trust-chat-template"
        ));
    }
    let got = norm_lines(source);
    if refs.iter().any(|r| got == norm_lines(r)) {
        return Ok(());
    }
    let (line, preview) = refs
        .iter()
        .map(|r| first_diff(source, r))
        .max_by_key(|(line, _)| *line)
        .unwrap_or((1, String::new()));
    Err(format!(
        "gguf: chat template for {arch} differs from reference at line {line} ({preview:?}); pass --trust-chat-template or set a chat_template override"
    ))
}
