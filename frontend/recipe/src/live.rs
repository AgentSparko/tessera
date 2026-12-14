//! Remote checks for live companions and their serve knobs.

use crate::Recipe;
use std::collections::BTreeMap;

/// Knobs that only mean something with `asr`.
const ASR: &[&str] = &["asr_manifest", "asr_batch", "asr_priority"];

/// Knobs that only mean something with a live `tts`.
const TTS: &[&str] = &[
    "tts_manifest",
    "tts_slots",
    "tts_context",
    "live_tts_ahead_ms",
];

/// Speech settings that also exist outside live.
const SPEECH: &[&str] = &["voc_strides", "codec_path"];

/// Whether `value` suits live knob `key`. `None` for others.
pub(crate) fn knob(key: &str, value: &toml::Value) -> Option<bool> {
    Some(match key {
        "asr_manifest" | "tts_manifest" => value.as_str().is_some_and(component),
        "asr_batch" | "tts_slots" | "tts_context" | "live_tts_ahead_ms" => {
            let min = i64::from(key != "live_tts_ahead_ms");
            value
                .as_integer()
                .is_some_and(|n| (min..=i64::from(u32::MAX)).contains(&n))
        }
        "asr_priority" => value.is_bool(),
        _ => return None,
    })
}

/// One path component with no separators.
fn component(name: &str) -> bool {
    name.len() <= 64
        && name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
}

/// `owner/name@<40 hex digits>`, with no path steps.
pub(crate) fn pin(spec: &str) -> bool {
    let name = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            && s.bytes().any(|b| b != b'.')
    };
    let Some((repo, commit)) = spec.split_once('@') else {
        return false;
    };
    let hex = commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit());
    let Some((owner, repo)) = repo.split_once('/') else {
        return false;
    };
    hex && name(owner) && name(repo)
}

/// Keys with `_` for `-`. `None` on a clash.
fn keyed<'a, V>(items: impl Iterator<Item = (&'a String, V)>) -> Option<BTreeMap<String, V>> {
    let mut map = BTreeMap::new();
    for (key, value) in items {
        if map.insert(key.replace('-', "_"), value).is_some() {
            return None;
        }
    }
    Some(map)
}

/// Checks a flat recipe, base or with a profile.
pub(crate) fn check(recipe: &Recipe) -> Result<(), &'static str> {
    let both = "remote recipe repeats a serve or extra option";
    let serve = keyed(recipe.serve.iter()).ok_or(both)?;
    let extra = keyed(recipe.weights.extra.iter()).ok_or(both)?;
    let has = |names: &[&str]| names.iter().any(|n| serve.contains_key(*n));
    let companion = |names: &[&str]| names.iter().any(|n| extra.contains_key(*n));
    let live = serve.get("task").and_then(|t| t.as_str()) == Some("live");
    if !live {
        let orphan = has(ASR) || has(TTS) || companion(&["asr", "tts"]);
        return match orphan {
            true => Err("remote recipe sets live options without task live"),
            false => Ok(()),
        };
    }
    if !extra.contains_key("asr") {
        return Err("remote live recipe needs [weights.extra] asr");
    }
    if !["asr", "tts", "vad"]
        .iter()
        .all(|n| extra.get(*n).is_none_or(|spec| pin(spec)))
    {
        return Err("remote live companions are owner/name@<commit>");
    }
    if !extra.contains_key("tts") && (has(TTS) || has(SPEECH) || companion(SPEECH)) {
        return Err("remote live speech options need [weights.extra] tts");
    }
    Ok(())
}

impl Recipe {
    /// The manifest a companion repository is fetched and served with.
    pub(crate) fn companion_manifest(&self, extra: &str) -> Option<&str> {
        let key = match extra.replace('-', "_").as_str() {
            "asr" => "asr_manifest",
            "tts" => "tts_manifest",
            _ => return None,
        };
        let (_, value) = self
            .serve
            .iter()
            .find(|(k, _)| k.replace('-', "_") == key)?;
        value.as_str()
    }
}
