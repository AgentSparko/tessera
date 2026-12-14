//! Streaming ASR, text and speech models, resident together.

#[cfg(test)]
mod live_test;

use super::{Beside, Entry, Flag, Load, Pick, generate, transcribe};
use crate::start::Options;
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_engine::Settings;
use tessera_engine::sizer;
use tessera_recipe::{Files, fetch_hf};

/// A flag whose value is a count above zero.
const fn positive(name: &'static str) -> Flag {
    let check = |v: &str| v.parse::<usize>().is_ok_and(|n| n > 0);
    Flag {
        check,
        ..Flag::text(name, "<n>")
    }
}

/// The flags that only mean something with `--tts`.
const SPEECH: &[&str] = &[
    "--tts-manifest",
    "--tts-context",
    "--tts-slots",
    "--live-tts-ahead-ms",
    "--voc-strides",
    "--codec-path",
];

const FLAGS: &[Flag] = &[
    Flag::text("--asr", "<path-or-hf-id>"),
    Flag::text("--asr-manifest", "<name>"),
    positive("--asr-batch"),
    Flag::switch("--asr-priority"),
    Flag::text("--vad", "<path-or-hf-id>"),
    Flag::text("--tts", "<path-or-hf-id>"),
    Flag::text("--tts-manifest", "<name>"),
    positive("--tts-context"),
    positive("--tts-slots"),
    Flag::count("--live-tts-ahead-ms", "<ms>"),
    Flag::text("--voc-strides", "<n,...>"),
    Flag::text("--codec-path", "<path>"),
    Flag::text("--manifest", "<name>"),
    Flag::text("--weight-dtype", "<form>"),
    Flag::switch("--reuse-prefix"),
    Flag::count("--prefix-marks", "<MiB>"),
];

super::entry!(Entry {
    task: "live",
    pick: Pick::Plain,
    flags: FLAGS,
    open,
});

/// Refuses `--also`: a live task keeps every model resident.
pub(crate) fn unshared(options: &Options) -> Result<(), String> {
    let live = std::iter::once(options)
        .chain(&options.also)
        .any(|o| o.task == "live");
    match live && !options.also.is_empty() {
        true => Err("--task live cannot combine with --also".into()),
        false => Ok(()),
    }
}

/// Refuses settings a live server cannot honor.
pub(super) fn refuse(o: &Options) -> Result<(), String> {
    if !o.ranks.alone() {
        return Err("--task live cannot run over ranks".into());
    }
    let owned = |flag: &str| FLAGS.iter().any(|f| f.name == flag);
    if let Some(flag) = o.given.keys().find(|flag| !owned(flag)) {
        return Err(format!("{flag} does not apply to --task live"));
    }
    if !o.given.contains_key("--asr") {
        return Err("--task live needs --asr".into());
    }
    let speech = SPEECH.iter().find(|flag| o.given.contains_key(**flag));
    match speech {
        Some(flag) if !o.given.contains_key("--tts") => Err(format!("{flag} needs --tts")),
        _ => Ok(()),
    }
}

/// A path, or `hf:<owner>/<name>[@<rev>]` fetched to the cache.
fn directory(load: &Load, flag: &str, manifest: Option<&str>) -> Result<Option<PathBuf>, String> {
    let Some(spec) = load.given(flag) else {
        return Ok(None);
    };
    if Path::new(spec).is_dir() {
        return Ok(Some(spec.into()));
    }
    let repo = spec.strip_prefix("hf:").filter(|r| r.contains('/'));
    let repo = repo.ok_or_else(|| {
        format!("{flag} {spec}: not a directory or hf:<owner>/<name>[@<revision>]")
    })?;
    let settings = tessera_frontend_settings::read();
    let cache = (settings.recipes.as_deref())
        .ok_or_else(|| format!("{flag} {spec}: fetching needs a recipe cache directory"))?;
    // Sizing reads tensor headers only.
    let files = if sizer::counting() {
        Files::Headers
    } else {
        Files::Whole
    };
    let at = (files, manifest);
    let token = settings.hf_token.as_deref();
    fetch_hf(repo, cache, token, &load.options.progress, at)
        .map(Some)
        .map_err(|e| format!("fetch {flag} {spec}: {e}"))
}

/// Loads ASR and speech first, then the text model.
fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    refuse(o)?;
    let manifest = load.given("--asr-manifest");
    let dir = directory(load, "--asr", manifest)?.expect("--asr is given");
    let vad = directory(load, "--vad", None)?.map(|p| p.display().to_string());
    let extras = tessera_realtime::Extras {
        manifest,
        max_batch: Some(load.count("--asr-batch", 1) as u64),
        vad: vad.as_deref(),
        diarizer: None,
        diarizer_manifest: None,
    };
    let none = Overrides::default();
    let frames = transcribe::FRAMES;
    let opened = tessera_realtime::open(&dir, extras, &none, &settings, &o.progress, frames)?;
    let manifest = load.given("--tts-manifest");
    let speech = match directory(load, "--tts", manifest)? {
        Some(dir) => {
            let codec = load.given("--codec-path").map(PathBuf::from);
            let (slots, context) = (
                load.count("--tts-slots", o.slots),
                load.count("--tts-context", o.max_model_len),
            );
            let strides = load.given("--voc-strides");
            let loaded = tessera_speech::open(
                &dir,
                manifest,
                codec.as_deref(),
                strides,
                slots,
                context,
                &settings,
            )?;
            if let Some(gates) = &load.priority {
                let input = gates.input.clone();
                loaded
                    .speech
                    .before_step(Box::new(move || input.yield_to()))?;
            }
            Some(loaded.speech)
        }
        None => None,
    };
    *load.beside.lock().expect("the beside lock") = Beside {
        asr: Some(opened.asr),
        speech,
    };
    generate::open(load, settings)
}
