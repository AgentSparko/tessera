//! `transcribe`: transcribe and optionally diarize an audio file.

#[cfg(test)]
mod transcribe_test;

use crate::source::{Origin, Source, Stop};
use serde_json::Value;
use std::path::{Path, PathBuf};
use tessera_recipe::Files;
use tessera_routes::Model;
use tessera_tasks::Error;
use tessera_tasks::api::Diarization;
use tessera_tasks::audio::{
    AudioForm, AudioOutcome, DiarizeMode, file_ext, format_diarize, format_plain, run_audio,
};
use tessera_tasks::task::{Argv, Field, Json, Role, Run, Sink, Task, Usage};

const FORMATS: [&str; 5] = ["text", "json", "diarized_json", "verbose_json", "rttm"];

/// Parsed arguments for `tesserax transcribe`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Transcribe {
    pub audio: PathBuf,
    pub diarize: bool,
    pub no_diarize: bool,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub format: Option<String>,
    pub num_speakers: Option<usize>,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub out: Option<PathBuf>,
    pub flags: Vec<String>,
}

const fn flag(
    key: &'static str,
    name: &'static str,
    value: &'static str,
    about: &'static str,
    kind: &'static str,
    takes: bool,
    min: Option<i64>,
) -> Field {
    Field {
        key,
        flag: name,
        value,
        about,
        kind,
        items: None,
        role: Role::Flag,
        takes,
        tool: true,
        min,
        max: None,
        example: None,
    }
}

const TRANSCRIBE_FIELDS: &[Field] = &[
    flag(
        "diarize",
        "--diarize",
        "",
        "Require speaker diarization.",
        "boolean",
        false,
        None,
    ),
    flag(
        "no_diarize",
        "--no-diarize",
        "",
        "Disable speaker diarization.",
        "boolean",
        false,
        None,
    ),
    flag(
        "language",
        "--language",
        "<lang>",
        "Spoken language name or ISO code.",
        "string",
        true,
        None,
    ),
    flag(
        "prompt",
        "--prompt",
        "<text>",
        "Optional transcription prompt.",
        "string",
        true,
        None,
    ),
    flag(
        "format",
        "--format",
        "<fmt>",
        "Output format: text, json, diarized_json, verbose_json, or rttm.",
        "string",
        true,
        None,
    ),
    flag(
        "num_speakers",
        "--num-speakers",
        "<n>",
        "Exact speaker count hint.",
        "integer",
        true,
        Some(1),
    ),
    flag(
        "min_speakers",
        "--min-speakers",
        "<n>",
        "Minimum speaker count hint.",
        "integer",
        true,
        Some(1),
    ),
    flag(
        "max_speakers",
        "--max-speakers",
        "<n>",
        "Maximum speaker count hint.",
        "integer",
        true,
        Some(1),
    ),
    flag(
        "out",
        "--out",
        "<path>",
        "Write output to a file instead of stdout.",
        "string",
        true,
        None,
    ),
    Field {
        key: "flags",
        flag: "",
        value: "",
        about: "Flags for the model load.",
        kind: "array",
        items: Some("string"),
        role: Role::Extra,
        takes: false,
        tool: false,
        min: None,
        max: None,
        example: None,
    },
    Field {
        key: "audio",
        flag: "",
        value: "<audio_path>",
        about: "Path to an audio file.",
        kind: "string",
        items: None,
        role: Role::Words,
        takes: false,
        tool: true,
        min: None,
        max: None,
        example: None,
    },
];

fn parse_count(name: &str, raw: &str) -> Result<usize, Usage> {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(Usage(format!("{name} must be a positive integer"))),
    }
}

/// Formats seconds as `MM:SS.ss` with centisecond rounding carry.
pub(crate) fn format_clock(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "00:00.00".into();
    }
    let cs = (secs * 100.0).round() as u64;
    let mins = cs / 6000;
    let rem = cs % 6000;
    format!("{mins:02}:{:02}.{:02}", rem / 100, rem % 100)
}

/// Renders diarization segments as timestamped CLI text lines.
pub(crate) fn format_cli_text(out: &Diarization) -> String {
    if out.segments.is_empty() {
        return out.text.clone().unwrap_or_default();
    }
    let mut lines = Vec::with_capacity(out.segments.len());
    let mut has_text = false;
    for seg in &out.segments {
        let start = format_clock(seg.start);
        let end = format_clock(seg.end);
        match seg.text.as_deref() {
            Some(text) => {
                has_text = true;
                lines.push(format!("[{start} - {end}] {}: {text}", seg.speaker));
            }
            None => lines.push(format!("[{start} - {end}] {}", seg.speaker)),
        }
    }
    if !has_text
        && let Some(text) = out.text.as_deref()
        && !text.is_empty()
    {
        lines.push(String::new());
        lines.push(text.to_string());
    }
    lines.join("\n")
}

/// Whether `transcribe` should enable Tern terminal views.
#[cfg(feature = "tern")]
pub(crate) fn uses_views(args: &[String]) -> bool {
    let mut fmt = "text";
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--" {
            break;
        }
        if arg == "--format" {
            fmt = it.next().map_or("", String::as_str);
        }
    }
    fmt == "text"
}

enum Rendered {
    Text(String),
    Json(Vec<u8>),
}

impl Transcribe {
    fn format_name(&self) -> &str {
        self.format.as_deref().unwrap_or("text")
    }

    fn diarize_mode(&self) -> DiarizeMode {
        if self.diarize {
            DiarizeMode::Require
        } else if self.no_diarize {
            DiarizeMode::Off
        } else {
            DiarizeMode::Auto
        }
    }

    fn resolve_speakers(&self) -> (Option<usize>, Option<usize>) {
        match self.num_speakers {
            Some(n) => (Some(n), Some(n)),
            None => (self.min_speakers, self.max_speakers),
        }
    }

    fn validate(&self) -> Result<(), Usage> {
        if self.audio.as_os_str().is_empty() {
            return Err(Usage("missing <audio_path>".into()));
        }
        if self.diarize && self.no_diarize {
            return Err(Usage(
                "--diarize and --no-diarize cannot be combined".into(),
            ));
        }
        let fmt = self.format_name();
        if !FORMATS.contains(&fmt) {
            return Err(Usage(format!(
                "unsupported --format {fmt}: use text, json, diarized_json, verbose_json, or rttm"
            )));
        }
        if self.no_diarize && matches!(fmt, "diarized_json" | "rttm") {
            return Err(Usage(format!(
                "--format {fmt} cannot be used with --no-diarize"
            )));
        }
        for (name, val) in [
            ("--num-speakers", self.num_speakers),
            ("--min-speakers", self.min_speakers),
            ("--max-speakers", self.max_speakers),
        ] {
            if val == Some(0) {
                return Err(Usage(format!("{name} must be a positive integer")));
            }
        }
        if self.num_speakers.is_some()
            && (self.min_speakers.is_some() || self.max_speakers.is_some())
        {
            return Err(Usage(
                "--num-speakers cannot be combined with --min-speakers or --max-speakers".into(),
            ));
        }
        if let (Some(min), Some(max)) = (self.min_speakers, self.max_speakers)
            && min > max
        {
            return Err(Usage("--min-speakers cannot exceed --max-speakers".into()));
        }
        Ok(())
    }

    /// Reads `self.audio` and transcribes it on a loaded model.
    #[cfg(test)]
    pub(crate) fn run_on_model(&self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        self.validate()?;
        let bytes =
            std::fs::read(&self.audio).map_err(|e| format!("{}: {e}", self.audio.display()))?;
        self.run_bytes(model, bytes, sink)
    }

    fn run_bytes(&self, model: &Model, bytes: Vec<u8>, sink: &mut dyn Sink) -> Result<(), Error> {
        let filename = self
            .audio
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_string);
        let ext = file_ext(filename.as_deref());
        let (min_speakers, max_speakers) = self.resolve_speakers();
        let fmt = self.format_name();
        let form = AudioForm {
            file: bytes,
            filename,
            ext,
            language: self.language.clone(),
            prompt: self.prompt.clone(),
            min_speakers,
            max_speakers,
            response_format: Some(fmt.to_string()),
            temperature: 0.0,
            timestamps: fmt == "verbose_json",
            diarize: self.diarize,
        };
        let outcome = run_audio(model, &form, self.diarize_mode(), fmt)?;
        let rendered = render_outcome(outcome, fmt, &model.info.name, form.filename.as_deref())?;
        emit_output(rendered, self.out.as_deref(), sink)
    }
}

fn render_outcome(
    outcome: AudioOutcome,
    fmt: &str,
    model: &str,
    filename: Option<&str>,
) -> Result<Rendered, Error> {
    match (outcome, fmt) {
        (AudioOutcome::Diarized(out), "text") => Ok(Rendered::Text(format_cli_text(&out))),
        (AudioOutcome::Plain(out), "text") => Ok(Rendered::Text(out.text)),
        (AudioOutcome::Diarized(out), "rttm") => {
            let body = format_diarize(&out, "rttm", model, filename)?;
            Ok(Rendered::Text(String::from_utf8(body.bytes)?))
        }
        (AudioOutcome::Diarized(out), _) => {
            let body = format_diarize(&out, fmt, model, filename)?;
            Ok(Rendered::Json(body.bytes))
        }
        (AudioOutcome::Plain(out), _) => {
            let body = format_plain(&out, fmt)?;
            Ok(Rendered::Json(body.bytes))
        }
    }
}

fn emit_output(
    rendered: Rendered,
    out_path: Option<&Path>,
    sink: &mut dyn Sink,
) -> Result<(), Error> {
    if let Some(path) = out_path {
        let mut bytes = match rendered {
            Rendered::Text(text) => text.into_bytes(),
            Rendered::Json(bytes) => bytes,
        };
        if !bytes.is_empty() && !bytes.ends_with(b"\n") {
            bytes.push(b'\n');
        }
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        sink.file(path);
        return Ok(());
    }
    match rendered {
        Rendered::Json(bytes) => {
            let value: Value = serde_json::from_slice(&bytes)?;
            sink.record(value);
        }
        Rendered::Text(text) => {
            if !text.is_empty() {
                sink.text(&format!("{text}\n"));
            }
        }
    }
    Ok(())
}

impl Task for Transcribe {
    const NAME: &'static str = "transcribe";
    const KIND: Option<&'static str> = None;
    const ABOUT: &'static str = "Transcribe and optionally diarize an audio file.";
    const EXAMPLE: Option<&'static str> = None;
    const FIELDS: &'static [Field] = TRANSCRIBE_FIELDS;

    fn parse(args: &[String], extra: &dyn Fn(&str) -> Option<bool>) -> Result<Self, Usage> {
        let needs = |f: &str| Usage(format!("{f} needs a value"));
        let mut parsed = Transcribe::default();
        let mut words = Vec::new();
        let mut rest = args.iter();
        while let Some(arg) = rest.next() {
            if arg == "--" {
                words.extend(rest.by_ref().cloned());
                break;
            }
            if arg == "-h" || arg == "--help" {
                return Err(Usage::help());
            }
            if !arg.starts_with('-') {
                words.push(arg.clone());
                continue;
            }
            match arg.as_str() {
                "--diarize" => parsed.diarize = true,
                "--no-diarize" => parsed.no_diarize = true,
                "--language" => {
                    parsed.language = Some(rest.next().ok_or_else(|| needs(arg))?.clone())
                }
                "--prompt" => parsed.prompt = Some(rest.next().ok_or_else(|| needs(arg))?.clone()),
                "--format" => parsed.format = Some(rest.next().ok_or_else(|| needs(arg))?.clone()),
                "--num-speakers" => {
                    let raw = rest.next().ok_or_else(|| needs(arg))?;
                    parsed.num_speakers = Some(parse_count(arg, raw)?);
                }
                "--min-speakers" => {
                    let raw = rest.next().ok_or_else(|| needs(arg))?;
                    parsed.min_speakers = Some(parse_count(arg, raw)?);
                }
                "--max-speakers" => {
                    let raw = rest.next().ok_or_else(|| needs(arg))?;
                    parsed.max_speakers = Some(parse_count(arg, raw)?);
                }
                "--out" => parsed.out = Some(rest.next().ok_or_else(|| needs(arg))?.into()),
                _ => {
                    let takes = extra(arg).ok_or_else(|| Usage(format!("unknown flag {arg}")))?;
                    parsed.flags.push(arg.clone());
                    if takes {
                        parsed
                            .flags
                            .push(rest.next().ok_or_else(|| needs(arg))?.clone());
                    }
                }
            }
        }
        match words.as_slice() {
            [] => return Err(Usage("missing <audio_path>".into())),
            [one] => parsed.audio = PathBuf::from(one),
            _ => {
                return Err(Usage(format!(
                    "expected one <audio_path>, got {}",
                    words.len()
                )));
            }
        }
        parsed.validate()?;
        Ok(parsed)
    }

    fn from_json(value: &Value) -> Result<Self, Usage> {
        let json = Json::new(value, Self::FIELDS)?;
        let parsed = Transcribe {
            audio: json.need("audio")?,
            diarize: json.take("diarize")?,
            no_diarize: json.take("no_diarize")?,
            language: json.take("language")?,
            prompt: json.take("prompt")?,
            format: json.take("format")?,
            num_speakers: json.take("num_speakers")?,
            min_speakers: json.take("min_speakers")?,
            max_speakers: json.take("max_speakers")?,
            out: json.take("out")?,
            flags: Vec::new(),
        };
        parsed.validate()?;
        Ok(parsed)
    }

    fn push(&self, out: &mut Argv) {
        out.flag("--diarize", &self.diarize, false);
        out.flag("--no-diarize", &self.no_diarize, false);
        out.flag("--language", &self.language, false);
        out.flag("--prompt", &self.prompt, false);
        out.flag("--format", &self.format, false);
        out.flag("--num-speakers", &self.num_speakers, false);
        out.flag("--min-speakers", &self.min_speakers, false);
        out.flag("--max-speakers", &self.max_speakers, false);
        out.flag("--out", &self.out, false);
        out.extra(&self.flags);
        out.words(&self.audio);
    }

    fn usage(extra: &str) -> String {
        let mut out = String::from(Self::NAME);
        for f in Self::FIELDS {
            match (f.role, f.takes) {
                (Role::Flag, true) => out.push_str(&format!(" [{} {}]", f.flag, f.value)),
                (Role::Flag, false) => out.push_str(&format!(" [{}]", f.flag)),
                (Role::Extra, _) if !extra.is_empty() => out.push_str(&format!(" {extra}")),
                _ => {}
            }
        }
        out.push_str(" <audio_path>");
        out
    }

    fn help(extra: &str) -> String {
        let mut out = format!(
            "usage: {}\n\n{}\n\noptions:\n",
            Self::usage(extra),
            Self::ABOUT
        );
        let mut rows = Vec::new();
        for f in Self::FIELDS {
            let label = match (f.role, f.takes) {
                (Role::Flag, true) => format!("{} {}", f.flag, f.value),
                (Role::Flag, false) => f.flag.to_string(),
                (Role::Extra, _) if !extra.is_empty() => extra.to_string(),
                (Role::Words, _) => f.value.to_string(),
                (Role::Extra, _) => continue,
            };
            rows.push((label, f.about));
        }
        let width = rows.iter().map(|(l, _)| l.len()).max().unwrap_or(0).min(28);
        for (label, desc) in rows {
            out.push_str(&format!("  {label:<width$}  {desc}\n"));
        }
        out
    }
}

impl Run<Option<Origin>> for Transcribe {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        self.validate()?;
        if origin.is_none() {
            return Err(Stop::Failed(
                "transcribe requires --model <dir | hf:...> or --recipe <src>".into(),
            )
            .into());
        }
        let bytes =
            std::fs::read(&self.audio).map_err(|e| format!("{}: {e}", self.audio.display()))?;
        let at = self.flags.iter().position(|f| f == "--manifest");
        let manifest = at.and_then(|i| self.flags.get(i + 1)).map(String::as_str);
        let source = Source::open_as(origin, sink.progress(), (Files::Whole, manifest))?;
        let mut options = source.options(&self.flags)?;
        options.slots = 1;
        options.warm = false;
        let slot = crate::task::load(options)?;
        self.run_bytes(crate::task::model(&slot), bytes, sink)
    }
}

crate::task::cli_entry!("transcribe": Transcribe, crate::task::OnOrigin<true>, false);
