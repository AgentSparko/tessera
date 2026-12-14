//! Multipart parsing, dispatch, and formatting for speaker diarization.

use super::{
    TranscribeError, Transcription, decode_pcm, file_ext, multipart_parts, transcribe_audio,
    trim_field,
};
use crate::api::{Diarization, DiarizeRequest, Model, Refused, WordTimestamp};
use serde::Serialize;

/// Parsed audio transcription or diarization request fields.
#[derive(Default)]
pub struct AudioForm {
    pub file: Vec<u8>,
    pub filename: Option<String>,
    pub ext: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub min_speakers: Option<usize>,
    pub max_speakers: Option<usize>,
    pub response_format: Option<String>,
    pub temperature: f32,
    pub timestamps: bool,
    pub diarize: bool,
}

/// Controls whether transcription runs speaker diarization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarizeMode {
    /// Diarize when supported, else fall back to plain ASR.
    Auto,
    /// Require speaker diarization and fail if unsupported.
    Require,
    /// Skip diarization even when the model supports it.
    Off,
}

/// Output from [`run_audio`], either diarized or plain text.
pub enum AudioOutcome {
    Diarized(Diarization),
    Plain(Transcription),
}

/// Rendered HTTP body for one audio response.
#[derive(Debug)]
pub struct AudioBody {
    pub content_type: &'static str,
    pub bytes: Vec<u8>,
}

impl AudioBody {
    fn json(bytes: Vec<u8>) -> Self {
        let content_type = "application/json";
        Self {
            content_type,
            bytes,
        }
    }

    fn text(bytes: Vec<u8>) -> Self {
        let content_type = "text/plain; charset=utf-8";
        Self {
            content_type,
            bytes,
        }
    }
}

/// The error for a format this route lacks.
fn unsupported(format: &str) -> TranscribeError {
    let why = format!("unsupported response_format: {format}");
    TranscribeError::bad(why, "response_format")
}

fn parse_speakers(raw: &str, field: &'static str) -> Result<usize, TranscribeError> {
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(TranscribeError::bad(
            format!("{field} must be a positive integer"),
            field,
        )),
    }
}

fn parse_bool(raw: &str, field: &'static str) -> Result<bool, TranscribeError> {
    match raw.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(TranscribeError::bad(
            format!("{field} must be true or false"),
            field,
        )),
    }
}

fn parse_temp(raw: &str) -> Result<f32, TranscribeError> {
    match raw.parse::<f32>() {
        Ok(t) if t.is_finite() && t >= 0.0 => Ok(t),
        _ => Err(TranscribeError::bad(
            "temperature must be non-negative",
            "temperature",
        )),
    }
}

fn check_format(fmt: &str) -> Result<(), TranscribeError> {
    match fmt {
        "json" | "verbose_json" | "diarized_json" | "text" | "rttm" => Ok(()),
        other => Err(unsupported(other)),
    }
}

fn validate_form(form: &AudioForm) -> Result<(), TranscribeError> {
    let fail = |why: &str, field| Err(TranscribeError::bad(why, field));
    if form.min_speakers == Some(0) {
        return fail("min_speakers must be a positive integer", "min_speakers");
    }
    if form.max_speakers == Some(0) {
        return fail("max_speakers must be a positive integer", "max_speakers");
    }
    if let (Some(min), Some(max)) = (form.min_speakers, form.max_speakers)
        && min > max
    {
        return fail("min_speakers cannot exceed max_speakers", "min_speakers");
    }
    if !form.temperature.is_finite() || form.temperature < 0.0 {
        return fail("temperature must be non-negative", "temperature");
    }
    Ok(())
}

/// Parses an audio transcription or diarization multipart form body.
pub(crate) fn parse_form(content_type: &str, body: &[u8]) -> Result<AudioForm, TranscribeError> {
    let parts = multipart_parts(content_type, body).map_err(|e| TranscribeError::bad(e, "file"))?;
    let mut file = None;
    let mut filename = None;
    let mut ext = None;
    let mut language = None;
    let mut prompt = None;
    let mut min_speakers = None;
    let mut max_speakers = None;
    let mut response_format = None;
    let mut temperature = 0.0f32;
    let mut timestamps = false;
    let mut diarize = false;
    let refuse = |field: &'static str| {
        let why = format!("{field} is not supported");
        Err(TranscribeError::bad(why, field))
    };
    for part in parts {
        if part.name == "file" {
            filename = part.filename.map(str::to_string);
            ext = file_ext(part.filename);
            file = Some(part.data.to_vec());
            continue;
        }
        let value = trim_field(part.data);
        match (part.name, value) {
            ("language", v) => language = v.or(language),
            ("prompt", v) => prompt = v.or(prompt),
            ("min_speakers", Some(s)) => min_speakers = Some(parse_speakers(&s, "min_speakers")?),
            ("max_speakers", Some(s)) => max_speakers = Some(parse_speakers(&s, "max_speakers")?),
            ("response_format", v) => response_format = v.or(response_format),
            ("temperature", Some(s)) => temperature = parse_temp(&s)?,
            ("timestamps", Some(s)) => timestamps = parse_bool(&s, "timestamps")?,
            ("diarize", Some(s)) => diarize = parse_bool(&s, "diarize")?,
            ("timestamp_granularities[]" | "timestamp_granularities", Some(s))
                if s.eq_ignore_ascii_case("word") =>
            {
                timestamps = true
            }
            ("known_speaker_names[]" | "known_speaker_names", Some(_)) => {
                return refuse("known_speaker_names");
            }
            ("known_speaker_references[]" | "known_speaker_references", Some(_)) => {
                return refuse("known_speaker_references");
            }
            _ => {}
        }
    }
    let form = AudioForm {
        file: file.ok_or_else(|| TranscribeError::bad("missing audio file field", "file"))?,
        filename,
        ext,
        language,
        prompt,
        min_speakers,
        max_speakers,
        response_format,
        temperature,
        timestamps,
        diarize,
    };
    validate_form(&form)?;
    Ok(form)
}

/// Decodes audio and runs the model's speaker diarizer.
pub(crate) fn diarize_audio(
    model: &Model,
    form: &AudioForm,
    format: &str,
) -> Result<Diarization, TranscribeError> {
    let diarizer = model
        .diarize
        .as_ref()
        .ok_or_else(|| TranscribeError::err(404, "the model does not diarize audio"))?;
    check_format(format)?;
    validate_form(form)?;
    let (pcm_16k, duration) = decode_pcm(&form.file, form.ext.as_deref())
        .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
    let req = DiarizeRequest {
        pcm_16k,
        duration,
        language: form.language.clone(),
        prompt: form.prompt.clone(),
        min_speakers: form.min_speakers,
        max_speakers: form.max_speakers,
        response_format: format.to_string(),
        temperature: form.temperature,
        timestamps: form.timestamps,
    };
    diarizer
        .diarize(&req)
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(r) => TranscribeError::bad(r.0.clone(), r.1),
            None => TranscribeError::err(500, e.to_string()),
        })
}

/// Decodes, diarizes, and formats an audio request.
pub(crate) fn run_diarize(
    model: &Model,
    form: &AudioForm,
    format: &str,
) -> Result<AudioBody, TranscribeError> {
    let out = diarize_audio(model, form, format)?;
    format_diarize(&out, format, &model.info.name, form.filename.as_deref())
}

/// Runs diarized or plain transcription based on `mode`.
pub fn run_audio(
    model: &Model,
    form: &AudioForm,
    mode: DiarizeMode,
    format: &str,
) -> Result<AudioOutcome, TranscribeError> {
    check_format(format)?;
    validate_form(form)?;
    let use_diarize = match mode {
        DiarizeMode::Require => true,
        DiarizeMode::Off => false,
        DiarizeMode::Auto => model.diarize.is_some(),
    };
    if use_diarize {
        return diarize_audio(model, form, format).map(AudioOutcome::Diarized);
    }
    if matches!(format, "diarized_json" | "rttm") {
        let msg = match mode {
            DiarizeMode::Off => format!("format {format} requires diarization"),
            DiarizeMode::Auto => format!("format {format} requires a diarizing model"),
            DiarizeMode::Require => unreachable!(),
        };
        return Err(TranscribeError::bad(msg, "response_format"));
    }
    transcribe_audio(model, form).map(AudioOutcome::Plain)
}

#[derive(Serialize)]
struct Verbose<'a> {
    task: &'static str,
    model: &'a str,
    #[serde(flatten)]
    result: &'a Diarization,
}

#[derive(Serialize)]
struct DiarizedSeg<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    id: String,
    start: f64,
    end: f64,
    text: &'a str,
    speaker: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<&'a [WordTimestamp]>,
}

#[derive(Serialize)]
struct DiarizedJson<'a> {
    task: &'static str,
    duration: f64,
    text: String,
    segments: Vec<DiarizedSeg<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<&'a WordTimestamp>>,
}

fn rttm_token(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    if clean.is_empty() {
        fallback.to_string()
    } else {
        clean
    }
}

fn rttm_id(filename: Option<&str>) -> String {
    let base = filename
        .and_then(|f| f.rsplit(['/', '\\']).next())
        .unwrap_or_default();
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    rttm_token(stem, "audio")
}

fn format_text(out: &Diarization) -> String {
    let mut lines = Vec::with_capacity(out.segments.len());
    for seg in &out.segments {
        let line = match seg.text.as_deref() {
            Some(text) => format!(
                "[{:.2} - {:.2}] {}: {text}",
                seg.start, seg.end, seg.speaker
            ),
            None => format!("[{:.2} - {:.2}] {}", seg.start, seg.end, seg.speaker),
        };
        lines.push(line);
    }
    lines.join("\n")
}

fn format_rttm(out: &Diarization, filename: Option<&str>) -> String {
    let file_id = rttm_id(filename);
    let mut lines = Vec::with_capacity(out.segments.len());
    for seg in &out.segments {
        let dur = (seg.end - seg.start).max(0.0);
        let spk = rttm_token(&seg.speaker, "SPEAKER_00");
        lines.push(format!(
            "SPEAKER {file_id} 1 {:.3} {:.3} <NA> <NA> {spk} <NA> <NA>",
            seg.start, dur
        ));
    }
    lines.join("\n")
}

fn format_openai(out: &Diarization) -> Result<Vec<u8>, TranscribeError> {
    let text = match out.text.as_deref() {
        Some(t) => t.to_string(),
        None => {
            let mut parts = Vec::new();
            for seg in &out.segments {
                if let Some(t) = seg.text.as_deref()
                    && !t.is_empty()
                {
                    parts.push(t);
                }
            }
            parts.join(" ")
        }
    };
    let mut segments = Vec::with_capacity(out.segments.len());
    let mut all_words: Vec<&WordTimestamp> = Vec::new();
    for (i, seg) in out.segments.iter().enumerate() {
        let seg_words = seg.words.as_deref();
        if let Some(ws) = seg_words {
            all_words.extend(ws.iter());
        }
        segments.push(DiarizedSeg {
            kind: "transcript.text.segment",
            id: format!("seg_{:03}", i + 1),
            start: seg.start,
            end: seg.end,
            text: seg.text.as_deref().unwrap_or(""),
            speaker: &seg.speaker,
            words: seg_words,
        });
    }
    let body = DiarizedJson {
        task: "transcribe",
        duration: out.duration,
        text,
        segments,
        words: (!all_words.is_empty()).then_some(all_words),
    };
    serde_json::to_vec(&body)
        .map_err(|e| TranscribeError::err(500, format!("encode diarization: {e}")))
}

/// Formats a plain transcription result into a response body.
pub fn format_plain(out: &Transcription, format: &str) -> Result<AudioBody, TranscribeError> {
    let lang = out.language.as_deref().unwrap_or_default();
    match format {
        "text" => Ok(AudioBody::text(out.text.as_bytes().to_vec())),
        "verbose_json" => {
            let mut v = serde_json::json!({
                "task": "transcribe",
                "language": lang,
                "duration": out.duration,
                "text": out.text,
            });
            if let Some(words) = &out.words {
                v["words"] = serde_json::to_value(words)
                    .map_err(|e| TranscribeError::err(500, format!("encode words: {e}")))?;
            }
            Ok(AudioBody::json(v.to_string().into_bytes()))
        }
        "json" => {
            let text = serde_json::json!({ "text": out.text });
            Ok(AudioBody::json(text.to_string().into_bytes()))
        }
        other => Err(unsupported(other)),
    }
}

/// Formats a diarization result into an HTTP response body.
pub fn format_diarize(
    out: &Diarization,
    format: &str,
    model: &str,
    filename: Option<&str>,
) -> Result<AudioBody, TranscribeError> {
    match format {
        "json" => {
            let bytes = serde_json::to_vec(out)
                .map_err(|e| TranscribeError::err(500, format!("encode diarization: {e}")))?;
            Ok(AudioBody::json(bytes))
        }
        "verbose_json" => {
            let body = Verbose {
                task: "diarize",
                model,
                result: out,
            };
            let bytes = serde_json::to_vec(&body)
                .map_err(|e| TranscribeError::err(500, format!("encode diarization: {e}")))?;
            Ok(AudioBody::json(bytes))
        }
        "diarized_json" => Ok(AudioBody::json(format_openai(out)?)),
        "text" => Ok(AudioBody::text(format_text(out).into_bytes())),
        "rttm" => Ok(AudioBody::text(format_rttm(out, filename).into_bytes())),
        other => Err(unsupported(other)),
    }
}

/// Parses, diarizes, and formats a `/v1/diarize` request body.
pub fn handle_diarize(
    model: &Model,
    content_type: Option<&str>,
    body: &[u8],
) -> Result<AudioBody, TranscribeError> {
    if model.diarize.is_none() {
        return Err(TranscribeError::err(
            404,
            "the model does not diarize audio",
        ));
    }
    let ct = content_type.ok_or_else(|| TranscribeError::bad("missing Content-Type", "file"))?;
    let form = parse_form(ct, body)?;
    let fmt = form.response_format.as_deref().unwrap_or("json");
    run_diarize(model, &form, fmt)
}
