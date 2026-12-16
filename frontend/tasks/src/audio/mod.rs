//! Pure-Rust audio decoding, resampling, chunking and transcription.

mod diarize;
pub mod tower;

#[cfg(test)]
pub(crate) mod audio_test;
#[cfg(test)]
mod diarize_test;

use crate::Error;
use crate::api::Step;
use std::f64::consts::PI;
use std::io::Cursor;
use std::time::Instant;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tessera_engine::metrics::enter_request;

pub use diarize::{
    AudioBody, AudioForm, AudioOutcome, DiarizeMode, format_diarize, format_plain, handle_diarize,
    run_audio,
};
use diarize::{parse_form, run_diarize};
pub use tower::AudioTower;

const SAMPLE_RATE: u32 = 16_000;

tessera_engine::metric_registry!(AUDIO = "audio");
tessera_engine::metric!(AUDIO_INPUT_US in AUDIO = Counter "tessera:audio_input_us_total", "Microseconds of input audio transcribed.");
tessera_engine::metric!(pub(super) DIARIZE_INPUT_US in AUDIO = Counter "tessera:diarize_input_us_total", "Microseconds of input audio diarized.");
tessera_engine::metric!(
    AUDIO_SECONDS = "tessera:audio_request_seconds",
    "Offline audio transcription duration in seconds.",
    1_000_000,
    [
        50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 15_000_000, 60_000_000
    ]
);
tessera_engine::metric!(
    pub(super) DIARIZE_SECONDS = "tessera:diarize_request_seconds",
    "Speaker diarization duration in seconds.",
    1_000_000,
    [100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000, 120_000_000]
);

pub(super) fn secs_to_us(secs: f64) -> u64 {
    if secs.is_finite() && secs > 0.0 {
        (secs * 1e6).round() as u64
    } else {
        0
    }
}

#[derive(Clone, Debug)]
struct AudioClip {
    samples: Vec<f32>,
    sample_rate: u32,
}

fn decode_audio(
    bytes: &[u8],
    ext: Option<&str>,
    max_secs: Option<f64>,
) -> Result<AudioClip, Error> {
    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = ext {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("audio probe failed: {e}"))?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or("audio is missing a default track")?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or("audio missing sample rate")?;
    if sample_rate == 0 {
        return Err("audio has zero sample rate".into());
    }
    if let (Some(limit), Some(n_frames)) = (max_secs, track.codec_params.n_frames) {
        let dur = n_frames as f64 / sample_rate as f64;
        if dur > limit + 1e-6 {
            return Err(format!("audio duration {dur:.2}s exceeds maximum of {limit:.0}s").into());
        }
    }
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("audio codec unsupported: {e}"))?;

    let mut samples = Vec::new();
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("audio read error: {e}").into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("audio decode error: {e}").into()),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        let sb =
            buf.get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if sb.capacity() < frames * channels {
            *sb = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        sb.copy_interleaved_ref(decoded);
        let interleaved = sb.samples();
        if channels == 1 {
            samples.extend_from_slice(&interleaved[..frames]);
        } else {
            let inv = 1.0 / channels as f32;
            for f in 0..frames {
                let mut sum = 0.0f32;
                for c in 0..channels {
                    sum += interleaved[f * channels + c];
                }
                samples.push(sum * inv);
            }
        }
    }
    if samples.is_empty() {
        return Err("audio decoded zero samples".into());
    }
    Ok(AudioClip {
        samples,
        sample_rate,
    })
}

fn resample(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = (16.0 / cutoff).ceil() as isize;
    let n = samples.len() as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let lo = (center.floor() as isize - half_taps).max(0);
        let hi = (center.ceil() as isize + half_taps).min(n - 1);
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let x = center - j as f64;
            let t = x * cutoff;
            let sinc = if t.abs() < 1e-9 {
                1.0
            } else {
                let px = PI * t;
                px.sin() / px
            };
            let u = x / (half_taps as f64);
            let win = if u.abs() < 1.0 {
                0.5 * (1.0 + (PI * u).cos())
            } else {
                0.0
            };
            let w = sinc * win;
            acc += samples[j as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Decodes audio bytes to `target_sr` mono PCM and duration.
pub fn decode_pcm_rate(
    bytes: &[u8],
    ext: Option<&str>,
    target_sr: u32,
    max_secs: Option<f64>,
) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, max_secs)?;
    let duration = clip.samples.len() as f64 / clip.sample_rate as f64;
    if let Some(limit) = max_secs
        && duration > limit + 1e-6
    {
        return Err(format!("audio duration {duration:.2}s exceeds maximum of {limit:.0}s").into());
    }
    let mut pcm = resample(&clip.samples, clip.sample_rate, target_sr);
    for s in &mut pcm {
        *s = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
    }
    let out_dur = pcm.len() as f64 / target_sr as f64;
    Ok((pcm, out_dur))
}

/// Decodes audio bytes to 16 kHz mono PCM and duration.
pub(crate) fn decode_pcm(bytes: &[u8], ext: Option<&str>) -> Result<(Vec<f32>, f64), Error> {
    let clip = decode_audio(bytes, ext, None)?;
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
    Ok((pcm, duration))
}

fn split_chunks(samples: &[f32], max_samples: usize) -> Vec<&[f32]> {
    if samples.len() <= max_samples || max_samples == 0 {
        return vec![samples];
    }
    let search = (SAMPLE_RATE as usize * 5).min(max_samples / 3);
    let win = (SAMPLE_RATE as usize / 5).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let rem = samples.len() - start;
        if rem <= max_samples {
            chunks.push(&samples[start..]);
            break;
        }
        let hi = start + max_samples;
        let lo = hi.saturating_sub(search);
        let mut best_pos = hi;
        let mut best_energy = f64::INFINITY;
        let mut pos = lo;
        while pos + win <= hi {
            let mut energy = 0.0f64;
            for &s in &samples[pos..pos + win] {
                energy += (s as f64) * (s as f64);
            }
            if energy < best_energy {
                best_energy = energy;
                best_pos = pos + win / 2;
            }
            pos += win / 2;
        }
        chunks.push(&samples[start..best_pos]);
        start = best_pos;
    }
    chunks
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_param<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    for line in header.lines() {
        let Some((hdr, val)) = line.split_once(':') else {
            continue;
        };
        if !hdr.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for part in val.split(';') {
            let Some((k, v)) = part.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim().trim_matches('"'));
            }
        }
    }
    None
}

/// One named field from a multipart form body.
pub(crate) struct FormPart<'a> {
    pub(crate) name: &'a str,
    pub(crate) filename: Option<&'a str>,
    pub(crate) data: &'a [u8],
}

/// Lowercase file extension extracted from an upload filename.
pub fn file_ext(filename: Option<&str>) -> Option<String> {
    let (_, ext) = filename?.rsplit_once('.')?;
    (!ext.is_empty()).then(|| ext.to_ascii_lowercase())
}

/// Splits a `multipart/form-data` body into named parts.
pub(crate) fn multipart_parts<'a>(
    content_type: &str,
    body: &'a [u8],
) -> Result<Vec<FormPart<'a>>, &'static str> {
    let boundary = content_type
        .split(';')
        .find_map(|p| {
            let (k, v) = p.split_once('=')?;
            k.trim().eq_ignore_ascii_case("boundary").then_some(v)
        })
        .map(|v| v.trim().trim_matches('"'))
        .filter(|v| !v.is_empty())
        .ok_or("missing multipart boundary")?;
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let mut pos = find_bytes(body, &delim).ok_or("malformed multipart body")?;
    while pos < body.len() {
        pos += delim.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let next = find_bytes(&body[pos..], &delim).unwrap_or(body.len() - pos);
        let mut part = &body[pos..pos + next];
        pos += next;
        part = part
            .strip_suffix(b"\r\n")
            .or_else(|| part.strip_suffix(b"\n"))
            .unwrap_or(part);
        let Some((hdr_end, sep_len)) = find_bytes(part, b"\r\n\r\n")
            .map(|i| (i, 4))
            .or_else(|| find_bytes(part, b"\n\n").map(|i| (i, 2)))
        else {
            continue;
        };
        let hdr = std::str::from_utf8(&part[..hdr_end]).unwrap_or_default();
        let data = &part[hdr_end + sep_len..];
        let Some(name) = parse_param(hdr, "name") else {
            continue;
        };
        parts.push(FormPart {
            name,
            filename: parse_param(hdr, "filename"),
            data,
        });
    }
    Ok(parts)
}

/// Trimmed non-empty UTF-8 form field value.
pub(crate) fn trim_field(data: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(data).trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// Result of transcribing an audio clip.
pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    pub duration: f64,
    pub words: Option<Vec<crate::api::WordTimestamp>>,
}

/// Transcription failure mapped to HTTP status, message, and optional field.
#[derive(Debug)]
pub struct TranscribeError {
    pub status: u16,
    pub message: String,
    pub field: Option<&'static str>,
}

impl std::fmt::Display for TranscribeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TranscribeError {}

impl TranscribeError {
    pub(crate) fn bad(message: impl Into<String>, field: &'static str) -> Self {
        Self {
            status: 400,
            message: message.into(),
            field: Some(field),
        }
    }

    pub(crate) fn err(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            field: None,
        }
    }

    /// A model failure: refusals are 400, the rest 500.
    pub(crate) fn model(e: Error) -> Self {
        match e.downcast_ref::<crate::api::Refused>() {
            Some(r) => Self::bad(r.0.clone(), r.1),
            None => Self::err(500, e.to_string()),
        }
    }
}

/// Decodes, chunks, and transcribes an audio upload.
pub(crate) fn transcribe_audio(
    model: &crate::api::Model,
    form: &AudioForm,
) -> Result<Transcription, TranscribeError> {
    if let Some(asr) = model.stream_asr.as_ref()
        && model
            .generator
            .as_ref()
            .and_then(|g| g.audio_model())
            .is_none()
    {
        let started = Instant::now();
        let (pcm, duration) = form.pcm()?;
        let cfg = crate::api::StreamAsrConfig {
            language: form.language.clone(),
            prompt: form.prompt.clone(),
            lookahead: None,
        };
        let _running = enter_request(0, true);
        let words = asr.transcribe_words(&pcm, &cfg);
        drop(_running);
        let (text, words) = words.map_err(TranscribeError::model)?;
        AUDIO_INPUT_US.add(secs_to_us(duration));
        AUDIO_SECONDS.observe(started.elapsed().as_micros() as u64);
        return Ok(Transcription {
            text,
            language: form.language.clone(),
            duration,
            words: (!words.is_empty()).then_some(words),
        });
    }
    let generator = model.generator.as_ref().ok_or_else(|| {
        TranscribeError::err(400, "this model does not support audio transcription")
    })?;
    let codec = generator
        .audio_codec()
        .ok_or_else(|| TranscribeError::err(400, "this model has no audio encoder"))?;
    let profile = codec.profile();
    let forced_lang = match form.language.as_deref() {
        Some(raw) => Some(codec.language(raw).ok_or_else(|| {
            TranscribeError::bad(format!("unsupported language: {raw}"), "language")
        })?),
        None => None,
    };
    let started = Instant::now();
    let (pcm, duration) = form.pcm()?;
    let prompt_str = codec.prompt(form.prompt.as_deref(), forced_lang);
    let prompt_ids = model
        .tokens
        .encode(&prompt_str)
        .map_err(|e| TranscribeError::err(500, format!("encode prompt: {e}")))?;

    let chunks = match profile.chunk_samples {
        Some(max_samples) => split_chunks(&pcm, max_samples),
        None => vec![pcm.as_slice()],
    };
    let mut parts = Vec::with_capacity(chunks.len());
    let mut detected_lang = forced_lang.map(str::to_string);
    for chunk in chunks {
        let prep_guard = enter_request(0, true);
        let (expanded, visual) = generator
            .prepare_audio(prompt_ids.clone(), chunk)
            .map_err(|e| TranscribeError::bad(e.to_string(), "file"))?;
        drop(prep_guard);
        let rem = model.info.context.saturating_sub(expanded.len());
        let max_tokens = match profile.max_tokens {
            Some(most) => rem.min(most),
            None => rem,
        };
        let params = crate::api::Params {
            max_tokens,
            sampling: tessera_engine::Sampling {
                temperature: form.temperature,
                ..tessera_engine::Sampling::default()
            },
            ..crate::api::Params::default()
        };
        let (tx, rx) = std::sync::mpsc::channel();
        generator
            .generate_visual(
                expanded,
                Some(visual),
                params,
                Box::new(move |s| tx.send(s).is_ok()),
            )
            .map_err(|e| TranscribeError::err(500, e.to_string()))?;
        let mut raw = String::new();
        for step in rx {
            match step {
                Step::Token { text, .. } | Step::Text { text, .. } => raw.push_str(&text),
                Step::Done { text, .. } => {
                    raw.push_str(&text);
                    break;
                }
                Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) => {}
            }
        }
        let (lang, text) = codec.parse(&raw, forced_lang);
        if detected_lang.is_none() {
            detected_lang = lang;
        }
        if !text.is_empty() {
            parts.push(text);
        }
    }
    AUDIO_INPUT_US.add(secs_to_us(duration));
    AUDIO_SECONDS.observe(started.elapsed().as_micros() as u64);
    Ok(Transcription {
        text: parts.join(" "),
        language: detected_lang,
        duration,
        words: None,
    })
}

/// Parses, transcribes or diarizes, and formats `/v1/audio/transcriptions`.
pub fn handle_transcribe(
    model: &crate::api::Model,
    content_type: Option<&str>,
    body: &[u8],
) -> Result<AudioBody, TranscribeError> {
    let ct = content_type.ok_or_else(|| TranscribeError::bad("missing Content-Type", "file"))?;
    let form = parse_form(ct, body)?;
    let wants_diarize = form.diarize || form.response_format.as_deref() == Some("diarized_json");
    if wants_diarize {
        let fmt = form.response_format.as_deref().unwrap_or("diarized_json");
        return run_diarize(model, &form, fmt);
    }
    let out = transcribe_audio(model, &form)?;
    let fmt = form.response_format.as_deref().unwrap_or("json");
    format_plain(&out, fmt)
}
