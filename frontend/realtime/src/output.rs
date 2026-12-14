//! Audio preferences, speech detection and client playback reports.

use crate::audio::AudioFormat;
use crate::protocol::parse_format_value;
use crate::voice::{Playback, VoiceConfig};
use serde_json::Value;
use tessera_tasks::api::SpeechParams;

#[derive(Default)]
pub(crate) struct Detection {
    pub respond: Option<bool>,
    pub interrupt: Option<bool>,
    pub explicit_silence: bool,
    pub min_words: Option<usize>,
}

impl Detection {
    pub fn parse(session: &Value) -> Result<Self, &'static str> {
        let td = session["audio"]["input"]
            .get("turn_detection")
            .unwrap_or(&session["turn_detection"]);
        let flag = |key: &str| {
            td.get(key)
                .filter(|v| !v.is_null())
                .map(|v| v.as_bool().ok_or("expected boolean turn detection flag"))
                .transpose()
        };
        let min_words = td
            .get("min_interruption_words")
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n != 0)
                    .ok_or("expected positive min_interruption_words")
            })
            .transpose()?;
        Ok(Self {
            respond: flag("create_response")?,
            interrupt: flag("interrupt_response")?,
            explicit_silence: td.get("silence_duration_ms").is_some_and(|v| !v.is_null()),
            min_words,
        })
    }
}

#[derive(Default)]
pub(crate) struct Output {
    pub audio: Option<bool>,
    pub voice: Option<String>,
    pub rate: Option<u32>,
}

impl Output {
    pub fn parse(v: &Value) -> Result<Self, &'static str> {
        let out = &v["audio"]["output"];
        let voice = out
            .get("voice")
            .or_else(|| v.get("voice"))
            .filter(|v| !v.is_null())
            .map(|v| v.as_str().map(str::to_owned).ok_or("expected voice name"))
            .transpose()?;
        let format = out
            .get("format")
            .or_else(|| v.get("output_audio_format"))
            .filter(|v| !v.is_null());
        let rate = match format.map(parse_format_value).transpose()? {
            Some(AudioFormat::Pcm16 { sample_rate }) => Some(sample_rate),
            Some(_) => return Err("expected PCM16 output"),
            None => None,
        };
        let audio = v
            .get("output_modalities")
            .or_else(|| v.get("modalities"))
            .filter(|v| !v.is_null())
            .map(|v| {
                let list = v.as_array().ok_or("expected output modalities")?;
                if list.is_empty() || !list.iter().all(|v| v == "audio" || v == "text") {
                    return Err("expected audio or text");
                }
                Ok(list.iter().any(|v| v == "audio"))
            })
            .transpose()?;
        Ok(Self { voice, rate, audio })
    }

    pub fn apply(&mut self, update: Self) {
        self.audio = update.audio.or(self.audio);
        self.rate = update.rate.or(self.rate);
        if update.voice.is_some() {
            self.voice = update.voice;
        }
    }

    pub fn config(&self, ahead_ms: u64) -> VoiceConfig {
        VoiceConfig {
            voice: self.voice.clone(),
            rate: self.rate.unwrap_or(24_000),
            ahead_ms,
            params: SpeechParams {
                max_frames: 600,
                temperature: 0.7,
                top_p: 0.7,
                top_k: 30,
                repetition_penalty: 1.0,
                seed: None,
                emit_pcm: true,
                emit_codes: false,
            },
        }
    }
}

pub(crate) struct Report {
    pub item: String,
    pub end: u64,
    pub event: Option<String>,
}

impl Report {
    pub fn parse(v: &Value) -> Result<Self, &'static str> {
        if v["content_index"].as_u64() != Some(0) {
            return Err("expected content_index 0");
        }
        Ok(Self {
            item: v["item_id"].as_str().ok_or("expected item_id")?.into(),
            end: v["audio_end_ms"]
                .as_u64()
                .ok_or("expected nonnegative audio_end_ms")?,
            event: v["event_id"].as_str().map(str::to_owned),
        })
    }
}

pub(crate) struct Spoken {
    pub item: String,
    pub history: usize,
    pub rate: u32,
    pub playback: Playback,
}

impl Spoken {
    pub fn new(item: &str, history: usize, rate: u32) -> Self {
        Self {
            item: item.into(),
            history,
            rate,
            playback: Playback::new(rate),
        }
    }
}
